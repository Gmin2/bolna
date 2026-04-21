"""End-to-end benchmark against real Deepgram.

Runs each fixture twice through the *real* TelephonyInputHandler path:
  1. vad_config = None       -> mirrors Bolna `main` (no local VAD)
  2. vad_config = {...}       -> our PR (local Silero + ring buffer + gating)

In both runs the bytes that the input handler decides to forward are
streamed to Deepgram over the same wire contract Bolna uses in
production (mulaw/8000, vad_events, interim_results, endpointing=400).
We capture every Deepgram event, compute WER against a ground-truth
transcript, and emit a side-by-side report plus per-run raw event logs
so the comparison is fully reproducible from a Deepgram key alone.
"""

from __future__ import annotations

import asyncio
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from jiwer import wer

from bolna.input_handlers.telephony import TelephonyInputHandler
from tests.benchmarks.deepgram_capture import DeepgramCapture, load_api_key
from tests.benchmarks.mock_twilio import MockTwilioWebSocket

FIXTURES = ["tests/benchmarks/fixtures/leading_speech.wav"]

REPORT_DIR = Path("tests/benchmarks/reports")
RAW_DIR = REPORT_DIR / "deepgram_raw"

VAD_CONFIG = {
    "sample_rate": 8000,
    "threshold": 0.5,
    "min_silence_ms": 100,
    "speech_pad_ms": 30,
    "pre_speech_ms": 500,
}


async def _pump_transcriber_to_deepgram(
    q: asyncio.Queue, dg: DeepgramCapture, listen_task: asyncio.Task
) -> None:
    """Forward every audio packet from the transcriber queue to Deepgram.

    Stops when the input handler signals EOS (data is None / meta_info.eos)
    or when the listen task has finished and the queue is drained.
    """
    while True:
        if listen_task.done() and q.empty():
            return
        try:
            packet = await asyncio.wait_for(q.get(), timeout=0.25)
        except asyncio.TimeoutError:
            continue
        meta = packet.get("meta_info", {}) or {}
        data = packet.get("data")
        if meta.get("eos"):
            return
        if isinstance(data, (bytes, bytearray)) and data:
            await dg.send_audio(bytes(data))


async def _run_once(wav_path: str, vad_config: dict | None, api_key: str) -> dict:
    """Single fixture × single mode E2E run. Returns a structured result."""
    queues: dict[str, asyncio.Queue] = {
        "transcriber": asyncio.Queue(),
        "dtmf": asyncio.Queue(),
    }
    speech_events_queue: asyncio.Queue | None = (
        asyncio.Queue() if vad_config else None
    )

    ws = MockTwilioWebSocket.from_wav(wav_path, pace_real_time=True)
    handler = TelephonyInputHandler(
        queues=queues,
        websocket=ws,
        input_types={"audio": 1},
        mark_event_meta_data=None,
        turn_based_conversation=False,
        is_welcome_message_played=False,
        observable_variables={},
        vad_config=vad_config,
        speech_events_queue=speech_events_queue,
    )
    handler.stream_sid = ws.stream_sid  # type: ignore[assignment]
    handler.call_sid = ws.call_sid  # type: ignore[assignment]
    handler.io_provider = "twilio"  # type: ignore[assignment]

    dg = DeepgramCapture(api_key=api_key)
    await dg.open()

    t0 = time.monotonic()
    listen_task = asyncio.create_task(handler._listen())
    pump_task = asyncio.create_task(
        _pump_transcriber_to_deepgram(queues["transcriber"], dg, listen_task)
    )

    local_speech_events: list[dict] = []
    if speech_events_queue is not None:
        async def _drain_speech() -> None:
            while True:
                if listen_task.done() and speech_events_queue.empty():
                    return
                try:
                    ev = await asyncio.wait_for(speech_events_queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                local_speech_events.append(ev)

        speech_drain_task = asyncio.create_task(_drain_speech())
    else:
        speech_drain_task = None

    await listen_task
    await pump_task
    if speech_drain_task is not None:
        await speech_drain_task

    summary = await dg.close()
    elapsed = time.monotonic() - t0

    # ASR-side / local timing references
    first_local_started_ms = None
    if local_speech_events:
        first = next(
            (e for e in local_speech_events if e.get("type") == "speech_started"),
            None,
        )
        if first is not None:
            first_local_started_ms = round(
                (first["wall_clock_monotonic"] - t0) * 1000.0, 2
            )

    return {
        "wav_path": wav_path,
        "vad_enabled": vad_config is not None,
        "wall_clock_elapsed_s": round(elapsed, 2),
        "deepgram_summary": summary,
        "raw_events": [
            {
                "arrival_wall_ms_since_open": ev.arrival_wall_ms_since_open,
                "raw": ev.raw,
            }
            for ev in dg.events
        ],
        "local_speech_events": local_speech_events,
        "first_local_speech_started_ms": first_local_started_ms,
    }


def _norm(text: str) -> str:
    """jiwer expects loose normalisation; lowercase + strip."""
    return " ".join((text or "").lower().split())


def _render_markdown(report: dict) -> str:
    cfg = report["vad_config"]
    lines = [
        "# E2E benchmark — Bolna telephony path against real Deepgram",
        "",
        f"- captured at: `{report['captured_at_utc']}`",
        f"- python: `{report['python']}`",
        f"- platform: `{report['platform']}`",
        f"- Deepgram model: `{report['deepgram_model']}`",
        f"- vad_config when enabled: `{json.dumps(cfg)}`",
        "",
        "Each fixture is replayed through the real `TelephonyInputHandler`",
        "twice -- once with the new VAD layer disabled (mirrors `main`) and",
        "once with it enabled. The bytes the handler decides to forward are",
        "streamed to a real Deepgram session over the same wire contract",
        "Bolna's production transcriber uses.",
        "",
        "## Side-by-side per fixture",
        "",
        "| fixture | mode | bytes to ASR | audio ms to ASR | ASR speech_started (ms) | local speech_started (ms) | first interim (ms) | WER vs ground truth | final transcript |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for entry in report["fixtures"]:
        gt = entry["ground_truth"]
        for run in entry["runs"]:
            mode = "vad-on" if run["vad_enabled"] else "main"
            s = run["deepgram_summary"]
            transcript = (s.get("final_transcript") or "").replace("|", "\\|")
            wer_score = run.get("wer_vs_ground_truth")
            lines.append(
                "| {fx} | {mode} | {b} | {ms} | {dgs} | {locs} | {fi} | {w} | {t} |".format(
                    fx=Path(entry["wav_path"]).name,
                    mode=mode,
                    b=s.get("bytes_sent_to_deepgram"),
                    ms=s.get("audio_ms_sent_to_deepgram"),
                    dgs=s.get("first_speech_started_ms") if s.get("first_speech_started_ms") is not None else "—",
                    locs=run.get("first_local_speech_started_ms") if run.get("first_local_speech_started_ms") is not None else "—",
                    fi=s.get("first_interim_transcript_ms") if s.get("first_interim_transcript_ms") is not None else "—",
                    w=f"{wer_score:.3f}" if wer_score is not None else "—",
                    t=transcript or "_(empty)_",
                )
            )

    lines += ["", "## Ground-truth references", ""]
    for entry in report["fixtures"]:
        lines.append(f"**{Path(entry['wav_path']).name}**: `{entry['ground_truth']}`")
    lines += [
        "",
        "## How to read this",
        "",
        "- **bytes to ASR** -- the audio our PR gates out is silence. With",
        "  vad-on the transcriber never sees those bytes, which directly",
        "  reduces Deepgram billing.",
        "- **ASR speech_started (ms)** -- when *Deepgram* first emitted a",
        "  SpeechStarted event for this stream. This is what `main` waits",
        "  on for barge-in detection. With vad-on, Deepgram receives only",
        "  speech-relevant audio so it fires sooner relative to its own",
        "  bytes; either way the meaningful comparison is to the *local*",
        "  speech_started value to the right.",
        "- **local speech_started (ms)** -- our in-process detection time.",
        "  On `main` this column is `—` because no local VAD exists.",
        "- **WER vs ground truth** -- Word Error Rate against a Deepgram",
        "  *pre-recorded* transcript of the same wav. Lower is better.",
        "  This is the apples-to-apples quality measurement -- if the PR",
        "  somehow degraded transcription it would surface here.",
        "",
        "## Reproduce",
        "",
        "```",
        "DEEPGRAM_API_KEY=... PYTHONPATH=. python tests/benchmarks/measure_e2e_deepgram.py",
        "```",
        "",
        "Per-run raw Deepgram event logs are saved alongside this report",
        "under `deepgram_raw/` for full traceability.",
    ]
    return "\n".join(lines) + "\n"


async def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()

    fixture_results: list[dict] = []
    for wav in FIXTURES:
        if not Path(wav).exists():
            print(f"skip (missing): {wav}", file=sys.stderr)
            continue
        sidecar = Path(wav).with_suffix(".json")
        meta = json.loads(sidecar.read_text())
        ground_truth = meta.get("ground_truth_transcript") or ""

        runs: list[dict] = []
        for vad_cfg in (None, VAD_CONFIG):
            mode = "vad-on" if vad_cfg else "main"
            print(f"running {Path(wav).name} mode={mode} ...", flush=True)
            run = await _run_once(wav, vad_cfg, api_key)

            transcript = (run["deepgram_summary"].get("final_transcript") or "").strip()
            run["wer_vs_ground_truth"] = (
                wer(_norm(ground_truth), _norm(transcript))
                if ground_truth and transcript
                else None
            )

            raw_path = RAW_DIR / f"{Path(wav).stem}__{mode}.json"
            raw_path.write_text(json.dumps({
                "wav_path": wav,
                "mode": mode,
                "deepgram_summary": run["deepgram_summary"],
                "raw_events": run["raw_events"],
                "local_speech_events": run["local_speech_events"],
                "first_local_speech_started_ms": run["first_local_speech_started_ms"],
            }, indent=2))
            run["raw_log_path"] = str(raw_path)
            run.pop("raw_events", None)
            runs.append(run)
            print(
                f"  {mode}: bytes={run['deepgram_summary']['bytes_sent_to_deepgram']} "
                f"asr_started={run['deepgram_summary'].get('first_speech_started_ms')}ms "
                f"wer={run['wer_vs_ground_truth']}"
            )

        fixture_results.append({
            "wav_path": wav,
            "ground_truth": ground_truth,
            "runs": runs,
        })

    report = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "deepgram_model": "nova-2-general",
        "vad_config": VAD_CONFIG,
        "fixtures": fixture_results,
    }

    json_path = REPORT_DIR / "e2e_deepgram.json"
    md_path = REPORT_DIR / "e2e_deepgram.md"
    json_path.write_text(json.dumps(report, indent=2))
    md_path.write_text(_render_markdown(report))

    print(f"\nwrote {json_path}")
    print(f"wrote {md_path}")
    print(f"raw logs in {RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
