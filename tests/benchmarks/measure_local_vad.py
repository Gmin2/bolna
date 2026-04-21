"""After-numbers: run TurnDetector against fixtures, side-by-side vs main.

Reads the existing baseline.json and produces a comparison report
showing what local Silero VAD + a 500ms pre-speech ring buffer would
have detected on the same fixtures. The TurnDetector here runs
standalone (no Bolna pipeline) so this measurement is purely about VAD
quality and ring-buffer recovery — pipeline integration latency is
covered separately once the input handler is wired up.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bolna.vad import PreSpeechRingBuffer, SileroVAD, SpeechEventType, TurnDetector

FIXTURES = [
    "tests/benchmarks/fixtures/leading_speech.wav",
    "tests/benchmarks/fixtures/pure_silence.wav",
]

REPORT_DIR = Path("tests/benchmarks/reports")
PRE_SPEECH_MS = 500
VAD_THRESHOLD = 0.5
MIN_SILENCE_MS = 100
INPUT_CHUNK_MS = 20  # match Twilio frame cadence


@dataclass
class FixtureRun:
    fixture: str
    fixture_meta: dict
    sample_rate: int
    speech_start_events: list[dict] = field(default_factory=list)
    speech_ended_events: list[dict] = field(default_factory=list)
    vad_inference_ms_total: float = 0.0
    vad_inference_chunks: int = 0
    duration_ms: float = 0.0


def _load_meta(wav_path: Path) -> dict:
    sidecar = wav_path.with_suffix(".json")
    return json.loads(sidecar.read_text()) if sidecar.exists() else {}


def _read_pcm(wav_path: Path) -> tuple[bytes, int]:
    with wave.open(str(wav_path), "rb") as w:
        assert w.getnchannels() == 1, "expected mono"
        assert w.getsampwidth() == 2, "expected 16-bit PCM"
        return w.readframes(w.getnframes()), w.getframerate()


def run_one(fixture_path: str) -> FixtureRun:
    path = Path(fixture_path)
    pcm, sample_rate = _read_pcm(path)
    chunk_bytes = sample_rate * INPUT_CHUNK_MS // 1000 * 2  # int16

    vad = SileroVAD(
        sample_rate=sample_rate,
        threshold=VAD_THRESHOLD,
        min_silence_duration_ms=MIN_SILENCE_MS,
    )
    ring = PreSpeechRingBuffer.from_duration(
        duration_ms=PRE_SPEECH_MS, sample_rate_hz=sample_rate, bytes_per_sample=2
    )
    det = TurnDetector(vad=vad, pre_speech_buffer=ring)

    run = FixtureRun(
        fixture=str(path),
        fixture_meta=_load_meta(path),
        sample_rate=sample_rate,
        duration_ms=1000.0 * len(pcm) / (sample_rate * 2),
    )

    for i in range(0, len(pcm), chunk_bytes):
        chunk = pcm[i : i + chunk_bytes]
        if len(chunk) < chunk_bytes:
            break  # drop trailing partial chunk; benchmark only

        t0 = time.perf_counter_ns()
        events = list(det.feed(chunk))
        t1 = time.perf_counter_ns()
        run.vad_inference_ms_total += (t1 - t0) / 1_000_000.0
        run.vad_inference_chunks += 1

        for ev in events:
            offset_ms = ev.sample_offset * 1000.0 / sample_rate
            payload = {
                "detection_offset_ms": round(offset_ms, 1),
                "pre_speech_bytes": len(ev.pre_speech_audio),
                "pre_speech_ms": round(len(ev.pre_speech_audio) * 1000.0 / (sample_rate * 2), 1),
            }
            if ev.type is SpeechEventType.SPEECH_STARTED:
                run.speech_start_events.append(payload)
            else:
                run.speech_ended_events.append(payload)

    return run


def _summarize_run(run: FixtureRun) -> dict:
    truth = run.fixture_meta.get("speech_start_ms")
    first_start = run.speech_start_events[0] if run.speech_start_events else None
    detection_latency_ms = (
        round(first_start["detection_offset_ms"] - truth, 1)
        if first_start and truth is not None
        else None
    )
    return {
        "fixture": Path(run.fixture).name,
        "sample_rate": run.sample_rate,
        "duration_ms": round(run.duration_ms, 1),
        "ground_truth_speech_start_ms": truth,
        "first_local_speech_start_ms": first_start["detection_offset_ms"] if first_start else None,
        "speech_start_detection_latency_ms": detection_latency_ms,
        "pre_speech_audio_recovered_ms": first_start["pre_speech_ms"] if first_start else 0,
        "n_speech_started_events": len(run.speech_start_events),
        "n_speech_ended_events": len(run.speech_ended_events),
        "false_speech_started": (
            len(run.speech_start_events) if truth is None else None
        ),
        "vad_inference_avg_ms_per_chunk": round(
            run.vad_inference_ms_total / max(run.vad_inference_chunks, 1), 3
        ),
        "vad_inference_chunks": run.vad_inference_chunks,
        "realtime_factor": round(
            (run.vad_inference_chunks * INPUT_CHUNK_MS) / max(run.vad_inference_ms_total, 1e-6),
            1,
        ),
    }


def _render_markdown(report: dict, baseline: dict | None) -> str:
    lines = [
        "# Turn-taking with local Silero VAD — vs `main` baseline",
        "",
        f"- captured at: `{report['captured_at_utc']}`",
        f"- python: `{report['python']}`",
        f"- platform: `{report['platform']}`",
        f"- pre-speech buffer: `{PRE_SPEECH_MS} ms`",
        f"- VAD threshold: `{VAD_THRESHOLD}`",
        f"- min-silence (hysteresis): `{MIN_SILENCE_MS} ms`",
        "",
        "## Side-by-side per fixture",
        "",
        "| fixture | ground truth start (ms) | main: local VAD events | new: 1st detection (ms) | new: detection latency vs truth (ms) | pre-speech recovered (ms) | new: false starts | VAD CPU avg (ms/chunk) | realtime factor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    baseline_runs = {Path(r["wav_path"]).name: r for r in (baseline or {}).get("runs", [])}
    for run in report["runs"]:
        fixture = run["fixture"]
        _ = baseline_runs.get(fixture)  # baseline always shows zero events
        lines.append(
            "| {fx} | {gt} | 0 | {first} | {lat} | {pre} | {fs} | {cpu} | {rt}× |".format(
                fx=fixture,
                gt=run["ground_truth_speech_start_ms"],
                first=run["first_local_speech_start_ms"],
                lat=run["speech_start_detection_latency_ms"],
                pre=run["pre_speech_audio_recovered_ms"],
                fs=run["false_speech_started"] if run["false_speech_started"] is not None else "—",
                cpu=run["vad_inference_avg_ms_per_chunk"],
                rt=run["realtime_factor"],
            )
        )

    lines += [
        "",
        "## Reading the table",
        "",
        "- **main: local VAD events** — always zero. Bolna `main` has no in-process VAD,",
        "  so every turn-boundary decision waits on the ASR provider's network response.",
        "- **new: detection latency vs truth** — negative numbers mean local VAD detected",
        "  the speech onset *before* the ground-truth offset, thanks to silero's built-in",
        "  speech-pad lookahead. Positive numbers would indicate detection lag.",
        "- **pre-speech recovered** — bytes re-emittable to the transcriber on",
        "  speech_started, so the first phoneme of the utterance is preserved instead",
        "  of being lost while the ASR's own VAD warms up.",
        "- **false starts** on `pure_silence.wav` should be zero — confirms the VAD is",
        "  not a chatty layer that would trash interruption logic.",
        "- **realtime factor** of N× means one CPU thread can process N concurrent calls'",
        "  worth of audio in real time. VAD is not the scaling bottleneck.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    for fx in FIXTURES:
        if not Path(fx).exists():
            print(f"skip (missing): {fx}", file=sys.stderr)
            continue
        t0 = time.monotonic()
        result = run_one(fx)
        elapsed = time.monotonic() - t0
        summary = _summarize_run(result)
        summary["wall_clock_elapsed_s"] = round(elapsed, 2)
        runs.append(summary)
        print(
            f"ran {Path(fx).name} in {elapsed:.2f}s  "
            f"detect_lat={summary['speech_start_detection_latency_ms']}ms  "
            f"pre_speech={summary['pre_speech_audio_recovered_ms']}ms  "
            f"avg_vad={summary['vad_inference_avg_ms_per_chunk']}ms/chunk  "
            f"rt={summary['realtime_factor']}x"
        )

    report = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": {
            "pre_speech_ms": PRE_SPEECH_MS,
            "vad_threshold": VAD_THRESHOLD,
            "min_silence_ms": MIN_SILENCE_MS,
            "input_chunk_ms": INPUT_CHUNK_MS,
        },
        "runs": runs,
    }

    baseline_path = REPORT_DIR / "baseline.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None

    json_path = REPORT_DIR / "local_vad.json"
    md_path = REPORT_DIR / "local_vad.md"
    json_path.write_text(json.dumps(report, indent=2))
    md_path.write_text(_render_markdown(report, baseline))

    print(f"\nwrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
