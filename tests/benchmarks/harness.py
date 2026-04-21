"""Harness: wire MockTwilioWebSocket into Bolna's real TelephonyInputHandler.

Runs the real input handler against the mock socket, drains whatever
reaches the transcriber queue, and returns a structured record of
everything that happened with monotonic timestamps.

Metrics are computed separately by measure_baseline.py so this module
stays free of analysis logic.
"""

from __future__ import annotations

import asyncio
import json
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

from bolna.input_handlers.telephony import TelephonyInputHandler

from tests.benchmarks.mock_twilio import MockTwilioWebSocket


@dataclass
class TranscriberPacket:
    """One packet as it arrived on the transcriber queue."""

    arrival_monotonic: float
    byte_length: int
    is_eos: bool
    meta_info: dict


@dataclass
class HarnessRun:
    """Everything the harness captured during one run."""

    wav_path: str
    fixture_meta: dict            # ground-truth from the .json sidecar
    start_monotonic: float        # when the socket began emitting frames
    transcriber_packets: list[TranscriberPacket] = field(default_factory=list)
    total_input_audio_ms: float = 0.0
    total_transcriber_bytes: int = 0
    speech_events: list[dict] = field(default_factory=list)


def _load_fixture_meta(wav_path: Path) -> dict:
    sidecar = wav_path.with_suffix(".json")
    if sidecar.exists():
        return json.loads(sidecar.read_text())
    return {}


def _wav_duration_ms(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as w:
        return 1000.0 * w.getnframes() / w.getframerate()


def _mulaw_to_ms(byte_len: int) -> float:
    """Each mulaw byte at 8kHz is 1 sample = 0.125ms."""
    return byte_len * 0.125


async def run_harness(
    wav_path: str,
    pace_real_time: bool = True,
    vad_config: dict | None = None,
) -> HarnessRun:
    path = Path(wav_path)
    run = HarnessRun(
        wav_path=str(path),
        fixture_meta=_load_fixture_meta(path),
        start_monotonic=0.0,
        total_input_audio_ms=_wav_duration_ms(path),
    )

    queues: dict[str, asyncio.Queue] = {
        "transcriber": asyncio.Queue(),
        "dtmf": asyncio.Queue(),
    }
    observable_variables: dict = {}
    speech_events_queue: asyncio.Queue = asyncio.Queue() if vad_config else None  # type: ignore[assignment]

    ws = MockTwilioWebSocket.from_wav(str(path), pace_real_time=pace_real_time)
    handler = TelephonyInputHandler(
        queues=queues,
        websocket=ws,
        input_types={"audio": 1},
        mark_event_meta_data=None,
        turn_based_conversation=False,
        is_welcome_message_played=False,
        observable_variables=observable_variables,
        vad_config=vad_config,
        speech_events_queue=speech_events_queue,
    )
    # stream_sid / call_sid normally set via call_start(); set directly here.
    handler.stream_sid = ws.stream_sid  # type: ignore[assignment]
    handler.call_sid = ws.call_sid  # type: ignore[assignment]
    handler.io_provider = "twilio"  # type: ignore[assignment]

    run.start_monotonic = time.monotonic()

    listen_task = asyncio.create_task(handler._listen())
    drainer_task = asyncio.create_task(_drain_transcriber_queue(queues["transcriber"], run))
    speech_drain_task: asyncio.Task | None = None
    if speech_events_queue is not None:
        speech_drain_task = asyncio.create_task(
            _drain_speech_events(speech_events_queue, run, listen_task)
        )

    await listen_task
    await drainer_task
    if speech_drain_task is not None:
        await speech_drain_task

    return run


async def _drain_speech_events(
    q: asyncio.Queue, run: HarnessRun, listen_task: asyncio.Task
) -> None:
    """Pull speech events until the listen task is done and queue drained."""
    while True:
        if listen_task.done() and q.empty():
            return
        try:
            ev = await asyncio.wait_for(q.get(), timeout=0.25)
        except asyncio.TimeoutError:
            continue
        ev = dict(ev)
        ev["arrival_monotonic"] = time.monotonic()
        ev["arrival_wall_ms_since_start"] = round(
            (ev["arrival_monotonic"] - run.start_monotonic) * 1000.0, 2
        )
        run.speech_events.append(ev)


async def _drain_transcriber_queue(q: asyncio.Queue, run: HarnessRun) -> None:
    """Pull every packet off the transcriber queue until EOS."""
    while True:
        packet = await q.get()
        meta = packet.get("meta_info", {}) or {}
        data = packet.get("data")
        is_eos = bool(meta.get("eos"))
        byte_length = len(data) if isinstance(data, (bytes, bytearray)) else 0

        run.transcriber_packets.append(
            TranscriberPacket(
                arrival_monotonic=time.monotonic(),
                byte_length=byte_length,
                is_eos=is_eos,
                meta_info=dict(meta),
            )
        )
        if byte_length:
            run.total_transcriber_bytes += byte_length
        if is_eos:
            break


def summarize(run: HarnessRun) -> dict:
    """Produce a compact dict for logging or JSON dump."""
    audio_packets = [p for p in run.transcriber_packets if not p.is_eos]
    first_audio_wall_ms = (
        (audio_packets[0].arrival_monotonic - run.start_monotonic) * 1000.0
        if audio_packets
        else None
    )
    total_transcriber_audio_ms = _mulaw_to_ms(run.total_transcriber_bytes)

    first_speech_started = next(
        (e for e in run.speech_events if e.get("type") == "speech_started"),
        None,
    )
    pre_speech_flush_packets = [
        p for p in run.transcriber_packets
        if not p.is_eos and p.meta_info.get("is_pre_speech_flush")
    ]
    pre_speech_bytes_flushed = sum(p.byte_length for p in pre_speech_flush_packets)
    return {
        "wav_path": run.wav_path,
        "fixture_meta": run.fixture_meta,
        "input_audio_ms": round(run.total_input_audio_ms, 1),
        "transcriber_audio_ms": round(total_transcriber_audio_ms, 1),
        "transcriber_coverage_ratio": round(
            total_transcriber_audio_ms / run.total_input_audio_ms, 4
        ) if run.total_input_audio_ms else None,
        "transcriber_packet_count": len(audio_packets),
        "first_transcriber_packet_wall_ms": round(first_audio_wall_ms, 2) if first_audio_wall_ms else None,
        "saw_eos": any(p.is_eos for p in run.transcriber_packets),
        "speech_event_count": len(run.speech_events),
        "speech_started_count": sum(1 for e in run.speech_events if e.get("type") == "speech_started"),
        "speech_ended_count": sum(1 for e in run.speech_events if e.get("type") == "speech_ended"),
        "first_speech_started_media_ts_ms": first_speech_started["media_ts_ms"] if first_speech_started else None,
        "first_speech_started_wall_ms": first_speech_started["arrival_wall_ms_since_start"] if first_speech_started else None,
        "first_speech_started_pre_speech_bytes": first_speech_started["pre_speech_bytes"] if first_speech_started else None,
        "pre_speech_flush_packet_count": len(pre_speech_flush_packets),
        "pre_speech_bytes_flushed_to_transcriber": pre_speech_bytes_flushed,
        "pre_speech_flush_ms": round(_mulaw_to_ms(pre_speech_bytes_flushed), 1),
    }


if __name__ == "__main__":
    import sys

    async def _main() -> None:
        wav = sys.argv[1] if len(sys.argv) > 1 else "tests/benchmarks/fixtures/leading_speech.wav"
        run = await run_harness(wav, pace_real_time=True)
        print(json.dumps(summarize(run), indent=2))

    asyncio.run(_main())
