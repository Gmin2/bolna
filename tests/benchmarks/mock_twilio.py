"""Mock Twilio Media Streams websocket.

Replays a wav file as Twilio-compatible JSON frames so Bolna's
TelephonyInputHandler can be exercised without any real websocket
or telephony account.

Audio contract matches what Twilio actually sends:
  - 8 kHz mulaw, mono
  - 20 ms per media frame (160 bytes)
  - JSON messages shaped {"event": "start|media|stop", ...}

The mock paces itself in real-time via asyncio.sleep so that the
downstream event loop experiences realistic inter-arrival timings
(100 ms flush boundaries inside TelephonyInputHandler, provider
VAD callbacks, etc.).
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import time
import wave
from dataclasses import dataclass, field
from typing import Optional

from starlette.websockets import WebSocketDisconnect


FRAME_MS = 20
SAMPLE_RATE_TWILIO = 8000
SAMPLES_PER_FRAME = SAMPLE_RATE_TWILIO * FRAME_MS // 1000  # 160


@dataclass
class FrameLog:
    """Record of one outbound Twilio media frame."""

    frame_index: int
    wall_clock_ts: float  # time.monotonic() when frame was yielded
    media_ts_ms: int      # Twilio-style timestamp carried in the JSON
    payload_bytes: int    # size of mulaw payload, typically 160


@dataclass
class MockTwilioWebSocket:
    """Async websocket stand-in that yields Twilio media frames from a wav.

    Use like:
        ws = MockTwilioWebSocket.from_wav("fixture.wav")
        handler = TelephonyInputHandler(queues=..., websocket=ws, ...)
        await handler._listen()
    """

    mulaw_bytes: bytes
    stream_sid: str = "MZ" + "0" * 30
    call_sid: str = "CA" + "0" * 30
    pace_real_time: bool = True
    frame_log: list[FrameLog] = field(default_factory=list)

    _message_queue: asyncio.Queue = field(default_factory=asyncio.Queue, init=False)
    _producer_task: Optional[asyncio.Task] = field(default=None, init=False)
    _start_monotonic: Optional[float] = field(default=None, init=False)

    # ---------- construction helpers ----------

    @classmethod
    def from_wav(cls, wav_path: str, pace_real_time: bool = True) -> "MockTwilioWebSocket":
        """Load a wav, downmix + resample + encode to 8kHz mulaw."""
        with wave.open(wav_path, "rb") as w:
            n_channels = w.getnchannels()
            samp_width = w.getsampwidth()
            sample_rate = w.getframerate()
            pcm = w.readframes(w.getnframes())

        if samp_width != 2:
            pcm, samp_width = audioop.lin2lin(pcm, samp_width, 2), 2
        if n_channels == 2:
            pcm = audioop.tomono(pcm, samp_width, 0.5, 0.5)
        if sample_rate != SAMPLE_RATE_TWILIO:
            pcm, _ = audioop.ratecv(
                pcm, samp_width, 1, sample_rate, SAMPLE_RATE_TWILIO, None
            )

        mulaw = audioop.lin2ulaw(pcm, samp_width)
        return cls(mulaw_bytes=mulaw, pace_real_time=pace_real_time)

    # ---------- websocket surface used by TelephonyInputHandler ----------

    async def receive_text(self) -> str:
        """Returns the next JSON frame as a text string, blocking until available."""
        if self._producer_task is None:
            self._producer_task = asyncio.create_task(self._produce_frames())
        msg = await self._message_queue.get()
        if msg is _SENTINEL_DISCONNECT:
            raise WebSocketDisconnect(code=1000)
        return msg

    async def close(self) -> None:
        if self._producer_task is not None and not self._producer_task.done():
            self._producer_task.cancel()

    # ---------- internals ----------

    async def _produce_frames(self) -> None:
        """Emit start -> N media frames -> stop, paced to 20 ms per frame."""
        self._start_monotonic = time.monotonic()

        start_packet = {
            "event": "start",
            "sequenceNumber": "1",
            "start": {
                "accountSid": "AC" + "0" * 32,
                "streamSid": self.stream_sid,
                "callSid": self.call_sid,
                "tracks": ["inbound"],
                "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
            },
            "streamSid": self.stream_sid,
        }
        await self._message_queue.put(json.dumps(start_packet))

        total_frames = len(self.mulaw_bytes) // SAMPLES_PER_FRAME
        for i in range(total_frames):
            chunk = self.mulaw_bytes[i * SAMPLES_PER_FRAME : (i + 1) * SAMPLES_PER_FRAME]
            media_ts_ms = i * FRAME_MS

            if self.pace_real_time:
                target_elapsed = media_ts_ms / 1000.0
                actual_elapsed = time.monotonic() - self._start_monotonic
                delay = target_elapsed - actual_elapsed
                if delay > 0:
                    await asyncio.sleep(delay)

            now_monotonic = time.monotonic()
            self.frame_log.append(
                FrameLog(
                    frame_index=i,
                    wall_clock_ts=now_monotonic,
                    media_ts_ms=media_ts_ms,
                    payload_bytes=len(chunk),
                )
            )

            media_packet = {
                "event": "media",
                "sequenceNumber": str(i + 2),
                "media": {
                    "track": "inbound",
                    "chunk": str(i + 1),
                    "timestamp": str(media_ts_ms),
                    "payload": base64.b64encode(chunk).decode("ascii"),
                },
                "streamSid": self.stream_sid,
            }
            await self._message_queue.put(json.dumps(media_packet))

        stop_packet = {
            "event": "stop",
            "sequenceNumber": str(total_frames + 2),
            "stop": {"accountSid": "AC" + "0" * 32, "callSid": self.call_sid},
            "streamSid": self.stream_sid,
        }
        await self._message_queue.put(json.dumps(stop_packet))
        await self._message_queue.put(_SENTINEL_DISCONNECT)


_SENTINEL_DISCONNECT = object()


if __name__ == "__main__":
    # Smoke test: load a wav, pull a handful of frames, print shape.
    import sys

    async def _main() -> None:
        path = sys.argv[1] if len(sys.argv) > 1 else "tests/benchmarks/fixtures/leading_speech.wav"
        ws = MockTwilioWebSocket.from_wav(path, pace_real_time=False)
        got = []
        for _ in range(5):
            got.append(await ws.receive_text())
        for m in got:
            p = json.loads(m)
            evt = p["event"]
            if evt == "media":
                print(f"media ts={p['media']['timestamp']}ms payload_b64_len={len(p['media']['payload'])}")
            else:
                print(f"event={evt}")
        await ws.close()

    asyncio.run(_main())
