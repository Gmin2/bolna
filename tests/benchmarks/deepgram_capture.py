"""Streaming Deepgram client for the E2E benchmark.

Talks to Deepgram exactly the way Bolna's production transcriber does:
raw websocket to ``api.deepgram.com/v1/listen`` with mulaw/8000 params
(see bolna/transcriber/deepgram_transcriber.py:107-128). Using the same
wire contract makes the benchmark a faithful proxy for what would
happen on a real Bolna call.

This module is benchmark-only, so it stays simple:
  - feed mulaw bytes in via send_audio
  - all events (transcripts, SpeechStarted, UtteranceEnd, Metadata,
    final close) land in self.events with wall-clock timestamps
  - the running transcript is concatenated into self.final_transcript

Authentication uses the DEEPGRAM_API_KEY env var, loaded from the
nearest .env (gitignored).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlencode

import websockets
from dotenv import load_dotenv

DEEPGRAM_HOST = "api.deepgram.com"


@dataclass
class DeepgramEvent:
    arrival_monotonic: float            # local wall clock when we received this event
    arrival_wall_ms_since_open: float   # ms since the websocket was opened
    raw: dict                           # the full Deepgram JSON message


@dataclass
class DeepgramCapture:
    """Streaming Deepgram session that records everything for later analysis."""

    api_key: str
    encoding: str = "mulaw"
    sample_rate: int = 8000
    channels: int = 1
    model: str = "nova-2-general"
    language: str = "en"
    endpointing_ms: int = 400
    interim_results: bool = True
    vad_events: bool = True
    utterance_end_ms: int = 1000

    events: list[DeepgramEvent] = field(default_factory=list)
    bytes_sent: int = 0
    open_monotonic: Optional[float] = None
    final_transcript: str = ""
    _ws: Optional[websockets.ClientConnection] = None
    _reader_task: Optional[asyncio.Task] = None

    def _build_url(self) -> str:
        params = {
            "encoding": self.encoding,
            "sample_rate": str(self.sample_rate),
            "channels": str(self.channels),
            "model": self.model,
            "language": self.language,
            "interim_results": "true" if self.interim_results else "false",
            "vad_events": "true" if self.vad_events else "false",
            "endpointing": str(self.endpointing_ms),
            "utterance_end_ms": str(self.utterance_end_ms),
            "smart_format": "true",
        }
        return f"wss://{DEEPGRAM_HOST}/v1/listen?{urlencode(params)}"

    async def open(self) -> None:
        url = self._build_url()
        headers = [("Authorization", f"Token {self.api_key}")]
        self._ws = await websockets.connect(url, additional_headers=headers)
        self.open_monotonic = time.monotonic()
        self._reader_task = asyncio.create_task(self._reader_loop())

    async def send_audio(self, mulaw_bytes: bytes) -> None:
        if not self._ws or not mulaw_bytes:
            return
        self.bytes_sent += len(mulaw_bytes)
        await self._ws.send(mulaw_bytes)

    async def close(self) -> dict:
        """Send Deepgram's CloseStream message, drain remaining events, return summary."""
        if self._ws and self._reader_task and not self._reader_task.done():
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._reader_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._reader_task.cancel()
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass

        # Concatenate every is_final transcript into a single string in order.
        final_pieces: list[str] = []
        for ev in self.events:
            r = ev.raw
            if r.get("type") != "Results":
                continue
            if not r.get("is_final"):
                continue
            alt = (r.get("channel") or {}).get("alternatives") or []
            if alt and alt[0].get("transcript"):
                final_pieces.append(alt[0]["transcript"])
        self.final_transcript = " ".join(p for p in final_pieces if p).strip()

        return self.summary()

    async def _reader_loop(self) -> None:
        try:
            assert self._ws is not None
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                self.events.append(
                    DeepgramEvent(
                        arrival_monotonic=now,
                        arrival_wall_ms_since_open=round(
                            (now - (self.open_monotonic or now)) * 1000.0, 2
                        ),
                        raw=msg,
                    )
                )
        except websockets.ConnectionClosed:
            pass

    # ---------- analysis helpers ----------

    def first_event_of(self, type_name: str) -> Optional[DeepgramEvent]:
        for ev in self.events:
            if ev.raw.get("type") == type_name:
                return ev
        return None

    def first_speech_started_ms(self) -> Optional[float]:
        ev = self.first_event_of("SpeechStarted")
        return ev.arrival_wall_ms_since_open if ev else None

    def first_interim_transcript_ms(self) -> Optional[float]:
        for ev in self.events:
            r = ev.raw
            if r.get("type") != "Results":
                continue
            alt = (r.get("channel") or {}).get("alternatives") or []
            if alt and alt[0].get("transcript"):
                return ev.arrival_wall_ms_since_open
        return None

    def event_type_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for ev in self.events:
            t = ev.raw.get("type", "Unknown")
            out[t] = out.get(t, 0) + 1
        return out

    def summary(self) -> dict:
        return {
            "bytes_sent_to_deepgram": self.bytes_sent,
            "audio_ms_sent_to_deepgram": round(self.bytes_sent * 1000.0 / (self.sample_rate * 1), 1),
            "event_counts": self.event_type_counts(),
            "first_speech_started_ms": self.first_speech_started_ms(),
            "first_interim_transcript_ms": self.first_interim_transcript_ms(),
            "final_transcript": self.final_transcript,
        }


def load_api_key() -> str:
    """Load DEEPGRAM_API_KEY from the bolna-repo .env or the environment."""
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        raise RuntimeError(
            "DEEPGRAM_API_KEY not set. Add it to bolna-repo/.env or export it."
        )
    return key
