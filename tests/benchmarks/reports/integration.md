# Integration: Bolna input handler + local Silero VAD

- captured at: `2026-04-21T08:05:41+00:00`
- python: `3.12.3`
- platform: `Linux-6.8.0-107-generic-x86_64-with-glibc2.39`
- vad_config: `{"sample_rate": 8000, "threshold": 0.5, "min_silence_ms": 100, "speech_pad_ms": 30, "pre_speech_ms": 500}`

## What this run proves

The real `TelephonyInputHandler` was instantiated with a `vad_config`
and a `speech_events_queue`. Mulaw frames from the mock Twilio socket
were decoded and piped through the turn detector on every 20ms frame,
with events collected as they arrived. With `vad_config=None`
(the default) the handler path is unchanged from `main`.

## Per-fixture results

| fixture | ground truth (ms) | main speech events | new speech events | 1st detection media_ts (ms) | detection latency vs truth (ms) | pre-speech flushed to transcriber (ms) | flush packets | transcriber coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leading_speech.wav | 1500 | 0 | 2 | 1520 | 20 | 1000.0 | 2 | 0.6833 |
| pure_silence.wav | — | 0 | 0 | — | — | 0.0 | 0 | 0.0 |

## What the pre-speech flush means

On each `speech_started` event the ring buffer's mulaw bytes are
injected into the transcriber queue ahead of the next regular 200ms
batch. The `media_buffer` is simultaneously cleared so no audio is
double-sent. Net effect: the ASR receives ~500ms of acoustic context
*before* the first phoneme of the utterance, which is what buys the
clean first-syllable transcript.

## Backwards-compatibility check

With `vad_config=None` the transcriber receives byte-for-byte the same
packet stream as unmodified `main`. With VAD enabled the only delta is
the extra pre-speech flush packet on speech boundaries (tagged
`is_pre_speech_flush=True` in meta_info).

## What to pair this with

- `reports/baseline.md` -- same fixtures, `main` behaviour (zero local events).
- `reports/local_vad.md` -- TurnDetector in isolation (no handler),
  showing the VAD quality ceiling before integration overhead.
- Follow-up PR: wire `speech_events_queue` into `task_manager.interruption_manager`
  so barge-in actually consumes the local signal instead of waiting on the ASR.
