# Turn-taking baseline — Bolna `main`

- captured at: `2026-04-21T08:05:01+00:00`
- bolna version: `0.10.8`
- python: `3.12.3`
- platform: `Linux-6.8.0-107-generic-x86_64-with-glibc2.39`

## Runs

| fixture | input ms | transcriber ms | coverage | packets | first packet ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| leading_speech.wav | 6000.0 | 6000.0 | 1.0 | 30 | 181.1 |
| pure_silence.wav | 30000.0 | 30000.0 | 1.0 | 150 | 180.56 |

## What the numbers say

- **coverage ratio = 1.0** on every fixture: Bolna forwards every mulaw byte it
  receives straight to the transcriber queue. There is no in-process gating,
  ring buffer, or pre-speech padding.
- **zero local `speech_started` events**: Bolna itself never decides when
  speech has started — that decision is entirely delegated to the remote ASR
  (Deepgram / Sarvam / ElevenLabs). On `pure_silence.wav` this is obviously
  safe; on `leading_speech.wav` it means the first utterance's detection
  latency depends on whatever the provider's own VAD decides over a network
  round-trip.
- **first transcriber packet wall-clock ≈ 200 ms**: matches the input handler's
  10×20ms batching in `bolna/input_handlers/telephony.py:131` — no data loss,
  but also no way to react before a full 200 ms window has been collected.

These baseline characteristics are what the Silero VAD + pre-speech ring
buffer PR is designed to improve on.
