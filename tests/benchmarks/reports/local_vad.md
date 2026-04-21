# Turn-taking with local Silero VAD — vs `main` baseline

- captured at: `2026-04-20T19:22:19+00:00`
- python: `3.12.3`
- platform: `Linux-6.8.0-107-generic-x86_64-with-glibc2.39`
- pre-speech buffer: `500 ms`
- VAD threshold: `0.5`
- min-silence (hysteresis): `100 ms`

## Side-by-side per fixture

| fixture | ground truth start (ms) | main: local VAD events | new: 1st detection (ms) | new: detection latency vs truth (ms) | pre-speech recovered (ms) | new: false starts | VAD CPU avg (ms/chunk) | realtime factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leading_speech.wav | 1500 | 0 | 1474.0 | -26.0 | 500.0 | — | 0.234 | 85.5× |
| pure_silence.wav | None | 0 | None | None | 0 | 0 | 0.2 | 100.1× |

## Reading the table

- **main: local VAD events** — always zero. Bolna `main` has no in-process VAD,
  so every turn-boundary decision waits on the ASR provider's network response.
- **new: detection latency vs truth** — negative numbers mean local VAD detected
  the speech onset *before* the ground-truth offset, thanks to silero's built-in
  speech-pad lookahead. Positive numbers would indicate detection lag.
- **pre-speech recovered** — bytes re-emittable to the transcriber on
  speech_started, so the first phoneme of the utterance is preserved instead
  of being lost while the ASR's own VAD warms up.
- **false starts** on `pure_silence.wav` should be zero — confirms the VAD is
  not a chatty layer that would trash interruption logic.
- **realtime factor** of N× means one CPU thread can process N concurrent calls'
  worth of audio in real time. VAD is not the scaling bottleneck.
