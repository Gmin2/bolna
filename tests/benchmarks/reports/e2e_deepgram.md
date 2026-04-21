# E2E benchmark — Bolna telephony path against real Deepgram

- captured at: `2026-04-21T05:27:07+00:00`
- python: `3.12.3`
- platform: `Linux-6.8.0-107-generic-x86_64-with-glibc2.39`
- Deepgram model: `nova-2-general`
- vad_config when enabled: `{"sample_rate": 8000, "threshold": 0.5, "min_silence_ms": 100, "speech_pad_ms": 30, "pre_speech_ms": 500}`

Each fixture is replayed through the real `TelephonyInputHandler`
twice -- once with the new VAD layer disabled (mirrors `main`) and
once with it enabled. The bytes the handler decides to forward are
streamed to a real Deepgram session over the same wire contract
Bolna's production transcriber uses.

## Side-by-side per fixture

| fixture | mode | bytes to ASR | audio ms to ASR | ASR speech_started (ms) | local speech_started (ms) | first interim (ms) | WER vs ground truth | final transcript |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| leading_speech.wav | main | 48000 | 6000.0 | 2049.88 | — | 2471.32 | 0.083 | And says, how do I get to Dublin? And the answer to that |
| leading_speech.wav | vad-on | 32800 | 4100.0 | 2059.42 | 1522.25 | 2461.81 | 0.083 | And says, how do I get to Dublin? And the answer to that |

## Ground-truth references

**leading_speech.wav**: `And says, how do I get to Dublin? And the answer that`

## How to read this

- **bytes to ASR** -- the audio our PR gates out is silence. With
  vad-on the transcriber never sees those bytes, which directly
  reduces Deepgram billing.
- **ASR speech_started (ms)** -- when *Deepgram* first emitted a
  SpeechStarted event for this stream. This is what `main` waits
  on for barge-in detection. With vad-on, Deepgram receives only
  speech-relevant audio so it fires sooner relative to its own
  bytes; either way the meaningful comparison is to the *local*
  speech_started value to the right.
- **local speech_started (ms)** -- our in-process detection time.
  On `main` this column is `—` because no local VAD exists.
- **WER vs ground truth** -- Word Error Rate against a Deepgram
  *pre-recorded* transcript of the same wav. Lower is better.
  This is the apples-to-apples quality measurement -- if the PR
  somehow degraded transcription it would surface here.

## Reproduce

```
DEEPGRAM_API_KEY=... PYTHONPATH=. python tests/benchmarks/measure_e2e_deepgram.py
```

Per-run raw Deepgram event logs are saved alongside this report
under `deepgram_raw/` for full traceability.
