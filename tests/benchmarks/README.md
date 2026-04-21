# Bolna turn-taking benchmark

A reproducible harness for measuring Bolna's turn-taking behaviour — how
quickly the orchestrator detects that a caller has started (or stopped)
speaking, and how much of the user's audio actually reaches the downstream
transcriber before the speech-started signal fires.

## Why this exists

Bolna today has no in-process VAD. Every `speech_started` / `speech_ended`
event comes from the ASR provider (Deepgram, Sarvam, ElevenLabs) over the
network. That means:

1. The first 100-300ms of each utterance is gambled against the provider's
   own VAD latency — if it fires late, the ASR starts recognizing mid-phoneme
   and the first word is often clipped in the transcript.
2. Barge-in detection pays a full websocket round-trip to the ASR before
   Bolna knows the agent should stop talking.
3. Turn-taking feel changes when you swap ASR providers — Bolna doesn't own
   the behaviour.

This harness produces numbers for those claims against unmodified `main`,
then against a proposed local-VAD + pre-speech-ring-buffer implementation,
so the improvement can be argued from data.

## What the harness does

- Replays a pre-recorded wav file through a mock Twilio websocket at
  real-time pace (20ms mulaw packets, matching Twilio Media Streams).
- Runs Bolna's real `TelephonyInputHandler` against that mock socket.
- Captures everything that reaches the transcriber queue, with wall-clock
  timestamps.
- Compares what arrived to what should have arrived given ground-truth
  speech boundaries on the source wav.

## Metrics

| Metric | Definition |
| --- | --- |
| `leading_audio_capture_rate` | Fraction of speech samples before the first speech-started event that still reach the transcriber (higher = better; ring buffer pushes this toward 1.0). |
| `speech_start_detection_latency_ms` | Time from the first speech sample in the source wav to the first `speech_started` event emitted inside Bolna. |
| `first_transcriber_byte_latency_ms` | Time from audio entering the websocket to the first byte arriving in the transcriber queue. |
| `false_speech_started_per_min` | Number of `speech_started` events fired while the source wav contains silence / noise only. |

## Layout

```
tests/benchmarks/
├── README.md             # this file
├── fixtures/             # test wav files + ground-truth labels
├── mock_twilio.py        # fake websocket streaming wav as Twilio media frames
├── harness.py            # wires mock socket into TelephonyInputHandler
└── measure_baseline.py   # entry point: run harness, emit metrics report
```

## Running

```
cd bolna-repo
PYTHONPATH=. python tests/benchmarks/measure_baseline.py \
    --fixture tests/benchmarks/fixtures/leading_speech.wav \
    --speech-start-ms 1200
```

## Status

- [x] Directory scaffold + mock Twilio socket
- [ ] Baseline measurement against main
- [ ] Silero VAD + ring-buffer integration
- [ ] After-numbers measurement
- [ ] Side-by-side report artifact
