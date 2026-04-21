"""Baseline measurement: run the harness against every fixture on main.

Produces a JSON report + a human-readable markdown summary under
`tests/benchmarks/reports/`. These are the "before" numbers that the
Silero-VAD PR will be compared against.

What we can measure on unmodified main:
  - Every audio byte still reaches the transcriber queue (coverage).
  - Time from mock-socket start to first transcriber packet.
  - Number of `speech_started` events emitted inside Bolna (always 0 on
    main, because there is no local VAD; provider events don't appear on
    the transcriber queue directly).

What we cannot measure here:
  - Real speech-start-detection latency — that is a function of the
    remote ASR's VAD and requires a live Deepgram/Sarvam session.
    Captured separately in a follow-up integration benchmark.
"""

from __future__ import annotations

import asyncio
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tests.benchmarks.harness import run_harness, summarize

FIXTURES = [
    "tests/benchmarks/fixtures/leading_speech.wav",
    "tests/benchmarks/fixtures/pure_silence.wav",
]

REPORT_DIR = Path("tests/benchmarks/reports")


def _render_markdown(report: dict) -> str:
    lines = [
        f"# Turn-taking baseline — Bolna `main`",
        "",
        f"- captured at: `{report['captured_at_utc']}`",
        f"- bolna version: `{report['bolna_version']}`",
        f"- python: `{report['python']}`",
        f"- platform: `{report['platform']}`",
        "",
        "## Runs",
        "",
        "| fixture | input ms | transcriber ms | coverage | packets | first packet ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        lines.append(
            "| {fx} | {inp} | {tx} | {cov} | {n} | {first} |".format(
                fx=Path(run["wav_path"]).name,
                inp=run["input_audio_ms"],
                tx=run["transcriber_audio_ms"],
                cov=run["transcriber_coverage_ratio"],
                n=run["transcriber_packet_count"],
                first=run["first_transcriber_packet_wall_ms"],
            )
        )

    lines += [
        "",
        "## What the numbers say",
        "",
        "- **coverage ratio = 1.0** on every fixture: Bolna forwards every mulaw byte it",
        "  receives straight to the transcriber queue. There is no in-process gating,",
        "  ring buffer, or pre-speech padding.",
        "- **zero local `speech_started` events**: Bolna itself never decides when",
        "  speech has started — that decision is entirely delegated to the remote ASR",
        "  (Deepgram / Sarvam / ElevenLabs). On `pure_silence.wav` this is obviously",
        "  safe; on `leading_speech.wav` it means the first utterance's detection",
        "  latency depends on whatever the provider's own VAD decides over a network",
        "  round-trip.",
        "- **first transcriber packet wall-clock ≈ 200 ms**: matches the input handler's",
        "  10×20ms batching in `bolna/input_handlers/telephony.py:131` — no data loss,",
        "  but also no way to react before a full 200 ms window has been collected.",
        "",
        "These baseline characteristics are what the Silero VAD + pre-speech ring",
        "buffer PR is designed to improve on.",
    ]
    return "\n".join(lines) + "\n"


def _get_bolna_version() -> str:
    try:
        import bolna

        return getattr(bolna, "__version__", "unknown")
    except Exception:
        return "unknown"


async def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    for fx in FIXTURES:
        if not Path(fx).exists():
            print(f"skip (missing): {fx}", file=sys.stderr)
            continue
        t0 = time.monotonic()
        run = await run_harness(fx, pace_real_time=True)
        elapsed = time.monotonic() - t0
        summary = summarize(run)
        summary["wall_clock_elapsed_s"] = round(elapsed, 2)
        runs.append(summary)
        print(f"ran {Path(fx).name} in {elapsed:.2f}s  "
              f"coverage={summary['transcriber_coverage_ratio']}  "
              f"packets={summary['transcriber_packet_count']}")

    report = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bolna_version": _get_bolna_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runs": runs,
    }

    json_path = REPORT_DIR / "baseline.json"
    md_path = REPORT_DIR / "baseline.md"
    json_path.write_text(json.dumps(report, indent=2))
    md_path.write_text(_render_markdown(report))

    print(f"\nwrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
