"""CLI entry point for HorseDoor Live."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="HorseDoorLive", add_help=True)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run headless import and fake speech pipeline verification and exit.",
    )
    parser.add_argument(
        "--speech-self-test",
        metavar="WAV",
        help="Load the configured speech model, transcribe a WAV via fake mic, and exit.",
    )
    parser.add_argument("--mic-probe", action="store_true", help="Try every microphone and print whether it captures.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        from .app import run_self_test

        return run_self_test()

    if args.mic_probe:
        from .speech.capture import run_mic_probe

        return run_mic_probe()

    if args.speech_self_test:
        from .app import run_speech_self_test

        return run_speech_self_test(Path(args.speech_self_test))

    from .app import HorseDoorApp

    app = HorseDoorApp()
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
