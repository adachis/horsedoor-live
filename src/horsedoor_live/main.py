"""CLI entry point for HorseDoor Live."""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be a positive number of seconds")
    return seconds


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
    parser.add_argument(
        "--load-probe", type=_positive_seconds, metavar="SECONDS",
        help="Sample local machine load and print JSON lines.",
    )
    # Ignore arguments meant for the launcher (--wait, --after-pid) instead of exiting on them,
    # so an older launcher that passes them through can never stop the app from starting.
    args, _unknown = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.load_probe is not None:
        from .overload import run_load_probe

        return run_load_probe(args.load_probe)

    if args.self_test:
        from .app import run_self_test

        return run_self_test()

    if args.mic_probe:
        from .speech.capture import run_mic_probe

        return run_mic_probe()

    if args.speech_self_test:
        from .app import run_speech_self_test

        return run_speech_self_test(Path(args.speech_self_test))

    from .single_instance import allow_startup

    with allow_startup() as allowed:
        if not allowed:
            return 0
        from .app import HorseDoorApp

        return HorseDoorApp().run()


if __name__ == "__main__":
    raise SystemExit(main())
