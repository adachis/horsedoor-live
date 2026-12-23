"""CLI entry point for HorseDoor Live."""

from __future__ import annotations

import argparse
import math
import os
import sys
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile

_DIAGNOSTIC_OPTIONS = ("--help", "--self-test", "--speech-self-test", "--mic-probe", "--load-probe")


@contextmanager
def _diagnostic_output(argv: list[str]):
    """Give a windowed diagnostic command an output stream when it has none."""
    options = [arg.partition("=")[0] for arg in argv]
    diagnostic = "-h" in options or any(
        option.startswith("--") and len(option) > 2 and flag.startswith(option)
        for option in options
        for flag in _DIAGNOSTIC_OPTIONS
    )
    if not diagnostic or os.name != "nt" or (sys.stdout is not None and sys.stderr is not None):
        yield
        return

    import ctypes

    from .constants import get_logs_dir

    # The windowed executable does not attach to its caller's console by default.
    # Python already provides streams for redirected handles.  Keep those streams.
    ctypes.WinDLL("kernel32").AttachConsole(0xFFFFFFFF)  # ATTACH_PARENT_PROCESS
    with ExitStack() as stack:
        try:
            output = stack.enter_context(open("CONOUT$", "w", encoding="utf-8"))
        except OSError:
            logs = get_logs_dir()
            logs.mkdir(parents=True, exist_ok=True)
            output = stack.enter_context(NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=logs, prefix="diagnostics-", suffix=".log", delete=False,
            ))
        if sys.stdout is None:
            stack.enter_context(redirect_stdout(output))
        if sys.stderr is None:
            stack.enter_context(redirect_stderr(output))
        yield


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
    argv = sys.argv[1:] if argv is None else argv
    with _diagnostic_output(argv):
        return _run(argv)


def _run(argv: list[str]) -> int:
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
