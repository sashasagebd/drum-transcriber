"""Command line: python -m drumtab transcribe song.mp3"""
import argparse
import sys
from pathlib import Path

from .drums import DEFAULT_THRESHOLDS, LINES


def parse_threshold(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    name = name.strip().upper()
    if not sep or name not in DEFAULT_THRESHOLDS:
        raise argparse.ArgumentTypeError(f"expected LINE=VALUE with LINE one of {', '.join(LINES)}; got {text!r}")
    try:
        v = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"threshold must be a number: {text!r}") from None
    if not 0 < v < 1:
        raise argparse.ArgumentTypeError(f"threshold must be between 0 and 1: {text!r}")
    return name, v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="drumtab", description="Drum transcription: audio in, MIDI and text tab out.")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="transcribe one song")
    t.add_argument("audio", type=Path, help="audio file (mp3, wav, flac, ...)")
    t.add_argument("-o", "--outdir", type=Path, help="output folder (default: next to the input)")
    t.add_argument("--no-separate", action="store_true", help="skip Demucs; detect hits on the full mix")
    defaults = " ".join(f"{k}={v}" for k, v in DEFAULT_THRESHOLDS.items())
    t.add_argument("--threshold", type=parse_threshold, nargs="+", default=[], metavar="LINE=VALUE",
                   help=f"per-class peak-picking thresholds (defaults: {defaults})")
    t.add_argument("--bars-per-row", type=int, default=4, help="bars per tab row (default: 4)")
    t.add_argument("--keep-stem", action="store_true", help="also save the Demucs drum stem as .drums.wav")
    t.add_argument("--max-seconds", type=float, help="only process the first N seconds")
    t.add_argument("-v", "--verbose", action="store_true", help="print tempo, meter, hit counts and timings")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.audio.is_file():
        print(f"drumtab: no such file: {args.audio}", file=sys.stderr)
        return 2
    if args.bars_per_row < 1:
        print("drumtab: --bars-per-row must be at least 1", file=sys.stderr)
        return 2

    from .pipeline import Options, transcribe, write_outputs  # heavy imports only when needed

    options = Options(separate=not args.no_separate, thresholds=dict(args.threshold),
                      max_seconds=args.max_seconds, bars_per_row=args.bars_per_row)
    result = transcribe(args.audio, options)
    written = write_outputs(result, args.outdir or args.audio.parent, keep_stem=args.keep_stem)
    if args.verbose:
        print(result.summary())
    for path in written:
        print(f"wrote {path}")
    return 0
