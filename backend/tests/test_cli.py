import argparse

import pytest

from drumtab.cli import build_parser, parse_threshold


def test_parse_threshold():
    assert parse_threshold("hh=0.15") == ("HH", 0.15)
    for bad in ("XX=0.2", "HH", "HH=abc", "HH=1.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_threshold(bad)


def test_transcribe_args():
    a = build_parser().parse_args(["transcribe", "s.mp3", "--no-separate", "--threshold", "BD=0.3", "HH=0.15"])
    assert a.no_separate and dict(a.threshold) == {"BD": 0.3, "HH": 0.15} and a.bars_per_row == 4
