"""Slow end-to-end test on a synthetic loop (runs Demucs, ADTOF and madmom). Run with: pytest -m slow"""
from collections import Counter

import numpy as np
import pytest

SR = 44100
BPM = 120
BARS = 8


def _env(n, decay):
    return np.exp(-np.arange(n) / (decay * SR))


def synth_loop() -> tuple[np.ndarray, Counter]:
    """8 bars of 4/4 at 120 BPM: kick on 1 and 3, snare on 2 and 4, closed hats on 8ths."""
    rng = np.random.default_rng(0)
    beat = 60 / BPM
    lead = 1.0
    y = np.zeros(int((lead + BARS * 4 * beat + 2) * SR))
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    kick = np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-t / 0.04)) / SR) * _env(n, 0.12)
    snare = (0.6 * rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * 190 * t)) * _env(n, 0.06)
    hat = np.diff(rng.standard_normal(n + 1)) * _env(n, 0.015) * 0.4
    truth = Counter()

    def put(sound, at, gain=1.0):
        i = int(at * SR)
        y[i:i + n] += gain * sound

    for bar in range(BARS):
        for eighth in range(8):
            at = lead + (bar * 4 + eighth / 2) * beat
            put(hat, at); truth["HH"] += 1
            if eighth in (0, 4):
                put(kick, at); truth["BD"] += 1
            if eighth in (2, 6):
                put(snare, at, 0.8); truth["SD"] += 1
    y = 0.5 * y / np.abs(y).max()
    return np.stack([y, y]).astype(np.float32), truth


@pytest.mark.slow
def test_synthetic_loop(tmp_path):
    import soundfile as sf

    from drumtab.pipeline import Options, transcribe, write_outputs

    y, truth = synth_loop()
    wav = tmp_path / "loop.wav"
    sf.write(wav, y.T, SR)
    result = transcribe(wav, Options())
    counts = Counter(h.line for h in result.hits)
    print(result.summary())

    assert result.grid.bpm == pytest.approx(BPM, rel=0.03)
    assert result.grid.beats_per_bar == 4 and not result.grid.halved
    for line in ("HH", "SD", "BD"):
        assert counts[line] == pytest.approx(truth[line], abs=2), line
    assert counts["CC"] + counts["T"] <= 2

    full = [b for b in result.bars if b.beats == 4]
    assert len(full) >= BARS - 1
    # Groove check on a full bar: kick on 1 and 3, snare on 2 and 4, hats on 8ths.
    bar = full[len(full) // 2]
    assert bar.cells["BD"] == {0, 8} and bar.cells["SD"] == {4, 12}
    assert bar.cells["HH"] == set(range(0, 16, 2))

    mid, txt = write_outputs(result, tmp_path)
    assert mid.exists() and txt.read_text().count("|") > 0
