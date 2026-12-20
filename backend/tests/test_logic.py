"""Unit tests for the model-free steps: beat grid, snapping, tab text, MIDI."""
import numpy as np
import pytest

from drumtab.beats import BeatGrid, resolve_grid, should_halve
from drumtab.drums import ADTOF_PITCHES, DEFAULT_THRESHOLDS, LINES, PITCH_TO_LINE, Hit
from drumtab.grid import build_bars, step_times
from drumtab.midi import build_midi, velocity
from drumtab.tab import render_tab

TAB_44 = """\
CC|x---------------|----------------|
HH|--x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----o-------o---|----o-------o---|
T |----------------|------------oooo|
BD|o-------o-o-----|o-------o-o-----|"""

TAB_34 = """\
CC|x-----------|------------|
HH|--x-x-x-x-x-|x-x-x-x-x-x-|
SD|----o---o---|----o---o---|
T |------------|--------oooo|
BD|o-----------|o-----------|"""


def madmom_output(n_beats, beats_per_bar, bpm=120.0, start=0.5, first_pos=1):
    times = start + np.arange(n_beats) * 60.0 / bpm
    pos = (np.arange(n_beats) + first_pos - 1) % beats_per_bar + 1
    return np.column_stack([times, pos])


def hits_from_tab(tab: str, grid: BeatGrid, jitter=0.0) -> list[Hit]:
    steps = step_times(grid.beats, grid.steps_per_beat)
    hits = []
    for row in tab.splitlines():
        line = row[:2].strip()
        cells = row[3:].replace("|", "")
        for i, c in enumerate(cells):
            if c != "-":
                hits.append(Hit(float(steps[i]) + jitter, line, 0.8))
    return sorted(hits, key=lambda h: h.time)


def test_constants_match_adtof():
    from adtof_pytorch.post_processing import FRAME_RNN_THRESHOLDS, LABELS_5

    assert tuple(LABELS_5) == ADTOF_PITCHES
    assert [DEFAULT_THRESHOLDS[PITCH_TO_LINE[p]] for p in LABELS_5] == list(FRAME_RNN_THRESHOLDS)


@pytest.mark.parametrize("tab,bpb", [(TAB_44, 4), (TAB_34, 3)])
def test_tab_round_trip(tab, bpb):
    grid = resolve_grid(madmom_output(2 * bpb, bpb))
    bars, err = build_bars(grid, hits_from_tab(tab, grid, jitter=0.02))
    assert [b.n_steps for b in bars] == [4 * bpb] * 2
    assert render_tab(bars) == tab + "\n"
    assert np.allclose(err, 0.02)


def test_compound_meter_uses_two_steps_per_eighth():
    grid = resolve_grid(madmom_output(12, 6, bpm=158))
    assert (grid.beats_per_bar, grid.steps_per_beat, grid.beat_unit) == (6, 2, 8)
    assert grid.quarter_bpm == pytest.approx(79, abs=0.5)
    bars, _ = build_bars(grid, [])
    assert [b.n_steps for b in bars] == [12, 12]


@pytest.mark.parametrize("madmom,librosa,halve", [
    (154, 76, True),     # Brain Stew: madmom doubled
    (143, 144, False),   # Freaking Out: really ~143, both agree
    (105, 103, False),   # Bags
    (95, 96, False),     # Caring Is Creepy
    (154, None, False),  # no librosa reading
    (150, 60, False),    # librosa not about half
])
def test_should_halve(madmom, librosa, halve):
    assert should_halve(madmom, librosa) is halve


def test_halving_merges_bar_pairs():
    # madmom at double time: 32 beats at 154 BPM, 4 per bar, starting on beat 2 of a bar.
    out = madmom_output(32, 4, bpm=154, first_pos=4)
    grid = resolve_grid(out, librosa_bpm=76)
    assert grid.halved and grid.beats_per_bar == 4
    assert grid.bpm == pytest.approx(77, abs=0.5)
    db_times = grid.beats[grid.downbeats]
    orig_db = out[out[:, 1] == 1, 0]
    assert np.allclose(db_times, orig_db[::2])  # every other original downbeat
    bars, _ = build_bars(grid, [])
    assert all(b.n_steps == 16 for b in bars[1:-1])


def test_compound_meter_is_never_halved():
    grid = resolve_grid(madmom_output(24, 6, bpm=158), librosa_bpm=79)
    assert not grid.halved and grid.steps_per_beat == 2


def test_pickup_and_closing_bars():
    grid = resolve_grid(madmom_output(11, 4, first_pos=4))  # 1 pickup beat, 2 bars, 2 extra beats
    bars, _ = build_bars(grid, [])
    assert [b.beats for b in bars] == [1, 4, 4, 2]


def test_hits_outside_the_grid_are_dropped():
    grid = resolve_grid(madmom_output(4, 4))  # beats at 0.5, 1.0, 1.5, 2.0; grid ends at 2.5
    hits = [Hit(0.0, "BD", 0.9), Hit(0.45, "BD", 0.9), Hit(2.42, "SD", 0.9), Hit(3.0, "SD", 0.9)]
    bars, err = build_bars(grid, hits)
    assert bars[0].cells["BD"] == {0} and bars[0].cells["SD"] == {15}
    assert len(err) == 2


def test_velocity_range():
    assert velocity(0.0) == 40 and velocity(1.0) == 127 and velocity(2.0) == 127


def test_midi_notes_tempo_and_time_signatures():
    out = np.vstack([madmom_output(8, 4), madmom_output(7, 3, start=4.5)])  # 2 bars 4/4, 2⅓ bars 3/4
    grid = BeatGrid(out[:, 0], np.flatnonzero(out[:, 1] == 1), 4, 4, 4, 120.0)
    hits = [Hit(0.5, "BD", 1.0), Hit(1.0, "SD", 0.0), Hit(1.25, "HH", 0.5)]
    bars, _ = build_bars(grid, hits)
    pm = build_midi(hits, bars, grid)
    notes = pm.instruments[0].notes
    assert pm.instruments[0].is_drum
    assert [(n.pitch, n.velocity) for n in notes] == [(35, 127), (38, 40), (42, 84)]
    assert notes[0].start == pytest.approx(0.5)
    assert pm.get_tempo_changes()[1][0] == pytest.approx(120)
    # 4/4 from the start, 3/4 at the switch; the 1-beat closing bar adds nothing.
    assert [(ts.numerator, ts.denominator, round(ts.time, 3)) for ts in pm.time_signature_changes] == [
        (4, 4, 0.0), (3, 4, 4.5)]


def test_midi_pickup_bar_adds_no_time_signature():
    grid = resolve_grid(madmom_output(14, 6, bpm=158, first_pos=5))  # 2-beat pickup, then 6/8
    bars, _ = build_bars(grid, [])
    pm = build_midi([], bars, grid)
    assert [(ts.numerator, ts.denominator, ts.time) for ts in pm.time_signature_changes] == [(6, 8, 0.0)]


def test_render_tab_rows_and_header():
    grid = resolve_grid(madmom_output(24, 4))
    bars, _ = build_bars(grid, [])
    text = render_tab(bars, bars_per_row=4, header="# Song")
    blocks = text.strip().split("\n\n")
    assert blocks[0] == "# Song" and len(blocks) == 3
    assert all(len(b.splitlines()) == len(LINES) for b in blocks[1:])
