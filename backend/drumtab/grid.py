"""Snap hits to the step grid and group the steps into bars (downbeat to downbeat)."""
from dataclasses import dataclass, field

import numpy as np

from .beats import BeatGrid
from .drums import LINES, Hit


@dataclass
class Bar:
    beats: int
    steps_per_beat: int
    start_time: float
    cells: dict[str, set[int]] = field(default_factory=lambda: {ln: set() for ln in LINES})

    @property
    def n_steps(self) -> int:
        return self.beats * self.steps_per_beat


def _extended_beats(beats: np.ndarray) -> np.ndarray:
    """Add one beat after the last, so the last beat gets its own steps."""
    ibi = np.median(np.diff(beats)) if len(beats) > 1 else 0.5
    return np.append(beats, beats[-1] + ibi)


def step_times(beats: np.ndarray, steps_per_beat: int) -> np.ndarray:
    """Start time of every step: each beat interval split evenly (follows tempo drift)."""
    ext = _extended_beats(np.asarray(beats, dtype=float))
    frac = np.arange(steps_per_beat) / steps_per_beat
    return (ext[:-1, None] + np.diff(ext)[:, None] * frac).ravel()


def build_bars(grid: BeatGrid, hits: list[Hit]) -> tuple[list[Bar], np.ndarray]:
    """Returns the bars and each placed hit's snap error in seconds.

    Beats before the first downbeat form a short pickup bar; beats after the last downbeat a
    short closing bar. Hits more than half a step outside the beat range are dropped.
    """
    beats = np.asarray(grid.beats, dtype=float)
    if len(beats) == 0:
        return [], np.array([])
    spb = grid.steps_per_beat
    ext = _extended_beats(beats)
    steps = step_times(beats, spb)

    edges = sorted(set(int(d) for d in grid.downbeats) | {0})
    edges.append(len(beats))
    bars = [Bar(b - a, spb, float(ext[a])) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    bar_start_steps = np.array([a * spb for a, b in zip(edges[:-1], edges[1:]) if b > a])

    first_half = (steps[1] - steps[0]) / 2 if len(steps) > 1 else 0.0
    last_half = (ext[-1] - steps[-1]) / 2
    errors = []
    for h in hits:
        if h.time < steps[0] - first_half or h.time >= ext[-1] - last_half:
            continue
        g = int(np.abs(steps - h.time).argmin())
        b = int(np.searchsorted(bar_start_steps, g, side="right")) - 1
        bars[b].cells[h.line].add(g - int(bar_start_steps[b]))
        errors.append(h.time - steps[g])
    return bars, np.array(errors)
