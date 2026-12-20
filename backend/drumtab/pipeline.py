"""Audio in, MIDI and text tab out. `transcribe` is the entry point the CLI (and later the worker) uses."""
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio, beats, hits, separate
from .beats import BeatGrid
from .drums import LINES, Hit
from .grid import Bar, build_bars
from .midi import build_midi
from .tab import render_tab


@dataclass
class Options:
    separate: bool = True
    thresholds: dict[str, float] = field(default_factory=dict)
    max_seconds: float | None = None
    bars_per_row: int = 4
    device: str = "cpu"


class Models:
    """Loaded on first use and kept, so a long-running process pays the load cost once."""

    def __init__(self):
        self._demucs = self._adtof = self._downbeat = None

    @property
    def demucs(self):
        if self._demucs is None:
            self._demucs = separate.load_model()
        return self._demucs

    @property
    def adtof(self):
        if self._adtof is None:
            self._adtof = hits.load_model()
        return self._adtof

    @property
    def downbeat(self):
        if self._downbeat is None:
            from madmom.features.downbeats import RNNDownBeatProcessor

            self._downbeat = RNNDownBeatProcessor()
        return self._downbeat


@dataclass
class Result:
    title: str
    duration: float
    hits: list[Hit]
    grid: BeatGrid
    bars: list[Bar]
    snap_errors: np.ndarray
    tab: str
    midi: object  # pretty_midi.PrettyMIDI
    stem: np.ndarray | None
    timings: dict[str, float]

    def summary(self) -> str:
        g = self.grid
        counts = Counter(h.line for h in self.hits)
        err = np.abs(self.snap_errors) * 1000
        lines = [
            f"{self.title}: {self.duration:.0f} s of audio, {len(self.bars)} bars",
            f"  meter {g.beats_per_bar}/{g.beat_unit}, {g.bpm:.1f} BPM"
            + (f" (halved from madmom's double time; librosa {g.librosa_bpm:.1f})" if g.halved else
               f" (librosa {g.librosa_bpm:.1f})" if g.librosa_bpm else ""),
            "  hits: " + ", ".join(f"{ln} {counts.get(ln, 0)}" for ln in LINES),
        ]
        if len(err):
            lines.append(f"  snap error: median {np.median(err):.0f} ms, p95 {np.percentile(err, 95):.0f} ms")
        lines.append("  timings: " + ", ".join(f"{k} {v:.1f}s" for k, v in self.timings.items()))
        return "\n".join(lines)


def header(title: str, grid: BeatGrid) -> str:
    return f"{title}\n{grid.bpm:.0f} BPM, {grid.beats_per_bar}/{grid.beat_unit}"


def transcribe(path: Path, options: Options | None = None, models: Models | None = None) -> Result:
    options = options or Options()
    models = models or Models()
    path = Path(path)
    timings: dict[str, float] = {}

    def timed(name, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        timings[name] = time.perf_counter() - t
        return out

    with tempfile.TemporaryDirectory(prefix="drumtab-") as tmp:
        tmp = Path(tmp)
        y = timed("decode", audio.load, path, options.max_seconds)
        mix_wav = audio.write_wav(tmp / "mix.wav", y)

        stem = None
        hit_source = mix_wav
        if options.separate:
            stem = timed("demucs", separate.separate_drums, models.demucs, y, options.device)
            hit_source = audio.write_wav(tmp / "drums.wav", stem)

        act = timed("adtof", hits.activations, models.adtof, str(hit_source), options.device)
        found = hits.pick_hits(act, options.thresholds)

        beat_pos = timed("madmom", beats.madmom_beats, str(mix_wav), models.downbeat)
        lib_bpm = timed("librosa", beats.librosa_tempo, y.mean(0), audio.SAMPLE_RATE)

    grid = beats.resolve_grid(beat_pos, lib_bpm)
    bars, errors = build_bars(grid, found)
    title = path.stem
    return Result(
        title=title,
        duration=y.shape[1] / audio.SAMPLE_RATE,
        hits=found,
        grid=grid,
        bars=bars,
        snap_errors=errors,
        tab=render_tab(bars, options.bars_per_row, header(title, grid)),
        midi=build_midi(found, bars, grid),
        stem=stem,
        timings=timings,
    )


def write_outputs(result: Result, outdir: Path, keep_stem: bool = False) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    base = outdir / result.title
    written = [base.with_suffix(".mid"), base.with_suffix(".txt")]
    result.midi.write(str(written[0]))
    written[1].write_text(result.tab)
    if keep_stem and result.stem is not None:
        written.append(audio.write_wav(outdir / f"{result.title}.drums.wav", result.stem))
    return written
