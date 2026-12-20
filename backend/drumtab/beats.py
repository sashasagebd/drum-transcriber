"""Beats, bars and tempo: madmom's DBN downbeat tracker plus two corrections.

1. Compound meter: when madmom finds 6 beats per bar it is counting eighth notes (6/8),
   so each beat gets 2 grid steps instead of 4.
2. Tempo octave: madmom sometimes tracks double time (Brain Stew: 154 vs ~77 BPM). When its
   tempo is over 140 BPM and librosa reads about half of it, keep every other beat.
"""
from dataclasses import dataclass

import numpy as np

FPS = 100
BEATS_PER_BAR_OPTIONS = (3, 4, 5, 6, 7)
HALVE_ABOVE_BPM = 140.0
HALF_TOLERANCE = 0.08  # librosa must be within ±8% of half madmom's tempo


@dataclass
class BeatGrid:
    beats: np.ndarray  # beat times in seconds
    downbeats: np.ndarray  # indices into `beats` where a bar starts
    beats_per_bar: int
    steps_per_beat: int
    beat_unit: int  # time-signature denominator: 4, or 8 for compound meter
    bpm: float  # beats per minute of `beats` (eighths in compound meter)
    halved: bool = False  # tempo-octave check dropped every other madmom beat
    librosa_bpm: float | None = None

    @property
    def quarter_bpm(self) -> float:
        return self.bpm * 4 / self.beat_unit


def median_bpm(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return 0.0
    return float(60.0 / np.median(np.diff(beats)))


def should_halve(madmom_bpm: float, librosa_bpm: float | None) -> bool:
    if librosa_bpm is None or madmom_bpm <= HALVE_ABOVE_BPM:
        return False
    half = madmom_bpm / 2
    return abs(librosa_bpm - half) <= HALF_TOLERANCE * half


def resolve_grid(beat_pos: np.ndarray, librosa_bpm: float | None = None) -> BeatGrid:
    """Turn madmom DBN output ([:, 0] time, [:, 1] position in bar, 1 = downbeat) into a grid."""
    beat_pos = np.asarray(beat_pos, dtype=float).reshape(-1, 2)
    beats = beat_pos[:, 0]
    pos = beat_pos[:, 1].astype(int)
    beats_per_bar = int(pos.max()) if len(pos) else 4
    downbeats = np.flatnonzero(pos == 1)
    bpm = median_bpm(beats)

    if beats_per_bar == 6:  # madmom counts eighths in 6/8
        return BeatGrid(beats, downbeats, 6, 2, 8, bpm, librosa_bpm=librosa_bpm)

    if beats_per_bar % 2 == 0 and len(downbeats) and should_halve(bpm, librosa_bpm):
        start = int(downbeats[0]) % 2
        kept = beats[start::2]
        # Every other downbeat starts a real bar; which of the pair is the real "1" is a guess.
        new_db = np.array([(d - start) // 2 for d in downbeats[::2] if (d - start) % 2 == 0], dtype=int)
        return BeatGrid(kept, new_db, beats_per_bar, 4, 4, median_bpm(kept), halved=True,
                        librosa_bpm=librosa_bpm)

    return BeatGrid(beats, downbeats, beats_per_bar, 4, 4, bpm, librosa_bpm=librosa_bpm)


def madmom_beats(audio_path: str, rnn_downbeat) -> np.ndarray:
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    act = rnn_downbeat(str(audio_path))
    dbn = DBNDownBeatTrackingProcessor(beats_per_bar=list(BEATS_PER_BAR_OPTIONS), fps=FPS)
    return dbn(act)


def librosa_tempo(y_mono: np.ndarray, sr: int) -> float:
    import librosa

    tempo, _ = librosa.beat.beat_track(y=y_mono, sr=sr)
    return float(np.atleast_1d(tempo)[0])
