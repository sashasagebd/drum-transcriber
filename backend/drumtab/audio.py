"""Decode the input once; every later step reads the same (optionally trimmed) audio."""
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100  # Demucs htdemucs and ADTOF both work at 44.1 kHz


def load(path: Path, max_seconds: float | None = None) -> np.ndarray:
    """Stereo float32 array, shape [2, samples], at SAMPLE_RATE."""
    import librosa

    y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=False, duration=max_seconds)
    y = np.atleast_2d(y)
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    return y.astype(np.float32)


def write_wav(path: Path, y: np.ndarray) -> Path:
    import soundfile as sf

    sf.write(str(path), y.T, SAMPLE_RATE)
    return path
