"""Hit detection with ADTOF: frame activations, then per-class peak picking."""
import numpy as np

from .drums import ADTOF_PITCHES, DEFAULT_THRESHOLDS, PITCH_TO_LINE, Hit

FPS = 100


def load_model():
    import contextlib
    import io

    import adtof_pytorch as adtof

    model = adtof.create_frame_rnn_model(adtof.calculate_n_bins())
    with contextlib.redirect_stdout(io.StringIO()):  # it prints the weights path
        return adtof.load_pytorch_weights(model, adtof.get_default_weights_path()).eval()


def activations(model, audio_path: str, device: str = "cpu") -> np.ndarray:
    """[frames, 5] activations in ADTOF class order, at FPS frames per second."""
    import torch
    import adtof_pytorch as adtof

    x = adtof.load_audio_for_model(str(audio_path))
    with torch.no_grad():
        return model(x.to(device)).cpu().numpy()[0]


def pick_hits(act: np.ndarray, thresholds: dict[str, float] | None = None) -> list[Hit]:
    from adtof_pytorch.post_processing import PeakPicker

    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    peaks = PeakPicker(thresholds=[th[PITCH_TO_LINE[p]] for p in ADTOF_PITCHES], fps=FPS)
    picked = peaks.pick(act[None], labels=list(ADTOF_PITCHES))[0]
    hits = []
    for pitch, times in picked.items():
        ci = ADTOF_PITCHES.index(pitch)
        for t in times:
            f = min(int(round(t * FPS)), len(act) - 1)
            conf = float(act[max(f - 2, 0):f + 3, ci].max())
            hits.append(Hit(float(t), PITCH_TO_LINE[pitch], conf))
    return sorted(hits, key=lambda h: (h.time, h.line))
