"""Drum separation with Demucs (htdemucs)."""
import numpy as np

from .audio import SAMPLE_RATE


def load_model():
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    assert model.samplerate == SAMPLE_RATE
    return model


def separate_drums(model, y: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Stereo mix [2, samples] → drum stem [2, samples]."""
    import torch
    from demucs.apply import apply_model

    wav = torch.from_numpy(y)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(model, ((wav - mean) / std)[None], device=device,
                              split=True, overlap=0.25, progress=False)[0]
    drums = sources[model.sources.index("drums")] * std + mean
    return drums.cpu().numpy()
