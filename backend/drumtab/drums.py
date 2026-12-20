"""Drum classes shared by every step. Kept free of heavy imports (no torch/madmom)."""
from dataclasses import dataclass

# ADTOF's class order and MIDI notes (adtof_pytorch.post_processing.LABELS_5): BD, SD, TT, HH, CY.
ADTOF_PITCHES = (35, 38, 47, 42, 49)
PITCH_TO_LINE = {35: "BD", 38: "SD", 47: "T", 42: "HH", 49: "CC"}
LINE_TO_PITCH = {line: pitch for pitch, line in PITCH_TO_LINE.items()}

# Tab lines, top to bottom, and the mark each one uses.
LINES = ("CC", "HH", "SD", "T", "BD")
MARK = {"CC": "x", "HH": "x", "SD": "o", "T": "o", "BD": "o"}

# ADTOF's default peak-picking thresholds (FRAME_RNN_THRESHOLDS), keyed by tab line.
DEFAULT_THRESHOLDS = {"BD": 0.22, "SD": 0.24, "T": 0.32, "HH": 0.22, "CC": 0.30}


@dataclass(frozen=True)
class Hit:
    time: float  # seconds
    line: str  # one of LINES
    conf: float  # ADTOF activation peak, 0..1
