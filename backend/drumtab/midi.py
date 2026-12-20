"""MIDI output: one GM drum track, notes at the detected onset times."""
import pretty_midi

from .beats import BeatGrid
from .drums import LINE_TO_PITCH, Hit
from .grid import Bar

NOTE_LENGTH = 0.1  # seconds


def velocity(conf: float) -> int:
    """ADTOF confidence 0..1 → MIDI velocity 40..127."""
    return int(round(40 + 87 * min(max(conf, 0.0), 1.0)))


def build_midi(hits: list[Hit], bars: list[Bar], grid: BeatGrid) -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI(initial_tempo=grid.quarter_bpm or 120.0)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for h in hits:
        drums.notes.append(pretty_midi.Note(velocity(h.conf), LINE_TO_PITCH[h.line], h.time, h.time + NOTE_LENGTH))
    pm.instruments.append(drums)

    # A time-signature event wherever the bar length changes. A short pickup or closing bar is
    # the song starting or ending mid-bar, not a meter change, so it gets none.
    body = list(bars)
    if len(body) > 1 and body[0].beats < body[1].beats:
        body = body[1:]
    if len(body) > 1 and body[-1].beats < body[-2].beats:
        body = body[:-1]
    prev = None
    for i, bar in enumerate(body):
        if bar.beats != prev:
            at = 0.0 if i == 0 else bar.start_time
            pm.time_signature_changes.append(pretty_midi.TimeSignature(bar.beats, grid.beat_unit, at))
            prev = bar.beats
    return pm
