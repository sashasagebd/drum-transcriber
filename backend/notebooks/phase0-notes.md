# Phase 0 notes

## Setup facts
- Env: uv, Python 3.10.22, torch 2.8.0+cpu (torchaudio <2.9 because Demucs 4.0.1 needs its old audio I/O), numpy 1.26, madmom from git main (0.17.dev0).
- ADTOF-pytorch is installed from git (the lockfile pins the commit) with bundled weights. Class order and MIDI notes from `post_processing.LABELS_5`: **BD 35, SD 38, TT 47, HH 42, CY 49**. Default per-class thresholds: 0.22, 0.24, 0.32, 0.22, 0.30.
- ADTOF-pytorch has no LICENSE file; it inherits upstream ADTOF's CC BY-NC-SA 4.0.

## Smoke test (synthetic loop: 120 BPM, 8 bars of 4/4 then 8 bars of 3/4, kick/snare/8th hats)
- Demucs → ADTOF counts matched the truth exactly: 112 HH, 32 SD, 24 BD. On the full mix (no Demucs) there were 2 extra kicks.
- madmom beats: 56 of 56 correct.
- **madmom's DBN downbeat tracker picks one meter for the whole track.** With `beats_per_bar=[3..7]` it chose 6 for everything, and with `[3,4]` it chose 4 for everything. It can't follow meter changes.
- The raw downbeat activation *does* follow the 4/4 → 3/4 switch (peaks land on the right beats in the 3/4 section). In the 4/4 section it fired every 2 beats, but kick on 1 and 3 with no crash makes that loop ambiguous by design. Check on real songs.
- Candidate approach for Phase 1: DBN for the beats, and downbeats from activation peaks snapped to those beats (or DBN run per section). Decide after the real songs.
- librosa `beat_track` took about 9 s on the first call, which is probably numba JIT warm-up. Check on later songs.

## Songs
| Song | Meter | Why picked | Failures (cymbals / fills / tempo) | Stem vs. mix | Meter detected? |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

## Beat tracker verdict (librosa vs. madmom)
TBD

## Timings (seconds per minute of audio; models loaded once beforehand)
| Machine | Demucs | ADTOF (stem) | ADTOF (mix) | librosa beats | madmom beats |
| --- | --- | --- | --- | --- | --- |
| ThinkPad T14 Gen 5 (16 threads), synthetic loop only | 42.4 | 0.9 | 1.0 | 18.3* | 5.9 |
| Home server | | | | | |

\* includes numba warm-up
