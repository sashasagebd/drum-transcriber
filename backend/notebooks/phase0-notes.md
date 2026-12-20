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

## Songs (ThinkPad run; full tabs and MIDI in `outputs/`, MIDI velocity = ADTOF confidence)
| Song | Meter | Picked for | Tempo (madmom / librosa) | Meter detected? | Findings |
| --- | --- | --- | --- | --- | --- |
| Brain Stew | 4/4 | known song | **154 (2x wrong)** / 76 | 4, but at double time | madmom tracks double time, so every tab "bar" is half a real bar on a 32nd-note grid. The groove itself reads right: snare on the backbeat, kick doubles, cymbal hits. |
| Caring Is Creepy | 4/4 (owner unsure) | fast snare fills | 95 / 96 | DBN 4 ✓; activation peaks often 2 | 240 toms, checked: their bar position is flat (not on 2/4), and 210 of them sit in 1:40-2:00 and 2:40-end, where snare and kick drop out. They look like real tom passages, not a misread deep snare. Snare backbeat is clean, with pickups on the "a" of 4. Ride/hats mostly read as CC. **To confirm by ear.** |
| Bags (Clairo) | 4/4 | known song | 105 / 103 | 4 ✓ | Kick/snare look right. HH is near-continuous 16ths with 155 low-confidence hits, so it's probably picking up a shaker or other percussion. **To confirm by ear.** |
| Freaking Out the Neighborhood | 4/4 | known song | 143 / 144 | 4 ✓ | Groove looks right. CC: 2 hits on the stem vs. 130 on the full mix. Either Demucs drops cymbals or the mix triggers false cymbals from guitars. **To confirm by ear.** |
| Fade Into You | 6/8 | compound meter | 158 (eighth notes) / 162 | 6 beats/bar ✓ | madmom counts eighths as beats, so the 6/8 bar comes out right: kick on 1, snare on the 4th eighth. With 4 steps per "beat" the grid is 32nds; 6/8 needs 2 steps per eighth. Ride reads as CC. |

## Findings so far
- **Demucs vs. full mix:** hit counts are mostly close. Cymbals differ most (Mac DeMarco 2 vs. 130, Fade Into You 155 vs. 248, Caring 182 vs. 222). The mix usually has more CC, likely false positives from guitars. Keep Demucs unless listening says otherwise.
- **Beat tracking: madmom beats are good** (steady tempos, the snap error median is 0-10 ms and p95 is ≤37 ms). librosa got Brain Stew's tempo right where madmom doubled it, but librosa has no downbeats. **Use madmom, and add a tempo-octave check** (e.g. compare against librosa, or prefer the 60-140 BPM range for the quarter note).
- **Meter:** the DBN tracker (one meter per track) got all 5 songs right as a bar length. Activation-peak downbeats are noisier: they often split 4/4 bars into 2+2 (Caring) or merge bars in quiet passages. **For Phase 1, use DBN per track.** Detecting meter changes needs more work later (e.g. DBN per section); no song here changes meter.
- **Compound meter (6/8):** detected as 6 beats per bar with eighth-note beats. The grid needs "steps per beat" to depend on beat length: 2 when the beat is an eighth in compound meter, 4 for quarter-note beats. The parameterized subdivision handles this.
- **Low-confidence hits** are mostly HH (Bags 155, Fade 97, Brain Stew 40), which matches the cymbal/hat risk in PLAN.md.

- **Bags hi-hats (owner reports missing hats):** the tempo is confirmed at 105 BPM by an external listing. In 1:00-1:15 the hats run in 16ths (median gap 140 ms) with gaps. Lowering ADTOF's HH threshold from 0.22 to 0.10 takes that window from 81 to 95 hits (about 105 expected for straight 16ths) and the whole song from 900 to 1041. Most windows have about 50 hits (8ths at the default threshold). **Per-class threshold tuning is worth exposing in Phase 1**, but it needs ground truth to set properly.
- **Reference tabs:** Songsterr has a Bags drum tab, but it's rendered by JavaScript and can't be fetched. There's no automatic check against online tabs.

- **Bags hi-hat vs. ground truth (owner: straight 8ths throughout).** Scored against the 891 8th-note slots on the madmom grid (±50 ms):

  | HH cutoff | 8ths found (recall) | extra hits | precision | F |
  | --- | --- | --- | --- | --- |
  | 0.30 | 79% | 63 | 0.92 | 0.85 |
  | 0.22 (default) | 89% | 105 | 0.88 | 0.89 |
  | 0.15 | 95% | 145 | 0.85 | 0.90 |
  | 0.10 | 97% | 172 | 0.83 | 0.90 |

  **Caveat:** the owner says one part has 16th-note hats, so some "extra" hits are real and precision is understated. Hit density suggests 1:00-1:15 and roughly 3:15-3:45 (unconfirmed timestamps). The default misses about 1 in 9 hats; lowering the cutoff trades misses for extra in-between 16ths (probably the shaker). Around 0.15 is slightly better overall, but it's a small gain from one song. Keep the default and make it configurable.
- **Owner listening checks:** the Caring Is Creepy toms feel at least somewhat accurate. Across songs there are occasional **extra kick/snare hits** (false positives), so per-class cutoffs may need raising for BD/SD, not only lowering for HH.
- Idea for later (out of scope for v1): a pattern-aware cleanup that drops off-grid hits that don't fit the song's repeating groove.

## Still to do
- [x] Listening checks (Caring toms OK-ish, Bags hats 8ths, extra BD/SD noticed); Mac DeMarco cymbals still unconfirmed
- [ ] Rerun timings on the home server
## Timings (seconds per minute of audio; models loaded once beforehand)
| Machine | Demucs | ADTOF (stem) | ADTOF (mix) | librosa beats | madmom beats |
| --- | --- | --- | --- | --- | --- |
| ThinkPad T14 Gen 5 (16 threads), synthetic loop only | 42.4 | 0.9 | 1.0 | 18.3* | 5.9 |
| ThinkPad T14 Gen 5 (16 threads), 5 songs (18 min audio) | 23.6 | 0.8 | 0.8 | 0.2 | 5.5 |
| Home server | | | | | |

\* includes numba warm-up
