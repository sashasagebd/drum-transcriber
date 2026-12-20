# Drum tab transcriber — project plan

## Overview

A web app that takes a song (uploaded audio or a YouTube link) and returns its drum part as a MIDI file and a text drum tab. Version 1 wraps the pretrained ADTOF model; a later phase trains a custom model and compares it against ADTOF.

- **Goals:** a strong résumé project, and a tool you actually use to learn songs.
- **Time budget:** a bit over 5 hours a week, no fixed deadline. Estimates below assume about 6 hours a week.
- **Hosting assumption:** the web app runs on the home server (CPU only); model training runs on the desktop GPU.

## Scope

| Area | Version 1 | Later |
| --- | --- | --- |
| Input | Audio file upload; YouTube link | Record from mic |
| Output | MIDI file; text drum tab | Drum notation with playback synced to the song |
| Drum classes | ADTOF’s 5: kick, snare, hi-hat, toms, cymbals | Crash vs. ride, open vs. closed hi-hat |
| Model | Pretrained ADTOF (PyTorch port) | Custom CRNN trained on an open dataset |
| Platform | Web app on the home server | Desktop app |

## Architecture and tech stack

*Diagram: A queued worker turns each song into drum tabs (processing pipeline · web layer, then 4 steps)*

The page only submits jobs and shows results. All the slow audio work runs in a background worker, so the server stays responsive.

| Layer | Tool | Notes |
| --- | --- | --- |
| Frontend | React + Vite + TypeScript | Upload, job progress, tab view, MIDI download |
| API | FastAPI | Upload and job-status endpoints |
| Job queue | Redis + RQ | One worker to start |
| Drum separation | Demucs (htdemucs) | Slowest step on a CPU |
| Hit detection | ADTOF-pytorch | 5 classes; non-commercial license |
| Beats and tempo | librosa or madmom | Builds the grid that hits snap to |
| Output | pretty\_midi + your own tab writer | General MIDI drum note numbers |
| YouTube input | yt-dlp + FFmpeg | Personal use only |
| Training (phase 4) | PyTorch on the desktop GPU, E-GMD dataset | Scored with mir\_eval |
| Hosting | Home server via the homelab deploy platform | Same setup as pokewordle’s backend |

## Roadmap

Version 1 (phases 0 to 3) lands in roughly 7 to 10 weeks at about 6 hours a week. Each phase ends with something that works.

1. **Phase 0: try it out (about 1 week).** In a notebook, run Demucs and then ADTOF-pytorch on 5 songs whose drum parts you know well.
   - [ ] Note where it fails (cymbals, fast fills, tempo changes)
   - [ ] Time each step on the home server’s CPU
2. **Phase 1: command-line pipeline (2 to 3 weeks).** Audio in, then MIDI and text tab out.
   - [x] Separate the drums with Demucs (with a flag to skip it and compare)
   - [x] Detect hits with ADTOF
   - [x] Find beats and tempo with librosa or madmom
   - [x] Snap hits to a 16th-note grid
   - [x] Write MIDI with pretty\_midi, using General MIDI drum note numbers
   - [x] Write the text tab: one line per drum, bar lines, `x`/`o` marks
   - **Decisions from Phase 0** (details in `backend/notebooks/phase0-notes.md`):
     - Demucs on by default; the full mix adds false cymbals.
     - Beats and bars from madmom `DBNDownBeatTrackingProcessor`, one meter per track (beats_per_bar 3–7). It was right on all 5 songs, including 6/8.
     - Add a tempo-octave check: madmom doubled Brain Stew (154 vs ~77 BPM). Compare with librosa or prefer a 60–140 BPM quarter note.
     - Steps per beat depends on beat length: 4 for quarter-note beats, 2 when madmom's beat is an eighth (6/8).
     - Per-class ADTOF thresholds as a CLI option; keep the defaults. HH misses quiet hits, and BD/SD sometimes add extras. Accuracy tuning waits for labelled data (Phase 4).
     - MIDI: time-signature events; velocity can follow ADTOF confidence.
     - ADTOF class order `LABELS_5 = [35, 38, 47, 42, 49]` (BD, SD, TT, HH, CY). Use `transcribe_to_midi(..., return_activations=True)` or the model directly, plus `PeakPicker`, to get onsets with confidence. `phase0.ipynb` has working code for every step.
     - Home-server timing is deferred to Phase 2 deploy (laptop: Demucs ~24 s per minute of audio, everything else ~6 s).
   - **Detailed plan (approved 2026-12-19):**
     - Modules in `backend/drumtab/`: `audio`, `separate`, `hits`, `beats`, `grid`, `tab`, `midi`, `pipeline` (`transcribe(path, options)`, models loaded once per process for reuse by the Phase 2 worker), `cli` + `__main__`.
     - CLI: `transcribe song.mp3 [-o OUTDIR] [--no-separate] [--threshold BD=0.3 ...] [--bars-per-row 4] [--keep-stem] [--max-seconds N] [-v]`.
     - Compound meter: 6 beats per bar means eighth-note beats, so 2 steps per beat; otherwise 4.
     - Tempo-octave check (not for compound meter): halve only if madmom > 140 BPM **and** librosa reads about half (±8%). A BPM range alone would wrongly halve Freaking Out (~143, both trackers agree). Halving keeps every other beat in phase with the downbeats and merges bar pairs; which downbeat is the real "1" is a guess (keep the first).
     - Tests: pytest unit tests on synthetic data (grid, tab strings matching the examples below, MIDI, tempo rule); one slow end-to-end test on a synthetic loop; manual diff on the 5 Phase 0 songs.
     - Defaults picked: no low-confidence marks in the tab, no Demucs stem cache.
   - **Result (2026-12-19):** done, awaiting review. 20 unit tests plus a slow end-to-end test (`pytest -m slow`; synthetic loop counts exact). On the 5 Phase 0 songs: Brain Stew halved to 77 BPM, Freaking Out kept at 143, Fade Into You 6/8 with 12-step bars; hit counts within ~1% of the notebook. The tab file starts with a two-line header (title; BPM and meter). MIDI notes sit at the raw onset times with one constant tempo, so a DAW's bar lines drift from the song over time.
3. **Phase 2: web app (3 to 4 weeks).**
   - [ ] FastAPI with an upload endpoint and a job-status endpoint
   - [ ] Redis + RQ worker for the slow processing
   - [ ] React + Vite + TypeScript page: upload, progress, tab view, MIDI download
   - [ ] Deploy on the home server through the homelab deploy platform
4. **Phase 3: YouTube input (about 1 week).**
   - [ ] Fetch audio with yt-dlp; cap song length
   - [ ] Cache results so the same song isn’t processed twice
5. **Phase 4: your own model (4 to 6 weeks).**
   - [ ] Train a CRNN on E-GMD on the desktop GPU
   - [ ] Score it against ADTOF on a held-out set, per drum class, using mir\_eval’s onset F-measure
   - [ ] Swap it in behind a setting if it competes
6. **Later.** Drum notation with synced playback (alphaTab), mic recording, more drum classes, a desktop app (Tauri would let you reuse the React frontend).

## Risks and open questions

- **CPU speed.** Demucs is the slowest step on a CPU. Measure it in phase 0; if a song takes too long, use a lighter separation model or send jobs to the desktop GPU when it’s on.
- **Cymbal accuracy.** Cymbals are ADTOF’s weakest class. Show a confidence level per hit, or mark uncertain cymbals in the tab.
- **Tempo changes.** Snapping to a grid breaks on songs that speed up or slow down. Start with songs at a steady tempo and track beats as they change, not one fixed BPM.
- **ADTOF license.** CC BY-NC-SA 4.0 (non-commercial). Fine for a portfolio; selling the app would need the custom model from phase 4. The ADTOF-pytorch port has no LICENSE file of its own; the weights carry upstream ADTOF's terms.
- **YouTube downloads.** yt-dlp may break YouTube’s terms. Keep YouTube input private or for personal use, and give a public demo upload-only.
- **Open question:** is the deployed app public, or just for you and friends?

## Success metrics and résumé framing

- **Accuracy:** onset F-measure for each drum class on a held-out test set, for ADTOF and for your own model.
- **Speed:** processing time per minute of audio on the home server.
- **Real use:** you’ve learned at least 3 songs from tabs the app produced.
- **Write-up:** a portfolio page with a short demo video and the results table.

Example résumé bullet, with the brackets filled in from your results: *Built a self-hosted web app that turns songs into drum tabs and MIDI using source separation and a CRNN; trained a custom model reaching \[X\] F-measure vs. \[Y\] for the open-source state of the art.*

## Notes for Claude Code

### Working rules

- Work on one phase at a time, in order. Stop after each phase for review before starting the next.
- Don’t add features or change scope beyond this plan without asking first.
- The “Success metrics and résumé framing” section is background for the project owner. Use only its accuracy and speed metrics; ignore the rest.

### Repo layout

```
backend/            Python: pipeline, FastAPI app, RQ worker
  drumtab/          transcription pipeline package
  api/              FastAPI app
  worker/           RQ job code
  notebooks/        phase 0 experiments
frontend/           React + Vite + TypeScript
docker-compose.yml  Redis (and later the app services)
PLAN.md             this plan
```

### Setup

- Python 3.10, which ADTOF was tested on, in a virtual environment (venv or uv).
- Redis runs from `docker-compose.yml`.
- FFmpeg must be installed on the system for audio decoding and yt-dlp.

### Tab output format

One line per drum, 4 steps per beat (16th notes), `|` between bars. Bar length follows the detected meter (bars run downbeat to downbeat), so a 4/4 bar has 16 steps, a 3/4 bar 12, a 5/4 bar 20, and the meter may change mid-song. The steps-per-beat value is a parameter so triplet grids (for 6/8, 12/8) can be added later. Use `x` for cymbal and hi-hat hits, `o` for drum hits (snare, toms, kick), and `-` for a rest. 4/4 example:

```
CC|x---------------|----------------|
HH|--x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----o-------o---|----o-------o---|
T |----------------|------------oooo|
BD|o-------o-o-----|o-------o-o-----|
```

3/4 example (12 steps per bar):

```
CC|x-----------|------------|
HH|--x-x-x-x-x-|x-x-x-x-x-x-|
SD|----o---o---|----o---o---|
T |------------|--------oooo|
BD|o-----------|o-----------|
```

The MIDI file gets a time-signature event wherever the beats per bar change.

Drum lines, top to bottom: CC (cymbals), HH (hi-hat), SD (snare), T (toms), BD (kick). These match ADTOF’s 5 classes.

### Done when

| Phase | Done when |
| --- | --- |
| 0 | The notebook transcribes 5 songs, and failures and CPU timings are written to `backend/notebooks/phase0-notes.md` |
| 1 | `python -m drumtab transcribe song.mp3` writes `song.mid` and `song.txt` in the tab format above |
| 2 | Uploading a song in the browser, on the home server, shows the tab and offers the MIDI download |
| 3 | Pasting a YouTube link gives the same result, and a repeated link is served from cache |
| 4 | An eval script prints per-class onset F-measure for ADTOF and the custom model on the same test set |
