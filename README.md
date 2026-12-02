# 🎧 DJ AutoMix

Drop songs onto the window and DJ AutoMix builds a real DJ mix: it analyzes every track (tempo, beat grid, downbeats, key, song sections), puts them in a sensible order, then mixes them on the phrase the way a DJ would, with EQ bass swaps, beatmatching, tempo slides and build-up FX. Built mainly for electronic music (house, techno, trance, dubstep, drum & bass).

![icon](assets/icon.png)

## Download (Windows)

Grab the latest `DJAutoMix-vX.Y.Z-windows.zip` from **[Releases](https://github.com/kefirman9000/auto-dj/releases/latest)**, unzip it anywhere and run `DJAutoMix.exe`.
The app checks for new versions on startup. Click **⟳ Check for Updates** to download and install one; the app restarts itself.

## What it does

**Analysis (per track)**
- BPM with genre-aware octave/triplet correction (dubstep 70 → 140, DnB 87 → 174)
- Constant beat grid locked to the kick drum, plus downbeat / bar detection
- Key detection, shown as Camelot (e.g. `8A`) for harmonic mixing
- Section detection on the bar grid: **Intro · Build · Drop · Breakdown · Verse · Outro**, snapped to 4/8/16-bar phrases, with an energy curve
- Loudness (tracks are level-matched in the mix)
- Results are cached, so re-adding a song is instant

**Ordering:** auto-orders the set for harmonic compatibility, close BPMs and a rising energy arc, or keeps your order (▲/▼).

**Tempo**
- *Follow the music:* each incoming track is synced to the one playing
- **BPM sliding:** the playing track glides its tempo toward the next song's real BPM over 8/16/32 bars (or the whole track), so the set drifts naturally from 122 → 128 → 140 instead of being stuck at one tempo
- *Lock to fixed BPM*
- Max tempo change limit; tracks beyond it get a non-beatmatched transition (echo out, cut on the drop…)
- **Keylock** (built-in variable-rate WSOLA time-stretch) or vinyl-style pitch-follows-speed

**Mix styles** (auto-chosen by song structure, and you can override each transition)
| Style | What happens |
|---|---|
| Long Blend | B's intro rides over A's outro, bass swap on the phrase, B's drop lands as A leaves |
| Double Drop | Both builds overlap and both drops hit together; B takes the bass |
| Drop to Drop | A's last drop ends on the phrase and B's drop slams straight in (back-to-back drops) |
| Build Swap | A's build-up plays, but B's drop hits instead of A's |
| Breakdown Bridge | A's drop ends and filters away while B's breakdown/build takes over before B drops |
| Echo Out | A echoes out on the last beat and B starts fresh (works across any tempo) |

**Build-up and drop FX:** Noise Riser (with high-pass sweep), Snare Roll (1/4 → 1/32 accelerating), Stutter Roll (beat-repeat), Vinyl Rewind, Tape Stop, Drop Gap, Echo Freeze. Pick which ones are allowed, how often they happen, and a variation seed (🎲 Reshuffle).

**Output:** preview playback with a clickable, zoomable timeline (Ctrl+wheel to zoom). Export to MP3 / WAV / FLAC, plus a tracklist `.txt` and `.cue` sheet.

Supported input: MP3, WAV, FLAC, OGG, AIFF, OPUS. M4A/AAC work if `ffmpeg` is installed and on PATH.

## Run from source

```
pip install -r requirements.txt
python main.py
```
(or double-click `run_from_source.bat`). Requires Python 3.10+.

## Making a release

Bump `__version__` in `djautomix/__init__.py` (e.g. `1.0.1`), commit and push to `main`. GitHub Actions builds the Windows app, smoke-tests it, and publishes release `v1.0.1` with `DJAutoMix-v1.0.1-windows.zip`. Every installed copy then offers the update through **Check for Updates**. Publishing a release or pushing a `v*` tag by hand also works.

## Project layout

```
main.py                 entry point (also: --selftest <folder> <out.wav>)
djautomix/analysis.py   tempo, beat grid, downbeats, key, sections
djautomix/planner.py    ordering, tempo/slide, mix styles, FX placement
djautomix/dsp.py        time-maps, WSOLA keylock stretch, filters, FX generators
djautomix/renderer.py   renders the plan, mastering, MP3/WAV/FLAC + tracklist/CUE
djautomix/gui.py        PySide6 interface
djautomix/updater.py    GitHub Releases self-updater
tools/make_test_songs.py  synthetic test tracks used by CI
```
