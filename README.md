# 🎧 DJ AutoMix

Drop songs onto the window and DJ AutoMix builds a real DJ mix: it analyzes every track (tempo, beat grid, downbeats, key, song sections), puts them in a sensible order, then mixes them on the phrase the way a DJ would, with EQ bass swaps, beatmatching, tempo slides and build-up FX. Built mainly for electronic music (house, techno, trance, dubstep, drum & bass).

![icon](assets/icon.png)

## Download (Windows)

Grab `DJAutoMix-vX.Y.Z-windows.zip` from **[Releases](https://github.com/kefirman9000/auto-dj/releases/latest)**, unzip it anywhere and run `DJAutoMix.exe`.

AI stem separation is an optional add-on: choose **Stems → AI - Demucs** (or click **AI ⬇** next to it) and the app downloads and installs it for you, no reinstall needed. Remove it again from the same button.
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

**Tempo and key**
- *Follow the music:* each incoming track is synced to the one playing
- **BPM sliding:** the playing track glides its tempo toward the next song's real BPM over 8/16/32 bars (or the whole track)
- *Lock to fixed BPM*, with a max tempo-change limit; tracks beyond it get a non-beatmatched transition
- **Key matching:** when keys clash, the next song is transposed up to ±2 semitones to a compatible key, or it *glides back* to its real key after the blend, or the current song *slides* into the next song's key
- **Keylock** (built-in variable-rate WSOLA) or vinyl-style pitch-follows-speed

**Transitions** (the "Feel" setting picks the mix: Smooth, Mixed or Energetic)
- **One drop per song** (default, short mixes): the first song starts just before its drop; each song plays its drop (whole drop up to 64 bars, or 32 / 16 bars), then the next song's intro and build blend in over what follows while the current song fades out, so the next drop is the next song's. A 4-song mix comes out around 5-9 minutes. Short intros are looped to keep the blend long. Choose **Songs → Full songs** to play everything.
- **Level matching:** every song is set to the same perceived loudness (LUFS), measured on the part that's actually played, with a look-ahead limiter on the output.
- Long equal-power fades, 30+ seconds at any tempo (16–64 bars)

| Style | What happens |
|---|---|
| Build Blend | B's intro/build blends over A's breakdown/build while A fades; B's drop lands where A's next drop would be |
| Long Blend | B's intro rides over A's outro, bass swap on the phrase |
| Stem Swap | phrase-by-phrase handover: B's drums, then bass, then vocals/music replace A's |
| Double Drop | both builds overlap and both drops hit together; B takes the drums and bass |
| Drop to Drop | B's build rises underneath A's last drop, then B's drop takes over |
| Build Swap | B's build layers under A's build, and B's drop hits instead of A's |
| Breakdown Bridge | A's drop filters away while B's breakdown/build takes over |
| Echo Out | A echoes out while B's intro rises (works across any tempo) |

**Stems:** choose per mix:
- *Off*: plain EQ mixing
- *Normal - built-in*: drums / bass / music, fast, no download
- *AI - Demucs*: drums / bass / **vocals** / music, much cleaner, so vocals never clash. Optional add-on downloaded in-app (PyTorch + Demucs, CPU); the ~80 MB model downloads on first use. Slower to render.

Separation only runs around transitions.

**Classic mixing:** set *Feel → Classic* for plain DJ mixing: long fades and EQ blends only, no effects, cuts or stem tricks. Or keep any feel and untick **Use build-up & drop effects**.

**Build-up and drop FX:** Noise Riser, Snare Roll, Stutter Roll, Vinyl Rewind, Tape Stop, Drop Gap, Echo Freeze. Choose which are allowed, how often, and a variation seed.

**Fix the analysis / approve drops**
- Songs where the app isn't sure about the drop are marked **⚠ Check drop**. Click **Review drops** to step through them: listen to the candidates, then approve or pick one (or set it at the playhead).
- **Smart drop picking:** click **🎯 Pick drop** (or right-click → *The drop is around here*) and click roughly where the drop hits, anywhere within ~2 bars. A green marker previews where it'll snap. The app finds the beat where the energy and bass actually jump, prefers bar/phrase starts, and plays it back so you can hear it. If the drop clearly starts on a beat that isn't bar 1, it offers to shift the bar grid to match.
- Double-click any song to open the editor: waveform with beat grid and energy curve, BPM ×2/÷2/×1.5/×⅔, "bar 1 starts at playhead", ±beat/±10 ms nudges, a click track to check the grid, draggable section edges, right-click to relabel/split/merge/set the drop. Corrections are saved per file.
- **↺ Reset** menu: reset settings, clear transition overrides, or clear all corrections.

**Drag to re-align:** drag a song left/right on the timeline to choose where it comes in. While dragging, a ghost shows where it will sit and what lines up ("B's drop lands right after A's drop", "...on the start of A's drop (double drop)", "...on A's breakdown"). It snaps to the previous song's section boundaries and the 4-bar phrase grid (hold **Shift** for any bar). Songs after it follow along. Right-click a moved song → *Reset position* to go back to automatic.

**Fade handles (like an audio editor):** hover a song on the timeline and white handles appear in its top corners. Drag the **top-right** handle inward to fade the song out (the **top-left** one fades it in), or drag the **right edge** to end the song earlier. Each block shows its real volume shape as a darkened overlay with a curve, covering both the automatic transition fades and yours. Lengths snap to bars (Shift = finer). Right-click → *Reset fades & trim*.

**📊 Edit report:** every manual adjustment is logged as *what the app chose → what you changed it to*: BPM and bar-1 fixes, drop moves (how many bars, earlier/later, where the real drop was), section edges and relabels, smart drop picks, timeline drags (described musically, e.g. "later within A's drop, +8 bars"), style/effect overrides, and the settings you export with. The report counts repeated patterns and suggests what to automate (e.g. "Drops are usually picked too early by ~8 bars"). **Copy report** gives a Markdown summary to share; **Export…** saves it plus the raw JSON log.

**Add songs while it plays:** drop a song onto the window during playback and it's analyzed in the background, then slotted in as the **next** song. Nothing you've heard (or that's already buffered) is re-generated and the music never stops. If the playing song's tempo, key or levels need to change to set up the new transition, they glide there instead of jumping. Drop several and they queue up in the order you dropped them.

**Tempo & key settle back:** songs are beat- and key-matched only while they overlap. After the blend, each song glides back to its own BPM and key, then slides toward the next song when its transition comes. Untick *Back to each song's own tempo & key after the blend* to keep the old behavior.

**Smart entry levels:** an incoming song doesn't do a quick fade up from silence. The app picks the level it comes in at on the phrase (sitting ~8 dB under what the playing song is doing: a sparse intro over a full drop comes in higher, a busy intro over a quiet breakdown lower), then rides it up over the blend.

**Visualizer:** a live spectrum strip under the timeline, tinted by the section that's playing, pulsing on the beat, with now playing / up next readouts and a countdown to the next mix.

**Live playback:** **▶ Play mix** mixes on the fly from the playhead (a few seconds ahead of what you hear), with no waiting for a full render. Click the timeline to jump, use **⏮ / ⏭** to hop between transitions, and change any setting while listening: it applies right away. Live preview uses the fast built-in stems; **Export** renders the full-quality mix (with AI stems if chosen).

**Housekeeping:** no preview files are written. Leftover temp files are cleaned automatically, and **↺ Reset → Clean up temporary files** / **Clear analysis cache** free space on demand.

**Output:** preview playback with a clickable, zoomable timeline (Ctrl+wheel to zoom). Export to MP3 / WAV / FLAC, plus a tracklist `.txt` and `.cue` sheet.

Supported input: MP3, WAV, FLAC, OGG, AIFF, OPUS. M4A/AAC work if `ffmpeg` is installed and on PATH.

## 🎛 Remix tab (with Studio Lab)

The **Remix** tab combines Auto DJ's analysis with [Studio Lab](https://github.com/kefirman9000/studio-lab)'s generator (built into the app). Drop a song and the app reads its tempo, beat grid, sections, key and **chord progression** (e.g. `i-III-VI-VII` = `Ebm-F#-B-C#`). Studio Lab then writes new parts in any of its 431 genres **in that key, over those chords and at that tempo**. The new parts are cut bar by bar onto the song's own sections, so they drop when the song drops, thin out in the breakdown and build in the build. Their kick is locked to where the song's kick really lands (groove lock).

| Mode | What happens |
|---|---|
| **Layer new parts** | The whole original plus new drums / bass / chords / pads / arps / lead / FX. Optionally the new bass takes over the low end. |
| **Genre remix** | The song is split into stems. The stems you keep (vocals with AI stems, or the music stem) get a new backing in another genre. *Auto* tempo moves to the genre's tempo when that's within 25% (1901 at 144 → DnB at 170), otherwise keeps the song's tempo and writes double- or half-time parts (an 87 BPM song under 174 BPM DnB). |
| **Mashup** | Song A's vocals / music over song B's drums / bass / music. A is tempo-matched (half / double time when closer) and moved to B's key (relative major/minor counts). A's first drop lands on B's first drop, adjustable in whole bars. Optional generated glue parts on B's chords. |

- **Switch-ups & edits** (Layer and Genre remix): a section flips to another genre, e.g. an **808 switch-up** on the 2nd drop (Switch-up 808, phonk, drill, trap... with its own parts and drum kit). The edits are cut from the original song itself:
  - **The hook, found for you:** the 2-bar phrase that comes back most often (in the vocals with AI stems), plus a second, different line that later switch-ups use for variety. Or pick the bar yourself (*Hook from*).
  - **Into drops:** a **stutter** (the drop's first beat, faster and faster), a **vocal stutter** (the hook's first word rolled quarters → 8ths → 16ths → 32nds), a **rising stutter** (climbing up to an octave as it speeds up), a **drop gap**, or *Mix it up* (a different one per drop).
  - **Into switch-ups:** tape stop, **rewind**, vocal stutter, stutter or gap. **Back from switch-ups:** rewind, vocal / rising stutter or gap, with the hook **reversed into a swell** right before the main beat returns.
  - **Hook chops** on switch-ups: **call & response** (2 bars of the real hook, then 2 bars of chops answering it) or straight chops (8ths, 16th rolls, octave-up).
  - **Callbacks:** the hook comes back where it wasn't: straight at the first switch-up, **chopped & screwed** (half speed, an octave down) on later ones, as an **echo** of its first word in the breakdown, washed out in the outro.
  - **Vocal tags:** the hook's strongest word on the 1 of every 4 bars with an echo, on switch-ups or every drop.
  - **Bar-end edits** in the drops (stutters, reverses, gates).
  The original makes room (drops out) whenever its own hook plays straight over it.
- **Chopped & Screwed** (mode): a slowed-down **808 switch-up** of the song. The song is slowed with its pitch following the speed (75 % = -5 semitones), always by whole semitones so it stays in tune. After the intro, an 808 beat from Studio Lab (Switch-up 808 by default, or hard 808, Houston slab, Memphis phonk, wave, drill, plugg...) takes over the song's own drums & bass, written in the slowed key and over the song's chords, in double time where that fits (rolling hats, half-time 808s). Chops are whole bars, DJ Screw style: 1- and 2-bar back-ups, "ch-ch-ch" quarter-note chops on the next downbeat, and rolled bars in the hard preset. The beat drops out for a chop bar and slams back in, and every cut is on the kick. Then tape saturation, a low-pass on the song that closes further in breakdowns, sub weight, vinyl crackle, echo throws, reverb, width and a brake at the end. Presets: Screwed 808 switch-up, Hard 808 + heavy chops, Wave / dreamy, Houston slab, Slowed + reverb (no new beat).
- **Section plan:** every section of the song in a table. Per section, pick the beat (main genre / switch-up genre / none), how much of the original plays (all of it / without its drums & bass / vocals only / off), what leads into it (stutter, vocal stutter, rising stutter, tape stop, rewind, gap), its hook chops, its callback (hook / screwed / reverse swell / echo / washed) and vocal tags. It fills in from your settings; change any cell to make it yours.
- **Drum kits:** pick any of Studio Lab's kits for the main beat and the switch-up (808, 909, phonk 808, real kits, re-played Amen / Think breaks, DnB kits...). Each new part has its own level.
- **Idea # / 🎲:** different patterns and sounds, same key and chords. Each idea is cached, so re-rendering with other levels or keeps is quick.
- **Chords:** the detected progression is shown. Type your own (`i-VI-III-VII` or `1-6-3-7`, one chord per bar, looping) to override it.
- **⚡ Preview** renders 40 s around the first drop; **💾 Render remix** saves WAV / FLAC / MP3. Tick *Also save every layer* for a folder of stems (original or kept stems, each new part, reverb returns) to finish in a DAW.
- From source, Studio Lab is found next to this repo (`../studio-lab`) or at `DJAUTOMIX_STUDIOLAB`.

## Run from source

```
pip install -r requirements.txt
python main.py
```
(or double-click `run_from_source.bat`). Requires Python 3.10+. For the Remix tab, clone [studio-lab](https://github.com/kefirman9000/studio-lab) next to this folder.

## Making a release

Bump `__version__` in `djautomix/__init__.py` (e.g. `1.0.1`), commit and push to `main`. GitHub Actions checks out the latest Studio Lab into `studiolab/`, builds the Windows app with it, smoke-tests mixing and all three remix modes, and publishes release `v1.0.1` with `DJAutoMix-v1.0.1-windows.zip`. Every installed copy then offers the update through **Check for Updates**. Publishing a release or pushing a `v*` tag by hand also works.

## Project layout

```
main.py                 entry point (also: --selftest / --remix-selftest <folder> <out.wav>)
djautomix/analysis.py   tempo, beat grid, downbeats, key, sections
djautomix/planner.py    ordering, tempo/slide, mix styles, FX placement
djautomix/dsp.py        time-maps, WSOLA keylock stretch, filters, FX generators
djautomix/renderer.py   renders the plan, mastering, MP3/WAV/FLAC + tracklist/CUE
djautomix/gui.py        PySide6 interface
djautomix/stems.py      stem separation (built-in DSP / Demucs AI)
djautomix/editor.py     section, beat-grid and drop editor
djautomix/remix.py      remix engine: layer / genre / mashup, section-aware arranging, groove lock
djautomix/remix_gui.py  the Remix tab
djautomix/screw.py       chopped & screwed: beat-synced chops, varispeed slowdown, tape / vinyl / space
djautomix/remix_edits.py section plan, switch-ups, hook finder, stutters, rewinds, tape stops, chops, callbacks, tags
djautomix/mashmix.py    mashup mix: a DJ mix where every transition is a mashup
djautomix/chords.py     per-bar chords + looping progression (and key check) of a song
djautomix/studiolab.py  bridge to Studio Lab's generator (sgcore): genres, locked-key/tempo/chord parts as stems
djautomix/live.py       live (streaming) mix playback
djautomix/splice.py     adding songs to a playing mix (seamless plan hot-swap)
djautomix/visualizer.py live spectrum / beat visualizer
djautomix/cleanup.py    temp-file housekeeping
djautomix/editlog.py    before/after edit log + pattern report
djautomix/updater.py    GitHub Releases self-updater + AI add-on lookup
tools/make_test_songs.py  synthetic test tracks used by CI
```
