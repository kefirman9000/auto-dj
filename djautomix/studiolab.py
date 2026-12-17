"""Bridge to Studio Lab's generator (sgcore).

The Windows build compiles in a copy of sgcore (pulled from kefirman9000/studio-lab
at build time, see release.yml / DJAutoMix.spec). From source, Studio Lab is found next to this repo, or wherever
DJAUTOMIX_STUDIOLAB points.

generate_parts() writes a song with Studio Lab locked to a given tempo, key and
chord progression, renders only the layers that were asked for, and returns
them as stereo stems on Studio Lab's own beat grid (beat 0 = sample 0).
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import soundfile as sf

from .dsp import SR

KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Groups offered in the remix maker -> Studio Lab layers
GROUPS = {
    "drums": ("kick", "snare", "top", "perc"),
    "bass": ("bass",),
    "chords": ("chords",),
    "pad": ("pad",),
    "arp": ("arp",),
    "lead": ("lead",),
    "fx": ("fx",),
}
GROUP_LABELS = {"drums": "Drums", "bass": "Bass", "chords": "Chords", "pad": "Pads",
                "arp": "Arps", "lead": "Lead", "fx": "FX / risers"}
ALL_LAYERS = ("kick", "snare", "top", "perc", "bass", "chords", "pad", "arp", "lead", "fx")

_err = None


def _candidates():
    env = os.environ.get("DJAUTOMIX_STUDIOLAB")
    if env:
        yield env
    base = getattr(sys, "_MEIPASS", None)
    if base:
        yield os.path.join(base, "studiolab")
    exe_dir = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
    yield os.path.join(exe_dir, "studiolab")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yield os.path.join(here, "studiolab")
    parent = os.path.dirname(here)
    for name in ("studio-lab", "studiolab", "Studio-Lab", os.path.join("kefirman9000", "studio-lab")):
        yield os.path.join(parent, name)


def _ensure_path():
    for d in _candidates():
        if d and os.path.isfile(os.path.join(d, "sgcore", "compose.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            return d
    return None


def available():
    """True when Studio Lab's generator can be imported (bundled into the app, or found next to this repo)."""
    global _err
    _ensure_path()
    try:
        import sgcore.compose  # noqa: F401
        return True
    except ModuleNotFoundError:
        _err = "Studio Lab (sgcore) not found - put the studio-lab repo next to auto-dj, or set DJAUTOMIX_STUDIOLAB"
        return False
    except Exception as e:  # pragma: no cover - reported in the UI
        _err = f"Studio Lab failed to load: {e}"
        return False


def error():
    return _err


def version():
    for d in [_ensure_path()] + list(_candidates()):
        try:
            with open(os.path.join(d, "VERSION")) as f:
                return f.read().strip()
        except Exception:
            continue
    return "bundled"


def styles():
    """[(id, menu name, category, (bpm_lo, bpm_hi))] for every Studio Lab genre."""
    _ensure_path()
    from sgcore import styles as S
    out = []
    for sid, st in S.STYLES.items():
        if sid.startswith("_"):
            continue
        name = S.LABELS.get(sid) or sid.replace("_", " ").title()
        bpm = st.get("bpm") or (120, 120)
        out.append((sid, name, st.get("category") or "Other", (int(bpm[0]), int(bpm[1]))))
    cat_rank = {"Electronic": 0}
    out.sort(key=lambda x: (cat_rank.get(x[2], 1), x[2], x[1].lower()))
    return out


def kits():
    """[(id, group, label)] of Studio Lab's drum kits (machines, real kits, re-played breaks, DnB kits)."""
    _ensure_path()
    try:
        from sgcore.drumkits import KIT_MENU
    except Exception:
        return []
    return [(k[0], k[1], k[2]) for k in KIT_MENU if not k[0].endswith("_classic")]


def style_bpm(style):
    _ensure_path()
    from sgcore import styles as S
    b = (S.STYLES.get(style) or {}).get("bpm") or (120, 124)
    return float(b[0]), float(b[1])


def cache_dir():
    d = os.path.join(os.path.expanduser("~"), ".djautomix_cache", "studiolab")
    os.makedirs(d, exist_ok=True)
    return d


def _options(style, seed, bpm, key_pc, mode, prog, groups, chord_speed=None, kit=None):
    from sgcore.compose import Options
    keep = {l for g in groups for l in GROUPS.get(g, ())}
    muted = [l for l in ALL_LAYERS if l not in keep]
    kw = dict(style=style, seed=int(seed), bpm=int(round(bpm)), key=KEY_NAMES[key_pc],
              scale="minor" if mode == "minor" else "major", muted=muted,
              production_pass=False, length=0.6)
    if prog:
        kw["progression"] = "-".join(str(d + 1) for d in prog)
    if chord_speed:
        kw["chord_speed"] = chord_speed
    if kit:
        kw["kit"] = kit
    return Options(**kw)


def _fit_prog(prog, cb):
    """A one-chord-per-bar progression as Studio Lab wants it for `cb` bars per chord."""
    if not prog or cb <= 1:
        return prog, cb
    out = prog[::cb]
    return out, cb


def generate_parts(style, bpm, key_pc, mode, prog=None, seed=1, groups=("drums", "bass", "chords"),
                   log=print, progress=None, cancel=None, kit=None):
    """Compose + render the chosen groups with Studio Lab.

    prog: scale degrees (0 = i/I), one per bar, looping. Returns dict:
      stems: {group: (n, 2) float32}, bpm, sections [{name, bar, bars}], prog_bars (loop length in bars),
      info (style, key ...). Cached on disk by its settings."""
    if not available():
        raise RuntimeError(_err or "Studio Lab not available")
    groups = tuple(sorted(set(groups)))
    sig = json.dumps([style, int(seed), int(round(bpm)), key_pc, mode, list(prog or []), groups, 4] + ([kit] if kit else []))
    h = hashlib.sha1(sig.encode()).hexdigest()[:16]
    cdir = os.path.join(cache_dir(), h)
    meta_path = os.path.join(cdir, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            stems = {g: sf.read(os.path.join(cdir, g + ".wav"), dtype="float32")[0] for g in meta["groups"]}
            log(f"Studio Lab parts from cache ({style}, seed {seed})")
            return dict(meta, stems=stems)
        except Exception:
            pass

    from sgcore import dsp as sgdsp
    from sgcore.compose import compose
    from sgcore.render import Renderer

    sgdsp.seed_rng(int(seed))
    # the progression has to change chords exactly where the song does
    opts = _options(style, seed, bpm, key_pc, mode, prog, groups, kit=kit)
    song = compose(opts)
    cb = int(song["st"].get("chord_bars", 1) or 1)
    if prog and cb > 1:
        changes_every_bar = any(a != b for a, b in zip(prog, prog[1:] + prog[:1]))
        if changes_every_bar:
            opts = _options(style, seed, bpm, key_pc, mode, prog, groups, chord_speed="fast", kit=kit)
            song = compose(opts)
            cb = int(song["st"].get("chord_bars", 1) or 1)
        if cb > 1:
            p2, _ = _fit_prog(prog, cb)
            opts = _options(style, seed, bpm, key_pc, mode, p2, groups,
                            chord_speed="fast" if changes_every_bar else None, kit=kit)
            song = compose(opts)
            cb = int(song["st"].get("chord_bars", 1) or 1)
    prog_bars = max(1, len(prog or [0]) if cb <= 1 else len(_fit_prog(prog, cb)[0]) * cb)
    if cancel and cancel():
        raise RuntimeError("cancelled")
    log(f"Studio Lab: {style} | {KEY_NAMES[key_pc]} {mode} | {song['bpm']} BPM | {song['total_bars']} bars")

    tmp = os.path.join(cdir, "_render")
    os.makedirs(tmp, exist_ok=True)
    r = Renderer(song, log=lambda *a: None)
    r.render(tmp, progress=progress)
    layer_of = {s["path"]: s["layer"] for s in getattr(r, "stems", [])}
    stems = {}
    n = 0
    for path in sorted(glob.glob(os.path.join(tmp, "*.wav"))):
        name = os.path.basename(path)
        layer = layer_of.get(path)
        if name.startswith("00_drum_bus"):
            g = "drums"
        elif name.startswith("91_"):
            g = "space"                     # reverb / delay returns of everything
        elif name.startswith("90_"):
            g = "fx"
        elif layer in ("kick", "snare", "top"):
            continue                        # already in the drum bus
        else:
            g = next((k for k, ls in GROUPS.items() if layer in ls), "fx")
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        if g in stems:
            m = max(len(stems[g]), len(x))
            stems[g] = np.pad(stems[g], ((0, m - len(stems[g])), (0, 0))) + np.pad(x, ((0, m - len(x)), (0, 0)))
        else:
            stems[g] = x
        n = max(n, len(x))
    for g in stems:
        stems[g] = np.pad(stems[g], ((0, n - len(stems[g])), (0, 0)))
    for f in glob.glob(os.path.join(tmp, "*")):
        try:
            os.remove(f)
        except OSError:
            pass
    meta = dict(bpm=float(song["bpm"]), groups=sorted(stems), prog_bars=int(prog_bars),
                sections=[{"name": s["name"], "bar": int(s["bar"]), "bars": int(s["bars"])} for s in song["sections"]],
                total_bars=int(song["total_bars"]),
                info=dict(style=style, key=f"{KEY_NAMES[key_pc]} {mode}", seed=int(seed), chord_bars=cb, kit=kit or ""))
    for g, x in stems.items():
        sf.write(os.path.join(cdir, g + ".wav"), x, SR, subtype="FLOAT")
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return dict(meta, stems=stems)
