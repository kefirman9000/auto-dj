"""Remix maker: Auto DJ's analysis + stems, Studio Lab's generator.

Modes
  layer   the original song, plus new parts written by Studio Lab in the song's
          key, tempo and chord progression, arranged on the song's own sections
  genre   the original is split into stems; the stems you keep (vocals, music...)
          get a new backing in another genre, at the song's tempo or the genre's
  mashup  song A's stems (vocals / music) over song B's (drums, bass...), A tempo-
          and key-matched to B, plus optional generated glue parts

Everything lands on one output beat grid: bar b starts at out_t(b).
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from . import chords, stems as stemsmod, studiolab
from .analysis import analyze_cached
from .dsp import SR, Limiter, split_bands
from .renderer import _to_mp3, load_stereo

MODES = ("layer", "genre", "mashup", "screw")
MODE_LABELS = {"layer": "Layer new parts on the song", "genre": "Genre remix (rebuild the backing)",
               "mashup": "Mashup (song A over song B)", "screw": "Chopped & Screwed"}

ROLE_OF_LABEL = {"Intro": "intro", "Build": "build", "Drop": "drop", "Chorus": "drop",
                 "Breakdown": "break", "Verse": "verse", "Outro": "outro"}
ROLE_FALLBACK = {"drop": ("drop", "verse", "build", "break"),
                 "verse": ("verse", "break", "drop", "intro"),
                 "break": ("break", "intro", "verse", "build"),
                 "build": ("build", "break", "verse", "drop"),
                 "intro": ("intro", "break", "verse", "build"),
                 "outro": ("outro", "intro", "break", "verse")}


@dataclass
class RemixSettings:
    mode: str = "layer"
    style: str = "liquid_dnb"
    seed: int = 1
    add: list = field(default_factory=lambda: ["drums", "bass"])   # generated groups
    keep: list = field(default_factory=lambda: ["vocals", "music"])  # original stems kept (genre mode)
    stems_engine: str = "dsp"            # dsp | demucs
    tempo: object = "auto"              # auto | song | genre | <bpm>
    gen_db: float = 0.0                  # generated parts level trim
    orig_db: float = 0.0                 # original (or song A) level trim
    replace_low: bool = True             # layer mode: the new bass takes over the original's low end
    progression: str = ""               # override, e.g. "i-VI-III-VII" or "1-6-3-7"; "" = detected
    # mashup
    a_keep: list = field(default_factory=lambda: ["vocals"])
    b_keep: list = field(default_factory=lambda: ["drums", "bass", "music"])
    offset_bars: int = 0
    key_match: bool = True
    trim_to_a: bool = True               # mashup: start 16 bars before song A comes in, end 8 bars after it ends
    export_stems: bool = False           # also write every layer of the remix (for a DAW)
    kit: str = ""                        # Studio Lab drum kit id ("" = the genre's own)
    levels: dict = field(default_factory=dict)   # per new part trim, dB: {"drums": -2, "bass": 1, ...}
    # switch-ups & edits (layer / genre)
    switch_style: str = "switchup_808"   # the genre a switch-up flips to
    switch_where: str = "off"            # off | 2nd | last | alt | half
    switch_add: list = field(default_factory=lambda: ["drums", "bass"])
    switch_kit: str = ""
    switch_max_bars: int = 16            # a longer drop switches for this many bars, then the main beat comes back
    stutters: bool = True                # 1.9: stutter into drops (False = into_drop "none")
    tapestops: bool = True               # 1.9: tape stop into switch-ups (False = into_switch "none")
    into_drop: str = "stutter"           # stutter | vocal | rise | gap | mix | none
    into_switch: str = "tapestop"        # tapestop | rewind | vocal | stutter | gap | none
    into_return: str = "rewind"          # back from a switch-up: rewind | vocal | stutter | rise | gap | none
    chops: object = "call"               # hook chops on switch-ups: call (& response) | chops | off
    callbacks: bool = True               # the hook comes back: switch-ups, the way back, a breakdown, the outro
    tags: str = "off"                    # vocal tags: off | switch | drops
    bar_edits: str = "off"               # off | some | lots
    hook_bar: int = -1                   # where the hook is taken from (-1 = found: the most repeated phrase)
    plan: list = None                    # section plan rows (see remix_edits.auto_plan); None = automatic
    screw: dict = None                   # chopped & screwed: screw.ScrewSettings fields (None = Classic preset)


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ helpers
def loud_db(x, win=0.4):
    """Level of the loud part of x (dB RMS of the loudest 30% of 400 ms windows)."""
    m = x.mean(axis=1) if x.ndim == 2 else x
    n = int(win * SR)
    k = len(m) // n
    if k < 1:
        return -120.0
    r = np.sqrt((m[:k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)
    r = np.sort(r)[int(k * 0.7):]
    return float(20 * np.log10(r.mean() + 1e-12))


def stretch(x, speed=1.0, semis=0.0, formants=False, chunk=60.0):
    """Time-stretch (speed > 1 = faster / shorter) and pitch-shift a (n, 2) signal, sample-accurately: Auto DJ's
    Rubber Band path re-times its output to pilot markers, so long stretches don't drift off the beat."""
    if abs(speed - 1) < 1e-4 and abs(semis) < 1e-3:
        return x
    from .dsp import TimeMap, render_track_audio
    dur = len(x) / SR
    tm = TimeMap(0.0, 0.0, [(0.0, speed), (dur + 1.0, speed)], dur + 1.0)
    total = dur / speed
    pts = [(-1.0, float(semis)), (total + 2.0, float(semis))] if abs(semis) > 1e-3 else None
    out = []
    t = 0.0
    while t < total - 1e-6:            # in pieces: bounded memory, same timing
        e = min(total, t + chunk)
        out.append(render_track_audio(x, tm, t, e, keylock=True, pitch_pts=pts))
        t = e
    return np.ascontiguousarray(np.concatenate(out).astype(np.float32))


def onset_offset(x, beat0, period, default=0.0):
    """Where the kicks of x really land against a beat grid (median, seconds, within +-60 ms)."""
    import librosa
    import scipy.signal as sps
    m = x.mean(axis=1) if x.ndim == 2 else x
    m = m[: int(240 * SR)]
    m = librosa.resample(m, orig_sr=SR, target_sr=22050)
    m = sps.sosfilt(sps.butter(4, 150, fs=22050, output="sos"), m)
    try:
        on = librosa.onset.onset_detect(y=m, sr=22050, units="time", hop_length=128)
    except Exception:
        return default
    ph = ((on - beat0) / period) % 1.0
    ph = np.where(ph > 0.5, ph - 1, ph) * period
    ph = ph[np.abs(ph) < 0.06]
    return float(np.median(ph)) if len(ph) >= 16 else default


def parse_progression(text, mode):
    """'i-VI-III-VII' / '1-6-3-7' -> degrees (0-based). One chord per bar."""
    import re
    rom = {"i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6}
    out = []
    for p in re.split(r"[\s,\-–>|]+", (text or "").strip()):
        if not p:
            continue
        q = p.lower().rstrip("°o+")
        if q.isdigit() and 1 <= int(q) <= 7:
            out.append(int(q) - 1)
        elif q in rom:
            out.append(rom[q])
        else:
            raise ValueError(f'Cannot read chord "{p}" - use 1-7 or roman numerals like i, IV, vi')
    return out


def key_shift(a, b):
    """Semitones to move song a into song b's key (relative major/minor counts as a match)."""
    target = b["pc"]
    if a["mode"] != b["mode"]:
        target = (b["pc"] + 9) % 12 if a["mode"] == "minor" else (b["pc"] + 3) % 12
    return ((target - a["pc"] + 6) % 12) - 6


def plan_tempo(song_bpm, style, tempo="auto", max_stretch=0.15):
    """-> (out_bpm, mult): the original plays at out_bpm; Studio Lab writes at out_bpm * mult
    (mult 2 = double time, e.g. a 87 BPM song under 174 BPM drum & bass)."""
    lo, hi = studiolab.style_bpm(style)
    if isinstance(tempo, (int, float)) and tempo > 0:
        out = float(tempo)
        return out, _best_mult(out, lo, hi)
    best = None
    for m in (1.0, 2.0, 0.5):
        out = min(max(song_bpm, lo / m), hi / m)
        cost = abs(math.log(out / song_bpm)) + (0 if m == 1 else 0.01)
        if best is None or cost < best[0]:
            best = (cost, out, m)
    _, out, m = best
    if tempo == "song" or (tempo == "auto" and abs(out / song_bpm - 1) > max_stretch):
        # keep the song's tempo; Studio Lab plays as close to its genre as the grid allows
        return float(song_bpm), _best_mult(song_bpm, lo, hi)
    return float(out), m


def _best_mult(bpm, lo, hi):
    """Double / half time for the new parts only when that is clearly nearer the genre (and stays 60-200 BPM)."""
    mid = (lo + hi) / 2
    ks = [k for k in (1.0, 2.0, 0.5) if 60 <= bpm * k <= 200] or [1.0]
    return min(ks, key=lambda k: abs(math.log(bpm * k / mid)) + (0 if k == 1 else 0.12))


def phrases(track):
    """The song as (start_bar, bars, role) phrases: its sections, long ones split into 8-bar phrases whose
    role follows their energy (rock / pop songs often come back as one long 'Drop')."""
    e = np.asarray(track.get("bar_energy") or [], float)
    q_lo, q_mid, q_hi = (np.quantile(e, [0.15, 0.35, 0.7]) if len(e) else (0, 0, 1))
    out = []
    for s in track["sections"]:
        a, b = int(s["start_bar"]), int(s["end_bar"])
        base = ROLE_OF_LABEL.get(s["label"], "verse")
        if b - a <= 24 or base in ("intro", "outro", "build"):
            out.append((a, b - a, base))
            continue
        for p in range(a, b, 8):
            n = min(8, b - p)
            pe = float(e[p:p + n].mean()) if len(e) > p else 0.5
            role = base
            if base == "drop" and pe < q_lo:
                role = "break"
            elif base == "drop" and pe < q_mid:
                role = "verse"
            elif base in ("verse", "break") and pe > q_hi:
                role = "drop"
            if out and out[-1][2] == role and out[-1][0] + out[-1][1] == p and out[-1][1] < 32:
                out[-1] = (out[-1][0], out[-1][1] + n, role)
            else:
                out.append((p, n, role))
    return out


def gen_role(name):
    n = name.lower()
    for pre, r in (("drop", "drop"), ("chorus", "drop"), ("climax", "drop"), ("hook", "drop"), ("peak", "drop"),
                   ("build", "build"), ("pre", "build"), ("rise", "build"), ("break", "break"), ("calm", "break"),
                   ("bridge", "break"), ("verse", "verse"), ("intro", "intro"), ("outro", "outro"),
                   ("ending", "outro"), ("end", "outro")):
        if n.startswith(pre):
            return r
    return "verse"


class Arranger:
    """Cuts Studio Lab's stems bar by bar onto the output grid, section by section, keeping the chord loop in
    phase with the song's."""

    def __init__(self, gen, gen_bar_sec, mult, prog_bars):
        self.gen = gen
        self.gbs = gen_bar_sec             # one generated bar, seconds (after stretching)
        self.mult = mult
        self.lp = max(1, int(prog_bars))
        self.secs = [dict(s, role=gen_role(s["name"])) for s in gen["sections"] if s["bars"] > 0]
        self.turn = {}

    def pick(self, role):
        for r in ROLE_FALLBACK.get(role, (role,)):
            c = [s for s in self.secs if s["role"] == r]
            if c:
                k = self.turn.get(r, 0)
                self.turn[r] = k + 1
                return c[k % len(c)]
        return max(self.secs, key=lambda s: s["bars"])

    def build(self, phr, out_t, n_out, phase_bar, groups):
        out = {g: np.zeros((n_out, 2), np.float32) for g in groups if g in self.gen["stems"]}
        fade = int(0.004 * SR)
        ramp_in = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        for (b0, nb, role) in phr:
            S = self.pick(role)
            need = int(round(nb * self.mult))
            if need <= 0:
                continue
            target = int(round((b0 - phase_bar) * self.mult))
            g = S["bar"] + ((target - S["bar"]) % self.lp)
            span = S["bar"] + S["bars"]
            if g >= span:
                g = S["bar"]
            jump = (S["bars"] // self.lp) * self.lp if S["bars"] >= self.lp else S["bars"]
            dest = out_t(b0)
            cur, left = g, need
            while left > 0:
                run = min(left, span - cur)
                if run <= 0:
                    cur -= jump
                    continue
                s0, s1 = int(round(cur * self.gbs * SR)), int(round((cur + run) * self.gbs * SR))
                d0 = int(round(dest * SR))
                for gname, buf in out.items():
                    src = self.gen["stems"][gname]
                    a, b = max(0, s0), min(len(src), s1)
                    if b <= a:
                        continue
                    chunk = src[a:b].copy()
                    if len(chunk) > 2 * fade:
                        chunk[:fade] *= ramp_in
                        chunk[-fade:] *= ramp_in[::-1]
                    da = d0 + (a - s0)
                    if da < 0:
                        chunk = chunk[-da:]
                        da = 0
                    db = min(n_out, da + len(chunk))
                    if db > da:
                        buf[da:db] += chunk[:db - da]
                dest += run * self.gbs
                left -= run
                cur = cur + run - jump if left > 0 else cur + run
        return out


# ------------------------------------------------------------------ engine
class RemixEngine:
    def __init__(self, log=print, progress=None, cancel=None):
        self.log = log
        self._progress = progress
        self._cancel = cancel

    def prog(self, f, msg):
        if self._progress:
            self._progress(f, msg)
        if self._cancel and self._cancel():
            raise Cancelled()

    def analyze(self, path):
        return analyze_cached(path)

    def harmony(self, track, s):
        if s.progression.strip():
            p = parse_progression(s.progression, track["mode"])
            det = track.get("_chords") or {}
            pc, mode = det.get("pc", track["pc"]), det.get("mode", track["mode"])
            return {"prog": p, "phase": int(track.get("first_drop_bar") or 0) % max(1, len(p)),
                    "pc": pc, "mode": mode, "agreement": 1.0,
                    "roman": "-".join(chords.roman(pc, mode, d) for d in p)}
        if "_chords" not in track:
            track["_chords"] = chords.detect(track)
        return track["_chords"]

    def _gen(self, track, s, out_bpm, mult, f0=0.2, f1=0.7, style=None, add=None, kit=None):
        """Studio Lab parts for `track`'s key and harmony, stretched to the output tempo."""
        style = style or s.style
        add = list(s.add if add is None else add)
        kit = s.kit if kit is None else kit
        if not add:
            return None
        h = self.harmony(track, s)
        prog = list(h["prog"])
        if mult == 2:
            prog = [d for d in prog for _ in (0, 1)]
        elif mult == 0.5 and len(prog) > 1:
            prog = prog[::2]
        gen_bpm = int(round(out_bpm * mult))
        self.prog(f0, f"Writing {', '.join(add)} with Studio Lab ({style}, {gen_bpm} BPM, {h.get('key', track['key'])}, {h['roman']})")
        gen = studiolab.generate_parts(
            style, gen_bpm, h.get("pc", track["pc"]), h.get("mode", track["mode"]), prog, s.seed, tuple(add),
            log=self.log, progress=lambda p: self.prog(f0 + (f1 - f0) * 0.9 * p, "Rendering new parts..."),
            cancel=self._cancel, kit=kit or None)
        speed = (out_bpm * mult) / gen["bpm"]
        if abs(speed - 1) > 1e-4:
            self.prog(f1 - 0.03, "Locking new parts to the song's tempo")
            gen["stems"] = {g: stretch(x, speed) for g, x in gen["stems"].items()}
        gen["bar_sec"] = 240.0 / (out_bpm * mult)
        gen["harmony"] = h
        return gen

    def _separate(self, x, engine, want, path=None):
        if not set(want) - {"full"}:
            return {"full": x}
        import hashlib
        names = stemsmod.engine_stems(engine if engine == "demucs" and stemsmod.demucs_available() else "dsp")
        cdir = None
        if path:
            st_ = os.stat(path)
            h = hashlib.sha1(f"{os.path.abspath(path)}|{st_.st_size}|{st_.st_mtime}|{names}".encode()).hexdigest()[:16]
            cdir = os.path.join(os.path.expanduser("~"), ".djautomix_cache", "remix_stems", h)
            if all(os.path.exists(os.path.join(cdir, n + ".flac")) for n in names):
                self.prog(0.62, "Stems from cache")
                return {n: sf.read(os.path.join(cdir, n + ".flac"), dtype="float32", always_2d=True)[0]
                        for n in names}
        self.prog(0.62, "Splitting the song into stems" + (" (AI)" if "vocals" in names else ""))
        st = stemsmod.separate(x, engine)
        if "vocals" not in st and "vocals" in want:
            self.log("Vocals need the AI stems add-on; using the 'music' stem (vocals + synths) instead")
        if cdir:
            try:
                os.makedirs(cdir, exist_ok=True)
                for n, v in st.items():
                    sf.write(os.path.join(cdir, n + ".flac"), np.clip(v, -1, 1), SR, subtype="PCM_24")
            except Exception as e:
                self.log(f"stem cache not written: {e}")
        return st

    def _render_screw(self, s, song, out_path, window):
        from . import screw
        t = self.analyze(song)
        ss = screw.ScrewSettings(**(s.screw or {})) if not isinstance(s.screw, screw.ScrewSettings) else s.screw
        if isinstance(ss.beat_parts, list):
            ss.beat_parts = tuple(ss.beat_parts)
        ss.seed = int(s.seed)
        self.prog(0.05, "Loading audio")
        x = load_stereo(t["path"])
        top, make_beat, bass, drums = None, None, None, None
        if ss.beat:
            st = self._separate(x, s.stems_engine, ["bass", "music"], t["path"])
            bass, drums = st.get("bass"), st.get("drums")
            topk = [k for k in st if k not in ("drums", "bass")]
            top = sum(st[k] for k in topk) if topk else None
        if ss.beat and ss.beat != "kick808" and ss.beat_parts and studiolab.available():

            def make_beat(out_bpm, semis):
                # a slowed switch-up: the beat at the slowed song's own pace, never in double time over it
                # (a song counted in double time, e.g. hip-hop at 188 for 94, gets the beat at half)
                mult = 1 if out_bpm <= 150 else 0.5
                h = dict(self.harmony(t, s))
                h["pc"] = (int(h.get("pc", t["pc"])) + int(semis)) % 12
                tt = dict(t, _chords=h, pc=(t["pc"] + int(semis)) % 12)
                tt["key"] = f"{t['key']} {semis:+d} st"
                return self._gen(tt, s, out_bpm, mult, 0.2, 0.5, style=ss.beat, add=list(ss.beat_parts),
                                 kit=ss.beat_kit), mult
        y, info = screw.render(t, x, ss, log=self.log, progress=lambda f, m: self.prog(0.05 + 0.85 * f, m),
                               top=top, make_beat=make_beat, bass=bass, drums=drums)
        if window == "drop":
            window = (max(0.0, info["first_drop_sec"] - 8 * 240.0 / info["bpm"]), 40.0)
        if window:
            a = int(window[0] * SR)
            y = y[a:a + int(window[1] * SR)]
        lim = Limiter(ceiling_db=-1.0)
        y = np.concatenate([lim.process(y), lim.flush()])[lim.latency:lim.latency + len(y)]
        out_path = out_path or os.path.splitext(song)[0] + "_chopped_and_screwed.wav"
        wav = out_path if not out_path.lower().endswith(".mp3") else out_path[:-4] + ".wav"
        sf.write(wav, y, SR, subtype="PCM_16" if wav.lower().endswith(".wav") else None)
        if out_path.lower().endswith(".mp3"):
            _to_mp3(wav, out_path)
            os.remove(wav)
        self.prog(1.0, "Done")
        bo = info["bar_out"]
        w0 = window[0] if window else 0.0
        secs = [(bo[min(x_["start_bar"], len(bo) - 1)] - w0, bo[min(x_["end_bar"], len(bo) - 1)] - w0, x_["label"])
                for x_ in t["sections"]] if bo else []
        return {"path": out_path, "duration": len(y) / SR, "bpm": info["bpm"], "key": t["key"], "progression": "",
                "notes": info["notes"], "first_drop_sec": info["first_drop_sec"] - w0,
                "window": list(window) if window else None, "hook": None, "sections": secs}

    def render(self, s, song, song_b=None, out_path=None, window=None):
        """song (and song_b for mashup): file paths. window: (start_sec, len_sec) of the output for a quick preview.
        Returns dict(path, duration, bpm, key, progression, notes)."""
        if s.mode == "mashup" and not song_b:
            raise ValueError("A mashup needs two songs (A on top, B underneath)")
        self.prog(0.0, "Analyzing")
        if s.mode == "screw":
            return self._render_screw(s, song, out_path, window)
        A = self.analyze(song)
        B = self.analyze(song_b) if s.mode == "mashup" else None
        base = B if B else A
        notes = []
        if s.mode == "layer" or s.mode == "mashup":
            out_bpm, mult = plan_tempo(base["bpm"], s.style, s.tempo if s.mode == "mashup" else "song")
        else:
            out_bpm, mult = plan_tempo(base["bpm"], s.style, s.tempo, max_stretch=0.25)
        sp_base = out_bpm / base["bpm"]
        bar_sec = 240.0 / out_bpm
        bar0 = base["bar_times"][0] / sp_base
        out_t = lambda b: bar0 + b * bar_sec
        n_bars = base["nbars"]
        n_out = int((out_t(n_bars) + 2.0) * SR)
        if abs(sp_base - 1) > 1e-3:
            notes.append(f"tempo {base['bpm']:.1f} -> {out_bpm:.1f} BPM")

        # section plan (layer / genre): which beat and how much of the original plays where, and the edits
        from . import remix_edits as ed
        rows = None
        if s.mode in ("layer", "genre"):
            rows = [ed.norm_row(r) for r in (s.plan or ed.auto_plan(base, s))]
        want_switch = bool(rows) and any(r["beat"] == "switch" for r in rows) and bool(s.switch_style) and bool(s.switch_add)
        # new parts first, while little else is in memory
        gen = self._gen(base, s, out_bpm, mult, 0.05, 0.45 if want_switch else 0.6) \
            if (not rows or any(r["beat"] == "main" for r in rows)) else None
        gen2, mult2 = None, 1.0
        if want_switch:
            lo2, hi2 = studiolab.style_bpm(s.switch_style)
            mult2 = _best_mult(out_bpm, lo2, hi2)
            gen2 = self._gen(base, s, out_bpm, mult2, 0.45, 0.6, style=s.switch_style, add=s.switch_add,
                             kit=s.switch_kit)
        layers = {}           # name -> (n_out, 2)
        trim = None           # (start, end) seconds kept of the output (mashup trimmed to song A)
        orig_ref = None       # loudness reference

        def place(x, shift_s):
            buf = np.zeros((n_out, 2), np.float32)
            d = int(round(shift_s * SR))
            a = max(0, -d)
            b = min(len(x), n_out - d)
            if b > a:
                buf[a + d:b + d] = x[a:b]
            return buf

        # ---------------- the base song (A for layer / genre, B for mashup)
        self.prog(0.6, "Loading audio")
        xb = load_stereo(base["path"])
        orig_ref = loud_db(xb)
        hook_src = None
        if s.mode == "layer":
            og = 10 ** (s.orig_db / 20)
            layers["original"] = place(stretch(xb, sp_base), 0.0) * og
            need_split = rows and (any(r["orig"] in ("top", "vocals") for r in rows) or ed.uses_hook(rows))
            if need_split:
                st = self._separate(xb, s.stems_engine, ["vocals", "music"], base["path"])
                self.prog(0.72, "Stretching stems for the section plan")
                topk = [k for k in st if k not in ("drums", "bass")]
                layers["orig_top"] = place(stretch(sum(st[k] for k in topk), sp_base), 0.0) * og
                if "vocals" in st:
                    layers["orig_vocals"] = place(stretch(st["vocals"], sp_base), 0.0) * og
                hook_src = layers.get("orig_vocals", layers["orig_top"])
        else:
            want = s.b_keep if s.mode == "mashup" else s.keep
            st = self._separate(xb, s.stems_engine, want, base["path"])
            kept = [k for k in want if k in st]
            if "vocals" in want and "vocals" not in st and s.mode == "genre":
                kept = sorted(set(kept) | {"music"})
            if not kept and want:
                kept = ["full"]
                st = {"full": xb}
            self.prog(0.72, "Stretching kept stems" if abs(sp_base - 1) > 1e-3 else "Preparing stems")
            for k in kept:
                gain = 10 ** (((s.orig_db + 2.0) if s.mode == "genre" else 0.0) / 20)   # the kept parts lead
                layers[("orig_" if s.mode == "genre" else "B_") + k] = place(stretch(st[k], sp_base), 0.0) * gain
            notes.append(("kept " if s.mode == "genre" else "B: ") + ", ".join(kept))
            if s.mode == "genre" and rows:
                kept_layers = [k for k in layers if k.startswith("orig_")]
                if kept_layers:
                    hook_src = layers.get("orig_vocals", sum(layers[k] for k in kept_layers))
                if any(r["orig"] == "full" for r in rows):
                    layers["original"] = place(stretch(xb, sp_base), 0.0) * 10 ** (s.orig_db / 20)

        # ---------------- song A on top (mashup)
        if s.mode == "mashup":
            ma = min((0.5, 1.0, 2.0), key=lambda m: abs(math.log(out_bpm / (A["bpm"] * m))))
            sp_a = out_bpm / (A["bpm"] * ma)
            semis = key_shift(A, B) if s.key_match else 0
            xa = load_stereo(A["path"])
            st = self._separate(xa, s.stems_engine, s.a_keep, A["path"])
            kept = [k for k in s.a_keep if k in st] or ["music"]
            a_anchor = int(A.get("first_drop_bar") or 0)
            b_anchor = int(B.get("first_drop_bar") or 0) + int(s.offset_bars)
            a_anchor_t = A["bar_times"][min(a_anchor, len(A["bar_times"]) - 1)] / sp_a
            shift = out_t(b_anchor) - a_anchor_t
            a_gain = 10 ** ((orig_ref - loud_db(xa) + s.orig_db) / 20)
            self.prog(0.78, f"Matching song A: x{sp_a:.3f} speed, {semis:+d} semitones")
            a_len = 0.0
            for k in kept:
                xs = stretch(st[k], sp_a, semis, formants=(k == "vocals"))
                a_len = max(a_len, len(xs) / SR)
                layers["A_" + k] = place(xs, shift) * a_gain
            if s.trim_to_a:
                b_in = max(0, int(math.floor((max(0.0, shift) - bar0) / bar_sec)) - 16)
                b_out = min(n_bars, int(math.ceil((shift + a_len - bar0) / bar_sec)) + 8)
                if b_out - b_in < n_bars - 2:
                    trim = (out_t(b_in) if b_in > 0 else 0.0, out_t(b_out))
                    notes.append(f"trimmed to song A: B bars {b_in}-{b_out}")
            notes.append(f"A: {', '.join(kept)} at {sp_a * 100:.1f}% speed, {semis:+d} st"
                         + (f", {'double' if ma == 2 else 'half'}-time" if ma != 1 else ""))

        # ---------------- generated parts
        phr = [(r["bar"], r["bars"], r["role"]) for r in rows] if rows else phrases(base)
        main_parts, sw_parts = {}, {}
        for which, G, m_ in (("main", gen, mult), ("switch", gen2, mult2)):
            if G is None:
                continue
            h = G["harmony"]
            ar = Arranger(G, G["bar_sec"], m_, G["prog_bars"])
            add = list(s.add if which == "main" else s.switch_add)
            groups = add + (["space"] if set(add) & {"chords", "pad", "arp", "lead"} else [])
            self.prog(0.82, "Arranging new parts on the song's sections" if which == "main" else "Arranging the switch-up")
            # groove lock: the new parts' kicks where the song's kicks really are
            beat_g = G["bar_sec"] / 4
            gen_off = onset_offset(G["stems"]["drums"], 0.0, beat_g, 0.008) if "drums" in G["stems"] else 0.008
            song_off = onset_offset(xb, base["beat0"], base["period"], gen_off * sp_base) / sp_base
            nd = float(np.clip(song_off - gen_off, -0.04, 0.04))
            if which == "main":
                if abs(nd) > 0.002:
                    notes.append(f"groove lock {nd * 1000:+.0f} ms")
            parts = ar.build(phr, lambda b, nd=nd: out_t(b) + nd, n_out, h["phase"], groups)
            if rows:
                mk = ed.mask(n_out, ed.spans_for(rows, out_t, lambda r, w=which: r["beat"] == w))[:, None]
                parts = {k: v * mk for k, v in parts.items()}
            (main_parts if which == "main" else sw_parts).update(parts)
            notes.append(("new: " if which == "main" else "switch-up: ") + f"{', '.join(add)} ({G['info']['style']}"
                         + (f", {G['info']['kit']} kit" if G["info"].get("kit") else "") + f", chords {h['roman']})")
        target = orig_ref - (4.0 if s.mode in ("layer", "mashup") else 2.0) + s.gen_db
        for tag, parts in (("new_", main_parts), ("sw_", sw_parts)):
            tot = sum(parts.values()) if parts else None
            if tot is None or not np.any(tot):
                continue
            g = 10 ** ((target - loud_db(tot)) / 20)
            for k, v in parts.items():
                lv = 10 ** (float((s.levels or {}).get(k, 0.0)) / 20)
                layers[tag + k] = v * g * lv
        if rows:
            # the original, section by section: full mix / without drums & bass / vocals only / off
            has_voc = "orig_vocals" in layers

            def active(name, v):
                if v == "off":
                    return False
                if v == "full":
                    return name == "original"
                if name == "original":
                    return False
                if s.mode == "layer":
                    if v == "top":
                        return name == "orig_top"
                    return name == ("orig_vocals" if has_voc else "orig_top")
                if v == "top":
                    return True
                return name == "orig_vocals" if has_voc else True

            for name in [k for k in layers if k == "original" or k.startswith("orig_")]:
                sp_ = ed.spans_for(rows, out_t, lambda r, n_=name: active(n_, r["orig"]))
                layers[name] = layers[name] * ed.mask(n_out, sp_)[:, None]
        # the new bass owns the low end
        nb_ = [layers[k] for k in ("new_bass", "sw_bass") if k in layers]
        if s.mode == "layer" and s.replace_low and nb_ and "original" in layers:
            env = np.abs(sum(nb_)).mean(axis=1)
            k = int(0.25 * SR)
            env = np.convolve(env, np.ones(k) / k, mode="same")
            act = np.clip(env / (np.quantile(env[env > 0], 0.6) + 1e-9 if np.any(env > 0) else 1), 0, 1)
            lo, hi = split_bands(layers["original"], 150.0)
            layers["original"] = hi + lo * (1 - 0.85 * act[:, None]).astype(np.float32)

        # hook chops, callbacks, tags, vocal stutters: the song's own hook, re-cut
        edits_note = []
        beat = bar_sec / 4
        hook_info = None
        if rows and hook_src is not None and ed.uses_hook(rows):
            alt = None
            if s.hook_bar is not None and int(s.hook_bar) >= 0:
                hb = int(s.hook_bar)
            else:
                try:
                    self.prog(0.86, "Finding the hook")
                    hb, reps, alt = ed.find_hooks(hook_src, rows, out_t, n_bars)
                except Exception as e:
                    self.log(f"hook finder: {e}")
                    hb, reps = None, 0
                if hb is None:
                    hb = int(base.get("first_drop_bar") or 0)
                    notes.append(f"hook: bars {hb}-{hb + 2} (first drop)")
                else:
                    notes.append(f"hook: bars {hb}-{hb + 2}" + (f", heard {reps + 1}x" if reps else "")
                                 + (f"; 2nd line: bars {alt}-{alt + 2}" if alt is not None else ""))
            hook_info = {"bar": hb, "alt": alt}

            def cut(b_):
                x = hook_src[int(out_t(b_) * SR):int(out_t(b_ + 2) * SR)].copy()
                if len(x) and np.any(x):
                    x *= 10 ** ((orig_ref - 3.0 - loud_db(x)) / 20)
                return x

            hook = cut(hb)
            hook2 = cut(alt) if alt is not None else None
            if len(hook) and np.any(hook):
                # later switch-ups (after the first) use the second line, when there is one
                sw_starts = [i for i, r in enumerate(rows) if r["beat"] == "switch"
                             and (i == 0 or rows[i - 1]["beat"] != "switch")]
                late = set()
                for j in sw_starts[1:]:
                    k = j
                    while k < len(rows) and rows[k]["beat"] == "switch":
                        late.add(k)
                        k += 1
                use2 = hook2 is not None and len(hook2) == len(hook) and np.any(hook2)
                hooks_for = lambda i: hook2 if (use2 and i in late and rows[i].get("callback") != "screwed") else hook
                rng = np.random.default_rng(int(s.seed) * 7 + 1)
                ch, straight = ed.chop_layer(n_out, hook, rows, out_t, bar_sec / 8, rng, hooks_for)
                cb, room = ed.callback_layer(n_out, hook, rows, out_t, beat, hooks_for)
                room = room + straight
                if room:
                    # the original makes room for its own hook
                    rm = ed.mask(n_out, room)
                    for k in ("original", "orig_top", "orig_vocals"):
                        if k in layers:
                            layers[k] = layers[k] * (1 - rm)[:, None]
                if ch is not None:
                    layers["chops"] = ch
                    edits_note.append("hook chops" + (" (call & response)" if straight else ""))
                if cb is not None:
                    layers["callbacks"] = cb
                    kinds = sorted({str(r["callback"]) for r in rows if r.get("callback") not in (None, "off", False)})
                    edits_note.append("callbacks (" + ", ".join(kinds) + ")")
                tg = ed.tag_layer(n_out, ed.hook_word(hook, beat), rows, out_t, beat)
                if tg is not None:
                    layers["tags"] = tg * 0.85
                    edits_note.append("vocal tags")
                vs = [r for i, r in enumerate(rows) if i and r.get("into") == "vocal"]
                if vs:
                    w = ed.first_word(hook, beat)
                    layers["vocal_stutters"] = sum(ed.vocal_stutter(n_out, w, out_t(r["bar"]), beat, 4) for r in vs)
                    edits_note.append(f"{len(vs)} vocal stutters")

        # ---------------- mix
        self.prog(0.9, "Mixing")
        mix = sum(layers.values())
        if rows:
            # edits cut on the song's real kick attacks (nearest within 35 ms of the grid), so stutters stay on beat
            from .analysis import kick_onsets
            from .screw import snapper
            kk = kick_onsets(xb.mean(axis=1).astype(np.float32), SR)
            snap = snapper(None if kk is None else np.asarray(kk) / sp_base, beat)
            out_ts = lambda b: snap(out_t(b))
            n_tr = ed.apply_transitions(mix, rows, out_ts, beat)
            n_be = ed.apply_bar_edits(mix, rows, out_ts, beat, s.bar_edits, np.random.default_rng(int(s.seed)))
            labels = {"stutter": "stutters", "rise": "rising stutters", "tapestop": "tape stops", "rewind": "rewinds",
                      "gap": "drop gaps"}
            for k, c in n_tr.items():
                edits_note.append(f"{c} {labels.get(k, k)}")
            if n_be:
                edits_note.append(f"{n_be} bar edits")
            if edits_note:
                notes.append("edits: " + ", ".join(edits_note))
        if trim and not window:
            a, b = int(trim[0] * SR), int(trim[1] * SR)
            mix = mix[a:b].copy()
            fi, fo = int(min(bar_sec, 2.0) * SR), int(min(8 * bar_sec, 15.0) * SR)
            if a > 0:
                mix[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)[:, None]
            if len(mix) > fo and b < n_out:
                mix[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)[:, None] ** 2
            for k in layers:
                layers[k] = layers[k][a:b]
        t_off = trim[0] if trim and not window else 0.0
        if window == "drop":           # quick preview: 8 bars before the first drop, 40 s
            fd = int(base.get("first_drop_bar") or 0)
            window = (max(0.0, out_t(max(0, fd - 8)) - t_off), 40.0)
        if window:
            a = int(window[0] * SR)
            mix = mix[a:a + int(window[1] * SR)]
        g = 10 ** ((orig_ref + 0.5 - loud_db(mix)) / 20)
        out_path = out_path or os.path.splitext(song)[0] + "_remix.wav"
        if s.export_stems and not window:
            sd = os.path.splitext(out_path)[0] + "_stems"
            os.makedirs(sd, exist_ok=True)
            for k, v in layers.items():
                sf.write(os.path.join(sd, k + ".wav"), np.clip(v * g, -1, 1), SR, subtype="PCM_24")
        lim = Limiter(ceiling_db=-1.0)
        y = np.concatenate([lim.process(mix * g), lim.flush()])[lim.latency:lim.latency + len(mix)]
        if not window:
            nz = np.flatnonzero(np.abs(y).max(axis=1) > 1e-4)
            if len(nz):
                y = y[:nz[-1] + int(0.5 * SR)]
        wav = out_path if not out_path.lower().endswith(".mp3") else out_path[:-4] + ".wav"
        sf.write(wav, y, SR, subtype="PCM_16" if wav.lower().endswith(".wav") else None)
        if out_path.lower().endswith(".mp3"):
            _to_mp3(wav, out_path)
            os.remove(wav)
        self.prog(1.0, "Done")
        return {"path": out_path, "duration": len(y) / SR, "bpm": out_bpm,
                "key": base["key"], "progression": gen["harmony"]["roman"] if gen else "",
                "notes": notes, "first_drop_sec": out_t(base.get("first_drop_bar") or 0) - t_off,
                "window": list(window) if window else None, "hook": hook_info,
                "sections": [(out_t(x["start_bar"]) - t_off - (window[0] if window else 0),
                              out_t(x["end_bar"]) - t_off - (window[0] if window else 0), x["label"])
                             for x in base["sections"]]}
