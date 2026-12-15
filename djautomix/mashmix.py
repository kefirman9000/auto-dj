"""Mashup mix: a DJ mix where every transition is a mashup.

Each song plays its drop on its own. Then the next song's vocals / music come in
over the current song's drums and bass (tempo-locked to it, moved to a key that
fits), a riser builds, and on the next song's drop its own drums and bass take
over. The new song then glides back to its own tempo and key, plays its drop,
and the next mashup begins.

    song A   [ build | drop (solo) | drums+bass ......... ]
    song B                         [ vocals/music ...... | drop (solo) | drums+bass .... ]
    song C                                                             [ vocals/music  | drop ...
                                   ^ Z: B comes in       ^ H: B's drop, A stops
"""
import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf

from . import dsp
from .analysis import HIGH_LABELS, analyze_cached
from .dsp import SR, TimeMap, render_track_audio, Limiter
from .planner import Settings as PlanSettings, best_mult, order_tracks
from .remix import RemixEngine, Cancelled, loud_db, onset_offset, _to_mp3

PALETTE = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#a855f7", "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#6366f1"]
KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


@dataclass
class MashMixSettings:
    order: str = "auto"            # auto (harmonic / tempo / energy, like the Mix tab) | keep
    drop_bars: int = 32            # each song on its own, from its drop
    mash_bars: int = 16            # the mashup: the next song's vocals / music over this song's drums & bass
    glide_bars: int = 8            # after its drop hits, the new song glides back to its own tempo and key
    intro_bars: int = 16           # first song starts this many bars before its drop
    outro_bars: int = 16           # last song fades out over this many bars after its drop
    stems_engine: str = "dsp"      # dsp | demucs
    key_match: bool = True
    risers: bool = True
    top: list = field(default_factory=lambda: ["vocals", "music"])   # what the incoming song brings in


# ------------------------------------------------------------ per-song planning
def bar_t(t, b):
    """Native time of bar b (extrapolated past the end of the grid)."""
    bt = t["bar_times"]
    if 0 <= b < len(bt):
        return float(bt[b])
    return float(bt[0] + b * 4 * t["period"])


def high_region(t, bar):
    """The run of drop / chorus sections that bar is in (or the next one), as (start, end) bars."""
    secs = t["sections"]
    for i, s in enumerate(secs):
        if s["label"] in HIGH_LABELS and s["end_bar"] > bar:
            a, b = s["start_bar"], s["end_bar"]
            for s2 in secs[i + 1:]:
                if s2["label"] in HIGH_LABELS and s2["start_bar"] == b:
                    b = s2["end_bar"]
                else:
                    break
            if a <= bar:
                return a, b
            return bar, max(b, bar + 8)
    return bar, min(t["nbars"], bar + 32)


def handover_bar(t, mash):
    """The bar where this song's drop hits (with room for `mash` bars of it before)."""
    d = t.get("first_drop_bar")
    if d is None:
        e = np.asarray(t.get("bar_energy") or [0.0])
        k = int(np.argmax([e[i:i + 8].mean() for i in range(0, max(1, len(e) - 8), 4)])) * 4 if len(e) > 8 else 0
        d = k
    return int(min(max(d, mash), max(mash, t["nbars"] - 8)))


def bar_sequence(t, start, n, region):
    """n bars from `start`, staying in the drop: past its end, jump back a phrase (keeps the 16-bar phase)."""
    a, b = region
    L = 16 if b - a >= 16 else max(4, b - a)
    out, x = [], start
    while len(out) < n:
        if x >= b or x >= t["nbars"]:
            x -= L
            if x < a:
                x = a
        out.append(x)
        x += 1
    return out


def key_shift_fit(a, b, limit=6):
    """Semitones moving song a to a key that fits song b: the same key, its relative, or a fifth away
    (all harmonic-mixing neighbours), whichever is the smallest move."""
    best = None
    for off in (0, 7, 5):
        target = (b["pc"] + off) % 12
        if a["mode"] != b["mode"]:
            target = (target + 9) % 12 if a["mode"] == "minor" else (target + 3) % 12
        s = ((target - a["pc"] + 6) % 12) - 6
        cost = abs(s) + (0 if off == 0 else 0.6)
        if best is None or cost < best[0]:
            best = (cost, s)
    return best[1] if abs(best[1]) <= limit else 0


def runs(seq):
    """[bar, bar+1, ...] -> [(index_in_seq, first_bar, n_bars)] contiguous runs."""
    out = []
    for i, b in enumerate(seq):
        if out and b == out[-1][1] + out[-1][2]:
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] + 1)
        else:
            out.append((i, b, 1))
    return out


class MashupMix:
    def __init__(self, log=print, progress=None, cancel=None):
        self.log = log
        self._progress = progress
        self._cancel = cancel

    def prog(self, f, msg):
        if self._progress:
            self._progress(f, msg)
        if self._cancel and self._cancel():
            raise Cancelled()

    # ---------------------------------------------------------- plan
    def plan(self, paths, s, tracks=None):
        """Everything but the audio: order, tempo / key moves, and where every song sits in the mix."""
        T = [(tracks or {}).get(p) or analyze_cached(p) for p in paths]
        order = order_tracks(T, PlanSettings(order_mode="auto")) if s.order == "auto" else list(range(len(T)))
        T = [T[i] for i in order]
        n = len(T)
        M, D, G = int(s.mash_bars), int(s.drop_bars), min(int(s.glide_bars), int(s.drop_bars))
        songs = []
        for j, t in enumerate(T):
            h = handover_bar(t, M if j > 0 else min(M, int(s.intro_bars)))
            songs.append(dict(t=t, h=h, region=high_region(t, h)))
        # tempo / key relation to the song before
        for j in range(1, n):
            A, B = songs[j - 1], songs[j]
            k = best_mult(B["t"]["bpm"], A["t"]["bpm"])            # B's beat spans k of A's beats
            B["k"] = k
            B["speed"] = B["t"]["period"] / (k * A["t"]["period"])   # B in the mashup, locked to A
            B["semis"] = key_shift_fit(B["t"], A["t"]) if s.key_match else 0
        for j, S in enumerate(songs):
            t = S["t"]
            nxt = songs[j + 1] if j + 1 < n else None
            bed = int(round(M * nxt["k"])) if nxt else int(s.outro_bars)
            S["bed"] = bed
            a = max(0, S["h"] - int(s.intro_bars)) if j == 0 else S["h"] - M
            S["start"] = a
            S["seq"] = list(range(a, S["h"])) + bar_sequence(t, S["h"], D + bed, S["region"])
            S["solo_i"] = S["h"] - a                     # index in seq where its drop hits
            S["bed_i"] = S["solo_i"] + D                 # index where the next song comes in on top
        # time maps: song j's piece 1 starts at the mix time song j-1's bed starts
        mix_t = 0.0
        for j, S in enumerate(songs):
            t = S["t"]
            if j == 0:
                start_mix = 0.0
            else:
                P = songs[j - 1]
                start_mix = P["bar_mix"][P["bed_i"]]
                # lock to the real bar grids at both ends of the mashup (not just the average tempos)
                span = P["bar_mix"][min(len(P["bar_mix"]) - 1, P["bed_i"] + P["bed"])] - start_mix
                nat = bar_t(t, S["h"]) - bar_t(t, S["start"])
                if span > 0 and nat > 0:
                    S["speed"] = nat / span
            pieces = []
            bar_mix = []
            glide_end = S["h"] + G
            # split runs where the glide ends, so the rest renders on the fast path
            rs = []
            for (i0, b0, nb) in runs(S["seq"]):
                if j > 0 and b0 < glide_end < b0 + nb and i0 < S["bed_i"]:
                    c = glide_end - b0
                    rs += [(i0, b0, c), (i0 + c, glide_end, nb - c)]
                else:
                    rs.append((i0, b0, nb))
            m = start_mix
            for (i0, b0, nb) in rs:
                t0, t1 = bar_t(t, b0), bar_t(t, b0 + nb)
                if j > 0 and b0 < glide_end:
                    sp = S["speed"]
                    pts = [(t0, sp), (bar_t(t, S["h"]), sp), (bar_t(t, glide_end), 1.0)]
                    pts = [p for p in pts if p[0] >= t0 - 1e-6] or [(t0, sp)]
                    if pts[0][0] > t0 + 1e-6:
                        pts.insert(0, (t0, sp))
                else:
                    pts = [(t0, 1.0)]
                tm = TimeMap(t0, m, pts + [(t1 + 1.0, pts[-1][1])], t1 + 1.0)
                for b in range(b0, b0 + nb):
                    bar_mix.append(float(tm.nat_to_mix(bar_t(t, b))))
                m1 = float(tm.nat_to_mix(t1))
                pieces.append(dict(tm=tm, m0=m, m1=m1, b0=b0, nb=nb))
                m = m1
            bar_mix.append(m)
            S["pieces"], S["bar_mix"] = pieces, bar_mix
            S["Z"] = bar_mix[0] if j > 0 else None                     # comes in on top
            S["H"] = bar_mix[S["solo_i"]]                              # its drop
            S["end"] = bar_mix[-1]
            if j > 0:
                g_end = bar_mix[min(len(bar_mix) - 1, S["solo_i"] + G)]
                S["pitch"] = [(S["Z"] - 1.0, float(S["semis"])), (S["H"], float(S["semis"])),
                              (g_end, 0.0), (S["end"] + 5.0, 0.0)] if S["semis"] else None
            else:
                S["pitch"] = None
            mix_t = max(mix_t, S["end"])
        # gains (mix time): top = vocals/music, bed = drums/bass
        for j, S in enumerate(songs):
            nxt = songs[j + 1] if j + 1 < n else None
            bar = 4 * S["t"]["period"]
            if j == 0:
                top = [(0.0, 1.0)]
                bedg = [(0.0, 1.0)]
            else:
                top = [(S["Z"], 0.0), (S["Z"] + bar, 1.0)]
                bedg = [(S["H"] - 0.012, 0.0), (S["H"], 1.0)]
            if nxt:
                Zn, Hn = nxt["Z"], nxt["H"]
                top += [(Zn, 1.0), (Zn + bar, 0.0)]
                bedg += [(Hn - 0.015, 1.0), (Hn, 0.0)]
            else:
                fade_from = S["bar_mix"][S["bed_i"]]
                top += [(fade_from, 1.0), (S["end"], 0.0)]
                bedg += [(fade_from, 1.0), (S["end"], 0.0)]
            S["g_top"], S["g_bed"] = top, bedg
        return dict(songs=songs, duration=mix_t, settings=s)

    # ---------------------------------------------------------- audio
    def render(self, paths, s, out_path, tracks=None):
        if len(paths) < 2:
            raise ValueError("A mashup mix needs at least two songs")
        self.prog(0.0, "Planning the mix")
        P = self.plan(paths, s, tracks)
        songs = P["songs"]
        n = len(songs)
        N = int((P["duration"] + 1.0) * SR)
        from .cleanup import temp_dir
        tmpdir = tempfile.mkdtemp(prefix="mashmix_", dir=temp_dir())
        mm = np.lib.format.open_memmap(os.path.join(tmpdir, "mix.npy"), mode="w+", dtype=np.float32, shape=(N, 2))
        helper = RemixEngine(log=self.log, progress=None, cancel=self._cancel)
        from .renderer import load_stereo
        notes = []
        shift, prev_off = 0.0, None        # groove lock: each song's kick where the one before it really hits
        try:
            for j, S in enumerate(songs):
                f0, f1 = 0.03 + 0.85 * j / n, 0.03 + 0.85 * (j + 1) / n
                t = S["t"]
                self.prog(f0, f"{j + 1}/{n}: {t['title']} - stems")
                x = load_stereo(t["path"])
                g = 10 ** ((-11.0 - loud_db(x)) / 20)
                off = onset_offset(x, t["beat0"], t["period"], 0.0)
                if j > 0:
                    shift += float(np.clip(prev_off - off / S["speed"], -0.03, 0.03))
                prev_off = off + 0.0       # by the time it's the bed it plays at its own speed
                S["shift"] = shift
                st = helper._separate(x, s.stems_engine, ["drums", "bass", "music"], t["path"])
                bed = (st.get("drums", 0) + st.get("bass", 0)) * g
                top_keys = [k for k in st if k not in ("drums", "bass")]
                top = sum(st[k] for k in top_keys) * g
                del x, st
                for name, stem, gpts in (("bed", bed, S["g_bed"]), ("top", top, S["g_top"])):
                    for pi, pc in enumerate(S["pieces"]):
                        pitch = S["pitch"] if S["pitch"] and pc["m0"] < S["pitch"][2][0] else None
                        self._render_piece(mm, stem, pc, gpts, pitch, S["shift"],
                                           lambda fr, nm=name: self.prog(f0 + (f1 - f0) * (0.1 + 0.9 * fr),
                                                                         f"{j + 1}/{n}: {t['title']} - {nm}"),
                                           (pi + (0 if name == "bed" else len(S["pieces"]))) / (2 * len(S["pieces"])))
                del bed, top
                if j > 0:
                    A = songs[j - 1]
                    d = f"{A['t']['title']} × {t['title']}: {t['bpm']:.0f}→{A['t']['bpm']:.0f} BPM"
                    if S["k"] != 1:
                        d += f" ({'half' if S['k'] == 2 else 'double'} time)"
                    if S["semis"]:
                        d += f", {S['semis']:+d} st"
                    if abs(math.log(S["speed"])) > 0.15:
                        d += " ⚠ big tempo jump"
                    notes.append(d)
                    if s.risers:
                        beat = A["t"]["period"]
                        n4 = int(16 * beat * SR)
                        a = int(S["H"] * SR) - n4
                        if a > 0:
                            r = dsp.fx_riser(n4, beat) * 0.38 * 10 ** (-11.0 / 20) / 0.3
                            mm[a:a + n4] += r[: max(0, min(n4, N - a))]
            # master
            self.prog(0.9, "Mastering")
            lvl = self._loud(mm)
            gain = 10 ** ((-10.0 - lvl) / 20)
            lim = Limiter(ceiling_db=-2.0 if out_path.lower().endswith(".mp3") else -1.0)   # MP3 overshoots
            wav = out_path if not out_path.lower().endswith(".mp3") else out_path[:-4] + ".wav"
            end = int((songs[-1]["end"] + 0.5) * SR)
            with sf.SoundFile(wav, "w", SR, 2, subtype="PCM_16" if wav.lower().endswith(".wav") else None) as f:
                skip = lim.latency
                for a in range(0, end, SR * 10):
                    y = lim.process(np.asarray(mm[a:min(end, a + SR * 10)]) * gain)
                    if skip:
                        k = min(skip, len(y))
                        y, skip = y[k:], skip - k
                    f.write(y)
                y = lim.flush()[skip:]
                f.write(y[: max(0, end - f.frames)])
            if out_path.lower().endswith(".mp3"):
                _to_mp3(wav, out_path)
                os.remove(wav)
        finally:
            del mm
            try:
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass
        self._tracklist(songs, out_path)
        self.prog(1.0, "Done")
        segs = []
        for j, S in enumerate(songs):
            c = PALETTE[j % len(PALETTE)]
            nxt = songs[j + 1] if j + 1 < n else None
            segs.append((S["H"] if j else 0.0, nxt["Z"] if nxt else S["end"], S["t"]["title"], c))
            if nxt:
                segs.append((nxt["Z"], nxt["H"], f"{S['t']['title']} × {nxt['t']['title']}", "#9aa4b2"))
        return {"path": out_path, "duration": songs[-1]["end"], "order": [S["t"]["path"] for S in songs],
                "notes": notes, "sections": segs}

    def _render_piece(self, mm, stem, pc, gpts, pitch, shift, prog, frac0, chunk=30.0, xf=0.05):
        from .renderer import _env as env
        m0, m1 = pc["m0"], pc["m1"]
        N = len(mm)
        c = m0
        while c < m1 - 1e-6:
            e = min(m1, c + chunk)
            gs = env(gpts, np.linspace(c, e, 64))
            if gs is not None and gs.max() < 1e-4:
                c = e
                continue
            last = e >= m1 - 1e-6
            e2 = e if last else e + xf
            y = render_track_audio(stem, pc["tm"], c, e2, keylock=True, pitch_pts=pitch)
            ts = c + np.arange(len(y)) / SR
            y = y * env(gpts, ts)[:, None]
            k = int(xf * SR)
            if c > m0 + 1e-6 and len(y) > k:
                y[:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
            if not last and len(y) > k:
                y[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
            a = int(round((c + shift) * SR))
            if a < 0:
                y, a = y[-a:], 0
            b = min(N, a + len(y))
            if b > a:
                mm[a:b] += y[: b - a]
            c = e
            prog(frac0)

    def _loud(self, mm, win=0.4):
        n = int(win * SR)
        rs = []
        for a in range(0, len(mm) - n, n * 4):
            seg = np.asarray(mm[a:a + n]).mean(axis=1)
            rs.append(np.sqrt(np.mean(seg ** 2) + 1e-12))
        if not rs:
            return -120.0
        rs = np.sort(rs)[int(len(rs) * 0.7):]
        return float(20 * np.log10(np.mean(rs) + 1e-12))

    def _tracklist(self, songs, out_path):
        def ts(x):
            x = max(0, int(x))
            return f"{x // 60}:{x % 60:02d}"
        lines = []
        for j, S in enumerate(songs):
            t = S["t"]
            if j:
                lines.append(f"{ts(S['Z'])}  + {t['title']} (vocals / music over {songs[j - 1]['t']['title']})")
            lines.append(f"{ts(S['H'] if j else 0)}  {t['title']}  [{t['bpm']:.0f} BPM, {t['key']}]")
        try:
            with open(os.path.splitext(out_path)[0] + "_tracklist.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass
