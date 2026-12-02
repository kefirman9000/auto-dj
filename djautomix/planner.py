"""
Mix planner: decides track order, tempo (sync / BPM sliding), transition
style per pair, phrase-aligned entry/exit points, EQ automation and FX.
All times are seconds. "native" = position in the original file,
"mix" = position in the finished mix.
"""
import math
import random
from dataclasses import dataclass, field

import numpy as np

from .dsp import TimeMap

STYLES = {
    "blend": "Long Blend",
    "double_drop": "Double Drop",
    "drop_to_drop": "Drop to Drop",
    "build_swap": "Build Swap",
    "bridge": "Breakdown Bridge",
    "echo_out": "Echo Out",
}
STYLE_HELP = {
    "blend": "B's intro rides over A's outro, bass swap on the phrase, B's drop lands as A leaves.",
    "double_drop": "Both builds overlap and both drops hit together; B takes the bass, A fades.",
    "drop_to_drop": "A's last drop ends on the phrase and B's drop slams in immediately (back-to-back drops).",
    "build_swap": "A's build-up plays, but instead of A's drop, B's drop hits.",
    "bridge": "A's drop ends and filters away while B's breakdown/build takes over, then B drops.",
    "echo_out": "A echoes out on the last beat and B starts fresh (works across any tempo).",
}
FX = {
    "none": "None",
    "riser": "Noise Riser",
    "snare_roll": "Snare Roll",
    "stutter": "Stutter Roll",
    "rewind": "Vinyl Rewind",
    "brake": "Tape Stop",
    "gap": "Drop Gap",
    "echo": "Echo Freeze",
}
STYLE_FX = {
    "blend": ["none"],
    "double_drop": ["none", "riser", "snare_roll"],
    "drop_to_drop": ["none", "stutter", "rewind", "brake", "gap", "echo", "riser", "snare_roll"],
    "build_swap": ["none", "riser", "snare_roll", "stutter", "rewind", "brake", "gap"],
    "bridge": ["none", "echo"],
    "echo_out": ["echo"],
}
STYLE_WEIGHT = {"blend": 3.0, "double_drop": 1.3, "drop_to_drop": 1.5, "build_swap": 2.0,
                "bridge": 1.5, "echo_out": 0.6}
BEATMATCH_STYLES = {"blend", "double_drop", "bridge"}
HIGH = ("Drop", "Chorus")


@dataclass
class Settings:
    order_mode: str = "auto"            # "auto" | "keep"
    tempo_mode: str = "follow"          # "follow" | "fixed"
    fixed_bpm: float = 126.0
    slide: bool = True                  # BPM sliding toward the next song
    slide_bars: int = 16                # 0 = across the whole track
    max_stretch: float = 0.08           # max tempo change per track (fraction)
    keylock: bool = True
    transition_bars: str = "auto"       # "auto" | "8" | "16" | "32"
    styles: set = field(default_factory=lambda: set(STYLES))
    fx: set = field(default_factory=lambda: set(FX) - {"none"})
    fx_chance: float = 0.6
    seed: int = 7
    min_play_bars: int = 24
    target_db: float = -14.0
    overrides: dict = field(default_factory=dict)   # {(pathA, pathB): {"style":..,"fx":..}}


# ------------------------------------------------------------ key helpers
def _camelot(c):
    return int(c[:-1]), c[-1]


def shift_camelot(c, semis):
    n, l = _camelot(c)
    n = (n - 1 + 7 * int(round(semis))) % 12 + 1
    return f"{n}{l}"


def key_distance(c1, c2):
    n1, l1 = _camelot(c1)
    n2, l2 = _camelot(c2)
    d = min((n1 - n2) % 12, (n2 - n1) % 12)
    if l1 == l2:
        return d
    return d + 1 if d else 1


def best_mult(native_bpm, ref_bpm):
    return min((0.5, 1.0, 2.0), key=lambda m: abs(math.log(native_bpm * m / ref_bpm)))


# ------------------------------------------------------------ ordering
def order_tracks(tracks, settings):
    n = len(tracks)
    if n <= 2 or settings.order_mode == "keep":
        return list(range(n))

    def cost(a, b):
        A, B = tracks[a], tracks[b]
        m = best_mult(B["bpm"], A["bpm"])
        d_bpm = abs(math.log(B["bpm"] * m / A["bpm"]))
        kd = key_distance(A["camelot"], B["camelot"])
        c = [0, 0.4, 1.6, 3.0][min(kd, 3)]
        c += d_bpm * 60
        c += max(0, A["avg_energy"] - B["avg_energy"] - 0.1) * 2
        return c

    C = np.array([[cost(a, b) if a != b else 1e9 for b in range(n)] for a in range(n)])
    best_path, best_c = None, 1e18
    starts = sorted(range(n), key=lambda i: (tracks[i]["bpm"], tracks[i]["avg_energy"]))[:max(3, n // 2)]
    for s in starts:
        path, used = [s], {s}
        while len(path) < n:
            last = path[-1]
            nxt = min((j for j in range(n) if j not in used), key=lambda j: C[last, j])
            path.append(nxt)
            used.add(nxt)
        # 2-opt refinement
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    newp = path[:i] + path[i:j + 1][::-1] + path[j + 1:]
                    if _pcost(newp, C) < _pcost(path, C) - 1e-9:
                        path, improved = newp, True
        pc = _pcost(path, C) + 0.3 * tracks[path[0]]["avg_energy"]
        if pc < best_c:
            best_c, best_path = pc, path
    return best_path


def _pcost(p, C):
    return sum(C[a, b] for a, b in zip(p[:-1], p[1:]))


# ------------------------------------------------------------ section helpers
def bar_time(tr, bar):
    bt = tr["bar_times"]
    if 0 <= bar < len(bt):
        return bt[bar]
    bp = 4 * tr["period"]
    if bar < 0:
        return bt[0] + bar * bp
    return bt[-1] + (bar - (len(bt) - 1)) * bp


def time_to_bar(tr, t):
    return int(np.floor((t - tr["bar_times"][0]) / (4 * tr["period"]) + 1e-6))


def highs(tr):
    return [s for s in tr["sections"] if s["label"] in HIGH]


def section_before(tr, bar):
    for s in tr["sections"]:
        if s["end_bar"] == bar:
            return s
    return None


def round4(x):
    return int(4 * round(x / 4))


# ------------------------------------------------------------ planning
class Planner:
    def __init__(self, tracks, settings: Settings):
        self.src = tracks
        self.s = settings
        self.rng = random.Random(settings.seed)
        self.fx_count = {}

    def plan(self):
        s = self.s
        order = order_tracks(self.src, s)
        tracks = [self.src[i] for i in order]
        plans, transitions, fx_events = [], [], []

        # first track
        t0 = tracks[0]
        if s.tempo_mode == "fixed":
            m = best_mult(t0["bpm"], s.fixed_bpm)
            spd = s.fixed_bpm / (t0["bpm"] * m)
            if abs(spd - 1) > s.max_stretch:
                spd = 1.0
        else:
            m, spd = 1.0, 1.0
        plans.append(self._new_plan(t0, m, play_from=0.0, mix_start=0.0, speed=spd))

        last_style = None
        for i in range(1, len(tracks)):
            A, B = plans[-1], tracks[i]
            ov = s.overrides.get((A["track"]["path"], B["path"]), {})
            tr, bplan, evs = self._transition(A, B, ov, last_style)
            last_style = tr["style"]
            tr["index"] = i - 1
            transitions.append(tr)
            plans.append(bplan)
            fx_events.extend(evs)

        # last track plays out to the end
        L = plans[-1]
        L["play_to"] = L["track"]["duration"]
        L["env"]["vol"] += [(L["tmap"].nat_to_mix(L["play_to"]) - 3.0, 1.0),
                            (L["tmap"].nat_to_mix(L["play_to"]), 0.0)]
        for p in plans:
            p["mix_end"] = float(p["tmap"].nat_to_mix(p["play_to"]))
            p["gain_db"] = float(np.clip(s.target_db - p["track"]["loudness_db"], -12, 12))
            p["mix_start_play"] = float(p["tmap"].nat_to_mix(p["play_from"]))
        total = max(p["mix_end"] for p in plans)
        for e in fx_events:
            total = max(total, e["mix_end"])
        return {"order": order, "tracks": plans, "transitions": transitions,
                "fx": fx_events, "duration": float(total)}

    # ..................................................................
    def _new_plan(self, tr, mult, play_from, mix_start, speed):
        tm = TimeMap(play_from, mix_start, [(play_from, speed)], tr["duration"] + 5)
        return {"track": tr, "mult": mult, "eff_bpm": tr["bpm"] * mult,
                "play_from": float(play_from), "play_to": tr["duration"],
                "speed_pts": [(play_from, speed)], "in_end": float(play_from),
                "tmap": tm, "env": {"vol": [], "lo": [], "hi": []}, "filters": []}

    def _speed_now(self, P):
        return P["speed_pts"][-1][1]

    def _choose(self, A, B, allowed, ov, last_style):
        s = self.s
        style = ov.get("style", "auto")
        if style == "auto" or style not in allowed:
            cands = [st for st in allowed if st in s.styles] or allowed
            w = [STYLE_WEIGHT[st] * (0.35 if st == last_style else 1.0) for st in cands]
            style = self.rng.choices(cands, weights=w)[0]
        fx = ov.get("fx", "auto")
        options = STYLE_FX[style]
        if fx == "auto" or fx not in options:
            usable = [f for f in options if f != "none" and f in s.fx]
            if style == "echo_out":
                fx = "echo"
            elif usable and self.rng.random() < s.fx_chance:
                w = [1.0 / (1 + 3 * self.fx_count.get(f, 0)) for f in usable]
                fx = self.rng.choices(usable, weights=w)[0]
            else:
                fx = "none"
        self.fx_count[fx] = self.fx_count.get(fx, 0) + 1
        return style, fx

    def _valid_styles(self, A, B, beatmatched):
        a, b = A["track"], B
        entry = time_to_bar(a, A["in_end"])
        need = entry + self.s.min_play_bars
        ah = [h for h in highs(a) if h["start_bar"] >= entry]
        bh = highs(b)
        ok = {"echo_out"}
        if beatmatched:
            ok.add("blend")
        if ah and bh:
            last = ah[-1]
            if last["end_bar"] >= need:
                ok.add("drop_to_drop")
            prev = section_before(a, last["start_bar"])
            if prev and prev["label"] in ("Build", "Breakdown") and last["start_bar"] >= need:
                ok.add("build_swap")
                if beatmatched and key_distance(a["camelot"], b["camelot"]) <= 1 and bh[0]["start_bar"] >= 4:
                    ok.add("double_drop")
            if beatmatched and bh[0]["start_bar"] >= 8 and last["end_bar"] >= need:
                ok.add("bridge")
        return ok

    # ..................................................................
    def _transition(self, A, B, ov, last_style):
        s = self.s
        a = A["track"]
        s_in = self._speed_now(A)
        T_in = A["eff_bpm"] * s_in          # tempo A is currently playing at
        # tempo for the transition
        if s.tempo_mode == "fixed":
            T = s.fixed_bpm if abs(s.fixed_bpm / A["eff_bpm"] - 1) <= s.max_stretch + 1e-9 else T_in
            slide = abs(T - T_in) > 1e-6
        elif s.slide:
            mB = best_mult(B["bpm"], T_in)
            T = B["bpm"] * mB
            lo, hi = A["eff_bpm"] * (1 - s.max_stretch), A["eff_bpm"] * (1 + s.max_stretch)
            T = float(np.clip(T, lo, hi))
            slide = abs(T - T_in) > 1e-6
        else:
            T, slide = T_in, False
        mB = best_mult(B["bpm"], T)
        sB = T / (B["bpm"] * mB)
        beatmatched = abs(sB - 1) <= s.max_stretch + 1e-9
        if not beatmatched:
            # fall back: keep A's tempo, B at native tempo, no beatmatching
            T, slide = T_in, False
            mB = best_mult(B["bpm"], T_in)
            sB = 1.0
            if s.tempo_mode == "fixed":
                sfix = s.fixed_bpm / (B["bpm"] * mB)
                if abs(sfix - 1) <= s.max_stretch:
                    sB = sfix
        valid = self._valid_styles(A, B, beatmatched)
        allowed = [st for st in STYLES if st in valid]
        style, fx = self._choose(A, B, allowed, ov, last_style)

        geo = self._geometry(style, fx, A, B, T)
        a_anchor, b_anchor, pre, post = geo["a_anchor"], geo["b_anchor"], geo["pre"], geo["post"]
        tA = bar_time(a, a_anchor)
        tB = bar_time(B, b_anchor)
        mixbar = 240.0 / T
        s_out = T / A["eff_bpm"] if beatmatched or slide else s_in
        if not beatmatched:
            s_out = s_in
        # A must reach s_out by the start of the overlap / fx region
        region_bars = max(pre, geo.get("fx_bars", 0))
        t_os = tA - region_bars * mixbar * s_out
        pts = [p for p in A["speed_pts"] if p[0] <= A["in_end"] + 1e-9]
        if not pts:
            pts = [(A["play_from"], s_in)]
        if pts[-1][0] < A["in_end"]:
            pts.append((A["in_end"], s_in))
        if abs(s_out - s_in) > 1e-9:
            a_bar_nat = 4 * a["period"] / A["mult"]
            if s.slide_bars > 0:
                r0 = max(A["in_end"], t_os - s.slide_bars * a_bar_nat * 4 / 4)
            else:
                r0 = A["in_end"]
            if t_os - r0 < 2 * a_bar_nat:
                # no room to slide: keep tempo and re-evaluate B at A's tempo
                s_out = s_in
                T = T_in
                sB = T / (B["bpm"] * mB)
                if abs(sB - 1) > s.max_stretch:
                    sB = 1.0
                mixbar = 240.0 / T
            else:
                pts += [(r0, s_in), (t_os, s_out)]
        A["speed_pts"] = pts
        A["tmap"] = A["tmap"].with_points(pts)
        Tm = float(A["tmap"].nat_to_mix(tA))
        beat = mixbar / 4

        # --- B placement
        b_from = max(0.0, tB - pre * mixbar * sB)
        b_mix_start = Tm - (tB - b_from) / sB
        bplan = self._new_plan(B, mB, b_from, b_mix_start, sB)
        bplan["eff_bpm"] = B["bpm"] * mB

        # --- A end
        a_end_nat = tA + post * mixbar * s_out
        A["play_to"] = min(a["duration"], a_end_nat)
        T0 = Tm - pre * mixbar
        T1 = Tm + post * mixbar
        evs = []
        Ae, Be = A["env"], bplan["env"]

        if style == "blend":
            sw = geo["swap"]
            Ts = Tm - sw * mixbar
            Ae["hi"] += [(Ts, 1.0), (Tm, 0.0)]
            Ae["lo"] += [(Ts - beat * 0.25, 1.0), (Ts + beat * 0.25, 0.0)]
            Be["hi"] += [(T0, 0.0), (T0 + (Ts - T0) * 0.5, 0.75), (Ts, 1.0)]
            Be["lo"] += [(Ts - beat * 0.25, 0.0), (Ts + beat * 0.25, 1.0)]
        elif style == "double_drop":
            Ae["lo"] += [(Tm - beat * 0.25, 1.0), (Tm, 0.0)]
            Ae["hi"] += [(Tm, 1.0), (T1, 0.0)]
            Be["hi"] += [(T0, 0.0), (Tm - mixbar, 0.8), (Tm, 1.0)]
            Be["lo"] += [(Tm - 0.02, 0.0), (Tm, 1.0)]
        elif style == "bridge" and fx != "echo":
            A["filters"].append({"kind": "lp", "points": [(Tm, 18000.0), (T1, 220.0)]})
            Ae["vol"] += [(Tm, 1.0), (T1, 0.0)]
            Be["hi"] += [(Tm, 0.25), (Tm + 2 * mixbar, 1.0)]
            Be["lo"] += [(Tm, 0.0), (T1, 1.0)]

        # --- FX
        a_cut_mix = None
        if fx in ("riser", "snare_roll"):
            fb = geo.get("fx_bars", 8)
            R0 = Tm - fb * mixbar
            evs.append({"type": fx, "track": None, "mix_start": R0, "mix_end": Tm, "beat": beat})
            A["filters"].append({"kind": "hp", "points": [(R0, 20.0), (Tm, 1400.0 if fx == "riser" else 700.0)]})
        elif fx == "stutter":
            fb = geo.get("fx_bars", 1)
            R0 = Tm - fb * mixbar
            a_cut_mix = R0
            evs.append({"type": "stutter", "mix_start": R0, "mix_end": Tm, "beat": beat,
                        "src_nat": float(A["tmap"].mix_to_nat(R0))})
        elif fx == "rewind":
            R0 = Tm - 1.5 * beat
            a_cut_mix = R0
            evs.append({"type": "rewind", "mix_start": R0, "mix_end": Tm, "beat": beat,
                        "src_nat": float(A["tmap"].mix_to_nat(R0))})
        elif fx == "brake":
            R0 = Tm - 2 * beat
            a_cut_mix = R0
            evs.append({"type": "brake", "mix_start": R0, "mix_end": Tm, "beat": beat,
                        "src_nat": float(A["tmap"].mix_to_nat(R0))})
        elif fx == "gap":
            a_cut_mix = Tm - beat
        elif fx == "echo":
            a_cut_mix = Tm
            evs.append({"type": "echo", "mix_start": Tm, "mix_end": Tm + 4 * mixbar, "beat": beat,
                        "src_nat": float(A["tmap"].mix_to_nat(Tm - beat)),
                        "src_len": beat})
        if a_cut_mix is not None:
            A["play_to"] = min(A["play_to"], float(A["tmap"].mix_to_nat(a_cut_mix)))
            if style == "bridge":
                Ae["vol"] = [v for v in Ae["vol"] if v[0] <= a_cut_mix]
        for e in evs:
            e["track_idx"] = None  # filled by renderer from 'owner'
            e["owner"] = A["track"]["path"]

        a_mix_end = float(A["tmap"].nat_to_mix(A["play_to"]))
        bplan["in_end"] = float(bplan["tmap"].mix_to_nat(max(a_mix_end, Tm)))

        desc = STYLES[style] + (f" + {FX[fx]}" if fx != "none" else "")
        tr = {"from": a["title"], "to": B["title"], "from_path": a["path"], "to_path": B["path"],
              "style": style, "fx": fx, "label": desc, "beatmatched": beatmatched,
              "tempo": round(T, 2), "slide": bool(slide and abs(s_out - s_in) > 1e-9),
              "mix_anchor": Tm, "mix_start": min(T0, Tm - geo.get("fx_bars", 0) * mixbar),
              "mix_end": max(T1, a_mix_end, Tm), "a_bar": a_anchor, "b_bar": b_anchor,
              "allowed_styles": allowed, "allowed_fx": STYLE_FX[style]}
        return tr, bplan, evs

    # ..................................................................
    def _geometry(self, style, fx, A, B, T):
        """Return anchor bars (A bar == B bar in the mix), pre (bars B plays
        before the anchor), post (bars A plays after the anchor)."""
        s = self.s
        a = A["track"]
        entry = time_to_bar(a, A["in_end"])
        need = entry + s.min_play_bars
        ah = [h for h in highs(a) if h["start_bar"] >= entry]
        bh = highs(B)
        g = {"pre": 0, "post": 0}

        if style == "blend":
            if s.transition_bars == "auto":
                L = int(np.clip(round4(B["intro_bars"]) if B["intro_bars"] >= 4 else 16, 8, 32))
            else:
                L = int(s.transition_bars)
            b_anchor = B["intro_bars"] if B["intro_bars"] >= 8 else max(B["intro_bars"], min(L, 16))
            pre = min(L, b_anchor)
            a_anchor = min(a["outro_start_bar"] + pre, a["nbars"])
            if a_anchor - pre < need:
                a_anchor = a["nbars"]
            pre = max(4, min(pre, a_anchor - entry - 4))
            b_anchor = max(b_anchor, pre)
            swap = max(2, round4(pre / 2)) if pre >= 8 else max(1, pre // 2)
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, pre=pre, swap=swap)
        elif style == "double_drop":
            last = ah[-1]
            a_anchor = last["start_bar"]
            b_anchor = bh[0]["start_bar"]
            prevA = section_before(a, a_anchor)
            pre = min(prevA["end_bar"] - prevA["start_bar"] if prevA else 8, b_anchor, 16)
            pre = max(4, round4(pre))
            post = min(last["end_bar"] - last["start_bar"], 16)
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, pre=pre, post=max(4, post))
            if fx in ("riser", "snare_roll"):
                g["fx_bars"] = min(8, pre)
        elif style == "drop_to_drop":
            a_anchor = ah[-1]["end_bar"]
            b_anchor = bh[0]["start_bar"]
            g.update(a_anchor=a_anchor, b_anchor=b_anchor)
        elif style == "build_swap":
            last = ah[-1]
            a_anchor = last["start_bar"]
            b_anchor = bh[0]["start_bar"]
            prevA = section_before(a, a_anchor)
            g.update(a_anchor=a_anchor, b_anchor=b_anchor)
            g["build_bars"] = prevA["end_bar"] - prevA["start_bar"] if prevA else 8
        elif style == "bridge":
            a_anchor = ah[-1]["end_bar"]
            fd = bh[0]["start_bar"]
            prevB = section_before(B, fd)
            bstart = prevB["start_bar"] if prevB else max(0, fd - 8)
            b_anchor = max(0, min(bstart, fd - 8))
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, post=0 if fx == "echo" else 4)
        else:  # echo_out
            entry_ok = a["outro_start_bar"] - entry >= s.min_play_bars
            a_anchor = a["outro_start_bar"] if entry_ok else a["nbars"]
            g.update(a_anchor=a_anchor, b_anchor=0)

        if fx in ("riser", "snare_roll") and "fx_bars" not in g:
            g["fx_bars"] = int(min(8, g.get("build_bars", 8)))
        if fx == "stutter":
            g["fx_bars"] = 2 if T >= 150 else 1
        # never let the fx region reach back before A's entry
        if "fx_bars" in g:
            g["fx_bars"] = max(1, min(g["fx_bars"], g["a_anchor"] - entry - 1))
        return g


def build_plan(tracks, settings):
    return Planner(tracks, settings).plan()
