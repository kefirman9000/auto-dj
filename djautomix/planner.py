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
    "stem_swap": "Stem Swap",
    "build_blend": "Build Blend",
    "fade": "Simple Fade",
}
STYLE_HELP = {
    "blend": "B's intro rides over A's outro, bass swap on the phrase, B's drop lands as A leaves.",
    "double_drop": "Both builds overlap and both drops hit together; B takes the bass, A fades.",
    "drop_to_drop": "A's last drop ends on the phrase and B's drop slams in immediately (back-to-back drops).",
    "build_swap": "A's build-up plays, but instead of A's drop, B's drop hits.",
    "bridge": "A's drop ends and filters away while B's breakdown/build takes over, then B drops.",
    "echo_out": "A echoes out on the last beat while B's intro rises underneath (works across any tempo).",
    "stem_swap": "Long phrase-by-phrase stem handover: B's drums, then bass, then vocals/music replace A's (needs stems).",
    "build_blend": "After A's drop, B's intro/build blends over A's breakdown/build while A slowly fades; B's drop lands where A's next drop would be.",
    "fade": "Plain crossfade: A fades out while B fades in. No EQ tricks or effects; works across any tempo.",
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
    "echo_out": ["echo", "none"],
    "stem_swap": ["none"],
    "build_blend": ["none", "riser", "snare_roll"],
    "fade": ["none"],
}
KEY_MODES = {
    "off": "Off",
    "shift": "Shift next song to a compatible key",
    "glide_back": "Shift next song, then glide back to its real key",
    "slide": "Slide current song into the next song's key",
}
FEELS = {"classic": "Classic (just fades, no effects)", "smooth": "Smooth (long blends)", "mixed": "Mixed", "energetic": "Energetic (cuts & drops)"}
CLASSIC_STYLES = {"blend", "build_blend", "fade"}
FEEL_WEIGHTS = {
    "classic": {"build_blend": 4.0, "blend": 4.0, "fade": 1.0},
    "smooth": {"fade": 0.1, "build_blend": 4.0, "blend": 4.0, "stem_swap": 4.0, "double_drop": 1.2, "bridge": 1.5,
               "build_swap": 0.35, "drop_to_drop": 0.25, "echo_out": 0.15},
    "mixed": {"fade": 0.3, "build_blend": 3.0, "blend": 3.0, "stem_swap": 2.5, "double_drop": 1.3, "bridge": 1.5,
              "build_swap": 2.0, "drop_to_drop": 1.5, "echo_out": 0.6},
    "energetic": {"fade": 0.2, "build_blend": 1.5, "blend": 1.0, "stem_swap": 1.2, "double_drop": 2.0, "bridge": 1.2,
                  "build_swap": 3.0, "drop_to_drop": 3.0, "echo_out": 1.0},
}
STYLE_WEIGHT = FEEL_WEIGHTS["mixed"]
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
    transition_bars: str = "auto"       # "auto" | "16" | "32" | "64"
    transition_feel: str = "smooth"     # "smooth" | "mixed" | "energetic"
    stems: str = "dsp"                  # "off" | "dsp" | "demucs"
    key_mode: str = "shift"             # "off" | "shift" | "glide_back" | "slide"
    max_key_shift: int = 2              # semitones
    drops_per_song: str = "one"         # "one": play one drop per song, then mix out | "all"
    max_drop_bars: int = 64             # in one-drop mode, how much of the drop to play (0 = whole drop)
    pre_roll_bars: int = 8              # incoming build under the outgoing track on cut styles
    styles: set = field(default_factory=lambda: set(STYLES))
    fx: set = field(default_factory=lambda: set(FX) - {"none"})
    fx_chance: float = 0.3
    effects: bool = True                # master switch for build-up / drop FX
    seed: int = 7
    min_play_bars: int = 24
    target_db: float = -14.0
    level_match: bool = True            # match perceived loudness (LUFS) of what's actually played
    overrides: dict = field(default_factory=dict)   # {(pathA, pathB): {"style":..,"fx":..}}
    track_overrides: dict = field(default_factory=dict)  # {path: {"fade_in_bars", "fade_out_bars", "end_bar"}}
    # live insert: {path: {"nat": t, "pts": [...]}} keeps a playing song's tempo curve as it
    # already sounded up to native time t; any new tempo change glides from there
    locks: dict = field(default_factory=dict)
    # after each blend, glide the new song back to its own tempo and key (it's only
    # stretched / transposed while the two songs overlap)
    settle_native: bool = True
    settle_bars: int = 16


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


def curve(t0, t1, v0, v1, shape="in", n=16):
    """Envelope keypoints from v0 to v1. 'in' = equal-power fade in shape,
    'out' = equal-power fade out, 'exp' = exponential (filters), 'lin'."""
    if t1 <= t0:
        return [(t0, v1)]
    u = np.linspace(0, 1, n)
    if shape == "in":
        k = np.sin(u * np.pi / 2)
    elif shape == "out":
        k = 1 - np.cos(u * np.pi / 2)
    else:
        k = u
    if shape == "exp" and v0 > 0 and v1 > 0:
        vals = v0 * (v1 / v0) ** u
    else:
        vals = v0 + (v1 - v0) * k
    return [(float(t0 + (t1 - t0) * a), float(v)) for a, v in zip(u, vals)]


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
        start_bar = 0
        if s.drops_per_song == "one" and t0.get("first_drop_bar"):
            start_bar = max(0, t0["first_drop_bar"] - 16)     # start just before the first drop
        start_t = max(0.0, bar_time(t0, start_bar)) if start_bar else 0.0
        plans.append(self._new_plan(t0, m, play_from=start_t, mix_start=0.0, speed=spd))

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
        fade_s = 3.0
        if s.drops_per_song == "one":
            _ds, de = self._drop_exit(L)
            lt = L["track"]
            end_bar = min(lt["nbars"], de + 8)
            L["play_to"] = min(lt["duration"], bar_time(lt, end_bar))
            fade_s = 8 * 4 * lt["period"] / L["mult"] / max(1e-6, L["speed_pts"][-1][1])
        Lend = L["tmap"].nat_to_mix(L["play_to"])
        L["env"]["vol"] += curve(Lend - fade_s, Lend, 1.0, 0.0, "out")
        self._apply_user_fades(plans)
        aux = [ax for p in plans for ax in p.get("aux", [])]
        for p in plans + aux:
            p["mix_end"] = float(p["tmap"].nat_to_mix(p["play_to"]))
            p["gain_db"] = self._level_gain(p)
            p["mix_start_play"] = float(p["tmap"].nat_to_mix(p["play_from"]))
        for ax in aux:
            ax["gain_db"] = next((q["gain_db"] for q in plans if q["track"]["path"] == ax["track"]["path"]), 0.0)
        total = max(p["mix_end"] for p in plans)
        for e in fx_events:
            total = max(total, e["mix_end"])
        return {"order": order, "tracks": plans, "transitions": transitions,
                "fx": fx_events, "duration": float(total), "stems": s.stems, "aux": aux}

    # ..................................................................
    def _new_plan(self, tr, mult, play_from, mix_start, speed):
        tm = TimeMap(play_from, mix_start, [(play_from, speed)], tr["duration"] + 5)
        return {"track": tr, "mult": mult, "eff_bpm": tr["bpm"] * mult,
                "play_from": float(play_from), "play_to": tr["duration"],
                "speed_pts": [(play_from, speed)], "in_end": float(play_from),
                "tmap": tm, "env": {"vol": [], "lo": [], "hi": [], "drums": [], "bass": [], "vocals": [], "music": []},
                "filters": [], "pitch_pts": []}

    @staticmethod
    def semis_at(P, t):
        pp = P.get("pitch_pts") or []
        if not pp:
            return 0.0
        pp = sorted(pp)
        return float(np.interp(t, [p[0] for p in pp], [p[1] for p in pp]))

    def _best_shift(self, cam, target_cam):
        """Smallest transpose (semitones) that makes `cam` harmonically compatible with target."""
        m = self.s.max_key_shift
        base = key_distance(cam, target_cam)
        best = (base, 0)
        for sh in range(-m, m + 1):
            d = key_distance(shift_camelot(cam, sh), target_cam)
            score = d + 0.3 * abs(sh)
            if score < best[0] + 0.3 * abs(best[1]) - 1e-9 and d <= 1:
                best = (d, sh)
        return best[1] if base >= 2 else 0

    def _speed_now(self, P):
        return P["speed_pts"][-1][1]

    def _choose(self, A, B, allowed, ov, last_style):
        s = self.s
        style = ov.get("style", "auto")
        if style == "auto" or style not in allowed:
            fw = FEEL_WEIGHTS.get(s.transition_feel, STYLE_WEIGHT)
            cands = [st for st in allowed if st in s.styles and fw.get(st, 0) > 0] or \
                    [st for st in allowed if fw.get(st, 0) > 0] or allowed
            w = [fw.get(st, 0.1) * (0.35 if st == last_style else 1.0) for st in cands]
            style = self.rng.choices(cands, weights=w)[0]
        fx = ov.get("fx", "auto")
        options = STYLE_FX[style]
        if fx == "auto" or fx not in options:
            fx_on = s.effects and s.transition_feel != "classic"
            usable = [f for f in options if f != "none" and f in s.fx] if fx_on else []
            if style == "echo_out" and fx_on:
                fx = "echo"
            elif usable and self.rng.random() < s.fx_chance:
                w = [1.0 / (1 + 3 * self.fx_count.get(f, 0)) for f in usable]
                fx = self.rng.choices(usable, weights=w)[0]
            else:
                fx = "none"
        self.fx_count[fx] = self.fx_count.get(fx, 0) + 1
        return style, fx

    def _apply_user_fades(self, plans):
        """Fades / end trims the user drew on the timeline (DAW-style handles)."""
        for P in plans:
            tr = P["track"]
            spd = max(1e-6, P["speed_pts"][-1][1])
            P["bar_mix_s"] = 4 * tr["period"] / spd
            P["auto_play_to"] = P["play_to"]
            P["auto_mix_end"] = float(P["tmap"].nat_to_mix(P["play_to"]))
            P["user_fade"] = {}
            o = self.s.track_overrides.get(tr["path"])
            if not o:
                continue
            if o.get("end_bar") is not None:
                end_t = bar_time(tr, int(o["end_bar"]))
                lo = P["play_from"] + 4 * tr["period"] * 2
                P["play_to"] = float(min(P["play_to"], max(lo, end_t)))
            m0 = float(P["tmap"].nat_to_mix(P["play_from"]))
            m1 = float(P["tmap"].nat_to_mix(P["play_to"]))
            fi = float(o.get("fade_in_bars") or 0) * P["bar_mix_s"]
            fo = float(o.get("fade_out_bars") or 0) * P["bar_mix_s"]
            fi = min(fi, 0.9 * (m1 - m0))
            fo = min(fo, 0.9 * (m1 - m0) - fi)
            pts = []
            if fi > 0.05:
                pts += curve(m0, m0 + fi, 0.0, 1.0, "in")
            if fo > 0.05:
                pts += curve(m1 - fo, m1, 1.0, 0.0, "out")
            if pts:
                P["env"].setdefault("fade", [])
                P["env"]["fade"] = sorted(pts)
            P["user_fade"] = {"fade_in_s": fi, "fade_out_s": fo, "trimmed": o.get("end_bar") is not None}

    TARGET_LUFS = -11.0

    def _level_gain(self, P):
        """Gain so the part of this song that's actually heard sits at the same
        perceived loudness as every other song (K-weighted, loudest half of the
        played bars). Falls back to plain RMS for old analyses."""
        tr = P["track"]
        if not self.s.level_match:
            return 0.0
        lufs = tr.get("bar_lufs")
        if not lufs:
            return float(np.clip(self.s.target_db - tr["loudness_db"], -12, 12))
        bt = tr["bar_times"]
        b0 = max(0, time_to_bar(tr, P["play_from"]))
        b1 = min(len(lufs), max(b0 + 1, time_to_bar(tr, P["play_to"])))
        vals = np.array(lufs[b0:b1] or lufs)
        top = np.sort(vals)[len(vals) // 2:]                   # the louder half (the drop)
        loud = 10 * np.log10(np.mean(10 ** (top / 10)) + 1e-12)
        return float(np.clip(self.TARGET_LUFS - loud, -12, 12))

    @staticmethod
    def _rel_db(tr, nat_t, bars=4):
        """Loudness of `bars` bars from native time nat_t, relative to the song's
        loud part (its drop), in dB. None for analyses without per-bar loudness."""
        lufs = tr.get("bar_lufs")
        if not lufs:
            return None
        v = np.array(lufs, float)
        ref = 10 * np.log10(np.mean(10 ** (np.sort(v)[len(v) // 2:] / 10)) + 1e-12)
        b = int(np.clip(time_to_bar(tr, nat_t), 0, len(v) - 1))
        seg = v[b:b + bars]
        return float(10 * np.log10(np.mean(10 ** (seg / 10)) + 1e-12) - ref)

    def _entry_level(self, A, B, T0, b_nat0):
        """How loud the incoming song should already be when it comes in on the
        phrase: sit ~8 dB under what A is doing right then. A sparse intro over a
        full drop can come in fairly high; a busy intro over a quiet breakdown
        starts low. Then it rides up from there (never a quick fade from silence)."""
        a_rel = self._rel_db(A["track"], float(A["tmap"].mix_to_nat(T0)))
        b_rel = self._rel_db(B, b_nat0)
        if a_rel is None or b_rel is None:
            return 0.35
        return float(np.clip(10 ** ((a_rel - 8.0 - b_rel) / 20), 0.12, 0.75))

    @staticmethod
    def _rise(t0, t1, g, top, beat):
        """Come in at level g on the phrase (one-beat lift so it doesn't click), then ride up to `top` by t1."""
        ta = t0 + min(beat, max(0.0, (t1 - t0) * 0.25))
        g = min(g, top)
        return [(t0, 0.0)] + curve(ta, max(ta, t1), g, top, "in")

    def _drop_exit(self, A):
        """One-drop mode: the drop this song is playing now, and the bar where we
        leave it (drop end, capped to max_drop_bars from the drop start)."""
        a = A["track"]
        entry = time_to_bar(a, A["in_end"])
        hs = [h for h in highs(a) if h["end_bar"] > entry + 2]
        if hs:
            h = hs[0]
            ds, de = max(h["start_bar"], entry), h["end_bar"]
            cap = self.s.max_drop_bars
            if cap:
                de = min(de, h["start_bar"] + cap)
        else:
            ds, de = entry, entry + 32
        de = int(min(a["nbars"], max(de, ds + 8, entry + 16)))   # at least 16 bars on its own
        return ds, de

    def _next_drop(self, A):
        """The next *real* drop after the one currently playing: it must come
        after a breakdown/build of 8+ bars, and the song must have played for
        a while (~75 s or 32 bars, whichever is longer) before we leave it."""
        a = A["track"]
        entry = time_to_bar(a, A["in_end"])
        bar_s = 4 * a["period"] / A["mult"] / max(1e-6, A["speed_pts"][-1][1])
        min_bars = max(32, int(75.0 / bar_s))
        hs = [h for h in highs(a) if h["end_bar"] > entry + 4]
        for prev, h in zip(hs, hs[1:]):
            if h["start_bar"] - prev["end_bar"] >= 8 and h["start_bar"] - entry >= min_bars:
                return h
        return None

    def _valid_styles(self, A, B, beatmatched):
        a, b = A["track"], B
        entry = time_to_bar(a, A["in_end"])
        need = entry + self.s.min_play_bars
        ah = [h for h in highs(a) if h["start_bar"] >= entry]
        bh = highs(b)
        classic = self.s.transition_feel == "classic"
        ok = {"fade"} if classic else {"echo_out", "fade"}
        if self.s.drops_per_song == "one":
            # one drop per song: leave right after this song's drop
            if beatmatched and bh and bh[0]["start_bar"] >= 4:
                return {"build_blend"}
            if beatmatched:
                return {"blend"}            # B has no run-up: long blend over A's post-drop
            return ok
        nd = self._next_drop(A)
        if beatmatched and nd is not None and bh and bh[0]["start_bar"] >= 8:
            ok.add("build_blend")
        if classic:
            if beatmatched:
                ok.add("blend")
            return ok
        if beatmatched:
            ok.add("blend")
            if self.s.stems != "off":
                ok.add("stem_swap")
        if ah and bh:
            last = ah[-1]
            runway = bh[0]["start_bar"] >= 4   # B has a build/intro to fade in before its drop
            if last["end_bar"] >= need and runway:
                ok.add("drop_to_drop")
            prev = section_before(a, last["start_bar"])
            if prev and prev["label"] in ("Build", "Breakdown") and last["start_bar"] >= need and runway:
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
        lock = s.locks.get(a["path"])
        floor = A["in_end"]
        if lock:
            # this song is already playing: keep what's been heard, change tempo only after it
            floor = max(A["in_end"], float(lock["nat"]))
            lp = sorted(lock["pts"])
            s_lock = float(np.interp(floor, [p[0] for p in lp], [p[1] for p in lp]))
            A["speed_pts"] = [p for p in lp if p[0] < floor - 1e-9] + [(floor, s_lock)]
        settle = A.get("settle")                 # (native start, native end) of A's glide back to native tempo
        if settle and settle[1] <= floor + 1e-9:
            settle = None                        # already done
        s_cur = float(np.interp(floor, [p[0] for p in sorted(A["speed_pts"])], [p[1] for p in sorted(A["speed_pts"])]))
        s_in = 1.0 if settle else self._speed_now(A)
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

        A["_beatmatched"] = beatmatched
        geo = self._geometry(style, fx, A, B, T)
        if geo.get("roll") and beatmatched and not geo["pre"]:
            geo["pre"] = int(geo["roll"])
        if ov.get("a_bar") is not None:
            geo = self._apply_position(geo, int(ov["a_bar"]), A, B)
            if ov.get("live"):
                geo["user_placed"] = False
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
        pts = [p for p in A["speed_pts"] if p[0] <= floor + 1e-9]
        if not pts:
            pts = [(A["play_from"], s_cur)]
        if pts[-1][0] < floor:
            pts.append((floor, s_cur))
        base_end = floor
        if settle:
            a_bar_nat0 = 4 * a["period"] / A["mult"]
            if t_os - settle[1] >= (2 * a_bar_nat0 if abs(s_out - s_in) > 1e-9 else 0):
                pts.append((settle[1], 1.0))     # back at its own tempo before the next slide
                base_end = settle[1]
            elif t_os - floor >= 2 * a_bar_nat0:
                pts.append((t_os, s_out))        # no room: one glide straight to the next tempo
                settle, s_in, base_end = None, s_out, t_os
            else:
                s_in = s_cur
                settle = None
        if abs(s_out - s_in) > 1e-9:
            a_bar_nat = 4 * a["period"] / A["mult"]
            if s.slide_bars > 0:
                r0 = max(base_end, t_os - s.slide_bars * a_bar_nat * 4 / 4)
            else:
                r0 = base_end
            if lock:
                # glide over at least 8 bars from where the song is now, never jump
                r0 = min(r0, max(floor, t_os - 8 * a_bar_nat))
            if t_os - r0 < 2 * a_bar_nat and settle:
                # no room after the settle glide: glide straight from where A is to the target
                pts = [p for p in pts if p[0] <= floor + 1e-9] + [(t_os, s_out)]
            elif t_os - r0 < 2 * a_bar_nat:
                # no room to slide: keep tempo and re-evaluate B at A's tempo
                s_out = s_in
                T = A["eff_bpm"] * s_in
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
        loop = geo.get("loop")
        if loop:
            b_from = bar_time(B, 0)
        else:
            b_from = max(0.0, tB - pre * mixbar * sB)
        b_mix_start = Tm - (tB - b_from) / sB
        bplan = self._new_plan(B, mB, b_from, b_mix_start, sB)
        bplan["eff_bpm"] = B["bpm"] * mB
        bplan["aux"] = []
        if loop:
            lb, reps = loop
            l0, l1 = bar_time(B, 0), bar_time(B, lb)
            ldur = (l1 - l0) / sB
            for j in range(reps):
                ms = b_mix_start - (reps - j) * ldur
                ax = self._new_plan(B, mB, l0, ms, sB)
                ax["play_to"] = l1
                ax["env"] = bplan["env"]          # same mix-time automation as B
                ax["filters"] = bplan["filters"]
                ax["is_loop"] = True
                bplan["aux"].append(ax)

        # --- A end
        a_end_nat = tA + post * mixbar * s_out
        A["play_to"] = min(a["duration"], a_end_nat)
        T0 = Tm - pre * mixbar
        T1 = Tm + post * mixbar
        evs = []
        Ae, Be = A["env"], bplan["env"]

        stems = s.stems != "off"
        g = self._entry_level(A, B, T0, bar_time(B, 0) if loop else b_from)
        rise = lambda t0, t1, top: self._rise(t0, t1, g * top, top, beat)
        if style in ("blend", "build_blend"):
            # DJ-style blend (not a crossfade): B's channel comes up on the phrase
            # with its bass cut, both tracks ride together, bass swap on the
            # phrase, and A only leaves over the last stretch.
            Ts = Tm - geo["swap"] * mixbar
            up = T0 + min(2 * mixbar, 0.25 * (Ts - T0))        # A starts making room
            ride_end = T0 + max(2 * mixbar, 0.6 * (Ts - T0))   # B rides up from its entry level until here
            ride_end = min(ride_end, Ts - beat)
            a_out = Ts + 0.5 * (Tm - Ts)                       # A holds, then leaves
            ride = 0.85                                        # both up: trim a little so it doesn't get louder
            if stems:
                Be["music"] += rise(T0, ride_end, ride) + [(Ts, ride), (Ts + beat, 1.0)]
                Be["drums"] += rise(T0, ride_end, 0.6) + [(Ts - beat * 0.5, 0.6), (Ts + beat * 0.5, 1.0)]
                Be["bass"] += [(Ts - beat * 0.5, 0.0), (Ts + beat * 0.5, 1.0)]
                Be["vocals"] += [(Ts, 0.0)] + curve(Ts, a_out + beat * 2, 0.0, 1.0, "in")[1:]
                Ae["drums"] += [(Ts - beat * 0.5, 1.0), (Ts + beat * 0.5, 0.0)]
                Ae["bass"] += [(Ts - beat * 0.5, 1.0), (Ts + beat * 0.5, 0.0)]
                Ae["vocals"] += curve(Ts - 2 * mixbar, Ts, 1.0, 0.0, "out")
                Ae["music"] += [(up, 1.0), (up + mixbar, ride), (a_out, ride)] + curve(a_out, Tm, ride, 0.0, "out")[1:]
            else:
                Be["hi"] += rise(T0, ride_end, ride) + [(Ts, ride), (Ts + beat, 1.0)]
                Be["lo"] += [(Ts - beat * 0.5, 0.0), (Ts + beat * 0.5, 1.0)]
                Ae["lo"] += [(Ts - beat * 0.5, 1.0), (Ts + beat * 0.5, 0.0)]
                Ae["hi"] += [(up, 1.0), (up + mixbar, ride), (a_out, ride)] + curve(a_out, Tm, ride, 0.0, "out")[1:]
        elif style == "fade":
            Ae["vol"] += curve(Tm, T1, 1.0, 0.0, "out")
            Be["vol"] += rise(Tm, Tm + (T1 - Tm) * 0.7, 1.0)
        elif style == "stem_swap":
            # phrase-by-phrase handover: drums -> bass -> vocals -> music
            q = max(1, (pre // 4) // 4 * 4) if pre >= 16 else max(1, pre // 4)
            S1, S2, S3 = T0 + q * mixbar, T0 + 2 * q * mixbar, T0 + 3 * q * mixbar
            Be["music"] += rise(T0, S3, 1.0)
            Be["drums"] += rise(T0, S1, 0.35) + [(S1 + beat * 0.5, 1.0)]
            Ae["drums"] += [(S1 - beat * 0.5, 1.0), (S1 + beat * 0.5, 0.0)]
            Be["bass"] += [(S2 - beat * 0.5, 0.0), (S2 + beat * 0.5, 1.0)]
            Ae["bass"] += [(S2 - beat * 0.5, 1.0), (S2 + beat * 0.5, 0.0)]
            Ae["vocals"] += curve(S2, S3, 1.0, 0.0, "out")
            Be["vocals"] += [(S3, 0.0)] + curve(S3, Tm, 0.0, 1.0, "in")[1:]
            Ae["music"] += curve(S3, Tm, 1.0, 0.0, "out")
        elif style == "double_drop":
            if stems:
                Be["drums"] += rise(T0, Tm, 0.5) + [(Tm, 1.0)]
                Be["bass"] += [(Tm - 0.03, 0.0), (Tm, 1.0)]
                Be["music"] += rise(T0, Tm, 1.0)
                Be["vocals"] += [(Tm, 0.0)] + curve(Tm, T1, 0.0, 1.0, "in")[1:]
                Ae["drums"] += [(Tm - 0.03, 1.0), (Tm, 0.0)]
                Ae["bass"] += [(Tm - 0.03, 1.0), (Tm, 0.0)]
                Ae["vocals"] += [(Tm - beat, 1.0), (Tm, 0.0)]
                Ae["music"] += curve(Tm, T1, 1.0, 0.0, "out")
            else:
                Ae["lo"] += [(Tm - beat * 0.25, 1.0), (Tm, 0.0)]
                Ae["hi"] += curve(Tm, T1, 1.0, 0.0, "out")
                Be["hi"] += rise(T0, Tm, 1.0)
                Be["lo"] += [(Tm - 0.02, 0.0), (Tm, 1.0)]
        elif style == "bridge" and fx != "echo":
            A["filters"].append({"kind": "lp", "points": curve(Tm, T1, 18000.0, 250.0, "exp")})
            Ae["vol"] += curve(Tm, T1, 1.0, 0.0, "out")
            Be["hi"] += curve(Tm, Tm + 4 * mixbar, max(0.2, g), 1.0, "in")
            Be["lo"] += curve(Tm, T1, 0.0, 1.0, "in")
        elif style in ("drop_to_drop", "build_swap", "echo_out") and pre > 0:
            # pre-roll: B's build/intro rises underneath, high-passed, then B lands on the anchor
            Be["vol"] += rise(T0, Tm, 0.85) + [(Tm, 1.0)]
            Be["lo"] += [(Tm - 0.03, 0.0), (Tm, 1.0)]
            bplan["filters"].append({"kind": "hp", "points": curve(T0, Tm - 0.05, 2500.0, 120.0, "exp") + [(Tm, 20.0)]})
            Ae["vol"] += curve(Tm - min(pre, 4) * mixbar, Tm, 1.0, 0.75, "lin")
            if fx == "gap":
                Be["vol"] += [(Tm - beat - 0.02, 0.85), (Tm - beat, 0.0), (Tm - 0.01, 0.0)]
                Be["vol"].sort()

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
        key_note = ""
        if s.key_mode != "off" and s.keylock:
            a_semis = self.semis_at(A, Tm)
            a_key = shift_camelot(a["camelot"], a_semis)
            b_start_mix = min([b_mix_start] + [ax["mix_start"] for ax in bplan.get("aux", []) if "mix_start" in ax]
                              + [float(ax["tmap"].mix_start) for ax in bplan.get("aux", [])])
            mode = "glide_back" if (s.key_mode == "shift" and s.settle_native) else s.key_mode
            if mode == "slide":
                tgt = self._best_shift(a["camelot"], B["camelot"])
                if tgt != round(a_semis):
                    g0 = max(float(A["tmap"].nat_to_mix(A["in_end"])), T0 - 16 * mixbar)
                    A["pitch_pts"] += [(g0, a_semis), (max(g0 + mixbar, T0), float(tgt))]
                    key_note = f"A slides {tgt - a_semis:+.0f} st into {B['camelot']}"
            else:
                sh = self._best_shift(B["camelot"], a_key)
                if sh:
                    bplan["pitch_pts"] = [(b_start_mix - 1.0, float(sh))]
                    newk = shift_camelot(B["camelot"], sh)
                    key_note = f"B {sh:+d} st ({B['camelot']}→{newk})"
                    if mode == "glide_back":
                        ge = max(a_mix_end, Tm, T1)
                        bplan["pitch_pts"] += [(ge, float(sh)), (ge + 16 * mixbar, 0.0)]
                        key_note += ", glides back"
            for ax in bplan.get("aux", []):
                ax["pitch_pts"] = bplan["pitch_pts"]
        bplan["in_end"] = float(bplan["tmap"].mix_to_nat(max(a_mix_end, Tm)))
        if s.settle_native and s.tempo_mode != "fixed" and abs(sB - 1) > 1e-4:
            # B only needs A's tempo while they overlap: glide back to its own tempo after
            r0 = bplan["in_end"]
            r1 = r0 + s.settle_bars * 4 * B["period"]
            bplan["settle"] = (r0, r1)
            bplan["speed_pts"] = [(b_from, sB), (r0, sB), (r1, 1.0)]
            bplan["tmap"] = bplan["tmap"].with_points(bplan["speed_pts"])

        desc = STYLES[style] + (f" + {FX[fx]}" if fx != "none" else "")
        tr = {"from": a["title"], "to": B["title"], "from_path": a["path"], "to_path": B["path"],
              "style": style, "fx": fx, "label": desc, "beatmatched": beatmatched,
              "tempo": round(T, 2), "slide": bool(slide and abs(s_out - s_in) > 1e-9),
              "mix_anchor": Tm, "mix_start": min(T0, Tm - geo.get("fx_bars", 0) * mixbar),
              "mix_end": max(T1, a_mix_end, Tm), "a_bar": a_anchor, "b_bar": b_anchor,
              "loop": loop, "key_note": key_note, "user_placed": bool(geo.get("user_placed")),
              "live_placed": bool(ov.get("live")), "entry_level": round(g, 2),
              "b_anchor_label": next((sec["label"] for sec in B["sections"] if sec["start_bar"] == b_anchor), "bar"),
              "allowed_styles": allowed, "allowed_fx": STYLE_FX[style]}
        return tr, bplan, evs

    # ..................................................................
    def _apply_position(self, g, a_bar, A, B):
        """User dragged the next song: B's anchor (usually its drop) lands on A's bar a_bar."""
        a = A["track"]
        entry = time_to_bar(a, A["in_end"])
        g = dict(g)
        a_bar = int(np.clip(a_bar, entry + 4, a["nbars"]))
        g["a_anchor"] = a_bar
        room = max(0, a_bar - entry - 4)
        if g.get("pre", 0) > room:
            g["pre"] = room
            loop = g.get("loop")
            if loop:
                lb, reps = loop
                reps = max(0, (room - g["b_anchor"]) // lb)
                g["loop"] = (lb, reps) if reps else None
                g["pre"] = g["b_anchor"] + lb * reps if reps else min(room, g["b_anchor"])
        if "swap" in g:
            g["swap"] = max(1, min(g["swap"], max(1, g["pre"] // 2)))
        if "fx_bars" in g:
            g["fx_bars"] = max(1, min(g["fx_bars"], a_bar - entry - 1))
        g["post"] = int(min(g.get("post", 0), max(0, a["nbars"] - a_bar)))
        g["user_placed"] = True
        return g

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

        if style == "build_blend":
            b_anchor = bh[0]["start_bar"]
            min_bars = 4 * math.ceil(28.0 / (240.0 / T) / 4)
            if s.drops_per_song == "one":
                # B's run-up plays over what comes after A's drop; B drops as A leaves
                ds, de = self._drop_exit(A)
                target = int(min(max(16, min_bars), 32 if T < 150 else 48))
                a_anchor = int(min(a["nbars"], de + target))
                target = min(target, a_anchor - ds - 8)
            else:
                nd = self._next_drop(A)
                a_anchor = nd["start_bar"]
                # A's breakdown+build length before its next drop
                prev_high = [h for h in highs(a) if h["end_bar"] <= a_anchor]
                R = a_anchor - (prev_high[-1]["end_bar"] if prev_high else entry)
                want = max(R, 16)
                target = int(min(max(want, min_bars), 32 if T < 150 else 48))
                target = min(target, a_anchor - entry - 4)
            pre = max(4, min(b_anchor, target))
            loop = None
            if target - pre >= 4 and b_anchor >= 4:
                # DJ trick: loop B's first bars to stretch the blend
                lb = 8 if b_anchor >= 8 else 4
                reps = int(math.ceil((target - pre) / lb))
                loop = (lb, reps)
                pre = b_anchor + lb * reps
            pre = 4 * (pre // 4) if pre >= 8 else pre
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, pre=pre, swap=max(4, round4(pre / 2)), loop=loop)
            if fx in ("riser", "snare_roll"):
                g["fx_bars"] = min(8, pre)
            return g
        if style in ("blend", "stem_swap"):
            intro = B["intro_bars"]
            if s.transition_bars == "auto":
                L = int(np.clip(round4(intro), 16, 32)) if intro >= 4 else 24
                if style == "stem_swap":
                    L = max(L, 24)
                # at least ~30 s of overlap at any tempo (DnB bars are short)
                L = int(min(64, max(L, 4 * math.ceil(30.0 / (240.0 / T) / 4))))
            else:
                L = int(s.transition_bars)
            # B enters at bar 0 (or later if its intro is longer than the blend)
            b_anchor = max(intro, L)
            pre = L
            if s.drops_per_song == "one":
                _ds, de = self._drop_exit(A)
                a_anchor = int(min(a["nbars"], de + pre))
            else:
                a_anchor = min(a["outro_start_bar"] + max(0, pre - 8), a["nbars"])
                a_anchor = max(a_anchor, min(a["nbars"], need + pre))
            pre = max(8, min(pre, a_anchor - entry - 4, b_anchor))
            pre = 4 * (pre // 4)
            # bass swap where B's drop arrives if that's inside the blend, else midway
            drop_at = pre - (b_anchor - intro)
            if 0.25 * pre <= drop_at <= 0.8 * pre and style == "blend":
                swap = pre - drop_at
            else:
                swap = max(4, round4(pre / 2))
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, pre=pre, swap=swap)
        elif style == "double_drop":
            last = ah[-1]
            a_anchor = last["start_bar"]
            b_anchor = bh[0]["start_bar"]
            prevA = section_before(a, a_anchor)
            pre = min(prevA["end_bar"] - prevA["start_bar"] if prevA else 8, b_anchor, 16)
            pre = max(4, round4(pre))
            post = min(last["end_bar"] - last["start_bar"], 16)
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, pre=max(pre, min(16, b_anchor)), post=max(8, post))
            if fx in ("riser", "snare_roll"):
                g["fx_bars"] = min(8, pre)
        elif style == "drop_to_drop":
            a_anchor = ah[-1]["end_bar"]
            b_anchor = bh[0]["start_bar"]
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, roll=min(s.pre_roll_bars, b_anchor))
        elif style == "build_swap":
            last = ah[-1]
            a_anchor = last["start_bar"]
            b_anchor = bh[0]["start_bar"]
            prevA = section_before(a, a_anchor)
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, roll=min(s.pre_roll_bars, b_anchor))
            g["build_bars"] = prevA["end_bar"] - prevA["start_bar"] if prevA else 8
        elif style == "bridge":
            a_anchor = ah[-1]["end_bar"]
            fd = bh[0]["start_bar"]
            prevB = section_before(B, fd)
            bstart = prevB["start_bar"] if prevB else max(0, fd - 8)
            b_anchor = max(0, min(bstart, fd - 8))
            g.update(a_anchor=a_anchor, b_anchor=b_anchor, post=0 if fx == "echo" else 8)
        elif style == "fade" and s.drops_per_song == "one":
            mixbar = 240.0 / T
            L = 16 if A.get("_beatmatched", True) else 4
            L = int(max(L, 4 * math.ceil((20.0 if L >= 16 else 8.0) / mixbar / 4)))
            _ds, de = self._drop_exit(A)
            a_anchor = int(min(de, max(entry + 4, a["nbars"] - L)))
            g.update(a_anchor=a_anchor, b_anchor=0, post=min(L, max(1, a["nbars"] - a_anchor)), fade_bars=L)
        elif style == "echo_out" and s.drops_per_song == "one":
            _ds, de = self._drop_exit(A)
            b0 = min(B["intro_bars"], 8) if B["intro_bars"] >= 4 else 0
            g.update(a_anchor=int(de), b_anchor=b0, roll=b0)
        elif style == "fade":
            mixbar = 240.0 / T
            L = 16 if A.get("_beatmatched", True) else 4
            L = int(max(L, 4 * math.ceil((20.0 if L >= 16 else 8.0) / mixbar / 4)))
            entry_ok = a["outro_start_bar"] - entry >= s.min_play_bars
            a_anchor = a["outro_start_bar"] if entry_ok else max(entry + s.min_play_bars, a["nbars"] - L)
            a_anchor = int(min(a_anchor, max(entry + 4, a["nbars"] - L)))
            g.update(a_anchor=a_anchor, b_anchor=0, post=min(L, max(1, a["nbars"] - a_anchor)), fade_bars=L)
        else:  # echo_out
            entry_ok = a["outro_start_bar"] - entry >= s.min_play_bars
            a_anchor = a["outro_start_bar"] if entry_ok else a["nbars"]
            b0 = min(B["intro_bars"], 8) if B["intro_bars"] >= 4 else 0
            g.update(a_anchor=a_anchor, b_anchor=b0, roll=b0)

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


def snap_targets(plan, i, mix_anchor_new, free=False):
    """Where can transition i's anchor (B's drop) land on song A near the dragged position?

    Returns dict(a_bar, mix_time, label). Snaps strongly to A's section
    starts/ends (within 4 bars), otherwise to the 4-bar phrase grid (or any bar
    when free=True)."""
    A = plan["tracks"][i]
    a = A["track"]
    tr = plan["transitions"][i]
    nat = float(A["tmap"].mix_to_nat(mix_anchor_new))
    bar_p = 4 * a["period"]
    fbar = (nat - a["bar_times"][0]) / bar_p
    entry = time_to_bar(a, A["in_end"])
    lo, hi = entry + 4, a["nbars"]
    fbar = float(np.clip(fbar, lo, hi))
    what = "B's " + tr.get("b_anchor_label", "drop").lower()
    cands = []
    for k, sec in enumerate(a["sections"]):
        nm = sec["label"].lower()
        cands.append((sec["start_bar"], f"{what} lands on the start of A's {nm}"
                      + (" (double drop)" if sec["label"] in HIGH and "drop" in what else "")))
        if sec["label"] in HIGH:
            cands.append((sec["end_bar"], f"{what} lands right after A's drop"))
    cands.append((a["nbars"], f"{what} lands at the end of A"))
    best = None
    if not free:
        for b, lab in cands:
            if lo <= b <= hi and abs(b - fbar) <= 4:
                d = abs(b - fbar)
                if best is None or d < best[0]:
                    best = (d, b, lab)
    if best is None:
        step = 1 if free else 4
        b = int(round(fbar / step) * step)
        b = int(np.clip(b, lo, hi))
        best = (0, b, f"{what} lands on A's bar {b + 1}")
    _, b, lab = best
    t = float(A["tmap"].nat_to_mix(bar_time(a, b)))
    return {"a_bar": int(b), "mix_time": t, "label": lab}
