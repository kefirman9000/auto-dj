"""Chopped & Screwed: the song slowed down (pitch following the speed, like a turntable at the wrong speed),
chopped on the beat the way DJ Screw did with two copies of the same record, with brakes, echo throws and the
warm, dark, a-bit-worn sound of a tape.

Pipeline (all on the song's own beat grid, so every chop lands on a beat):
  1. chop plan   per 4-bar phrase (more in hooks / drops, fewer in verses, none in the intro): "back it up"
                 repeats of the last beat / two beats / half bar / bar, "ch-ch" stutters, and a stop-chop
  2. edit list   the original cut and re-joined with short crossfades (the crossfader)
  3. slowdown    classic (one varispeed pass: pitch follows speed, plus a glide down in the intro and wow &
                 flutter), modern (time-stretch, independent pitch) or hybrid (classic, then extra pitch)
  4. colour      low-pass (closing further in breakdowns), sub weight, tape saturation, vinyl crackle, echo
                 throws at phrase ends, reverb, stereo width; a brake at the very end
"""
import math
from dataclasses import dataclass, asdict
from fractions import Fraction

import numpy as np

from .dsp import SR

PRESETS = {
    "classic": dict(label="Classic DJ Screw", slow="classic", rate=0.75, semis=0.0, chop=0.55, lowpass=0.35,
                    vinyl=0.2, reverb=0.15, saturation=0.3, sub=0.4, width=1.0, echo=0.5, glide=True, brake=True),
    "slowed": dict(label="Slowed + reverb", slow="classic", rate=0.82, semis=0.0, chop=0.0, lowpass=0.15,
                   vinyl=0.1, reverb=0.55, saturation=0.1, sub=0.3, width=1.2, echo=0.2, glide=False, brake=True),
    "aggressive": dict(label="Aggressive chopping", slow="classic", rate=0.72, semis=0.0, chop=0.9, lowpass=0.3,
                       vinyl=0.25, reverb=0.1, saturation=0.45, sub=0.5, width=1.0, echo=0.4, glide=True,
                       brake=True),
    "dreamy": dict(label="Atmospheric / dreamy", slow="hybrid", rate=0.8, semis=-1.0, chop=0.25, lowpass=0.5,
                   vinyl=0.3, reverb=0.7, saturation=0.15, sub=0.35, width=1.3, echo=0.8, glide=True, brake=True),
}
SLOW_MODES = [("classic", "Classic (pitch follows speed)"), ("modern", "Modern (time-stretch, own pitch)"),
              ("hybrid", "Hybrid (classic + extra pitch)")]

# how much each kind of section gets chopped (times the intensity)
ROLE_CHOP = {"drop": 1.0, "build": 0.8, "verse": 0.55, "break": 0.3, "outro": 0.25, "intro": 0.0}
CHOPS = ("back1", "back2", "half", "stutter", "bar", "stop")


@dataclass
class ScrewSettings:
    slow: str = "classic"       # classic | modern | hybrid
    rate: float = 0.75          # playback speed (0.75 = 75 %)
    semis: float = 0.0          # extra pitch (modern / hybrid)
    chop: float = 0.55          # chopping intensity 0..1
    lowpass: float = 0.35       # 0 = open .. 1 = very dark
    vinyl: float = 0.2          # crackle + wow & flutter 0..1
    reverb: float = 0.15
    saturation: float = 0.3
    sub: float = 0.4
    width: float = 1.0
    echo: float = 0.5           # echo throws at phrase ends 0..1
    glide: bool = True          # the intro slows down from full speed
    brake: bool = True          # turntable brake at the end
    seed: int = 1

    @classmethod
    def preset(cls, name, **over):
        p = {k: v for k, v in PRESETS.get(name, PRESETS["classic"]).items() if k != "label"}
        p.update(over)
        return cls(**p)


# ------------------------------------------------------------------ 1. chop plan
def roles_by_bar(track):
    from .remix import phrases
    n = int(track["nbars"])
    roles = ["verse"] * n
    for b0, nb, role in phrases(track):
        for b in range(b0, min(n, b0 + nb)):
            roles[b] = role
    return roles


def chop_plan(track, s):
    """-> list of (beat_index, kind): a chop placed at the END of that beat (the beat grid of the original)."""
    rng = np.random.default_rng(int(s.seed) * 31 + 7)
    roles = roles_by_bar(track)
    n = len(roles)
    plan = []
    last_kind = None
    per = 60.0 / track["bpm"]
    bt = list(track["bar_times"])

    def bar_beat(b):
        """Index (on the beat grid) of the first beat of bar b: chops line up with the bar, not with beat 0."""
        t = bt[b] if b < len(bt) else bt[-1] + (b - len(bt) + 1) * 4 * per
        return int(round((t - float(track["beat0"])) / per))

    for p in range(4, n - 1, 4):                      # phrase ends: bars 4, 8, 12...
        role = roles[p - 1]
        w = ROLE_CHOP.get(role, 0.5) * float(s.chop)
        if w <= 0:
            continue
        # the end of the phrase: the big chop
        if rng.random() < min(0.95, w * 1.1):
            kinds = ["back1", "back2", "half", "stutter", "bar", "stop"]
            pr = np.array([0.28, 0.24, 0.16, 0.14, 0.1 if role == "drop" else 0.04, 0.08])
            if last_kind in kinds:
                pr[kinds.index(last_kind)] *= 0.3       # don't repeat the same move twice in a row
            k = str(rng.choice(kinds, p=pr / pr.sum()))
            plan.append((bar_beat(p) - 1, k))
            last_kind = k
        # heavier sections also get a small chop in the middle of the phrase
        if w > 0.45 and rng.random() < (w - 0.45) * 1.4:
            plan.append((bar_beat(p - 2) - 1, str(rng.choice(["back1", "stutter"]))))
    plan.sort()
    return plan


# ------------------------------------------------------------------ 2. edit list
def snapper(kicks, per, reach=0.035, pre=0.003):
    """-> f(t): t moved onto the kick attack nearest to it (within `reach` s, a hair before the attack), so a
    repeated slice starts right on the hit; t itself when no kick is that close."""
    k = np.sort(np.asarray(kicks, float)) if kicks is not None and len(kicks) else None

    def f(t):
        if k is None:
            return t
        i = int(np.searchsorted(k, t))
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(k) and abs(k[j] - t) <= reach and (best is None or abs(k[j] - t) < abs(best - t)):
                best = k[j]
        return t if best is None else best - pre
    return f


def build_edits(track, plan, dur, kicks=None):
    """Cut list of (src_t0, src_t1) in seconds of the original, the chops inserted as repeats. Every cut is on
    a beat of the grid, moved onto the real kick attack where there is one (see snapper)."""
    per = 60.0 / track["bpm"]
    b0 = float(track["beat0"])
    snap = snapper(kicks, per)
    beat_t = lambda k: snap(b0 + k * per)
    segs = []
    cur = 0.0
    for k, kind in plan:
        t = beat_t(k + 1)                            # the chop happens at the end of beat k
        if t <= cur + 4 * per or t >= dur - per:
            continue
        # repeats are exactly 1 / 2 / 4 beats long, counted back from the (kick-snapped) cut: the song after the
        # chop stays on the same grid however many chops there are
        b1, b2, b4 = t - per, t - 2 * per, t - 4 * per
        L1 = per
        segs.append((cur, t, "play"))
        if kind == "back1":
            segs.append((b1, t, "chop"))
        elif kind == "back2":
            segs.append((b2, t, "chop"))
        elif kind == "half":
            segs.append((b2, t, "chop"))
            segs.append((b1, t, "chop"))
        elif kind == "stutter":                      # ch-ch: the last beat's first 8th, twice (= one beat)
            segs.append((b1, b1 + L1 / 2, "chop"))
            segs.append((b1, b1 + L1 - L1 / 2, "chop"))
        elif kind == "bar":
            segs.append((b4, t, "chop"))
        elif kind == "stop":                         # the record stops for an 8th, then the beat again
            segs.append((b1, b1 + L1 / 2, "chop"))
            segs.append((None, L1 - L1 / 2, "rest"))
        cur = t
    segs.append((cur, dur, "play"))
    return segs


def render_edits(x, segs, xfade=0.006):
    """Join the cut list with short equal-power crossfades (the crossfader)."""
    out = []
    f = int(xfade * SR)
    for a, b, kind in segs:
        if kind == "rest":
            out.append(np.zeros((int(round(b * SR)), 2), np.float32))
            continue
        i0, i1 = int(round(a * SR)), int(round(b * SR))
        seg = x[max(0, i0):min(len(x), i1)].astype(np.float32).copy()
        if len(seg) > 4 * f and kind == "chop" or (out and len(seg) > 4 * f):
            r = np.sin(np.linspace(0, np.pi / 2, f, dtype=np.float32))[:, None]
            seg[:f] *= r
            seg[-f:] *= r[::-1]
        out.append(seg)
    return np.concatenate(out) if out else x


def map_times(segs, src_times):
    """Where original times land in the edited timeline (first play of each)."""
    res = []
    for t in src_times:
        pos = 0.0
        hit = None
        for a, b, kind in segs:
            ln = (b if kind == "rest" else b - a)
            if kind == "play" and a <= t < b:
                hit = pos + (t - a)
                break
            pos += ln
        res.append(hit if hit is not None else pos)
    return res


# ------------------------------------------------------------------ 3. slowdown
def varispeed(x, rate_curve):
    """Turntable playback: rate_curve[n] = speed at output sample n (pitch follows). -> y, read positions."""
    pos = np.concatenate([[0.0], np.cumsum(rate_curve[:-1])])
    pos = pos[pos < len(x) - 1]
    idx = np.arange(len(x))
    y = np.stack([np.interp(pos, idx, x[:, c]) for c in range(x.shape[1])], axis=1).astype(np.float32)
    return y, pos


def slow_classic(x, s, glide_s=0.0):
    """One varispeed pass: base rate, an intro glide from full speed, wow (0.55 Hz) and flutter (6 Hz)."""
    n_out = int(len(x) / s.rate) + SR
    t = np.arange(n_out, dtype=np.float64) / SR
    rate = np.full(n_out, float(s.rate))
    if glide_s > 0:
        g = np.clip(t / glide_s, 0, 1)
        g = g * g * (3 - 2 * g)
        rate = 1.0 + (s.rate - 1.0) * g
    v = float(s.vinyl)
    if v > 0:
        rng = np.random.default_rng(int(s.seed))
        ph1, ph2 = rng.random(2) * 2 * np.pi
        rate *= 1 + v * (0.0035 * np.sin(2 * np.pi * 0.55 * t + ph1) + 0.0009 * np.sin(2 * np.pi * 6.1 * t + ph2))
    return varispeed(x, rate)


def resample(x, rate):
    """x played `rate` times as fast (classic, pitch follows), polyphase - fast and clean."""
    import scipy.signal as sps
    fr = Fraction(1 / rate).limit_denominator(64)
    return sps.resample_poly(x, fr.numerator, fr.denominator, axis=0).astype(np.float32)


# ------------------------------------------------------------------ 4. colour
def _pb():
    try:
        import pedalboard as pb
        return pb
    except Exception:
        return None


def lp_hz(amount):
    """0 -> 18 kHz (open), 1 -> 900 Hz (very dark)."""
    return float(18000 * (900 / 18000) ** np.clip(amount, 0, 1))


def lowpass_automated(y, base, dark_spans, block=2048):
    """A low-pass that closes further inside `dark_spans` (breakdowns), with smooth moves between."""
    from .dsp import filter_sweep
    n = len(y)
    target = np.full(n, base, np.float32)
    for a, b in dark_spans:
        i0, i1 = max(0, int(a * SR)), min(n, int(b * SR))
        if i1 > i0:
            target[i0:i1] = min(1.0, base + 0.25)
    k = int(1.5 * SR)
    if n > k:                                   # smooth moves: a 1.5 s moving average (running sums)
        c = np.concatenate([[0.0], np.cumsum(target, dtype=np.float64)])
        lo = np.clip(np.arange(n) - k // 2, 0, n)
        hi = np.clip(np.arange(n) + k // 2, 0, n)
        target = ((c[hi] - c[lo]) / np.maximum(1, hi - lo)).astype(np.float32)
    if float(target.max()) <= 0.02:
        return y
    fc = 18000 * (900 / 18000) ** target
    out = filter_sweep(y.astype(np.float64), "lp", fc, block=block)
    return out.astype(np.float32)


def saturate(y, amount):
    if amount <= 0:
        return y
    d = 1 + 4 * amount
    wet = np.tanh(y * d) / np.tanh(d)
    return (y * (1 - amount) + wet * amount).astype(np.float32)


def crackle(n, amount, seed):
    if amount <= 0:
        return None
    import scipy.signal as sps
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 2), np.float32)
    k = int(n / SR * 9 * amount)                # clicks per second
    pos = rng.integers(0, max(1, n - 64), k)
    amp = rng.random(k) ** 3 * 0.25 * amount
    for p, a in zip(pos, amp):
        L = int(rng.integers(8, 48))
        out[p:p + L] += (rng.standard_normal((L, 1)) * a * np.exp(-np.arange(L) / 6.0)[:, None]).astype(np.float32)
    hiss = rng.standard_normal((n, 2)).astype(np.float32) * 0.004 * amount
    hiss = sps.sosfilt(sps.butter(2, [800, 6000], btype="band", fs=SR, output="sos"), hiss, axis=0).astype(np.float32)
    return out + hiss


def widen(y, width):
    if abs(width - 1) < 1e-3:
        return y
    m = (y[:, 0] + y[:, 1]) / 2
    sd = (y[:, 0] - y[:, 1]) / 2 * width
    return np.stack([m + sd, m - sd], axis=1).astype(np.float32)


def echo_throws(y, times, beat, amount):
    """At each time: the beat before it echoes on (dotted 8ths, ping-pong), the dry continues."""
    if amount <= 0 or not times:
        return y
    from .dsp import fx_echo
    out = y.copy()
    L = int(beat * SR)
    n = int(beat * 6 * SR)
    for t in times:
        a = int(t * SR)
        if a - L < 0 or a >= len(y):
            continue
        src = y[a - L:a].copy()
        tail = fx_echo(src, n, beat, 0.75, 0.45 + 0.25 * amount) * (0.6 + 0.5 * amount)
        e = min(len(out), a + n)
        out[a:e] += tail[: e - a]
    return out


# ------------------------------------------------------------------ the whole thing
def render(track, x, s, log=print, progress=None):
    """track: Auto DJ analysis; x: (n, 2) the song at SR. -> (audio, info)."""
    from .remix import stretch, loud_db
    from .remix_edits import tape_stop
    prog = progress or (lambda f, m: None)
    dur = len(x) / SR
    per = 60.0 / track["bpm"]
    ref = loud_db(x)

    # 1-2: chops on the original's beat grid
    prog(0.1, "Chopping on the beat")
    plan = chop_plan(track, s) if s.chop > 0 else []
    kicks = None
    if plan:
        from .analysis import kick_onsets
        kicks = kick_onsets(x.mean(axis=1).astype(np.float32), SR)
    segs = build_edits(track, plan, dur, kicks)
    y = render_edits(x, segs)
    bars_src = list(track["bar_times"])
    bars_ed = map_times(segs, bars_src)

    # 3: slow it down
    prog(0.35, "Screwing it down")
    first = float(track.get("first_drop_bar") or 0)
    if s.slow == "modern":
        y = stretch(y, s.rate, s.semis)
        to_out = lambda te: te / s.rate
    else:
        glide = 0.0
        if s.glide and len(bars_ed) > 4:
            glide = max(2.0, min(bars_ed[min(4, len(bars_ed) - 1)], 12.0))
        y, pos = slow_classic(y, s, glide)
        to_out = lambda te: float(np.searchsorted(pos, te * SR)) / SR
        if s.slow == "hybrid" and abs(s.semis) > 1e-3:
            y = stretch(y, 1.0, s.semis)
    out_bpm = track["bpm"] * s.rate
    beat = per / s.rate
    bar_out = [to_out(t) for t in bars_ed]

    # 4: colour
    prog(0.6, "Tape, vinyl and space")
    roles = roles_by_bar(track)
    dark, throws = [], []
    for b in range(len(roles)):
        if roles[b] in ("break", "intro", "outro") and b + 1 < len(bar_out):
            dark.append((bar_out[b], bar_out[b + 1]))
        # echo throws: the end of phrases going into breakdowns / builds, and every 8 bars of verses
        if b + 1 < len(bar_out) and b % 4 == 3 and s.echo > 0:
            nxt = roles[b + 1] if b + 1 < len(roles) else "outro"
            if (nxt in ("break", "build") and roles[b] != nxt) or (roles[b] == "verse" and b % 8 == 7 and s.echo >= 0.5):
                throws.append(bar_out[b + 1])
    pb = _pb()
    if pb is not None and s.sub > 0:
        y = pb.Pedalboard([pb.LowShelfFilter(cutoff_frequency_hz=90, gain_db=6.0 * s.sub, q=0.7)])(
            np.ascontiguousarray(y.T), SR).T.astype(np.float32)
    y = saturate(y, s.saturation)
    y = echo_throws(y, throws, beat, s.echo)
    y = lowpass_automated(y, float(s.lowpass) * 0.9, dark)
    if pb is not None and s.reverb > 0:
        y = pb.Pedalboard([pb.Reverb(room_size=0.55 + 0.35 * s.reverb, damping=0.6, wet_level=0.12 + 0.33 * s.reverb,
                                     dry_level=1.0 - 0.25 * s.reverb, width=1.0)])(
            np.ascontiguousarray(np.vstack([y, np.zeros((int(2.5 * SR), 2), np.float32)]).T), SR).T.astype(np.float32)
    y = widen(y, s.width)
    cr = crackle(len(y), s.vinyl, int(s.seed))
    if cr is not None:
        y = y + cr
    if s.brake:
        # the brake: the last bar of the song slows to a stop over 2 beats
        nz = np.flatnonzero(np.abs(y).max(axis=1) > 1e-3)
        end = (nz[-1] / SR) if len(nz) else len(y) / SR
        last_bar = [t for t in bar_out if t < end - 2 * beat]
        if last_bar:
            t_end = last_bar[-1] + 2 * beat if end - last_bar[-1] > 2 * beat else end
            tape_stop(y, t_end, 2 * beat)
            y = y[: int(t_end * SR) + int(0.05 * SR)]
            y[-int(0.05 * SR):] = 0
    y *= 10 ** ((ref - loud_db(y)) / 20)

    counts = {}
    for _, k in plan:
        counts[k] = counts.get(k, 0) + 1
    names = {"back1": "1-beat back-ups", "back2": "2-beat back-ups", "half": "double back-ups",
             "stutter": "ch-ch stutters", "bar": "bar repeats", "stop": "stop chops"}
    pitch = 12 * math.log2(s.rate) if s.slow != "modern" else 0.0
    pitch += s.semis if s.slow != "classic" else 0.0
    notes = [f"screwed: {s.rate * 100:.0f}% speed, {pitch:+.1f} semitones ({dict(SLOW_MODES)[s.slow].split(' (')[0].lower()})",
             f"{track['bpm']:.1f} -> {out_bpm:.1f} BPM"]
    if plan:
        notes.append("chops: " + ", ".join(f"{c} {names[k]}" for k, c in sorted(counts.items(), key=lambda kv: -kv[1])))
    if throws:
        notes.append(f"{len(throws)} echo throws")
    info = {"bpm": out_bpm, "notes": notes, "bar_out": bar_out, "plan": plan, "pitch": pitch,
            "first_drop_sec": bar_out[int(first)] if bar_out and first < len(bar_out) else 0.0}
    prog(0.9, "Mixing")
    return y, info


def settings_dict(s):
    return asdict(s)
