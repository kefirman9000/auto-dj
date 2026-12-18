"""Chopped & Screwed: a slowed-down 808 switch-up of the song. The song is slowed (pitch following the speed,
in whole semitones so it stays in tune), an 808 beat from Studio Lab (Switch-up 808 by default, slowed down to
the song's own felt tempo, never doubled) takes over its drums and bass after the intro, its 808 playing the
song's own bassline, and it is
chopped in whole bars the way DJ Screw did with two copies of the record: 1- and 2-bar back-ups, and "ch-ch-ch"
quarter-note chops on the next downbeat (the beat drops out for that bar, then slams back in).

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
    "classic": dict(label="Screwed 808 switch-up", slow="classic", rate=0.84, semis=0.0, chop=0.55, lowpass=0.3,
                    vinyl=0.15, reverb=0.15, saturation=0.25, sub=0.3, width=1.0, echo=0.5, glide=False, brake=True,
                    beat="switchup_808", rolls=False),
    "slowed": dict(label="Slowed + reverb (no new beat)", slow="classic", rate=0.82, semis=0.0, chop=0.0,
                   lowpass=0.15, vinyl=0.1, reverb=0.55, saturation=0.1, sub=0.3, width=1.2, echo=0.2, glide=False,
                   brake=True, beat="", rolls=False),
    "aggressive": dict(label="Hard 808 + heavy chops", slow="classic", rate=0.8, semis=0.0, chop=0.9, lowpass=0.25,
                       vinyl=0.15, reverb=0.1, saturation=0.4, sub=0.4, width=1.0, echo=0.4, glide=False,
                       brake=True, beat="switchup_808_hard", rolls=True),
    "dreamy": dict(label="Wave / dreamy", slow="hybrid", rate=0.89, semis=-1.0, chop=0.3, lowpass=0.45,
                   vinyl=0.25, reverb=0.6, saturation=0.15, sub=0.3, width=1.3, echo=0.8, glide=False, brake=True,
                   beat="ethereal_wave", rolls=False),
    "kick808": dict(label="Slowed + 808 under the song (keeps its drums)", slow="classic", rate=0.84,
                    semis=0.0, chop=0.35, lowpass=0.2, vinyl=0.1, reverb=0.15, saturation=0.2, sub=0.0, width=1.0,
                    echo=0.4, glide=False, brake=True, beat="kick808", rolls=False),
    "slab": dict(label="Houston slab (Studio Lab's screwed genre)", slow="classic", rate=0.75, semis=0.0, chop=0.55,
                 lowpass=0.35, vinyl=0.2, reverb=0.15, saturation=0.3, sub=0.4, width=1.0, echo=0.5, glide=False,
                 brake=True, beat="screwed_slab", rolls=False),
}
SLOW_MODES = [("classic", "Classic (pitch follows speed)"), ("modern", "Modern (time-stretch, own pitch)"),
              ("hybrid", "Hybrid (classic + extra pitch)")]

# how much each kind of section gets chopped (times the intensity)
ROLE_CHOP = {"drop": 1.0, "build": 0.8, "verse": 0.55, "break": 0.3, "outro": 0.25, "intro": 0.0}
CHOPS = ("back1", "back2", "half", "stutter", "bar", "stop")


@dataclass
class ScrewSettings:
    slow: str = "classic"       # classic | modern | hybrid
    rate: float = 0.84          # playback speed (0.84 = 84 % = -3 semitones)
    semis: float = 0.0          # extra pitch (modern / hybrid)
    chop: float = 0.55          # chopping intensity 0..1
    lowpass: float = 0.35       # 0 = open .. 1 = very dark
    vinyl: float = 0.2          # crackle + wow & flutter 0..1
    reverb: float = 0.15
    saturation: float = 0.3
    sub: float = 0.4
    width: float = 1.0
    echo: float = 0.5           # echo throws at phrase ends 0..1
    glide: bool = False         # the intro slows down from full speed (only without a new beat)
    brake: bool = True          # turntable brake at the end
    beat: str = "switchup_808"  # Studio Lab genre for the 808 beat ("" = just the slowed song)
    beat_parts: tuple = ("drums", "bass")
    beat_kit: str = ""
    beat_db: float = 0.0
    rolls: bool = False         # also rolled bars (the phrase's last beat in quarters, 8ths, 16ths)
    follow_bass: bool = True    # the 808 plays the song's own bass notes (Studio Lab's rhythm, the song's notes)
    mute_song: bool = False     # listening aids: hear the 808 alone / the song alone
    mute_beat: bool = False
    seed: int = 1

    @classmethod
    def preset(cls, name, **over):
        p = {k: v for k, v in PRESETS.get(name, PRESETS["classic"]).items() if k != "label"}
        p.update(over)
        return cls(**p)

    def total_semis(self):
        """Whole semitones the song moves (classic / hybrid: from the speed; snapped so it stays in tune)."""
        st = 0.0 if self.slow == "modern" else 12 * math.log2(self.rate)
        if self.slow != "classic":
            st += self.semis
        return int(round(st))

    def tuned_rate(self):
        """The speed nearest to `rate` that moves the pitch by whole semitones (classic / hybrid)."""
        if self.slow == "modern":
            return float(self.rate)
        return float(2 ** (round(12 * math.log2(self.rate)) / 12))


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


def audible_808(x, part):
    """An 808 that small speakers can play: a sub alone (under 60 Hz) all but disappears on laptop / phone
    speakers and earbuds. Bass: parallel distortion, its harmonics (100-400 Hz) high-passed in under the clean
    sub. Drums: a little saturation and the kick's 80-200 Hz body brought forward."""
    import scipy.signal as sps
    x = x.astype(np.float32)
    pk = float(np.max(np.abs(x))) + 1e-9
    if part == "bass":
        n = x / pk
        dist = np.tanh(5.0 * n) * pk
        dist = sps.sosfilt(sps.butter(2, 90, btype="high", fs=SR, output="sos"), dist, axis=0)
        dist = sps.sosfilt(sps.butter(2, 900, fs=SR, output="sos"), dist, axis=0)
        y = (x + 0.7 * dist).astype(np.float32)
        return _eq(y, [("lowshelf", 60, -9.0), ("peak", 100, 5.0)])
    if part == "drums":
        body = sps.sosfilt(sps.butter(2, [80, 200], btype="band", fs=SR, output="sos"), x, axis=0)
        y = x + 0.8 * body
        y = (np.tanh(1.6 * y / pk) * pk / np.tanh(1.6)).astype(np.float32)
        return _eq(y, [("lowshelf", 50, -6.0), ("peak", 120, 4.0), ("highshelf", 5000, 3.0)])
    return x


# ------------------------------------------------------------------ the song's bassline -> an 808
def bass_notes(bass, track, slots_per_beat=2):
    """The song's bass note (MIDI) for every 8th of the beat grid (source time), None where the bass is silent.
    Harmonic sum: each candidate note (C1-C3) scored by its first five harmonics, so the 3rd-5th harmonics
    (100-650 Hz, where neighbouring notes are far apart) decide what the low fundamental alone can't, over a
    window of at least 0.35 s around the 8th. The 808 folds the note into its own octave, so the note name is
    what counts."""
    m = bass.mean(axis=1) if bass.ndim == 2 else bass
    per = 60.0 / track["bpm"] / slots_per_beat
    t0 = float(track["beat0"]) % per
    n = int((len(m) / SR - t0) / per)
    L = int(max(per, 0.35) * SR)
    nfft = 1 << int(np.ceil(np.log2(L * 2)))
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    win = np.hanning(L)
    cand = np.arange(24, 49)                         # C1 .. C3
    f0 = 440.0 * 2 ** ((cand - 69) / 12)
    wts = np.array([1.0, 0.9, 0.8, 0.7, 0.6])
    Ls = int(per * SR)
    rms = np.array([np.sqrt(np.mean(m[int((t0 + i * per) * SR):int((t0 + i * per) * SR) + Ls] ** 2) + 1e-12)
                    for i in range(n)])
    floor = max(np.quantile(rms, 0.3) * 1.5, rms.max() * 0.05) if n else 0
    notes = []
    for i in range(n):
        c = int((t0 + (i + 0.5) * per) * SR)
        a_ = max(0, c - L // 2)
        seg = m[a_:a_ + L]
        if len(seg) < L or rms[i] < floor:
            notes.append(None)
            continue
        sp = np.abs(np.fft.rfft(seg * win, nfft))
        sc = np.zeros(len(cand))
        for h, w in enumerate(wts, 1):
            sc += w * np.interp(f0 * h, fr, sp)
        notes.append(int(cand[int(np.argmax(sc))]))
    out = list(notes)
    for i in range(1, n - 1):
        w = [v % 12 for v in notes[i - 1:i + 2] if v is not None]
        if notes[i] is not None and len(w) == 3 and w[0] == w[2] != w[1]:
            out[i] = notes[i - 1]                      # a one-8th glitch between two equal notes
    return {"t0": t0, "per": per, "notes": out}


def note_at(bn, t_src):
    """The song's bass note at source time t (the last one sounding)."""
    i = int((t_src - bn["t0"]) / bn["per"])
    for j in range(min(i, len(bn["notes"]) - 1), max(-1, i - 8), -1):
        if 0 <= j < len(bn["notes"]) and bn["notes"][j] is not None:
            return bn["notes"][j]
    return None


def synth_808(n_out, hits, decay=0.7):
    """An 808: hits = [(t0, t1, midi)] in output seconds. Sine folded into E1-E2, a pitch punch at the start
    (from 2x down to the note in ~15 ms), glides between notes that touch, a long decay and a click-free end."""
    out = np.zeros(n_out, np.float32)
    prev_f, prev_end = None, -1.0
    for t0, t1, midi in hits:
        a, b = int(t0 * SR), min(n_out, int(t1 * SR))
        if b - a < 64 or midi is None:
            continue
        mm = midi
        while mm >= 40:
            mm -= 12
        while mm < 28:
            mm += 12
        f = 440.0 * 2 ** ((mm - 69) / 12)
        tt = np.arange(b - a) / SR
        fcur = f * (1 + 1.0 * np.exp(-tt / 0.012))
        if prev_f is not None and abs(t0 - prev_end) < 0.02 and abs(prev_f - f) > 0.5:
            g = np.clip(tt / 0.04, 0, 1)
            fcur = prev_f + (f - prev_f) * g             # legato: glide from the last note
        ph = 2 * np.pi * np.cumsum(fcur) / SR
        env = np.minimum(1.0, tt / 0.003) * np.exp(-tt / decay)
        r = min(len(env), int(0.015 * SR))
        env[-r:] *= np.linspace(1, 0, r)
        out[a:b] += (np.sin(ph) * env).astype(np.float32)
        prev_f, prev_end = f, t1
    return np.stack([out, out], axis=1) * 0.5


def strong_kicks(x, per):
    """Kick drums only: peaks of the sub-100 Hz attack envelope that stand out (above 40 % of the loud ones),
    at least a 16th apart."""
    import librosa
    import scipy.signal as sps
    m = x.mean(axis=1) if x.ndim == 2 else x
    lo = sps.sosfilt(sps.butter(4, 100, fs=SR, output="sos"), m).astype(np.float32)
    hop = 256
    env = librosa.onset.onset_strength(y=lo, sr=SR, hop_length=hop, n_mels=32, fmax=400)
    if not np.any(env):
        return []
    thr = 0.55 * np.quantile(env[env > 0], 0.98)
    dist = max(1, int(per / 4 * SR / hop))
    pk, _ = sps.find_peaks(env, height=thr, distance=dist)
    tt = librosa.frames_to_time(pk, sr=SR, hop_length=hop)
    # a kick's energy is down low; a snare's low end comes with far more 150-600 Hz body
    sub = sps.sosfilt(sps.butter(4, [30, 90], btype="band", fs=SR, output="sos"), m)
    body = sps.sosfilt(sps.butter(4, [150, 600], btype="band", fs=SR, output="sos"), m)
    L = int(0.06 * SR)
    if not len(tt):
        return []
    r = []
    for t in tt:
        a = int(t * SR)
        r.append(np.log10((np.mean(sub[a:a + L] ** 2) + 1e-12) / (np.mean(body[a:a + L] ** 2) + 1e-12)))
    r = np.array(r)
    # relative to this song: the hits with the most low end for their body are the kicks
    hi = np.quantile(r, 0.9)
    return [float(t) for t, v in zip(tt, r) if v >= hi - 0.6]


def onsets_in(x, lo_hz=200):
    """Attack times (s) of a part (its low end)."""
    import librosa
    import scipy.signal as sps
    m = x.mean(axis=1) if x.ndim == 2 else x
    lo = sps.sosfilt(sps.butter(4, lo_hz, fs=SR, output="sos"), m).astype(np.float32)
    return librosa.onset.onset_detect(y=lo, sr=SR, units="time", hop_length=128, backtrack=True)


def _eq(x, bands):
    """Shelves / peaks with pedalboard (unchanged without it). The 808 balance: less sub, more punch."""
    pb = _pb()
    if pb is None:
        return x
    fx = []
    for kind, f, g in bands:
        fx.append(pb.LowShelfFilter(cutoff_frequency_hz=f, gain_db=g, q=0.7) if kind == "lowshelf" else
                  pb.HighShelfFilter(cutoff_frequency_hz=f, gain_db=g, q=0.7) if kind == "highshelf" else
                  pb.PeakFilter(cutoff_frequency_hz=f, gain_db=g, q=1.0))
    return pb.Pedalboard(fx)(np.ascontiguousarray(x.T), SR).T.astype(np.float32)


# ------------------------------------------------------------------ the whole thing
def render(track, x, s, log=print, progress=None, top=None, make_beat=None, bass=None, drums=None):
    """track: Auto DJ analysis; x: (n, 2) the song at SR; top: the song without its drums & bass (for under the
    new beat); make_beat(out_bpm, semis) -> (studio lab parts, mult) or None. -> (audio, info)."""
    from .remix import stretch, loud_db, Arranger, phrases
    from .remix_edits import tape_stop
    prog = progress or (lambda f, m: None)
    dur = len(x) / SR
    per = 60.0 / track["bpm"]
    ref = loud_db(x)
    kick808 = s.beat == "kick808"
    want_beat = bool(s.beat) and make_beat is not None and not kick808
    rate = s.tuned_rate()
    semis = s.total_semis()

    # 1-2: chops in whole bars, cut on the kick
    prog(0.05, "Chopping in whole bars")
    plan = bar_chop_plan(track, s) if s.chop > 0 else []
    from .analysis import kick_onsets
    kicks = kick_onsets(x.mean(axis=1).astype(np.float32), SR) if plan else None
    segs, bars = bar_edits(track, plan, dur, kicks)
    roles_ = roles_by_bar(track)
    roles = type("R", (), {"__getitem__": lambda self, b: roles_[min(max(0, b), len(roles_) - 1)]})()

    def slow(z, glide_s=0.0):
        if s.slow == "modern":
            return stretch(z, rate, semis), None
        zz, pos_ = slow_classic(z, ScrewSettings(**{**asdict(s), "rate": rate}), glide_s)
        if s.slow == "hybrid" and abs(semis - 12 * math.log2(rate)) > 1e-3:
            zz = stretch(zz, 1.0, semis - 12 * math.log2(rate))
        return zz, pos_

    prog(0.15, "Screwing it down")
    glide = 0.0
    if s.glide and not want_beat and len(bars) > 4:
        glide = max(2.0, min(bars[4][0], 12.0))
    full, pos = slow(render_edits(x, segs), glide)
    if pos is not None and glide > 0:
        to_out = lambda te: float(np.searchsorted(pos, te * SR)) / SR
    else:
        to_out = lambda te: te / rate
    bar_out = [to_out(e) for e, _, _ in bars]
    out_bpm = track["bpm"] * rate
    beat = per / rate
    n_out = len(full)

    # 3: the 808 beat, arranged run by run on the chopped bars (chord loop in phase with the song's bars)
    beat_mix = None
    notes_beat = []
    if want_beat:
        prog(0.3, f"Writing the 808 beat ({s.beat})")
        got = make_beat(out_bpm, semis)
        if got is not None:
            G, mult = got
            ar = Arranger(G, G["bar_sec"], mult, G["prog_bars"])
            groups = [g for g in s.beat_parts if g in G["stems"]]
            beat_mix = {g: np.zeros((n_out, 2), np.float32) for g in groups}
            phr = phrases(track)
            start = next((i for i, (_, b, _) in enumerate(bars) if b is not None and roles[b] != "intro"), len(bars))
            i = start
            while i < len(bars):
                e0, b0, on = bars[i]
                if b0 is None or not on:
                    i += 1
                    continue
                j = i
                while j + 1 < len(bars) and bars[j + 1][1] == bars[j][1] + 1:
                    j += 1
                lo_b, hi_b = b0, bars[j][1] + 1
                ph = [(max(a, lo_b), min(a + n, hi_b) - max(a, lo_b), r) for a, n, r in phr
                      if a < hi_b and a + n > lo_b]
                t_run = bar_out[i]
                bt0 = float(track["bar_times"][b0])
                ot = lambda b, t_run=t_run, bt0=bt0: t_run + (float(track["bar_times"][min(b, len(track["bar_times"]) - 1)])
                                                         + max(0, b - len(track["bar_times"]) + 1) * 4 * per - bt0) / rate
                parts = ar.build(ph, ot, n_out, G["harmony"]["phase"], groups)
                end_t = bar_out[j] + 4 * beat
                cut = min(n_out, int(end_t * SR))
                for g, v in parts.items():
                    v[cut:] = 0                       # each run stops at its own last bar (the next one may be a chop)
                    beat_mix[g] += v
                i = j + 1
            tot = sum(beat_mix.values())
            if np.any(tot):
                # each part at its own level: the drums (kick, snare, hats) up front where the song's own drums
                # were, the 808 bass under them - leveled together, the long 808 boom would pull the kick down
                lv = {"drums": -1.0, "bass": -5.0}
                for k in list(beat_mix):
                    if np.any(beat_mix[k]):
                        beat_mix[k] = audible_808(beat_mix[k], k)
                for k, v in list(beat_mix.items()):
                    if np.any(v):
                        beat_mix[k] = v * 10 ** ((ref + lv.get(k, -6.0) + float(s.beat_db) - loud_db(v)) / 20)
                notes_beat.append(f"808 beat: {', '.join(groups)} ({G['info']['style']}, {out_bpm * mult:.0f} BPM"
                                  + (f" = {'double' if mult == 2 else 'half'} time" if mult != 1 else "")
                                  + f", chords {G['harmony']['roman']})")
            else:
                beat_mix = None

    # output time -> source time (through the slowdown and the chops)
    bt_src = [float(v) for v in track["bar_times"]]

    def to_src(T):
        k = int(np.searchsorted(bar_out, T, side="right")) - 1
        if k < 0 or k >= len(bars) or bars[k][1] is None:
            return None
        b = bars[k][1]
        return bt_src[min(b, len(bt_src) - 1)] + (T - bar_out[k]) * rate

    bn = bass_notes(bass, track) if bass is not None and (s.follow_bass or kick808) else None

    # the 808 plays the song's own notes: Studio Lab's rhythm (its 808 hits), the song's bass under them
    if beat_mix is not None and bn is not None and s.follow_bass and "bass" in beat_mix and np.any(beat_mix["bass"]):
        on = onsets_in(beat_mix["bass"])
        hits, last = [], None
        for i, T in enumerate(on):
            T1 = on[i + 1] if i + 1 < len(on) else T + 4 * beat
            T1 = min(T1, T + 4 * beat)
            ts = to_src(T)
            nt = note_at(bn, ts) if ts is not None else None
            nt = last if nt is None else nt
            if nt is not None:
                hits.append((T, T1, nt + semis))
                last = nt
        if hits:
            lv = loud_db(beat_mix["bass"])
            new = audible_808(synth_808(n_out, hits), "bass")
            beat_mix["bass"] = new * 10 ** ((lv - loud_db(new)) / 20)
            notes_beat.append(f"808 follows the song's bassline ({len(hits)} notes)")

    # lighter: the song keeps its own drums, an 808 on beats 1 and 3 of every bar (the song's bass note there)
    if kick808 and bn is not None:
        hits = []
        for k_, (e, b, onb) in enumerate(bars):
            if b is None or roles[b] == "intro" or b + 1 >= len(bt_src):
                continue
            for q in (0, 2):
                v = bt_src[b] + q * per
                nt = note_at(bn, v + 0.02)
                if nt is not None:
                    T = bar_out[k_] + q * beat
                    hits.append((T, T + 2 * beat, nt + semis))
        if hits:
            b8 = audible_808(synth_808(n_out, hits, decay=0.45), "bass")
            beat_mix = {"bass": b8 * 10 ** ((ref - 7.0 + float(s.beat_db) - loud_db(b8)) / 20)}
            notes_beat.append(f"808 on beats 1 and 3 ({len(hits)} hits, the song's own bass notes)")

    # the song: whole where there's no new beat (intro, chop bars), without its own drums & bass under the 808
    prog(0.6, "Tape, vinyl and space")
    song = full
    if beat_mix is not None and top is not None and not kick808:
        top_s, _ = slow(render_edits(top, segs), glide)
        top_s = top_s[:n_out] if len(top_s) >= n_out else np.vstack([top_s, np.zeros((n_out - len(top_s), 2), np.float32)])
        on = np.zeros(n_out, np.float32)
        for k, (e, b, onb) in enumerate(bars):
            if b is not None and onb and roles[b] != "intro":
                a_ = int(bar_out[k] * SR)
                z = int((bar_out[k + 1] if k + 1 < len(bars) else n_out / SR) * SR)
                on[a_:min(n_out, z)] = 1.0
        r_ = int(0.008 * SR)
        on = np.convolve(on, np.ones(r_) / r_, mode="same").astype(np.float32)[:, None]
        song = full * (1 - on) + top_s * on * 1.15

    dark, throws = [], []
    for k, (e, b, onb) in enumerate(bars):
        if b is None or k + 1 >= len(bars):
            continue
        if roles[b] in ("break", "intro", "outro"):
            dark.append((bar_out[k], bar_out[k + 1]))
        nb_ = bars[k + 1][1]
        if s.echo > 0 and nb_ is not None and b % 4 == 3 and nb_ == b + 1:
            nxt = roles[nb_]
            if (nxt in ("break", "build") and roles[b] != nxt) or (roles[b] == "verse" and b % 8 == 7 and s.echo >= 0.5):
                throws.append(bar_out[k + 1])
    pb = _pb()
    song = saturate(song, s.saturation)
    song = echo_throws(song, throws, beat, s.echo)
    song = lowpass_automated(song, float(s.lowpass) * 0.9, dark)
    if pb is not None and s.reverb > 0:
        song = pb.Pedalboard([pb.Reverb(room_size=0.55 + 0.35 * s.reverb, damping=0.6, wet_level=0.12 + 0.33 * s.reverb,
                                        dry_level=1.0 - 0.25 * s.reverb, width=1.0)])(
            np.ascontiguousarray(np.vstack([song, np.zeros((int(2.5 * SR), 2), np.float32)]).T), SR).T.astype(np.float32)
    song = widen(song, s.width)
    if kick808 and beat_mix is not None:
        song = _eq(song, [("lowshelf", 70, -4.0)])     # room for the 808 under the song's own kick
    y = song * (0.0 if s.mute_song else 1.0)
    if beat_mix is not None and not s.mute_beat:
        bsum = sum(beat_mix.values())
        import os as _os
        if _os.environ.get("DJAM_DEBUG_BEAT"):
            import soundfile as _sf
            _sf.write(_os.environ["DJAM_DEBUG_BEAT"], bsum, SR)
            _sf.write(_os.environ["DJAM_DEBUG_BEAT"] + ".song.wav", song[:len(bsum)], SR)
        bsum = saturate(bsum, 0.5 * s.saturation)
        if len(y) < len(bsum):
            y = np.vstack([y, np.zeros((len(bsum) - len(y), 2), np.float32)])
        y = y.copy()
        y[:len(bsum)] += bsum
    if pb is not None and s.sub > 0:
        y = pb.Pedalboard([pb.LowShelfFilter(cutoff_frequency_hz=90, gain_db=5.0 * s.sub, q=0.7)])(
            np.ascontiguousarray(y.T), SR).T.astype(np.float32)
    cr = crackle(len(y), s.vinyl, int(s.seed))
    if cr is not None:
        y = y + cr
    if s.brake:
        nz = np.flatnonzero(np.abs(y).max(axis=1) > 1e-3)
        end = (nz[-1] / SR) if len(nz) else len(y) / SR
        last_bar = [t for t in bar_out if t < end - 2 * beat]
        if last_bar:
            t_end = last_bar[-1] + 2 * beat if end - last_bar[-1] > 2 * beat else end
            tape_stop(y, t_end, 2 * beat)
            y = y[: int(t_end * SR) + int(0.05 * SR)]
            y[-int(0.05 * SR):] = 0
    if not (s.mute_song or s.mute_beat):
        y *= 10 ** ((ref - loud_db(y)) / 20)

    counts = {}
    for _, k in plan:
        counts[k] = counts.get(k, 0) + 1
    notes = [f"screwed: {rate * 100:.1f}% speed, {semis:+d} semitones ({dict(SLOW_MODES)[s.slow].split(' (')[0].lower()})",
             f"{track['bpm']:.1f} -> {out_bpm:.1f} BPM"] + notes_beat
    if plan:
        notes.append("chops: " + ", ".join(f"{c} {BAR_CHOPS[k]}" for k, c in sorted(counts.items(), key=lambda kv: -kv[1])))
    if throws:
        notes.append(f"{len(throws)} echo throws")
    first = int(track.get("first_drop_bar") or 0)
    fd = next((bar_out[k] for k, (_, b, _) in enumerate(bars) if b == first), 0.0)
    src_bar_out = {}
    for k, (_, b, _) in enumerate(bars):
        if b is not None and b not in src_bar_out:
            src_bar_out[b] = bar_out[k]
    info = {"bpm": out_bpm, "notes": notes, "bar_out": [src_bar_out.get(b, 0.0) for b in range(len(track["bar_times"]))],
            "plan": plan, "pitch": semis, "first_drop_sec": fd}
    prog(0.95, "Mixing")
    return y, info


def settings_dict(s):
    return asdict(s)


# ------------------------------------------------------------------ bar-level chops (the screwed 808 version)
BAR_CHOPS = {"back1": "1-bar back-ups", "back2": "2-bar back-ups", "quarter": "ch-ch-ch quarter chops",
             "roll": "rolled bars"}


def bar_chop_plan(track, s):
    """-> [(bar p, kind)]: a whole bar (or two) inserted just before bar p. Phrase ends (every 8 bars, every 4 in
    heavy sections when the intensity is high); none in the intro."""
    rng = np.random.default_rng(int(s.seed) * 31 + 7)
    roles = roles_by_bar(track)
    n = len(roles)
    plan, last = [], None
    for p in range(4, n - 1, 4):
        role = roles[p - 1]
        w = ROLE_CHOP.get(role, 0.5) * float(s.chop)
        if w <= 0 or roles[p] == "intro":
            continue
        if p % 8 and not (w > 0.6 and role == "drop"):
            continue                                  # 4-bar ends only in the busiest drops
        new_section = roles[p] != roles[p - 1]
        if rng.random() > min(0.95, w * (1.3 if new_section else 0.9)):
            continue
        kinds = ["back2", "back1", "quarter"] + (["roll"] if s.rolls else [])
        pr = np.array([0.38, 0.3, 0.32 if new_section else 0.18] + ([0.2] if s.rolls else []))
        if last in kinds:
            pr[kinds.index(last)] *= 0.35
        k = str(rng.choice(kinds, p=pr / pr.sum()))
        plan.append((p, k))
        last = k
    return plan


def bar_edits(track, plan, dur, kicks=None):
    """The song cut in whole bars: -> (segs for render_edits, bars) where bars = [(edited_start, src_bar or None,
    beat_on)] for every bar of the edited song. Inserted bars are exactly one bar long, so the grid never breaks."""
    per = 60.0 / track["bpm"]
    bar = 4 * per
    bt = [float(x) for x in track["bar_times"]]
    snap = snapper(kicks, per)
    nb = len(bt)
    segs, bars = [], []
    cur, pos = 0.0, 0.0                               # source time / edited time of the current play run

    def play_to(t, b_from, b_to):
        nonlocal cur, pos
        segs.append((cur, t, "play"))
        for b in range(b_from, b_to):
            if bt[b] >= cur - 1e-6 and bt[b] < t - 1e-6:
                bars.append((pos + bt[b] - cur, b, True))
        pos += t - cur
        cur = t

    b_done = 0
    for p, kind in plan:
        if p >= nb or p < 2:
            continue
        t = snap(bt[p])
        if t <= cur + 2 * bar or t >= dur - bar:
            continue
        play_to(t, b_done, p)
        b_done = p
        if kind in ("back1", "back2"):
            k = 1 if kind == "back1" else 2
            for j in range(k):
                a = t - (k - j) * bar
                segs.append((a, a + bar, "chop"))
                bars.append((pos, p - k + j, True))
                pos += bar
        elif kind == "quarter":                       # the next downbeat: ch - ch - ch - (ch)
            for j in range(3):
                segs.append((t, t + per, "chop"))
            segs.append((t, t + per / 2, "chop"))
            segs.append((None, per / 2, "rest"))
            bars.append((pos, None, False))
            pos += bar
        elif kind == "roll":                          # the phrase's last beat: 2 quarters, 2 8ths, 4 16ths
            a = t - per
            for L, n_ in ((per, 2), (per / 2, 2), (per / 4, 4)):
                for _ in range(n_):
                    segs.append((a, a + L, "chop"))
            bars.append((pos, None, False))
            pos += bar
    play_to(dur, b_done, nb)
    return segs, bars
