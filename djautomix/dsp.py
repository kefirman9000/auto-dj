"""
DSP building blocks: tempo time-maps, variable-speed WSOLA time stretching
(keylock), variable-speed resampling (vinyl mode), band splitting,
filter sweeps and the transition / build-up effects.
"""
import numpy as np
import scipy.signal as sps

try:  # Rubber Band (studio-quality stretcher) via Spotify's pedalboard
    import pedalboard as _pb
    _HAVE_RB = True
except Exception:
    _HAVE_RB = False

SR = 44100


# ======================================================== tempo time-map
class TimeMap:
    """Maps a track's native time to mix time for a piecewise-linear
    playback-speed profile defined over native time.

    speed > 1 plays faster (shorter in the mix)."""

    STEP = 0.01  # seconds of native time per integration step

    def __init__(self, play_from, mix_start, points, end):
        self.play_from = float(play_from)
        self.mix_start = float(mix_start)
        self.points = sorted((float(t), float(s)) for t, s in points)
        self.end = float(end)
        self._build()

    def _build(self):
        n = max(2, int((self.end - self.play_from) / self.STEP) + 2)
        self.nat = self.play_from + np.arange(n) * self.STEP
        ts = [p[0] for p in self.points]
        ss = [p[1] for p in self.points]
        self.spd = np.interp(self.nat, ts, ss)
        inv = 1.0 / self.spd
        cum = np.concatenate([[0.0], np.cumsum((inv[1:] + inv[:-1]) * 0.5 * self.STEP)])
        self.mix = self.mix_start + cum

    def speed_at(self, t_nat):
        return float(np.interp(t_nat, [p[0] for p in self.points], [p[1] for p in self.points]))

    def nat_to_mix(self, t_nat):
        t_nat = np.asarray(t_nat, float)
        out = np.interp(t_nat, self.nat, self.mix)
        # linear extrapolation past the integrated range
        hi = t_nat > self.nat[-1]
        if np.any(hi):
            out = np.where(hi, self.mix[-1] + (t_nat - self.nat[-1]) / self.spd[-1], out)
        lo = t_nat < self.nat[0]
        if np.any(lo):
            out = np.where(lo, self.mix[0] - (self.nat[0] - t_nat) / self.spd[0], out)
        return out if out.ndim else float(out)

    def mix_to_nat(self, t_mix):
        t_mix = np.asarray(t_mix, float)
        out = np.interp(t_mix, self.mix, self.nat)
        hi = t_mix > self.mix[-1]
        if np.any(hi):
            out = np.where(hi, self.nat[-1] + (t_mix - self.mix[-1]) * self.spd[-1], out)
        lo = t_mix < self.mix[0]
        if np.any(lo):
            out = np.where(lo, self.nat[0] - (self.mix[0] - t_mix) * self.spd[0], out)
        return out if out.ndim else float(out)

    def with_points(self, points):
        return TimeMap(self.play_from, self.mix_start, points, self.end)


# ======================================================== time stretching
def wsola(x, in_pos, n_out, frame=2048, tol=512):
    """Variable-rate WSOLA.

    x       : (N, C) float32 input
    in_pos  : function(k_out_frame_start_sample) -> desired input sample position
              given as an array of desired input positions for each output hop
    n_out   : number of output samples
    """
    hop = frame // 2
    win = np.hanning(frame + 1)[:frame].astype(np.float32)  # periodic hann, sums to 1 at 50%
    n_frames = int(np.ceil(n_out / hop)) + 1
    N, C = x.shape
    pad = frame + tol * 2
    xp = np.concatenate([np.zeros((pad, C), np.float32), x, np.zeros((pad, C), np.float32)])
    mono = xp.mean(axis=1)
    out = np.zeros((n_frames * hop + frame, C), np.float32)
    desired = np.asarray(in_pos, float)
    prev = int(round(desired[0])) - frame // 2 + pad
    for k in range(n_frames):
        # desired[k] = input position that should sound at the CENTRE of output frame k
        target = int(round(desired[min(k, len(desired) - 1)])) - frame // 2 + pad
        if k == 0:
            pos = target
        else:
            # natural continuation of previous frame
            nat = prev + hop
            lo = max(0, target - tol)
            hi = min(len(xp) - frame, target + tol)
            if hi <= lo:
                pos = max(0, min(len(xp) - frame, target))
            else:
                ref = mono[nat:nat + hop]
                seg = mono[lo:hi + hop]
                if len(ref) == hop and len(seg) >= hop and np.any(ref):
                    c = sps.correlate(seg, ref, mode="valid", method="fft")
                    pos = lo + int(np.argmax(c))
                else:
                    pos = target
        pos = max(0, min(len(xp) - frame, pos))
        out[k * hop:k * hop + frame] += xp[pos:pos + frame] * win[:, None]
        prev = pos
    return out[:n_out]


def render_track_audio(x, tmap, mix_t0, mix_t1, keylock=True, pitch_pts=None):
    """Render native audio x (N,C) for mix-time range [mix_t0, mix_t1)
    following the track's time-map. pitch_pts: [(mix_time, semitones)] for
    key shifting / key glides. Returns (n, C)."""
    n_out = int(round((mix_t1 - mix_t0) * SR))
    if n_out <= 0:
        return np.zeros((0, x.shape[1]), np.float32)
    pitched = bool(pitch_pts) and any(abs(p[1]) > 1e-3 for p in pitch_pts)
    if keylock or pitched:
        if not (np.allclose(tmap.spd, 1.0, atol=1e-5) and not pitched) and _HAVE_RB:
            return _render_rubberband(x, tmap, mix_t0, n_out, pitch_pts if pitched else None)
    if pitched:
        return _render_pitched(x, tmap, mix_t0, n_out, pitch_pts)
    # constant-speed-1 fast path
    nat0 = tmap.mix_to_nat(mix_t0)
    spds = tmap.spd
    if np.allclose(spds, 1.0, atol=1e-5):
        s = int(round(nat0 * SR))
        seg = np.zeros((n_out, x.shape[1]), np.float32)
        a, b = max(0, s), min(len(x), s + n_out)
        if b > a:
            seg[a - s:b - s] = x[a:b]
        return seg
    if keylock:
        hop = 1024
        lead = hop  # pre-roll so the first output samples get full overlap
        n_frames = int(np.ceil((n_out + lead) / hop)) + 2
        tm = (mix_t0 - lead / SR) + (np.arange(n_frames) * hop + hop) / SR
        pos = tmap.mix_to_nat(tm) * SR
        return wsola(x, pos, n_out + lead)[lead:]
    # vinyl: variable-rate resampling (pitch follows speed)
    tm = mix_t0 + np.arange(n_out) / SR
    pos = tmap.mix_to_nat(tm) * SR
    out = np.zeros((n_out, x.shape[1]), np.float32)
    idx = np.arange(len(x))
    for c in range(x.shape[1]):
        out[:, c] = np.interp(pos, idx, x[:, c], left=0, right=0)
    return out


# ======================================================== filters
_SOS_CACHE = {}


def _sos(kind, fc, order=2):
    key = (kind, int(fc), order)
    s = _SOS_CACHE.get(key)
    if s is None:
        fc = float(np.clip(fc, 20, SR / 2 - 200))
        s = sps.butter(order, fc, btype="lowpass" if kind == "lp" else "highpass", fs=SR, output="sos")
        _SOS_CACHE[key] = s
    return s


def split_bands(x, fc=180.0):
    sos = sps.butter(4, fc, btype="lowpass", fs=SR, output="sos")
    low = sps.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    return low, (x - low).astype(np.float32)


def filter_sweep(x, kind, freqs, block=512):
    """Time-varying 2nd-order filter. freqs: per-sample cutoff array (len(x))."""
    out = np.empty_like(x)
    zi = None
    n = len(x)
    for s in range(0, n, block):
        e = min(n, s + block)
        fc = float(np.exp(np.mean(np.log(np.maximum(freqs[s:e], 20)))))
        # quantise to limit cache size
        fc = float(np.exp(np.round(np.log(fc) * 40) / 40))
        sos = _sos(kind, fc)
        if zi is None:
            zi = np.zeros((sos.shape[0], 2, x.shape[1]))
        out[s:e], zi = sps.sosfilt(sos, x[s:e], axis=0, zi=zi)
    return out


def fade(n, kind="in", curve="lin"):
    t = np.linspace(0, 1, n, dtype=np.float32)
    if curve == "pow":
        t = np.sin(t * np.pi / 2)
    return t if kind == "in" else t[::-1]


# ======================================================== effects
rng = np.random.default_rng(7)


def fx_riser(n, beat):
    """White-noise riser with rising band-pass and swelling level."""
    noise = rng.standard_normal((n, 2)).astype(np.float32) * 0.25
    t = np.linspace(0, 1, n)
    freqs = 300 * (12000 / 300) ** (t ** 1.6)
    y = filter_sweep(noise, "hp", freqs * 0.5)
    y = filter_sweep(y, "lp", np.minimum(freqs * 2.5, 18000))
    env = (t ** 2.2)[:, None].astype(np.float32)
    return y * env * 0.9


def _snare_hit(n, pitch=1.0):
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * 185 * pitch * t) * np.exp(-t * 35)
    noise = rng.standard_normal(n) * np.exp(-t * 22)
    s = (0.45 * body + 0.6 * noise).astype(np.float32)
    s = sps.sosfilt(sps.butter(2, 900, "hp", fs=SR, output="sos"), s).astype(np.float32)
    return s


def fx_snare_roll(n, beat):
    """Accelerating snare roll: 1/4 -> 1/8 -> 1/16 -> 1/32 with crescendo."""
    out = np.zeros((n, 2), np.float32)
    total = n / SR
    t = 0.0
    while t < total:
        frac = t / total
        if frac < 0.5:
            step = beat
        elif frac < 0.75:
            step = beat / 2
        elif frac < 0.9:
            step = beat / 4
        else:
            step = beat / 8
        s = int(t * SR)
        L = min(int(SR * 0.25), n - s)
        if L > 0:
            hit = _snare_hit(L, 1.0 + frac * 0.6) * (0.25 + 0.75 * frac ** 1.5)
            out[s:s + L, 0] += hit
            out[s:s + L, 1] += hit
        t += step
    return out * 0.8


def fx_stutter(src, n, beat):
    """Beat-repeat roll. src: audio starting at the stutter region start."""
    out = np.zeros((n, src.shape[1]), np.float32)
    total = n / SR
    plan = [(0.5, 1.0), (0.75, 0.5), (0.875, 0.25), (0.9375, 0.125), (1.01, 0.0625)]
    t = 0.0
    while t < total - 1e-6:
        frac = t / total
        div = next(d for lim, d in plan if frac < lim)
        L = max(32, int(beat * div * SR))
        s = int(t * SR)
        seg = src[:L].copy()
        if len(seg) < L:
            seg = np.pad(seg, ((0, L - len(seg)), (0, 0)))
        f = min(64, L // 4)
        seg[:f] *= fade(f, "in")[:, None]
        seg[-f:] *= fade(f, "out")[:, None]
        e = min(n, s + L)
        out[s:e] += seg[:e - s]
        t += beat * div
    tt = np.linspace(0, 1, n)
    out = filter_sweep(out, "hp", 30 * (800 / 30) ** tt)
    return out * (0.85 + 0.3 * tt[:, None]).astype(np.float32)


def fx_rewind(src_before, n):
    """Vinyl rewind / backspin. src_before: audio leading up to the rewind
    point (the last sample is where the needle starts going backwards)."""
    t = np.linspace(0, 1, n)
    # stop briefly then spin back, accelerating
    speed = np.where(t < 0.08, 1 - t / 0.08, -((np.clip(t - 0.08, 0, None) / 0.92) ** 0.6) * 5.0)
    pos = len(src_before) - 1 + np.cumsum(speed)
    pos = np.clip(pos, 0, len(src_before) - 1)
    idx = np.arange(len(src_before))
    out = np.stack([np.interp(pos, idx, src_before[:, c]) for c in range(src_before.shape[1])], axis=1)
    env = np.ones(n)
    k = int(n * 0.65)
    env[k:] = np.linspace(1, 0, n - k) ** 1.5
    out = out * env[:, None]
    out = filter_sweep(out.astype(np.float32), "hp", np.full(n, 120.0))
    return out.astype(np.float32)


def fx_brake(src_after, n):
    """Tape stop / turntable brake: speed decays from 1 to 0."""
    t = np.linspace(0, 1, n)
    speed = (1 - t) ** 1.3
    pos = np.cumsum(speed)
    pos = np.clip(pos, 0, len(src_after) - 1)
    idx = np.arange(len(src_after))
    out = np.stack([np.interp(pos, idx, src_after[:, c]) for c in range(src_after.shape[1])], axis=1)
    env = np.ones(n)
    k = int(n * 0.8)
    env[k:] = np.linspace(1, 0, n - k)
    return (out * env[:, None]).astype(np.float32)


def fx_echo(src, n, beat, delay_beats=0.75, feedback=0.55):
    """Echo-out tail generated from the last slice of audio."""
    out = np.zeros((n, src.shape[1]), np.float32)
    d = int(beat * delay_beats * SR)
    rep = src.copy()
    k = 1
    g = feedback
    while k * d < n and g > 0.02:
        s = k * d
        e = min(n, s + len(rep))
        rep = filter_sweep(rep, "hp", np.full(len(rep), 150.0 * (1.5 ** k)))
        # ping-pong
        r = rep[:e - s] * g
        if k % 2:
            r = r * np.array([1.0, 0.55], np.float32)
        else:
            r = r * np.array([0.55, 1.0], np.float32)
        out[s:e] += r
        g *= feedback
        k += 1
    return out


def _render_pitched(x, tmap, mix_t0, n_out, pitch_pts):
    """Independent tempo + pitch: WSOLA into an intermediate timeline u where
    du/dt = q(t) (q = pitch ratio), then resample z(u(t)). Reading z q-times
    faster raises the pitch by q while WSOLA keeps the tempo at the time-map's."""
    pts = sorted(pitch_pts)
    pt, ps = [p[0] for p in pts], [p[1] for p in pts]
    lead = 2048 / SR
    dt = 1.0 / 400
    tg = mix_t0 - lead + np.arange(int((n_out / SR + 2 * lead) / dt) + 2) * dt
    qg = 2.0 ** (np.interp(tg, pt, ps) / 12.0)
    ug = np.concatenate([[0.0], np.cumsum((qg[1:] + qg[:-1]) * 0.5 * dt)])
    u_end = ug[-1]
    hop = 1024
    n_z = int(u_end * SR) + 1
    n_frames = int(np.ceil(n_z / hop)) + 2
    uj = (np.arange(n_frames) * hop + hop) / SR      # frame centres (frame = 2*hop)
    tj = np.interp(uj, ug, tg)
    pos = tmap.mix_to_nat(tj) * SR
    z = wsola(x, pos, n_z)
    t_out = mix_t0 + np.arange(n_out) / SR
    u_out = np.interp(t_out, tg, ug) * SR
    idx = np.arange(len(z))
    out = np.empty((n_out, x.shape[1]), np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(u_out, idx, z[:, c])
    return out


def _render_rubberband(x, tmap, mix_t0, n_out, pitch_pts=None):
    """High-quality variable tempo + pitch with Rubber Band.

    Rubber Band's own timing wanders a little when the ratio changes, so an
    extra "pilot" channel of marker clicks is stretched along with the audio;
    finding those markers in the output gives the exact time mapping, and the
    result is re-timed so beats land precisely where the time-map says."""
    pad = 0.75
    nat0 = float(tmap.mix_to_nat(mix_t0)) - pad
    nat1 = float(tmap.mix_to_nat(mix_t0 + n_out / SR)) + pad
    i0, i1 = int(np.floor(nat0 * SR)), int(np.ceil(nat1 * SR))
    C = x.shape[1]
    seg = np.zeros((i1 - i0, C + 1), np.float32)
    a, b = max(0, i0), min(len(x), i1)
    if b > a:
        seg[a - i0:b - i0, :C] = x[a:b]
    n_in = len(seg)
    nat0 = i0 / SR
    # pilot markers every 0.25 s of input
    mark_every = int(0.25 * SR)
    click = np.hanning(48).astype(np.float32)
    mpos = np.arange(mark_every // 2, n_in - 64, mark_every)
    for m in mpos:
        seg[m:m + 48, C] = click
    # per-input-sample controls
    step = 512
    gi = np.arange(0, n_in + step, step)
    gt = nat0 + gi / SR
    spd_g = np.interp(gt, tmap.nat, tmap.spd)
    if pitch_pts:
        pts = sorted(pitch_pts)
        pitch_g = np.interp(tmap.nat_to_mix(gt), [p[0] for p in pts], [p[1] for p in pts])
    else:
        pitch_g = np.zeros_like(gt)
    idx = np.arange(n_in)
    sf_arg = float(spd_g[0]) if np.ptp(spd_g) < 1e-6 else np.interp(idx, gi, spd_g).astype(np.float64)
    ps_arg = float(pitch_g[0]) if np.ptp(pitch_g) < 1e-6 else np.interp(idx, gi, pitch_g).astype(np.float64)
    y = _pb.time_stretch(np.ascontiguousarray(seg.T), float(SR), stretch_factor=sf_arg,
                         pitch_shift_in_semitones=ps_arg, high_quality=True,
                         transient_mode="crisp", preserve_formants=False).T
    # where each marker should be in the mix vs where it actually ended up
    m_start = float(tmap.nat_to_mix(nat0))
    m_end = float(tmap.nat_to_mix(nat0 + n_in / SR))
    scale = len(y) / max(1.0, (m_end - m_start) * SR)
    target = tmap.nat_to_mix(nat0 + (mpos + 24) / SR)          # mix seconds
    guess = (target - m_start) * SR * scale                     # output samples
    pilot = np.abs(y[:, C])
    env = sps.lfilter([1.0 / 32] * 32, [1.0], pilot)
    found_out, found_mix = [], []
    win = int(0.09 * SR)
    for g, tmix in zip(guess, target):
        lo, hi = int(max(0, g - win)), int(min(len(env), g + win))
        if hi - lo < 64:
            continue
        k = lo + int(np.argmax(env[lo:hi]))
        if env[k] > 0.05:
            found_out.append(k - 16)            # undo the moving-average delay
            found_mix.append(tmix)
    t_out = mix_t0 + np.arange(n_out) / SR
    fo, fm = np.array(found_out, float), np.array(found_mix, float)
    if len(fo) >= 4 and np.all(np.diff(fo) > 0):
        src = np.interp(t_out, fm, fo,
                        left=None, right=None)
        # linear extrapolation outside the marker span
        sl = (fo[-1] - fo[0]) / max(1e-9, fm[-1] - fm[0])
        src = np.where(t_out < fm[0], fo[0] - (fm[0] - t_out) * sl, src)
        src = np.where(t_out > fm[-1], fo[-1] + (t_out - fm[-1]) * sl, src)
    else:
        src = (t_out - m_start) * SR * scale
    out = np.empty((n_out, C), np.float32)
    yi = np.arange(len(y))
    for c in range(C):
        out[:, c] = np.interp(src, yi, y[:, c], left=0.0, right=0.0)
    return out


# ======================================================== master limiter
class Limiter:
    """Look-ahead peak limiter (stateful, so audio can be fed in chunks).

    Gain drops just before a peak (look-ahead) and recovers with a release
    time, keeping the output under `ceiling` without the distortion a clipper
    adds. Output is delayed by the look-ahead (see .latency)."""

    BLOCK = 64

    def __init__(self, ceiling_db=-0.5, lookahead_ms=5.0, release_ms=120.0):
        self.ceiling = 10 ** (ceiling_db / 20)
        self.la = int(round(lookahead_ms / 1000 * SR / self.BLOCK)) * self.BLOCK
        self.latency = self.la
        self.rel_step = self.BLOCK / (release_ms / 1000 * SR)     # max gain rise per block
        self.delay = np.zeros((self.la, 2), np.float32)
        self.pending = np.zeros((0, 2), np.float32)
        self.g_prev = 1.0
        self.req_prev = 1.0

    def process(self, x):
        x = np.concatenate([self.pending, np.asarray(x, np.float32)])
        n = (len(x) // self.BLOCK) * self.BLOCK
        self.pending = x[n:]
        x = x[:n]
        if n == 0:
            return np.zeros((0, 2), np.float32)
        z = np.concatenate([self.delay, x])          # z[i] is output sample i (delayed by la)
        self.delay = z[-self.la:] if self.la else self.delay
        B = self.BLOCK
        nb = n // B
        # peak of each block of the *input* side (look-ahead) and of the delayed side
        pk_in = np.abs(z[self.la:self.la + n]).reshape(nb, B, 2).max(axis=(1, 2))
        pk_out = np.abs(z[:n]).reshape(nb, B, 2).max(axis=(1, 2))
        req = np.minimum(1.0, self.ceiling / np.maximum(np.maximum(pk_in, pk_out), 1e-9))
        g = np.empty(nb + 1)
        g[0] = self.g_prev
        prev_req = self.req_prev
        for k in range(nb):
            r = min(req[k], prev_req)                 # look-behind one block
            gk = min(r, g[k] + self.rel_step)
            g[k + 1] = gk
            prev_req = req[k]
        self.g_prev, self.req_prev = g[-1], req[-1]
        # per-sample gain: ramp between block gains (never above either neighbour's requirement)
        ramps = np.linspace(0, 1, B, endpoint=False)
        gs = (g[:-1, None] * (1 - ramps) + g[1:, None] * ramps).reshape(-1)
        out = z[:n] * gs[:, None]
        return np.clip(out, -self.ceiling, self.ceiling).astype(np.float32)

    def flush(self):
        tail = np.concatenate([self.pending, np.zeros((self.la + self.BLOCK, 2), np.float32)])
        return self.process(tail)
