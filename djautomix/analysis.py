"""
Track analysis: tempo, beat grid, downbeats, bars, key, loudness and
musical section detection (intro / verse / build / drop / breakdown / outro).
"""
import hashlib
import json
import os

import numpy as np
import librosa
import scipy.ndimage
import scipy.signal

ANALYSIS_VERSION = 18
SR = 22050
HOP = 512

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".djautomix_cache")

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# Camelot wheel numbers, indexed by pitch class
CAMELOT_MAJOR = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}
CAMELOT_MINOR = {9: 8, 4: 9, 11: 10, 6: 11, 1: 12, 8: 1, 3: 2, 10: 3, 5: 4, 0: 5, 7: 6, 2: 7}

HIGH_LABELS = ("Drop", "Chorus")


# ----------------------------------------------------------------- caching
def _cache_path(path):
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{ANALYSIS_VERSION}"
    return os.path.join(CACHE_DIR, hashlib.sha1(key.encode()).hexdigest() + ".json")


def analyze_cached(path, use_cache=True, with_edits=True):
    """Analysis (cached) with the user's saved corrections applied."""
    cp = _cache_path(path)
    res = None
    if use_cache and os.path.exists(cp):
        try:
            with open(cp, "r", encoding="utf-8") as f:
                res = json.load(f)
        except Exception:
            res = None
    if res is None:
        res = analyze(path)
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(cp, "w", encoding="utf-8") as f:
                json.dump(res, f)
        except Exception:
            pass
    edits = load_edits(path) if with_edits else None
    return apply_edits(res, edits) if edits else finalize(res)


# ----------------------------------------------------------------- user corrections
EDITS_DIR = os.path.join(CACHE_DIR, "edits")
LABELS = ("Intro", "Build", "Drop", "Breakdown", "Verse", "Chorus", "Outro")


def _edits_path(path):
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"
    return os.path.join(EDITS_DIR, hashlib.sha1(key.encode()).hexdigest() + ".json")


def load_edits(path):
    try:
        with open(_edits_path(path), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_edits(path, edits):
    os.makedirs(EDITS_DIR, exist_ok=True)
    with open(_edits_path(path), "w", encoding="utf-8") as f:
        json.dump(edits, f, indent=1)


def clear_edits(path=None):
    """Remove corrections for one file, or for every file when path is None."""
    if path is None:
        import shutil
        shutil.rmtree(EDITS_DIR, ignore_errors=True)
        return
    try:
        os.remove(_edits_path(path))
    except OSError:
        pass


def _derive_points(res):
    secs = res["sections"]
    nbars = res["nbars"]
    intro = 0
    for s_ in secs:
        if s_["label"] not in ("Intro", "Build"):
            intro = s_["start_bar"]
            break
    res["intro_bars"] = int(intro)
    res["first_drop_bar"] = next((s_["start_bar"] for s_ in secs if s_["label"] in HIGH_LABELS), None)
    out = nbars
    for s_ in reversed(secs):
        if s_["label"] != "Outro":
            out = s_["end_bar"]
            break
    res["outro_start_bar"] = int(out)


def _bar_time(bt, bar_p, k):
    if 0 <= k < len(bt):
        return bt[k]
    return bt[0] + k * bar_p


def apply_edits(res, edits):
    """Apply user corrections: tempo, downbeat, section boundaries/labels, approved drop."""
    r = json.loads(json.dumps(res))  # deep copy
    old_bt = np.array(r["bar_times"])
    old_bar_p = 4 * r["period"]
    old_centers = old_bt[:-1] + old_bar_p / 2
    old_E = np.array(r["bar_energy"][:len(old_centers)])
    grid_changed = False
    if edits.get("bpm"):
        r["bpm"] = round(float(edits["bpm"]), 3)
        r["period"] = 60.0 / r["bpm"]
        grid_changed = True
    if edits.get("downbeat") is not None:
        grid_changed = True
    if grid_changed:
        bar_p = 4 * r["period"]
        d = float(edits["downbeat"]) if edits.get("downbeat") is not None else float(old_bt[0])
        b0 = d - np.floor(d / bar_p) * bar_p
        bt = np.arange(b0, r["duration"] + 1e-6, bar_p)
        r["bar_times"] = [float(t) for t in bt]
        r["nbars"] = len(bt) - 1
        r["beat0"] = float(b0 - np.floor(b0 / r["period"]) * r["period"])
        centers = bt[:-1] + bar_p / 2
        r["bar_energy"] = [round(float(v), 3) for v in np.interp(centers, old_centers, old_E)]
        # carry detected sections over by time if the user didn't redraw them
        if not edits.get("sections"):
            conv = []
            for s_ in res["sections"]:
                sb = int(round((s_["start"] - b0) / bar_p))
                conv.append([max(0, sb), s_["label"]])
            edits = dict(edits, sections=conv)
    bt = r["bar_times"]
    nb = r["nbars"]
    bar_p = 4 * r["period"]
    if edits.get("sections"):
        raw = sorted((int(a), l) for a, l in edits["sections"])
        cleaned = []
        for a, l in raw:
            a = max(0, min(a, nb - 1))
            if cleaned and a <= cleaned[-1][0]:
                cleaned[-1] = (cleaned[-1][0], l)
                continue
            cleaned.append((a, l))
        if cleaned[0][0] != 0:
            cleaned.insert(0, (0, "Intro"))
        E = np.array(r["bar_energy"])
        secs = []
        for k, (a, l) in enumerate(cleaned):
            b = cleaned[k + 1][0] if k + 1 < len(cleaned) else nb
            secs.append({"start_bar": a, "end_bar": b, "start": float(_bar_time(bt, bar_p, a)),
                         "end": float(_bar_time(bt, bar_p, b)), "label": l,
                         "energy": float(E[a:b].mean()) if b > a else 0.0})
        ev = np.array([s_["energy"] for s_ in secs])
        if len(ev) > 1 and np.ptp(ev) > 0:
            ev = (ev - ev.min()) / np.ptp(ev)
        for s_, e in zip(secs, ev):
            s_["energy"] = round(float(e), 3)
        r["sections"] = secs
    if edits.get("drop_bar") is not None:
        r = set_drop(r, int(edits["drop_bar"]))
    _derive_points(r)
    r["edited"] = True
    r["drop_approved"] = bool(edits.get("approved"))
    return finalize(r)


def set_drop(r, bar):
    """Make `bar` the start of the first drop (splitting sections as needed);
    everything before it becomes Intro/Build."""
    secs = r["sections"]
    starts = [(s_["start_bar"], s_["label"]) for s_ in secs]
    starts = [(a, l) for a, l in starts if a != bar]
    starts.append((bar, "Drop"))
    starts.sort()
    out = []
    for a, l in starts:
        if a < bar:
            l = "Intro"
        out.append([a, l])
    # with two or more sections before the drop, the last short one is the build
    prev = [i for i, (a, _) in enumerate(out) if a < bar]
    if len(prev) > 1 and bar - out[prev[-1]][0] <= 16:
        out[prev[-1]][1] = "Build"
    return apply_edits_sections(r, out)


def apply_edits_sections(r, sections):
    # rebuild sections on the existing grid
    bt, nb, bar_p = r["bar_times"], r["nbars"], 4 * r["period"]
    E = np.array(r["bar_energy"])
    secs = []
    for k, (a, l) in enumerate(sections):
        b = sections[k + 1][0] if k + 1 < len(sections) else nb
        if b <= a:
            continue
        secs.append({"start_bar": int(a), "end_bar": int(b), "start": float(_bar_time(bt, bar_p, a)),
                     "end": float(_bar_time(bt, bar_p, b)), "label": l,
                     "energy": float(E[a:b].mean())})
    ev = np.array([s_["energy"] for s_ in secs])
    if len(ev) > 1 and np.ptp(ev) > 0:
        ev = (ev - ev.min()) / np.ptp(ev)
    for s_, v in zip(secs, ev):
        s_["energy"] = round(float(v), 3)
    r = dict(r, sections=secs)
    _derive_points(r)
    return r


# ----------------------------------------------------------------- drop confidence
def drop_candidates(r, k=4):
    """Bars where the arrangement energy jumps up the most (likely drops)."""
    E = np.array(r["bar_energy"])
    n = len(E)
    cands = []
    for b in range(4, n - 4):
        jump = E[b:b + 4].mean() - E[max(0, b - 8):b].mean()
        if jump <= 0.05:
            continue
        sc = jump * (1.25 if b % 8 == 0 else 1.1 if b % 4 == 0 else 1.0)
        cands.append((sc, b))
    cands.sort(reverse=True)
    out = []
    for sc, b in cands:
        if all(abs(b - o) >= 6 for _, o in out):
            out.append((round(float(sc), 3), int(b)))
        if len(out) >= k:
            break
    return [{"bar": b, "score": sc, "time": float(r["bar_times"][b]) if b < len(r["bar_times"]) else 0.0}
            for sc, b in out]


def finalize(r):
    """Attach drop confidence + candidates (cheap, works on cached results)."""
    r = dict(r)
    r["drop_candidates"] = drop_candidates(r)
    fd = r.get("first_drop_bar")
    if r.get("drop_approved"):
        conf = 1.0
    elif fd is None:
        conf = 0.0
    else:
        E = np.array(r["bar_energy"])
        spread = max(0.08, float(np.percentile(E, 90) - np.percentile(E, 10)))
        jump = E[fd:fd + 4].mean() - E[max(0, fd - 8):fd].mean() if fd >= 4 else 0.0
        conf = float(np.clip((jump / spread - 0.3) / 0.5, 0, 1))
        if fd % 4:
            conf *= 0.8
        others = [c for c in r["drop_candidates"] if abs(c["bar"] - fd) >= 6 and c["bar"] < fd]
        if others and jump > 0 and others[0]["score"] > 1.05 * jump:
            conf *= 0.6   # a similar-looking jump earlier in the track
        highs = [s_ for s_ in r["sections"] if s_["label"] in HIGH_LABELS]
        if highs and sum(h["end_bar"] - h["start_bar"] for h in highs) > 0.8 * r["nbars"]:
            conf *= 0.5   # nearly the whole track looks like one drop
    r["drop_confidence"] = round(conf, 2)
    grid_ok = r.get("downbeat_confidence", 1.0) >= 0.2 or r.get("edited")
    r["drop_uncertain"] = (conf < 0.5 or not grid_ok) and not r.get("drop_approved")
    return r


# ----------------------------------------------------------------- helpers
def camelot(pc, mode):
    if mode == "major":
        return f"{CAMELOT_MAJOR[pc]}B"
    return f"{CAMELOT_MINOR[pc]}A"


def detect_key(y, sr):
    y_h = librosa.effects.harmonic(y, margin=2.0)
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=HOP * 4)
    prof = chroma.mean(axis=1)
    prof = (prof - prof.mean()) / (prof.std() + 1e-9)
    best = (-2, 0, "major")
    for pc in range(12):
        for mode, p in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            ref = np.roll(p, pc)
            ref = (ref - ref.mean()) / ref.std()
            c = float(np.corrcoef(prof, ref)[0, 1])
            if c > best[0]:
                best = (c, pc, mode)
    _, pc, mode = best
    return {"key": KEY_NAMES[pc] + ("m" if mode == "minor" else ""),
            "pc": pc, "mode": mode, "camelot": camelot(pc, mode),
            "key_confidence": round(best[0], 3)}


TEMPO_MIN, TEMPO_MAX = 89.5, 189.5   # DJ convention: 70 -> 140 (dubstep), 87 -> 174 (DnB)


def choose_tempo(bpm0, env):
    """Resolve octave / triplet errors. Each candidate is scored by how
    periodic the onset envelope is at 1, 2, 4 and 8 beats of that tempo
    (true tempos have strong beat, half-bar and bar periodicity)."""
    fps = SR / HOP
    n = len(env)
    e = env - env.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, 2 * n)) ** 2)[:n]
    ac = ac / (ac[0] + 1e-9)

    def at(lag_s):
        l = lag_s * fps
        i = int(round(l))
        if i + 2 >= n:
            return 0.0
        return float(ac[max(1, i - 2):i + 3].max())

    cands = set()
    for k in (1, 2, 0.5, 1.5, 2 / 3, 4 / 3, 3 / 4, 3, 1 / 3):
        b = bpm0 * k
        while b < TEMPO_MIN:
            b *= 2
        while b >= TEMPO_MAX:
            b /= 2
        cands.add(round(b, 3))
    best, best_s = bpm0, -1e9
    for b in sorted(cands):
        p = 60.0 / b
        sc = 1.0 * at(p) + 1.0 * at(2 * p) + 1.5 * at(4 * p) + 1.0 * at(8 * p) + 0.5 * at(16 * p)
        if sc > best_s:
            best, best_s = b, sc
    return best


def kick_onsets(y, sr):
    """Kick-drum attack times (s), ~6 ms resolution: onsets of the signal below 120 Hz."""
    import scipy.signal as sps
    try:
        lo = sps.sosfilt(sps.butter(4, 120, fs=sr, output="sos"), y).astype(np.float32)
        return librosa.onset.onset_detect(y=lo, sr=sr, units="time", hop_length=128)
    except Exception:
        return None


def kick_coherence(kicks, bpm):
    """How consistently the kick onsets (seconds) fall on one phase of a `bpm` grid (0 = random, 1 = all)."""
    if kicks is None or len(kicks) < 16:
        return 0.0
    return float(abs(np.mean(np.exp(2j * np.pi * np.asarray(kicks) * bpm / 60.0))))


def _fit_grid(beat_times, oenv, duration, kicks=None):
    """Fit a constant-tempo beat grid to tracked beats and refine its phase
    against the onset envelope. Returns (period, t0, stability)."""
    if len(beat_times) < 8:
        return 0.5, 0.0, 0.0
    period = float(np.median(np.diff(beat_times)))
    bpm = choose_tempo(60.0 / period, oenv)
    # Comb search: find (period, phase) maximising onset strength on the grid.
    frame_t = librosa.frames_to_time(np.arange(len(oenv)), sr=SR, hop_length=HOP)
    env = oenv / (oenv.max() + 1e-9)

    def search(bpms, nph):
        best = (-1.0, bpm, 0.0)
        for b in bpms:
            p = 60.0 / b
            n = int((duration - p) / p)
            if n < 4:
                continue
            ks = np.arange(n) * p
            phases = np.linspace(0, p, nph, endpoint=False)
            G = phases[:, None] + ks[None, :]
            sc = np.interp(G, frame_t, env).mean(axis=1)
            i = int(np.argmax(sc))
            if sc[i] > best[0]:
                best = (float(sc[i]), float(b), float(phases[i]))
        return best

    _, b1, _ = search(np.arange(bpm * 0.97, bpm * 1.03, 0.05), 48)
    s2, b2, ph = search(np.arange(b1 - 0.1, b1 + 0.1, 0.005), 160)

    # triplet check: a grid at 4/3 or 2/3 of the real tempo only meets the beat every 3rd beat, so the
    # tempo whose grid sits on far more of the onsets wins (each folded into the same DJ tempo range)
    def fold(b):
        while b < TEMPO_MIN:
            b *= 2
        while b >= TEMPO_MAX:
            b /= 2
        return b

    def kpeak(b, width):
        """The tempo near b where the kicks line up best (0.002 BPM steps) -> (coherence, bpm)."""
        bs = np.arange(b - width, b + width, 0.002)
        cs = [kick_coherence(kicks, x) for x in bs]
        i = int(np.argmax(cs))
        return cs[i], float(bs[i])

    switched = False
    if kicks is not None and len(kicks) >= 32:
        k0, kb = kpeak(b2, 0.3)
        best = (k0, kb)
        # every tempo in the DJ range, scored by how well the kicks line up with it (catches 4:3, 2:3, 4:5...)
        kt = np.asarray(kicks, float)
        grid = np.arange(TEMPO_MIN, TEMPO_MAX, 0.05)
        sc = np.abs(np.exp(2j * np.pi * np.outer(grid / 60.0, kt)).mean(axis=1))
        for i in np.argsort(sc)[::-1][:5]:
            c = float(grid[i])
            if abs(c / b2 - 1) < 0.02 or abs(c / b2 - 2) < 0.04 or abs(c / b2 - 0.5) < 0.01:
                continue
            kc, cb = kpeak(c, 0.1)
            if os.environ.get("DJAM_DEBUG"):
                print(f"  tempo {b2:.2f} kicks {k0:.3f} @ {kb:.3f}; scan -> {cb:.3f} kicks {kc:.3f}")
            if kc > best[0] * 1.4 and kc > 0.1:
                best = (kc, cb)
        if best[1] != kb:
            # swing: swung kicks sit on triplet positions, so a grid 1.5x the real beat can fit them best;
            # when 2/3 of the new tempo fits nearly as well, that slower one is the beat
            alt = best[1] * 2 / 3
            if alt >= TEMPO_MIN * 0.98:
                ka, ab = kpeak(alt, 0.1)
                if os.environ.get("DJAM_DEBUG"):
                    print(f"  swing check: {best[1]:.3f} ({best[0]:.3f}) vs {ab:.3f} ({ka:.3f})")
                if ka >= 0.55 * best[0] and ka > 0.1:
                    best = (ka, ab)
        if best[1] != kb:
            b2 = best[1]                  # triplet / 4:3 error: the kicks only meet the old grid every 3rd beat
            switched = True
        elif k0 > 0.05:
            b2 = kb                       # fine tempo from the kicks: the whole song's worth of them, no drift
    # snap to a "nice" tempo (most produced music is integer BPM), but only when the grid would drift
    # less than ~15 ms over the whole song or the kicks fit it just as well
    kb_c = kick_coherence(kicks, b2)
    for nice in (float(round(b2)), round(b2 * 2) / 2):
        if duration * abs(1 - b2 / nice) < 0.015 or (kb_c > 0.05 and kick_coherence(kicks, nice) >= 0.985 * kb_c):
            b2 = nice
            break
    _, b2, ph = search([b2], 400)
    if switched and kicks is not None and len(kicks) >= 32:
        # the grid's phase came from a search led by the wrong tempo: put the beats where the kicks are
        kt = np.asarray(kicks, float)
        z = np.mean(np.exp(2j * np.pi * kt * b2 / 60.0))
        if abs(z) > 0.1:
            ph = (np.angle(z) / (2 * np.pi)) * 60.0 / b2
    period = 60.0 / b2
    t0 = ph % period
    grid = np.arange(t0, duration, period)
    if len(grid):
        d = np.abs(beat_times[:, None] - grid[None, :]).min(axis=1)
        stability = float((d < 0.05).mean())
    else:
        stability = 0.0
    return period, t0, stability


def k_weighting(y, sr):
    """ITU-R BS.1770 K-weighting (high shelf + RLB high-pass), any sample rate."""
    import scipy.signal as sg

    def biquad(kind, fc, q, gain_db=0.0):
        A = 10 ** (gain_db / 40)
        w = 2 * np.pi * fc / sr
        cw, sw = np.cos(w), np.sin(w)
        al = sw / (2 * q)
        if kind == "shelf":
            b = [A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * cw),
                 A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * al)]
            a = [(A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * cw),
                 (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * al]
        else:
            b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
            a = [1 + al, -2 * cw, 1 - al]
        return np.array(b) / a[0], np.array(a) / a[0]

    b1, a1 = biquad("shelf", 1681.97, 0.7072, 3.9998)
    b2, a2 = biquad("hp", 38.135, 0.5003)
    return sg.lfilter(b2, a2, sg.lfilter(b1, a1, y))


def k_weighted_bar_loudness(y, sr, bar_times):
    """Perceived loudness (LUFS-style, mono) of every bar."""
    yk = k_weighting(y, sr)
    out = []
    for a, b in zip(bar_times[:-1], bar_times[1:]):
        seg = yk[int(max(0, a) * sr):int(max(0, b) * sr)]
        ms = float(np.mean(seg ** 2)) if len(seg) else 0.0
        out.append(-0.691 + 10 * np.log10(ms + 1e-12))
    return np.maximum(np.array(out), -70.0)


def _band_env(y, sr, lo_hz, hi_hz, frame=64):
    """Attack envelope of a frequency band: positive log-energy flux at ~3 ms frames."""
    import scipy.signal as sg
    if lo_hz <= 0:
        sos = sg.butter(4, hi_hz, "lowpass", fs=sr, output="sos")
    else:
        sos = sg.butter(4, [lo_hz, hi_hz], "bandpass", fs=sr, output="sos")
    b = sg.sosfilt(sos, y)
    n = len(b) // frame
    e = np.log1p(100 * (b[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    d = np.diff(e, prepend=e[0])
    d[d < 0] = 0
    return d / (d.max() + 1e-9), frame / sr


def refine_phase(y, sr, period, t0):
    """Shift the grid so beats sit on the actual kick/snare attacks."""
    lo, fdt = _band_env(y, sr, 0, 150)
    mid, _ = _band_env(y, sr, 150, 4000)
    env = lo + mid
    ft = np.arange(len(env)) * fdt
    bins = 240
    ph = (((ft - t0) / period) % 1.0 * bins).astype(int) % bins
    h = np.bincount(ph, weights=env, minlength=bins)
    k = np.convolve(np.r_[h[-4:], h, h[:4]], np.hanning(9) / np.hanning(9).sum(), "valid")
    off = int(np.argmax(k)) / bins
    if off > 0.5:
        off -= 1.0
    if abs(off) <= 0.3:
        t0 = t0 + off * period
    return t0 % period


def _beat_levels(sig, sr, grid):
    n = len(grid) - 1
    v = np.array([np.sqrt(np.mean(sig[int(grid[i] * sr):int(grid[i + 1] * sr)] ** 2) + 1e-12)
                  for i in range(n)])
    f = 20 * np.log10(v + 1e-9)
    return np.maximum(f, f.max() - 40)          # ignore digital silence / fades


def change_events(f, max_events=16):
    """Beats where the arrangement changes, located to the exact beat.
    Returns [(beat_index, strength_dB)]."""
    n = len(f)
    L = np.zeros(n)
    for i in range(8, n - 8):
        L[i] = np.median(f[i:i + 8]) - np.median(f[i - 8:i])
    A = np.abs(L)
    ev = []
    for i in np.argsort(-A):
        if A[i] < 2.5 or len(ev) >= max_events:
            break
        if any(abs(i - e) <= 6 for e, _ in ev):
            continue
        sgn = np.sign(L[i])
        # pinpoint: the single biggest step in the right direction nearby
        best, bi = -1e9, i
        for j in range(max(1, i - 4), min(n, i + 5)):
            st = sgn * (np.mean(f[j:j + 2]) - np.mean(f[max(0, j - 2):j]))
            if st > best:
                best, bi = st, j
        ev.append((bi, float(A[i])))
    return ev


def find_downbeat_phase(y, sr, grid, period):
    """Pick which beat of each group of 4 is the bar start.

    Main cue: arrangement changes (drops, breakdowns, builds) start on bar
    lines. Tie-breakers: kick on 1, snare/clap (2/4, or 3 in half-time) not on 1."""
    n = len(grid) - 1
    if n < 24:
        return 0
    import scipy.signal as sg
    sigs = [y,
            sg.sosfilt(sg.butter(4, 150, "lowpass", fs=sr, output="sos"), y),
            sg.sosfilt(sg.butter(4, 4000, "highpass", fs=sr, output="sos"), y)]
    votes = np.zeros(4)
    for sig in sigs:
        f = _beat_levels(sig, sr, grid)
        for bi, w in change_events(f):
            if bi < 8 or bi > n - 16:          # fade-ins / fade-outs aren't phrase-aligned
                continue
            rise = np.median(f[bi:bi + 8]) - np.median(f[max(0, bi - 8):bi]) > 0
            votes[bi % 4] += min(w, 12.0) * (1.0 if rise else 0.5)
    votes = votes / (votes.max() + 1e-9)
    lo, fdt = _band_env(y, sr, 0, 150)
    mid, _ = _band_env(y, sr, 150, 4000)

    def at(env):
        w = max(1, int(0.015 / fdt))
        return np.array([env[max(0, int(g / fdt) - w):int(g / fdt) + w + 1].max() if int(g / fdt) < len(env) else 0
                         for g in grid[:n]])
    kick, snare = at(lo), at(mid) - 0.5 * at(lo)
    k4 = np.array([kick[p::4].mean() for p in range(4)])
    s4 = np.array([snare[p::4].mean() for p in range(4)])
    k4 = (k4 - k4.min()) / (np.ptp(k4) + 1e-9)
    s4 = (s4 - s4.min()) / (np.ptp(s4) + 1e-9)
    total = votes + 0.2 * k4 - 0.15 * s4
    srt = np.sort(total)[::-1]
    find_downbeat_phase.last_confidence = float(np.clip((srt[0] - srt[1]) / (abs(srt[0]) + 1e-9) * 2, 0, 1))
    return int(np.argmax(total))


def _novelty(F, w):
    """Foote checkerboard-kernel novelty on a self-similarity matrix."""
    n = len(F)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    S = Fn @ Fn.T
    g = np.exp(-0.5 * (np.linspace(-1.5, 1.5, 2 * w) ** 2))
    K = np.outer(g, g) * np.outer(np.r_[-np.ones(w), np.ones(w)], np.r_[-np.ones(w), np.ones(w)])
    Sp = np.pad(S, w, mode="edge")
    nov = np.zeros(n)
    for i in range(n):
        nov[i] = (Sp[i:i + 2 * w, i:i + 2 * w] * K).sum()
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + 1e-9)


# ----------------------------------------------------------------- main
def analyze(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / sr
    if duration < 10:
        raise ValueError("Track is too short (< 10 s)")

    # --- tempo + beat grid
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=HOP, n_mels=64, fmax=8000)
    logS = librosa.power_to_db(S)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
    low_on = librosa.onset.onset_strength(S=logS[:10], sr=sr, hop_length=HOP)
    m = min(len(oenv), len(low_on))
    phase_env = oenv[:m] / (oenv.max() + 1e-9) + 1.5 * low_on[:m] / (low_on.max() + 1e-9)
    _, beats = librosa.beat.beat_track(onset_envelope=phase_env, sr=sr, hop_length=HOP,
                                       start_bpm=124, tightness=120, units="time")
    kicks = kick_onsets(y, sr)
    period, t0, stability = _fit_grid(np.asarray(beats), phase_env, duration, kicks)
    grid = np.arange(t0, duration, period)

    # --- precise beat phase: fold kick/snare attacks onto the grid (~3 ms resolution)
    t0 = refine_phase(y, sr, period, t0)
    grid = np.arange(t0, duration, period)
    rms_f = librosa.feature.rms(y=y, hop_length=HOP)[0]
    frame_t = librosa.frames_to_time(np.arange(len(low_on)), sr=sr, hop_length=HOP)

    # --- downbeat (which beat of 4 is "1")
    phase = find_downbeat_phase(y, sr, grid, period)
    downbeat_conf = getattr(find_downbeat_phase, "last_confidence", 1.0)
    downbeats = grid[phase::4]
    bar_period = 4 * period
    # extend grid backwards so bar 0 is at/just before t=0 for pickups
    while downbeats[0] - bar_period >= -0.12 * bar_period:
        downbeats = np.r_[downbeats[0] - bar_period, downbeats]
    bar_times = downbeats
    nbars = len(bar_times) - 1
    if nbars < 8:
        raise ValueError("Could not find enough bars")

    # --- bar-level features
    bar_frames = np.maximum(0, librosa.time_to_frames(bar_times, sr=sr, hop_length=HOP))
    chroma = librosa.feature.chroma_stft(S=np.abs(librosa.stft(y, hop_length=HOP)) ** 2, sr=sr)
    mfcc = librosa.feature.mfcc(S=logS, n_mfcc=14)[1:]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)
    low_e = S[:8].sum(axis=0, keepdims=True)
    Hm, _Pm = librosa.decompose.hpss(S, margin=1.5)
    harm_hi = Hm[8:].sum(axis=0, keepdims=True)      # sustained melodic / vocal content
    harm_lo = Hm[:8].sum(axis=0, keepdims=True)      # sustained bassline
    T = min(chroma.shape[1], mfcc.shape[1], rms_f.shape[0], cent.shape[1], low_e.shape[1], Hm.shape[1])

    def sync(M):
        return librosa.util.sync(M[:, :T], bar_frames, aggregate=np.mean, pad=False)[:, :nbars]

    C = sync(chroma)
    M = sync(mfcc)
    R = sync(rms_f[None, :])[0]
    CE = sync(cent)[0]
    LE = sync(low_e)[0]
    HH = sync(harm_hi)[0]
    HL = sync(harm_lo)[0]
    band_db = sync(logS)                               # (64, nbars)
    fullness = (band_db > (band_db.max(axis=1, keepdims=True) - 18)).mean(axis=0)

    R_db = librosa.amplitude_to_db(R + 1e-6)
    def z(X):
        X = np.atleast_2d(X)
        return ((X.T - X.mean(axis=1)) / (X.std(axis=1) + 1e-9))
    F = np.hstack([z(C) * 0.8, z(M) * 1.0, z(R_db) * 2.0, z(np.log(LE + 1e-9)) * 1.5, z(CE) * 0.7])

    nov = _novelty(F, w=4) if nbars >= 12 else np.zeros(nbars)
    # energy jump novelty
    ej = np.zeros(nbars)
    for i in range(2, nbars - 1):
        ej[i] = abs(R_db[i:i + 2].mean() - R_db[i - 2:i].mean())
    ej = ej / (ej.max() + 1e-9)
    def norm(v):
        v = np.asarray(v, float)
        return (v - v.min()) / (v.max() - v.min() + 1e-9)
    bar_energy = (0.30 * norm(R_db) + 0.25 * norm(np.log(HH + 1e-9)) +
                  0.25 * norm(np.log(HL + 1e-9)) + 0.20 * norm(fullness))
    # arrangement-energy change points (4-bar windows, robust to 1-bar fills)
    ej4 = np.zeros(nbars)
    for i in range(4, nbars - 3):
        ej4[i] = abs(np.median(bar_energy[i:i + 4]) - np.median(bar_energy[i - 4:i]))
    ej4 = ej4 / (ej4.max() + 1e-9)
    novelty = 0.45 * nov + 0.2 * ej + 0.35 * ej4

    # --- peak picking + phrase snapping
    thresh = novelty.mean() + 0.35 * novelty.std()
    peaks = [i for i in range(2, nbars - 2)
             if novelty[i] >= thresh and novelty[i] == novelty[max(0, i - 2):i + 3].max()]
    bounds = []
    for p in peaks:
        cands = [(novelty[c] * (1.25 if c % 4 == 0 else 1.0) * (1.15 if c % 8 == 0 else 1.0), c)
                 for c in range(max(1, p - 1), min(nbars - 1, p + 2))]
        bounds.append(max(cands)[1])
    bounds = sorted(set(bounds))
    # enforce minimum section length of 4 bars (keep the stronger boundary)
    cleaned = []
    for b in bounds:
        if cleaned and b - cleaned[-1] < 4:
            if novelty[b] > novelty[cleaned[-1]]:
                cleaned[-1] = b
        else:
            cleaned.append(b)
    cleaned = [b for b in cleaned if b >= 4 and nbars - b >= 4]
    edges = [0] + cleaned + [nbars]

    # split overly long sections at strongest internal phrase boundary
    changed = True
    while changed:
        changed = False
        for k in range(len(edges) - 1):
            a, b = edges[k], edges[k + 1]
            if b - a > 40:
                inner = [c for c in range(a + 8, b - 7) if c % 8 == 0] or [a + (b - a) // 2]
                c = max(inner, key=lambda c: novelty[c])
                edges.insert(k + 1, c)
                changed = True
                break

    # --- label sections
    pairs = list(zip(edges[:-1], edges[1:]))
    energy = norm(np.array([bar_energy[a:b].mean() for a, b in pairs]))
    n = len(energy)
    labels = ["Verse"] * n
    # absolute check: a drop must be (nearly) as loud as the loudest part of the
    # song - a quiet intro must not make a medium section look like a drop
    loud_ref = float(np.sort(R_db)[int(len(R_db) * 0.7):].mean())
    sec_db = np.array([R_db[a:b].mean() for a, b in pairs])
    for k in range(n):
        if energy[k] >= 0.75 and sec_db[k] >= loud_ref - 4.5:
            labels[k] = "Drop"
    if "Drop" not in labels and n:
        labels[int(np.argmax(sec_db))] = "Drop"
    highs = [k for k in range(n) if labels[k] == "Drop"]
    first_hi = highs[0] if highs else n
    last_hi = highs[-1] if highs else -1
    # leading sections -> intro (+ build right before the first drop)
    for k in range(first_hi):
        labels[k] = "Intro"
    if first_hi >= 2 or (first_hi == 1 and edges[1] > 16):
        k = first_hi - 1
        a, b = pairs[k]
        r = bar_energy[a:b]
        slope = np.polyfit(np.arange(len(r)), r, 1)[0] if len(r) > 1 else 0
        if first_hi >= 2 or slope > 0.01:
            labels[k] = "Build"
    # trailing sections -> outro
    for k in range(last_hi + 1, n):
        labels[k] = "Outro"
    # middle sections
    for k in range(first_hi + 1, last_hi):
        if labels[k] == "Drop":
            continue
        if energy[k] < 0.45:
            labels[k] = "Breakdown"
        if labels[k + 1] == "Drop":
            a, b = pairs[k]
            r = bar_energy[a:b]
            slope = np.polyfit(np.arange(len(r)), r, 1)[0] if len(r) > 1 else 0
            if slope > 0.01 or (b - a) <= 8 or labels[k] == "Verse":
                labels[k] = "Build"
    # tracks without strong contrast (e.g. pop): call high sections Chorus
    if np.ptp([bar_energy[a:b].mean() for a, b in pairs]) < 0.25:
        labels = ["Chorus" if l == "Drop" else l for l in labels]

    # merge neighbouring sections with the same label (e.g. a long drop split in phrases)
    merged_edges, merged_labels = [edges[0]], []
    for k in range(n):
        if merged_labels and labels[k] == merged_labels[-1]:
            merged_edges[-1] = edges[k + 1]
        else:
            merged_labels.append(labels[k])
            merged_edges.append(edges[k + 1])
    edges, labels = merged_edges, merged_labels
    # a "drop" that starts with a clearly quieter run-up: split the run-up off as Build
    new_edges, new_labels = [edges[0]], []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if labels[k] == "Drop" and b - a >= 12:
            best_j, best_gain = None, 0.0
            for j in range(a + 4, min(b - 8, a + 40) + 1):
                gain = R_db[j:j + 8].mean() - R_db[a:j].mean()
                gain *= 1.15 if (j - a) % 4 == 0 else 1.0
                if gain > best_gain:
                    best_j, best_gain = j, gain
            if best_j is not None and best_gain >= 3.0:
                new_labels += ["Build", "Drop"]
                new_edges += [best_j, b]
                continue
        new_labels.append(labels[k])
        new_edges.append(b)
    me, ml = [new_edges[0]], []
    for k, l in enumerate(new_labels):
        if ml and l == ml[-1]:
            me[-1] = new_edges[k + 1]
        else:
            ml.append(l)
            me.append(new_edges[k + 1])
    edges, labels = me, ml
    n = len(labels)
    # (run after merging so a drop split across phrases is judged as one)

    energy = [bar_energy[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]
    energy = list(norm(np.array(energy))) if len(energy) > 1 else [1.0]

    sections = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        sections.append({"start_bar": int(a), "end_bar": int(b), "start": float(bar_times[a]),
                         "end": float(bar_times[b]), "label": labels[k],
                         "energy": round(float(energy[k]), 3)})

    # --- key points for mixing
    intro_bars = 0
    for s in sections:
        if s["label"] not in ("Intro", "Build"):
            intro_bars = s["start_bar"]
            break
    first_drop_bar = next((s["start_bar"] for s in sections if s["label"] in HIGH_LABELS), None)
    outro_start_bar = nbars
    for s in reversed(sections):
        if s["label"] != "Outro":
            outro_start_bar = s["end_bar"]
            break

    # loudness: rms of the loudest 30% of bars
    loud = np.sort(R_db)[int(len(R_db) * 0.7):]
    loudness_db = float(loud.mean())
    bar_lufs = k_weighted_bar_loudness(y, sr, bar_times)

    key = detect_key(y, sr)
    title = os.path.splitext(os.path.basename(path))[0]
    be = bar_energy
    return {
        "version": ANALYSIS_VERSION,
        "path": os.path.abspath(path),
        "title": title,
        "duration": float(duration),
        "bpm": round(60.0 / period, 2),
        "period": float(period),
        "beat0": float(t0),
        "tempo_stability": round(stability, 3),
        "downbeat_confidence": round(downbeat_conf, 2),
        "bar_times": [float(t) for t in bar_times],
        "nbars": int(nbars),
        "sections": sections,
        "intro_bars": int(intro_bars),
        "first_drop_bar": first_drop_bar,
        "outro_start_bar": int(outro_start_bar),
        "loudness_db": round(loudness_db, 2),
        "bar_lufs": [round(float(v), 2) for v in bar_lufs],
        "bar_energy": [round(float(v), 3) for v in be],
        "avg_energy": round(float(np.mean(be)), 3),
        **key,
    }


# ----------------------------------------------------------------- smart drop picking
class BeatLevels:
    """Per-beat loudness (full band + bass) on a given grid, for snapping clicks."""

    def __init__(self, y, sr, b0, period):
        import scipy.signal as sg
        self.sr, self.b0, self.period = sr, b0, period
        y_low = sg.sosfilt(sg.butter(4, 150, "lowpass", fs=sr, output="sos"), y)
        self.k0 = -int(np.ceil(b0 / period))                 # first beat index (may be < 0)
        n = int((len(y) / sr - b0) / period)
        self.ks = np.arange(self.k0, n)

        def lev(sig):
            out = np.empty(len(self.ks))
            for i, k in enumerate(self.ks):
                a = int(max(0, (b0 + k * period) * sr))
                b = int(max(a + 1, (b0 + (k + 1) * period) * sr))
                seg = sig[a:b]
                out[i] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-7) if len(seg) else -140
            return np.maximum(out, out.max() - 45)
        self.full, self.low = lev(y), lev(y_low)

    def beat_time(self, k):
        return self.b0 + k * self.period

    def rise(self, k):
        """How much louder the music gets starting at beat k (dB, positive = drop-like)."""
        i = k - self.k0
        if i < 2 or i + 2 > len(self.ks):
            return 0.0
        F, L = self.full, self.low
        # the beat itself vs the two before it: sharp, so the beat just before a drop scores low
        # must be louder than the beat right before AND the two before it, so neither
        # the beat after the drop nor a loud fill just before it looks like the start
        s_full = min(F[i] - F[i - 1], F[i] - F[max(0, i - 2):i].mean())
        s_low = min(L[i] - L[i - 1], L[i] - L[max(0, i - 2):i].mean())
        l_full = F[i:i + 8].mean() - F[max(0, i - 8):i].mean()
        return 0.5 * s_full + 0.5 * s_low + 0.3 * l_full


def smart_drop_pick(levels, t_click, bar0_time, window_bars=2.25):
    """Where does the drop the user clicked near actually start?

    Looks at every beat within ~2 bars of the click and scores: how strongly
    the energy/bass jumps there, whether it is a bar line (and phrase start),
    and how close it is to the click. Returns dict(bar, time, on_bar,
    shift_beats, rise_db, reason)."""
    per = levels.period
    bar_p = 4 * per
    kc = int(round((t_click - levels.b0) / per))
    win = int(round(window_bars * 4))
    ks = [k for k in range(kc - win, kc + win + 1) if levels.k0 + 2 <= k < levels.ks[-1] - 2]
    if not ks:
        b = int(round((t_click - bar0_time) / bar_p))
        return {"bar": max(0, b), "time": bar0_time + max(0, b) * bar_p, "on_bar": True,
                "shift_beats": 0, "rise_db": 0.0, "reason": "nearest bar"}
    down_k = int(round((bar0_time - levels.b0) / per))       # a beat index that is a bar line

    def bar_of(k):
        return int(round((levels.beat_time(k) - bar0_time) / bar_p))

    rises = np.array([levels.rise(k) for k in ks])
    rmax = max(1e-6, rises.max())
    best, best_s = None, -1e9
    best_bar, best_bar_s = None, -1e9
    for k, r in zip(ks, rises):
        on_bar = (k - down_k) % 4 == 0
        prox = np.exp(-0.5 * ((levels.beat_time(k) - t_click) / (1.25 * per * 2)) ** 2)
        sc = max(0.0, r) / rmax + 0.45 * prox
        if on_bar:
            b = bar_of(k)
            sc_bar = sc + 0.25 + (0.12 if b % 4 == 0 else 0) + (0.06 if b % 8 == 0 else 0)
            if sc_bar > best_bar_s:
                best_bar, best_bar_s = (k, r), sc_bar
            sc = sc_bar
        if sc > best_s:
            best, best_s = (k, r), sc
    k, r = best
    if rises.max() < 1.5:
        # no clear jump nearby: trust the click, snap to the nearest bar line
        b = max(0, int(round((t_click - bar0_time) / bar_p)))
        return {"bar": b, "time": bar0_time + b * bar_p, "on_bar": True, "shift_beats": 0,
                "rise_db": float(rises.max()), "reason": "no clear energy jump nearby, nearest bar"}
    on_bar = (k - down_k) % 4 == 0
    kb, rb = best_bar
    if not on_bar and r > 1.15 * max(rb, 0.5) and r >= 3.0:
        # the drop really starts on another beat: the bar grid is probably shifted
        shift = (k - down_k) % 4
        shift = shift - 4 if shift > 2 else shift
        return {"bar": bar_of(kb), "time": levels.beat_time(k), "on_bar": False, "shift_beats": int(shift),
                "beat_k": int(k), "rise_db": float(r), "bar_alt": bar_of(kb),
                "reason": f"energy jumps {r:.0f} dB on a beat that isn't bar 1"}
    return {"bar": bar_of(kb), "time": levels.beat_time(kb), "on_bar": True, "shift_beats": 0,
            "rise_db": float(rb), "reason": f"energy jumps {rb:.0f} dB here"}
