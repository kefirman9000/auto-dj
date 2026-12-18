"""Producer-style edits for remixes, built from the original song itself.

- Section plan: per section of the song, which beat plays (the main genre, the switch-up genre or none), how much
  of the original plays (all of it, without its drums & bass, vocals only, or nothing), and which edits it gets.
- Switch-ups: a section flips to another genre (e.g. an 808 switch-up on the second drop), with a tape stop or a
  rewind into it, and a rewind / stutter back out of it.
- Hook finder: the song's most repeated 2-bar phrase (the hook), plus a second, different line for variety.
- Into each section: stutters (the drop's first beat faster and faster), vocal stutters (the hook's first word
  rolled 8ths -> 16ths -> 32nds), rising stutters (pitched up as they speed up), tape stops, rewinds, drop gaps.
- Hook chops: the hook cut into 8th notes and re-sequenced, or call & response (2 bars of the real hook, then 2
  bars of chops answering it).
- Callbacks: the hook replayed where it wasn't: straight, chopped & screwed (half speed, an octave down), a
  reversed swell into the section, an echo of its first word, or washed out (outro).
- Vocal tags: the hook's strongest word dropped on the 1 of every 4 bars, with an echo.
- Bar-end edits: stutters, reverses and gates on the last beat of phrases inside the drops.
"""
import numpy as np

from .dsp import SR

ORIG_CHOICES = [("full", "Whole original"), ("top", "Original without its drums & bass"),
                ("vocals", "Vocals only"), ("off", "Off")]
BEAT_CHOICES = [("main", "Main genre"), ("switch", "Switch-up genre"), ("none", "No new beat")]
INTO_CHOICES = [("none", "-"), ("stutter", "Stutter"), ("vocal", "Vocal stutter"), ("rise", "Rising stutter"),
                ("tapestop", "Tape stop"), ("rewind", "Rewind"), ("gap", "Drop gap")]
CHOP_CHOICES = [("off", "-"), ("chops", "Chops"), ("call", "Call & response")]
CALLBACK_CHOICES = [("off", "-"), ("hook", "Hook"), ("screwed", "Screwed (slowed, octave down)"),
                    ("reverse", "Reverse swell in"), ("echo", "Echo out"), ("washed", "Washed out")]
ROLE_NAMES = {"intro": "Intro", "build": "Build", "drop": "Drop", "break": "Breakdown", "verse": "Verse",
              "outro": "Outro"}
SWITCH_WHERE = [("off", "Off"), ("2nd", "2nd drop"), ("last", "Last drop"), ("alt", "Every other drop"),
                ("half", "2nd half of every drop")]
EDIT_DENSITY = [("off", "Off"), ("some", "Some (every 8 bars)"), ("lots", "Lots (every 4 bars)")]
INTO_DROP = [("stutter", "Stutter (the drop's first beat)"), ("vocal", "Vocal stutter (the hook's first word)"),
             ("rise", "Rising stutter (pitched up)"), ("gap", "Drop gap"), ("mix", "Mix it up"), ("none", "Nothing")]
INTO_SWITCH = [("tapestop", "Tape stop"), ("rewind", "Rewind"), ("vocal", "Vocal stutter"), ("stutter", "Stutter"),
               ("gap", "Drop gap"), ("none", "Nothing")]
INTO_RETURN = [("rewind", "Rewind"), ("vocal", "Vocal stutter"), ("stutter", "Stutter"), ("rise", "Rising stutter"),
               ("gap", "Drop gap"), ("none", "Nothing")]
TAGS = [("off", "Off"), ("switch", "On switch-ups"), ("drops", "On every drop")]
MIX_CYCLE = ("stutter", "vocal", "rise")


def norm_row(r):
    """Plan rows from 1.9 (stutter / tapestop / chops / callback as booleans) -> current values."""
    r = dict(r)
    if "into" not in r:
        r["into"] = "tapestop" if r.get("tapestop") else ("stutter" if r.get("stutter") else "none")
    for k, on in (("chops", "chops"), ("callback", "washed" if r.get("role") in ("outro", "break") else "hook")):
        v = r.get(k, False)
        if v is True:
            r[k] = on
        elif not v:
            r[k] = "off"
    r.setdefault("tags", False)
    r.pop("stutter", None)
    r.pop("tapestop", None)
    return r


def _opt(s, name, default, legacy=None, legacy_off="none"):
    """A setting, falling back to its 1.9 on/off checkbox."""
    v = getattr(s, name, None)
    if v is None:
        v = default
    if legacy is not None and getattr(s, legacy, True) is False:
        return legacy_off
    return v


# ---------------------------------------------------------------- section plan
def auto_plan(track, s):
    """Default plan for `track` (an Auto DJ analysis) under RemixSettings `s`."""
    from .remix import phrases
    phr = phrases(track)
    n_drops, prev = 0, None
    for _, _, role in phr:
        if role == "drop" and prev != "drop":
            n_drops += 1
        prev = role
    # slivers (under 4 bars, left over when a long section is cut into 8-bar phrases) join the phrase before
    merged = []
    for b0, nb, role in phr:
        if merged and nb < 4 and role not in ("build", "outro") and merged[-1][0] + merged[-1][1] == b0:
            merged[-1] = (merged[-1][0], merged[-1][1] + nb, merged[-1][2])
        else:
            merged.append((b0, nb, role))
    phr = merged
    where0 = getattr(s, "switch_where", "off") if getattr(s, "switch_style", "") else "off"
    if where0 == "half" or (where0 == "2nd" and n_drops < 2):
        # the switch-up comes halfway through a drop: drops of 16+ bars are cut in two phrases
        out = []
        for b0, nb, role in phr:
            if role == "drop" and nb >= 16:
                h = max(8, (nb // 2) // 8 * 8)
                out += [(b0, h, role), (b0 + h, nb - h, role)]
            else:
                out.append((b0, nb, role))
        phr = out
    into_drop = _opt(s, "into_drop", "stutter", "stutters")
    into_switch = _opt(s, "into_switch", "tapestop", "tapestops")
    into_return = _opt(s, "into_return", "rewind")
    chops = getattr(s, "chops", True)
    chops = "call" if chops is True else ("off" if not chops else chops)
    callbacks = bool(getattr(s, "callbacks", True))
    tags = getattr(s, "tags", "off") or "off"
    rows, prev, drop_no, counts = [], None, 0, {}
    n_switch, n_break_cb, sw_run, runs_done = 0, 0, 0, 0
    for b0, nb, role in phr:
        if role == "drop" and prev != "drop":
            drop_no += 1
        counts[role] = counts.get(role, 0) + 1
        name = ROLE_NAMES.get(role, role.title())
        name += f" {drop_no}" if role == "drop" else (f" {counts[role]}" if role in ("verse", "break", "build") else "")
        where = getattr(s, "switch_where", "off") if getattr(s, "switch_style", "") else "off"
        sw = role == "drop" and (
            (where == "2nd" and drop_no == (2 if n_drops >= 2 else 1) and (n_drops >= 2 or b0 >= first_drop_half(phr)))
            or (where == "last" and drop_no == n_drops)
            or (where == "alt" and drop_no % 2 == 0)
            or (where == "half" and is_second_half(phr, b0)))
        # a switch-up lasts 16 bars at most (a whole long drop of 808 wears thin); the drop comes back after it
        cap = int(getattr(s, "switch_max_bars", 16) or 0)
        left = cap - sw_run if cap else 10 ** 9           # bars this switch-up still has
        if sw and (left < 4 or (runs_done and where in ("2nd", "last"))):
            sw = False                    # "2nd drop" / "last drop" is one switch-up, even in one long drop
        if sw and nb >= left + 4:
            pieces = [(b0, left, True), (b0 + left, nb - left, False)]
        else:
            pieces = [(b0, nb, sw)]
        name0 = name
        for b0, nb, sw in pieces:
            beat = "switch" if sw else ("main" if s.add else "none")
            if s.mode == "layer":
                orig = "top" if sw else "full"
            else:
                orig = "top"
            prev_beat = rows[-1]["beat"] if rows else None
            starts_switch = sw and prev_beat != "switch"
            returns = (not sw) and prev_beat == "switch" and role in ("drop", "verse")
            new_drop = role == "drop" and prev != "drop"
            into = "none"
            if rows:
                if starts_switch:
                    into = into_switch
                elif returns:
                    into = into_return
                elif new_drop:
                    into = MIX_CYCLE[(drop_no - 1) % len(MIX_CYCLE)] if into_drop == "mix" else into_drop
            cb = "off"
            if callbacks:
                if starts_switch:
                    n_switch += 1
                    # the first switch-up states the hook (call & response chops already open with it)
                    cb = ("off" if chops == "call" else "hook") if n_switch == 1 else "screwed"
                elif returns:
                    cb = "reverse"
                elif role == "outro":
                    cb = "washed"
                elif role == "break" and prev == "drop" and n_break_cb == 0:
                    cb = "echo"
                    n_break_cb += 1
            rows.append(dict(
                bar=int(b0), bars=int(nb), role=role, name=name, beat=beat, orig=orig, into=into,
                chops=chops if sw else "off", callback=cb,
                tags=(tags == "switch" and sw) or (tags == "drops" and role == "drop"),
            ))
            if not sw and sw_run:
                runs_done += 1
            sw_run = sw_run + nb if sw else 0
            prev = role
            name = name0 + " (back)"
    return rows


def first_drop_half(phr):
    """For a song with one drop: the bar where the second half of that drop starts."""
    drop = [(b, n) for b, n, r in phr if r == "drop"]
    if not drop:
        return 10 ** 9
    a = drop[0][0]
    e = a
    for b, n in drop:
        if b == e:
            e = b + n
    return a + max(8, ((e - a) // 2) // 8 * 8)


def is_second_half(phr, b0):
    """True when the phrase at b0 is in the second half of its drop."""
    runs, cur = [], None
    for b, n, r in phr:
        if r == "drop":
            if cur and cur[1] == b:
                cur[1] = b + n
            else:
                cur = [b, b + n]
                runs.append(cur)
        else:
            cur = None
    for a, e in runs:
        if a <= b0 < e:
            return b0 >= a + max(8, ((e - a) // 2) // 8 * 8)
    return False


def plan_text(row):
    return f"{row['name']}  ·  bars {row['bar']}-{row['bar'] + row['bars']}"


# ---------------------------------------------------------------- masks
def mask(n, spans, ramp=0.006):
    """(n,) gain: 1 inside the [t0, t1) spans (seconds), 0 outside, with short ramps."""
    m = np.zeros(n, np.float32)
    r = max(1, int(ramp * SR))
    for t0, t1 in spans:
        a, b = int(round(t0 * SR)), int(round(t1 * SR))
        a, b = max(0, a), min(n, b)
        if b <= a:
            continue
        m[a:b] = 1.0
        k = min(r, (b - a) // 2)
        if k > 0:
            m[a:a + k] = np.minimum(m[a:a + k], np.linspace(0, 1, k, dtype=np.float32)) if a > 0 else m[a:a + k]
            m[b - k:b] = np.minimum(m[b - k:b], np.linspace(1, 0, k, dtype=np.float32)) if b < n else m[b - k:b]
    # merge touching spans cleanly (no dip at a shared boundary)
    return m


def spans_for(rows, out_t, pred):
    out = []
    for r in rows:
        if pred(r):
            t0, t1 = out_t(r["bar"]), out_t(r["bar"] + r["bars"])
            if out and abs(out[-1][1] - t0) < 1e-6:
                out[-1] = (out[-1][0], t1)
            else:
                out.append((t0, t1))
    return out


def _fade(x, ms=2.0):
    k = min(len(x) // 2, int(ms / 1000 * SR))
    if k > 0:
        x[:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
        x[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
    return x


def _seg(x, t0, t1):
    a, b = max(0, int(round(t0 * SR))), min(len(x), int(round(t1 * SR)))
    return a, b


# ---------------------------------------------------------------- edits on the mix
def stutter_into(mix, t_drop, beat, beats=2):
    """The last `beats` beats before t_drop become the drop's first beat, repeated faster and faster:
    8ths, then 16ths, the last 16th silent (the gap before the drop)."""
    src_a, src_b = _seg(mix, t_drop, t_drop + beat)
    if src_b - src_a < 32:
        return
    src = mix[src_a:src_b].copy()
    a, b = _seg(mix, t_drop - beats * beat, t_drop)
    n = b - a
    out = np.zeros((n, 2), np.float32)
    pos = 0
    plan = []
    for k in range(beats):
        div = 2 if k < beats - 1 else 4          # 8ths, then 16ths on the last beat
        plan += [beat / div] * div
    for i, d in enumerate(plan):
        L = int(round(d * SR))
        last = i == len(plan) - 1
        if not last:
            sl = _fade(src[:L].copy())
            gain = 0.75 + 0.25 * i / max(1, len(plan) - 1)
            out[pos:pos + len(sl)] += sl[: n - pos] * gain
        pos += L
        if pos >= n:
            break
    mix[a:b] = out


def tape_stop(mix, t_end, dur):
    """The audio before t_end slows to a stop over `dur` seconds (a turntable power-down)."""
    a, b = _seg(mix, t_end - dur, t_end)
    n = b - a
    if n < 64:
        return
    x = mix[a:b].copy()
    tau = np.arange(n) / SR
    T = n / SR
    p = (tau - tau ** 2 / (2 * T)) * SR       # read position: rate falls linearly 1 -> 0
    i0 = np.clip(p.astype(np.int64), 0, n - 2)
    fr = (p - i0)[:, None].astype(np.float32)
    y = x[i0] * (1 - fr) + x[i0 + 1] * fr
    k = int(0.012 * SR)
    y[-k:] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
    mix[a:b] = y


def rewind_into(mix, t, dur):
    """A vinyl rewind / backspin over the `dur` seconds before t (the "pull up" into a switch-up and back)."""
    from .dsp import fx_rewind
    a, b = _seg(mix, t - dur, t)
    if b - a < 64:
        return
    src = mix[max(0, a - int(4 * SR)):a].copy()
    if len(src) < SR // 4:
        return
    y = fx_rewind(src, b - a)
    k = min(len(y) // 4, int(0.01 * SR))
    y[:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
    mix[a:b] = y


def gap_into(mix, t, dur):
    """Silence the `dur` seconds before t (everything drops out, then the section hits)."""
    a, b = _seg(mix, t - dur, t)
    if b - a < 64:
        return
    k = min((b - a) // 4, int(0.006 * SR))
    mix[a:a + k] *= np.linspace(1, 0, k, dtype=np.float32)[:, None]
    mix[a + k:b] = 0.0


def _resample(x, rate):
    """x played `rate` times faster (pitch moves with it)."""
    n = int(len(x) / rate)
    if n < 2 or len(x) < 2:
        return np.zeros((max(n, 0), x.shape[1]), np.float32)
    pos = np.arange(n) * rate
    idx = np.arange(len(x))
    return np.stack([np.interp(pos, idx, x[:, c]) for c in range(x.shape[1])], axis=1).astype(np.float32)


def rise_stutter_into(mix, t_drop, beat, beats=4):
    """The drop's first beat repeated into the drop, faster AND higher each time (8ths -> 16ths -> 32nds,
    pitch climbing to an octave up), the last 32nd silent."""
    src_a, src_b = _seg(mix, t_drop, t_drop + beat)
    if src_b - src_a < 64:
        return
    src = mix[src_a:src_b].copy()
    a, b = _seg(mix, t_drop - beats * beat, t_drop)
    n = b - a
    out = np.zeros((n, 2), np.float32)
    plan = [beat / 2] * 2 * max(1, beats - 2) + [beat / 4] * 4 + [beat / 8] * 8
    plan = plan[-int(round(beats * 8)):]
    tot = len(plan)
    pos = 0
    for i, d in enumerate(plan):
        L = int(round(d * SR))
        if i < tot - 1:
            rate = 2 ** (i / max(1, tot - 1))        # up to an octave
            sl = _fade(_resample(src, rate)[:L].copy())
            gain = 0.7 + 0.3 * i / max(1, tot - 1)
            e = min(n, pos + len(sl))
            out[pos:e] += sl[: e - pos] * gain
        pos += L
        if pos >= n:
            break
    mix[a:b] = out


def vocal_stutter(n_out, word, t_drop, beat, beats=4):
    """A layer: the hook's first word rolled into t_drop over `beats` beats: quarter, 8ths, 16ths, 32nds,
    getting louder and brighter, the last 32nd silent."""
    out = np.zeros((n_out, 2), np.float32)
    a, b = _seg(out, t_drop - beats * beat, t_drop)
    if b - a < 64 or len(word) < 64:
        return out
    if beats >= 4:
        plan = [beat] + [beat / 2] * 2 + [beat / 4] * 4 + [beat / 8] * 8
        plan = [beat] * int(beats - 4) + plan
    else:
        plan = [beat / 4] * 4 * (int(beats) - 1) + [beat / 8] * 8
    tot = len(plan)
    pos = a
    for i, d in enumerate(plan):
        L = int(round(d * SR))
        if i < tot - 1:
            sl = _fade(word[:L].copy())
            gain = 0.55 + 0.45 * (i / max(1, tot - 1)) ** 0.7
            e = min(n_out, pos + len(sl))
            out[pos:e] += sl[: e - pos] * gain
        pos += L
    try:
        from .dsp import filter_sweep
        tt = np.linspace(0, 1, b - a)
        out[a:b] = filter_sweep(out[a:b], "hp", 60 * (500 / 60) ** tt)
    except Exception:
        pass
    return out


def bar_edit(mix, t_bar_end, beat, kind):
    """An edit on the last beat before t_bar_end: 'stutter' (16th repeats), 'reverse' or 'gate' (32nd chops)."""
    a, b = _seg(mix, t_bar_end - beat, t_bar_end)
    n = b - a
    if n < 64:
        return
    x = mix[a:b].copy()
    if kind == "stutter":
        L = n // 4
        sl = _fade(x[:L].copy())
        y = np.zeros_like(x)
        for i in range(4):
            y[i * L:(i + 1) * L] = sl[: len(y[i * L:(i + 1) * L])]
    elif kind == "reverse":
        y = _fade(x[::-1].copy(), 4)
    else:
        L = max(1, n // 8)
        g = np.ones(n, np.float32)
        for i in range(1, 8, 2):
            g[i * L:(i + 1) * L] = 0.0
        k = int(0.002 * SR)
        g = np.convolve(g, np.ones(k) / k, mode="same").astype(np.float32)
        y = x * g[:, None]
    mix[a:b] = y


def apply_bar_edits(mix, rows, out_t, beat, density, rng):
    if density == "off":
        return 0
    every = 8 if density == "some" else 4
    n = 0
    for r in rows:
        if r["beat"] == "none" or r["role"] not in ("drop", "verse"):
            continue
        for k in range(every, r["bars"], every):       # not the row's last bar (the next row may stutter in)
            if rng.random() < (0.55 if density == "some" else 0.7):
                bar_edit(mix, out_t(r["bar"] + k), beat, rng.choice(["stutter", "reverse", "gate", "stutter"]))
                n += 1
    return n


# ---------------------------------------------------------------- hook chops & callbacks
CHOP_PATTERNS = [  # 8 steps of an 8th note: slice index, None = rest; ('roll', i) = two 16ths; ('up', i) = octave up x2
    [0, None, 0, None, 2, 3, None, 4],
    [0, 0, ("roll", 1), None, 4, None, 6, 7],
    [8, None, 8, 9, ("roll", 9), None, 12, None],
    [0, 1, 0, 1, ("roll", 2), ("roll", 2), ("roll", 3), ("roll", 3)],
    [("up", 0), ("up", 0), None, 2, ("up", 4), None, ("roll", 6), ("roll", 6)],
    [0, None, None, 0, None, None, 4, None],
    [12, 13, 12, None, 8, 9, ("roll", 10), None],
    [("up", 4), None, 4, None, ("up", 6), 6, None, ("roll", 7)],
]


def hook_slices(hook, eighth):
    L = int(round(eighth * SR))
    return [hook[i * L:(i + 1) * L].copy() for i in range(len(hook) // L)] if L > 0 else []


# ---------------------------------------------------------------- the hook
def find_hooks(src, rows, out_t, n_bars, length=2):
    """The song's hook: the `length`-bar phrase of `src` (its vocals, or everything but drums & bass) that comes
    back most often, inside drops / verses, where something is actually playing. Also a second line that sounds
    different (for variety in later switch-ups). -> (hook_bar, repeats, alt_bar or None)."""
    import librosa
    m = src.mean(axis=1) if src.ndim == 2 else src
    if not np.any(m):
        return None, 0, None
    sr2 = 22050
    y = librosa.resample(np.ascontiguousarray(m, np.float32), orig_sr=SR, target_sr=sr2)
    hop = 512
    C = librosa.feature.chroma_stft(y=y, sr=sr2, hop_length=hop, n_fft=2048)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    fr = lambda t: int(t * sr2 / hop)
    feats, en = [], []
    for b in range(n_bars):
        a, e = fr(out_t(b)), fr(out_t(b + 1))
        if a < 0 or e - a < 8 or e > C.shape[1]:
            feats.append(np.zeros(12 * 8))
            en.append(0.0)
            continue
        cols = np.array_split(np.arange(a, e), 8)      # 8 steps a bar: the shape of the line, not just its notes
        v = np.concatenate([C[:, c].mean(axis=1) for c in cols])
        v = v - v.mean()
        feats.append(v / (np.linalg.norm(v) + 1e-9))
        en.append(float(rms[a:e].mean()))
    feats, en = np.array(feats), np.array(en)
    if not np.any(en):
        return None, 0, None
    live = en > max(np.quantile(en[en > 0], 0.35), 1e-4)
    ok = np.zeros(n_bars, bool)
    for r in rows:
        if r["role"] in ("drop", "verse"):
            ok[r["bar"]:min(n_bars, r["bar"] + r["bars"])] = True
    if not ok.any():
        ok[:] = True

    def win(b):
        return np.concatenate(feats[b:b + length]) / np.sqrt(length)

    starts = [b for b in range(0, n_bars - length + 1) if live[b:b + length].all()]
    even = [b for b in starts if b % 2 == 0]       # hooks start on a phrase (even bar) when they can
    starts = even or starts
    if not starts:
        return None, 0, None
    W = np.array([win(b) for b in starts])
    S = W @ W.T
    best, alt = None, None
    scores = []
    for i, b in enumerate(starts):
        if not ok[b:b + length].all():
            continue
        far = np.array([abs(c - b) >= length for c in starts])
        reps = int(((S[i] > 0.8) & far).sum())
        # repeats count most, then loudness; prefer phrase starts (even bars of the section)
        sc = reps + 0.5 * en[b:b + length].mean() / (en.max() + 1e-9) + (0.4 if b % 4 == 0 else 0)
        scores.append((sc, i, b, reps))
    if not scores:
        return None, 0, None
    scores.sort(reverse=True)
    _, bi, best, reps = scores[0]
    for sc, i, b, _r in scores[1:]:
        if abs(b - best) >= 4 and S[bi, i] < 0.55:
            alt = b
            break
    return best, reps, alt


def hook_word(hook, beat):
    """The hook's strongest one-beat word: the loudest beat-long slice that starts on a beat."""
    L = int(round(beat * SR))
    if L <= 0 or len(hook) < L:
        return hook.copy()
    best, bv = 0, -1.0
    for i in range(len(hook) // L):
        x = hook[i * L:(i + 1) * L]
        v = float(np.sqrt(np.mean(x[: L // 2] ** 2)))   # loud at the start = a word starting on the beat
        if v > bv:
            best, bv = i, v
    return _fade(hook[best * L:(best + 1) * L].copy(), 3)


def first_word(hook, beat):
    """The hook's first beat (the opening word), or its strongest word when the first beat is near silent."""
    L = int(round(beat * SR))
    x = hook[:L].copy()
    ref = float(np.sqrt(np.mean(hook ** 2)) + 1e-9)
    if len(x) < 64 or float(np.sqrt(np.mean(x ** 2))) < 0.35 * ref:
        return hook_word(hook, beat)
    return _fade(x, 3)


def _verb(x, tail=2.5, lp=1400, room=0.8, wet=0.45, dry=0.7):
    try:
        import pedalboard as pb
        return pb.Pedalboard([pb.LowpassFilter(lp), pb.Reverb(room_size=room, wet_level=wet, dry_level=dry)])(
            np.ascontiguousarray(np.vstack([x, np.zeros((int(tail * SR), 2), np.float32)]).T), SR).T.astype(np.float32)
    except Exception:
        return x.astype(np.float32)


def _add(out, x, a):
    e = min(len(out), a + len(x))
    if a < 0:
        x, a = x[-a:], 0
    if e > a:
        out[a:e] += x[: e - a]
        return True
    return False


def chop_layer(n_out, hook, rows, out_t, eighth, rng, hooks_for=None):
    """Re-sequenced hook chops over the first 4 of every 8 bars of the rows that ask for them (the other 4 are
    the original's). 'call' rows: call & response, 2 bars of the hook as it is, then 2 bars of chops answering it. -> (layer, [(t0, t1) where the hook plays straight])."""
    out = np.zeros((n_out, 2), np.float32)
    straight = []
    L = int(round(eighth * SR))
    for ri, r in enumerate(rows):
        kind = r.get("chops")
        if kind is True:
            kind = "chops"
        if not kind or kind == "off":
            continue
        h = hooks_for(ri) if hooks_for else hook
        sl = hook_slices(h, eighth)
        if len(sl) < 8:
            continue
        sl = [_fade(x) for x in sl]
        pats = rng.permutation(len(CHOP_PATTERNS))
        k = 0
        while k < r["bars"]:
            if k % 8 >= 4:
                k += 1                    # the 2nd half of every 8 bars belongs to the original again
                continue
            if kind == "call" and (k // 2) % 2 == 0:
                n2 = min(2, r["bars"] - k)
                seg = _fade(h[: int(round(n2 * 8 * eighth * SR))].copy(), 4)
                t0 = out_t(r["bar"] + k)
                _add(out, seg, int(round(t0 * SR)))
                straight.append((t0, out_t(r["bar"] + k + n2)))
                k += n2
                continue
            pat = CHOP_PATTERNS[pats[(k // 2) % len(pats)]]   # a pattern holds for 2 bars, then switches up
            t_bar = out_t(r["bar"] + k)
            for st, step in enumerate(pat):
                if step is None:
                    continue
                a = int(round((t_bar + st * eighth) * SR))
                if isinstance(step, tuple):
                    kk, i = step
                    s = sl[i % len(sl)]
                    if kk == "roll":
                        hh = _fade(s[: L // 2].copy())
                        pieces = [(a, hh), (a + L // 2, hh)]
                    else:   # octave up: twice as fast, played twice
                        up = _fade(s[::2].copy())
                        pieces = [(a, up), (a + len(up), up)]
                else:
                    pieces = [(a, sl[step % len(sl)])]
                for p0, x in pieces:
                    _add(out, x, p0)
            k += 1
    return (out if np.any(out) else None), straight


def callback_layer(n_out, hook, rows, out_t, beat=None, hooks_for=None):
    """The hook replayed where it wasn't, per row: 'hook' (as it is, from the row's first bar), 'screwed' (half
    speed, an octave down, 4 bars), 'reverse' (reversed with its reverb, swelling INTO the row), 'echo' (its
    first word echoing out from the row's first bar) or 'washed' (low-passed, big reverb).
    -> (layer or None, [(t0, t1) where the original should make room])."""
    out = np.zeros((n_out, 2), np.float32)
    room = []
    bar = (out_t(1) - out_t(0))
    beat = beat or bar / 4
    any_ = False
    for ri, r in enumerate(rows):
        kind = r.get("callback")
        if kind is True:
            kind = "washed" if r["role"] in ("outro", "break") else "hook"
        if not kind or kind == "off":
            continue
        if kind == "hook" and r.get("chops") == "call":
            continue                      # call & response already opens with the hook
        h = hooks_for(ri) if hooks_for else hook
        t0 = out_t(r["bar"])
        a = int(round(t0 * SR))
        if kind == "hook":
            x = _fade(h.copy(), 8)
            room.append((t0, t0 + len(h) / SR))
        elif kind == "washed":
            x = _fade(_verb(h.copy()), 8)
            room.append((t0, t0 + len(h) / SR))
        elif kind == "screwed":
            nb = min(4, r["bars"])
            x = _resample(h, 0.5)[: int(round(nb * bar * SR))]
            x = _fade(_verb(x, tail=1.0, lp=5000, room=0.5, wet=0.2, dry=0.9) * 1.1, 8)
            room.append((t0, t0 + nb * bar))
        elif kind == "echo":
            from .dsp import fx_echo
            w = first_word(h, beat)
            n = int(round(2 * bar * SR))
            x = np.zeros((n, 2), np.float32)
            x[: len(w)] += w
            x += fx_echo(w, n, beat, 0.75, 0.6)
            x = _fade(x, 8)
        elif kind == "reverse":
            last = h[-int(round(bar * SR)):].copy() if len(h) > bar * SR else h.copy()
            wet = _verb(last, tail=1.5 * bar, lp=6000, room=0.9, wet=0.6, dry=0.6)
            x = wet[::-1].copy()
            ramp = np.linspace(0, 1, len(x), dtype=np.float32) ** 2
            x = _fade(x * ramp[:, None], 4)
            a = a - len(x)                # ends right on the row's downbeat
        else:
            continue
        any_ |= _add(out, x.astype(np.float32), a)
    return (out if any_ else None), room


def tag_layer(n_out, word, rows, out_t, beat):
    """The hook's strongest word on the 1 of every 4 bars of the rows that ask for tags, with a dotted-8th echo."""
    if word is None or len(word) < 64:
        return None
    from .dsp import fx_echo
    n = int(round(3 * beat * SR))
    one = np.zeros((max(n, len(word)), 2), np.float32)
    one[: len(word)] += word
    one[:n] += fx_echo(word, n, beat, 0.75, 0.45) * 0.8
    one = _fade(one, 6)
    out = np.zeros((n_out, 2), np.float32)
    any_ = False
    for r in rows:
        if not r.get("tags"):
            continue
        for k in range(0, r["bars"], 4):
            if _on(r.get("chops")) and k % 8 == 0:
                continue                  # the chops already open these 8 bars
            if k == 0 and r.get("callback") not in (None, "off", False, "reverse", "echo"):
                continue                  # the callback is already on the row's first bar
            any_ |= _add(out, one, int(round(out_t(r["bar"] + k) * SR)))
    return out if any_ else None


def _on(v):
    return bool(v) and v != "off" and v != "none"


def uses_hook(rows):
    """True when any row needs the song's hook (chops, callbacks, tags, vocal stutters)."""
    return any(_on(r.get("chops")) or _on(r.get("callback")) or r.get("tags") or r.get("into") == "vocal"
               for r in rows or [])


def apply_transitions(mix, rows, out_t, beat):
    """The 'into' edit of every row, on the summed mix (vocal stutters are a layer, see vocal_stutter).
    -> counts per kind."""
    n = {}
    for i, r in enumerate(rows):
        if i == 0:
            continue
        k = r.get("into", "none")
        t = out_t(r["bar"])
        if k == "tapestop":
            tape_stop(mix, t, beat * 2)
        elif k == "stutter":
            stutter_into(mix, t, beat, 2)
        elif k == "rise":
            rise_stutter_into(mix, t, beat, 4)
        elif k == "rewind":
            rewind_into(mix, t, beat * 2)
        elif k == "gap":
            gap_into(mix, t, beat / 2)
        else:
            continue
        n[k] = n.get(k, 0) + 1
    return n
