"""Producer-style edits for remixes, built from the original song itself.

- Section plan: per section of the song, which beat plays (the main genre, the switch-up genre or none), how much
  of the original plays (all of it, without its drums & bass, vocals only, or nothing), and which edits it gets.
- Switch-ups: a section flips to another genre (e.g. an 808 switch-up on the second drop), with a tape stop into it.
- Stutters: the drop's first beat repeated faster and faster into the drop.
- Hook chops: the song's hook cut into 8th notes and re-sequenced (rests, 16th rolls, octave-up chops).
- Callbacks: the hook replayed where it wasn't (at a switch-up, washed out in the outro).
- Bar-end edits: stutters, reverses and gates on the last beat of phrases inside the drops.
"""
import numpy as np

from .dsp import SR

ORIG_CHOICES = [("full", "Whole original"), ("top", "Original without its drums & bass"),
                ("vocals", "Vocals only"), ("off", "Off")]
BEAT_CHOICES = [("main", "Main genre"), ("switch", "Switch-up genre"), ("none", "No new beat")]
ROLE_NAMES = {"intro": "Intro", "build": "Build", "drop": "Drop", "break": "Breakdown", "verse": "Verse",
              "outro": "Outro"}
SWITCH_WHERE = [("off", "Off"), ("2nd", "2nd drop"), ("last", "Last drop"), ("alt", "Every other drop"),
                ("half", "2nd half of every drop")]
EDIT_DENSITY = [("off", "Off"), ("some", "Some (every 8 bars)"), ("lots", "Lots (every 4 bars)")]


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
    rows, prev, drop_no, counts = [], None, 0, {}
    first_switch = True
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
        beat = "switch" if sw else ("main" if s.add else "none")
        if s.mode == "layer":
            orig = "top" if sw else "full"
        else:
            orig = "top"
        prev_beat = rows[-1]["beat"] if rows else None
        rows.append(dict(
            bar=int(b0), bars=int(nb), role=role, name=name, beat=beat, orig=orig,
            tapestop=bool(getattr(s, "tapestops", True)) and sw and prev_beat != "switch" and bool(rows),
            stutter=bool(getattr(s, "stutters", True)) and role == "drop" and (prev != "drop" or (sw and prev_beat != "switch"))
            and not (bool(getattr(s, "tapestops", True)) and sw and prev_beat != "switch" and bool(rows)),
            chops=bool(getattr(s, "chops", True)) and sw,
            callback=bool(getattr(s, "callbacks", True)) and ((sw and first_switch) or role == "outro"),
        ))
        if sw:
            first_switch = False
        prev = role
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


def chop_layer(n_out, hook, rows, out_t, eighth, rng):
    """Re-sequenced hook chops over every row that asks for them."""
    sl = hook_slices(hook, eighth)
    if len(sl) < 8:
        return None
    sl = [_fade(x) for x in sl]
    out = np.zeros((n_out, 2), np.float32)
    L = int(round(eighth * SR))
    for r in rows:
        if not r.get("chops"):
            continue
        pats = rng.permutation(len(CHOP_PATTERNS))
        for k in range(r["bars"]):
            pat = CHOP_PATTERNS[pats[(k // 2) % len(pats)]]   # a pattern holds for 2 bars, then switches up
            t_bar = out_t(r["bar"] + k)
            for st, step in enumerate(pat):
                if step is None:
                    continue
                a = int(round((t_bar + st * eighth) * SR))
                if isinstance(step, tuple):
                    kind, i = step
                    s = sl[i % len(sl)]
                    if kind == "roll":
                        h = _fade(s[: L // 2].copy())
                        pieces = [(a, h), (a + L // 2, h)]
                    else:   # octave up: twice as fast, played twice
                        up = _fade(s[::2].copy())
                        pieces = [(a, up), (a + len(up), up)]
                else:
                    pieces = [(a, sl[step % len(sl)])]
                for p0, x in pieces:
                    e = min(n_out, p0 + len(x))
                    if e > p0 >= 0:
                        out[p0:e] += x[: e - p0]
    return out


def callback_layer(n_out, hook, rows, out_t, washed_roles=("outro", "break")):
    """The hook replayed at the start of every row that asks for a callback (washed out in outros / breakdowns)."""
    out = np.zeros((n_out, 2), np.float32)
    any_ = False
    for r in rows:
        if not r.get("callback"):
            continue
        x = hook.copy()
        if r["role"] in washed_roles:
            try:
                import pedalboard as pb
                x = pb.Pedalboard([pb.LowpassFilter(1400), pb.Reverb(room_size=0.8, wet_level=0.45, dry_level=0.7)])(
                    np.ascontiguousarray(np.vstack([x, np.zeros((int(2.5 * SR), 2), np.float32)]).T), SR).T
            except Exception:
                pass
        x = _fade(x.astype(np.float32), 8)
        a = int(round(out_t(r["bar"]) * SR))
        e = min(n_out, a + len(x))
        if e > a >= 0:
            out[a:e] += x[: e - a]
            any_ = True
    return out if any_ else None
