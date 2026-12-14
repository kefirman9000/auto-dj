"""
Live insert: add a song to a mix that's already playing, as the next song,
without touching anything the listener has already heard (or that's already
rendered into the playback buffer).

The new plan is built with the same settings, with the playing song's tempo
curve locked up to the "frontier" (the first mix time not yet rendered). From
there on, tempo, key and volume/EQ automation *glide* from what was playing
to what the new plan wants instead of jumping.
"""
import copy
import math

import numpy as np

from .planner import build_plan

MARGIN = 1.0       # s after the frontier before the new song / transition may start
ENV_RAMP = 1.5     # s glide for volume / EQ / stem levels
OPEN = {"lp": 20000.0, "hp": 20.0}


def track_start(P):
    """First mix time this song is audible (including looped intro copies)."""
    return min([P["mix_start_play"]] + [ax["mix_start_play"] for ax in P.get("aux", [])])


def frontier_index(plan, F):
    """Index of the latest song that has started by mix time F."""
    k = 0
    for i, P in enumerate(plan["tracks"]):
        if track_start(P) <= F:
            k = i
    return k


def _ev(pts, t, default):
    if not pts:
        return default
    return float(np.interp(t, [p[0] for p in pts], [p[1] for p in pts]))


def splice_curve(old, new, a, b, default):
    """Old automation before a, a straight glide a->b, new automation after b."""
    o, n = sorted(old or []), sorted(new or [])
    if o == n:
        return n
    va, vb = _ev(o, a, default), _ev(n, b, default)
    head, tail = [p for p in o if p[0] < a], [p for p in n if p[0] > b]
    glide = [(a, va), (b, vb)]
    # drop glide points that change nothing (extra keypoints would e.g. switch on
    # stem separation around them, which alters the sound slightly)
    for g in list(glide):
        rest = head + [x for x in glide if x != g] + tail
        if abs(_ev(rest, g[0], default) - g[1]) < 1e-7:
            glide.remove(g)
    return head + glide + tail


def _splice_filters(old, new, F, R):
    out = []
    for f in new:
        if f in old:
            out.append(f)
            continue
        pts = sorted(f["points"])
        if pts[0][0] >= F:
            out.append(f)
            continue
        if pts[-1][0] <= F + R:
            continue
        v = _ev(pts, F + R, OPEN[f["kind"]])
        out.append({**f, "points": [(F, OPEN[f["kind"]]), (F + R, v)] + [p for p in pts if p[0] > F + R]})
    for f in old:
        if f in new:
            continue
        pts = sorted(f["points"])
        if pts[0][0] >= F:
            continue                    # never heard: just drop it
        if pts[-1][0] <= F:
            out.append(f)               # fully in the past (kept so warm-up renders match)
            continue
        v = _ev(pts, F, OPEN[f["kind"]])
        out.append({**f, "points": [p for p in pts if p[0] < F] + [(F, v), (F + R, OPEN[f["kind"]])]})
    return out


def splice(old, new, F, upto):
    """Make songs 0..upto of `new` sound exactly like `old` before F and glide after."""
    for i in range(upto + 1):
        Po, Pn = old["tracks"][i], new["tracks"][i]
        assert Po["track"]["path"] == Pn["track"]["path"]
        Pn["gain_db"] = Po["gain_db"]               # loudness stays put
        for ax in Pn.get("aux", []):
            ax["gain_db"] = Po["gain_db"]
        for k in set(Po["env"]) | set(Pn["env"]):
            Pn["env"][k] = splice_curve(Po["env"].get(k), Pn["env"].get(k), F, F + ENV_RAMP, 1.0)
        bar = Pn.get("bar_mix_s") or 2.0
        Pn["pitch_pts"] = splice_curve(Po.get("pitch_pts"), Pn.get("pitch_pts"), F, F + 4 * bar, 0.0)
        Pn["filters"] = _splice_filters(Po["filters"], Pn["filters"], F, ENV_RAMP)
        for ax in Pn.get("aux", []):
            ax["env"], ax["filters"], ax["pitch_pts"] = Pn["env"], Pn["filters"], Pn["pitch_pts"]
    return new


def _fx_key(e):
    return (e["type"], round(e["mix_start"], 4), e.get("owner"))


def _check(old, new, F, j):
    """None if `new` (inserted after song j) is safe to switch to at F, else the reason."""
    lim = F + MARGIN
    tr = new["transitions"][j]
    N = new["tracks"][j + 1]
    if min(tr["mix_start"], track_start(N)) < lim:
        return "late"
    ko = {_fx_key(e) for e in old["fx"]}
    kn = {_fx_key(e) for e in new["fx"]}
    for e in old["fx"] + new["fx"]:
        if (_fx_key(e) in ko) != (_fx_key(e) in kn) and e["mix_start"] < lim:
            return "fx"
    for i in range(j + 1):
        Po, Pn = old["tracks"][i], new["tracks"][i]
        a = Po["mix_start_play"]
        if a >= F:
            continue
        ts = np.linspace(a, F, 400)
        if np.max(np.abs(Po["tmap"].mix_to_nat(ts) - Pn["tmap"].mix_to_nat(ts))) > 1e-4:
            return "tempo"
    if new["tracks"][j]["mix_end"] < lim:
        return "ended"
    return None


def plan_insert(old, tracks, new_track, settings, F, queued=()):
    """Insert new_track into the playing mix as early as possible after F.

    tracks   : analyses in the order of old["tracks"]
    queued   : paths of earlier live drops (a new drop goes after those that haven't started)
    Returns (plan, j, overrides_added) or None if there's no room anymore.
    """
    n = len(old["tracks"])
    paths = [P["track"]["path"] for P in old["tracks"]]
    k = frontier_index(old, F)
    while k + 1 < n and paths[k + 1] in queued:
        k += 1
    for j in range(k, n):
        if j < n - 1 and old["transitions"][j]["mix_start"] < F + MARGIN:
            continue                    # the next song is already on its way in
        A = old["tracks"][j]
        if A["mix_end"] < F + MARGIN:
            continue
        res = _try_slot(old, tracks, new_track, settings, F, j)
        if res:
            return res
    return None


def _try_slot(old, tracks, new_track, settings, F, j):
    A = old["tracks"][j]
    a_path = A["track"]["path"]
    s = copy.copy(settings)
    s.order_mode = "keep"
    s.overrides = dict(settings.overrides)
    s.locks = {a_path: {"nat": float(A["tmap"].mix_to_nat(F)), "pts": list(A["speed_pts"])}}
    key = (a_path, new_track["path"])
    order = list(tracks[:j + 1]) + [new_track] + list(tracks[j + 1:])
    added = {}
    for _attempt in range(4):
        plan = build_plan(order, s)
        why = _check(old, plan, F, j)
        if why is None:
            return splice(old, plan, F, j), j, added
        if why != "late":
            return None
        # push the new song's entry later on the playing song (by whole phrases)
        tr = plan["transitions"][j]
        start = min(tr["mix_start"], track_start(plan["tracks"][j + 1]))
        mixbar = 240.0 / max(1e-6, tr["tempo"])
        need = 4 * math.ceil((F + MARGIN - start) / mixbar / 4 + 1e-9)
        a_bar = int(tr["a_bar"]) + max(4, need)
        if a_bar > A["track"]["nbars"]:
            return None
        ov = dict(s.overrides.get(key, {}))
        ov.update(a_bar=a_bar, live=True)
        s.overrides[key] = ov
        added[key] = ov
    return None
