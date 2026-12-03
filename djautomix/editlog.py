"""
Edit log: every manual correction is recorded as "what the app chose" (before)
vs "what you changed it to" (after), so repeated adjustments can be spotted
and automated.

Stored as JSON lines in ~/.djautomix_cache/edit_log.jsonl.
"""
import collections
import json
import os
import time

import numpy as np

from . import __version__
from .analysis import CACHE_DIR

LOG_PATH = os.path.join(CACHE_DIR, "edit_log.jsonl")


# ------------------------------------------------------------------ writing
def _track_ctx(tr):
    if not tr:
        return {}
    bpm = float(tr.get("bpm", 0))
    band = ("house/techno" if bpm < 132 else "trance/dubstep" if bpm < 150 else
            "drum & bass" if bpm >= 160 else "other")
    return {"title": tr.get("title", "")[:80], "bpm": round(bpm, 2), "key": tr.get("camelot"),
            "tempo_band": band, "duration": round(float(tr.get("duration", 0)), 1),
            "drop_confidence": tr.get("drop_confidence"), "downbeat_confidence": tr.get("downbeat_confidence")}


def log(kind, track=None, before=None, after=None, **extra):
    entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "version": __version__, "kind": kind,
             "track": _track_ctx(track), "before": before, "after": after}
    entry.update(extra)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=float) + "\n")
    except Exception as e:  # logging must never break editing
        print("edit log failed:", e)


def read_all():
    out = []
    try:
        with open(LOG_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
    except OSError:
        pass
    return out


def clear():
    try:
        os.remove(LOG_PATH)
    except OSError:
        pass


# ------------------------------------------------------------------ describing changes
def describe_bar(tr, bar):
    """Where a bar sits musically in a song, e.g. 'end of drop', 'start of breakdown', '8 bars into drop'."""
    for s in tr["sections"]:
        nm = s["label"].lower()
        if bar == s["start_bar"]:
            return f"start of {nm}"
        if bar == s["end_bar"]:
            return f"end of {nm}"
    for s in tr["sections"]:
        if s["start_bar"] < bar < s["end_bar"]:
            return f"{bar - s['start_bar']} bars into {s['label'].lower()}"
    return f"bar {bar + 1}"


def editor_diff(auto, final):
    """Compare the app's analysis (auto) with the user's corrected one (final)."""
    d = {}
    if abs(final["bpm"] - auto["bpm"]) > 0.01:
        r = final["bpm"] / auto["bpm"]
        named = {2.0: "x2", 0.5: "÷2", 1.5: "x1.5", 2 / 3: "x2/3", 4 / 3: "x4/3", 0.75: "x3/4"}
        lab = next((v for k, v in named.items() if abs(r - k) < 0.01), f"{(r - 1) * 100:+.2f}%")
        d["bpm"] = {"before": auto["bpm"], "after": final["bpm"], "change": lab}
    per = final["period"]
    shift = final["bar_times"][0] - auto["bar_times"][0]
    if "bpm" not in d and abs(shift) > 0.002:
        beats = shift / per
        whole = int(np.round(beats)) % 4
        whole = whole - 4 if whole > 2 else whole
        ms = (beats - np.round(beats)) * per * 1000
        if whole or abs(ms) > 2:
            d["downbeat"] = {"shift_beats": whole, "nudge_ms": round(float(ms), 1)}
    fa, ff = auto.get("first_drop_bar"), final.get("first_drop_bar")
    ta = auto["bar_times"][fa] if fa is not None and fa < len(auto["bar_times"]) else None
    tf = final["bar_times"][ff] if ff is not None and ff < len(final["bar_times"]) else None
    if ta != tf:
        dd = {"before_bar": None if fa is None else fa + 1, "after_bar": None if ff is None else ff + 1,
              "before_was": None if fa is None else describe_bar(auto, fa)}
        if ta is not None and tf is not None:
            dd["moved_bars"] = round((tf - ta) / (4 * per), 1)
            dd["moved_s"] = round(tf - ta, 2)
            dd["auto_position_was"] = _section_at_time(auto, tf)
        d["drop"] = dd
    # section boundaries (by time) and labels
    ba = [s["start"] for s in auto["sections"][1:]]
    bf = [s["start"] for s in final["sections"][1:]]
    bar_s = 4 * per
    moved, added, removed = [], [], []
    used = set()
    for t in bf:
        j = int(np.argmin([abs(t - x) for x in ba])) if ba else None
        if j is not None and abs(ba[j] - t) <= 8 * bar_s and j not in used:
            used.add(j)
            dlt = round((t - ba[j]) / bar_s)
            if dlt:
                moved.append(dlt)
        else:
            added.append(round(t / bar_s))
    removed = [round(ba[j] / bar_s) for j in range(len(ba)) if j not in used]
    if moved or added or removed:
        d["boundaries"] = {"moved_bars": moved, "added": len(added), "removed": len(removed)}
    rel = []
    for s in final["sections"]:
        mid = (s["start"] + s["end"]) / 2
        was = _label_at_time(auto, mid)
        if was and was != s["label"]:
            rel.append(f"{was}→{s['label']}")
    if rel:
        d["relabels"] = rel
    if final.get("drop_approved") and not auto.get("drop_approved"):
        d["approved"] = {"auto_confidence": auto.get("drop_confidence"),
                         "drop_kept": "drop" not in d}
    return d


def _label_at_time(r, t):
    for s in r["sections"]:
        if s["start"] <= t < s["end"]:
            return s["label"]
    return None


def _section_at_time(r, t):
    for s in r["sections"]:
        if s["start"] <= t < s["end"]:
            bars = round((t - s["start"]) / (4 * r["period"]))
            return f"{bars} bars into {s['label'].lower()}" if bars else f"start of {s['label'].lower()}"
    return None


# ------------------------------------------------------------------ report
def summarize(entries):
    """Patterns + automation suggestions. Returns (rows, suggestions, markdown)."""
    C = collections.Counter
    rows, sug = [], []
    ed = [e for e in entries if e["kind"] == "editor_save"]
    picks = [e for e in entries if e["kind"] == "drop_pick"]
    drags = [e for e in entries if e["kind"] == "timeline_drag"]
    ovs = [e for e in entries if e["kind"] == "override"]
    exports = [e for e in entries if e["kind"] == "export"]

    bpm = C((e["after"]["bpm"]["change"], e["track"].get("tempo_band")) for e in ed if "bpm" in (e["after"] or {}))
    for (chg, band), n in bpm.most_common():
        rows.append(("Tempo", f"BPM {chg} on {band} tracks", n))
        if n >= 2 and chg in ("x2", "÷2", "x1.5", "x2/3"):
            sug.append(f"BPM is often corrected {chg} for {band} - adjust the tempo range rule for that band.")

    db = C((e["after"]["downbeat"]["shift_beats"], e["track"].get("tempo_band"))
           for e in ed if "downbeat" in (e["after"] or {}) and e["after"]["downbeat"]["shift_beats"])
    for (b, band), n in db.most_common():
        rows.append(("Bar 1", f"Downbeat shifted {b:+d} beat(s) on {band}", n))
        if n >= 2:
            sug.append(f"Bar 1 is often off by {b:+d} beat on {band} - tune downbeat detection for that style.")
    nud = [e["after"]["downbeat"]["nudge_ms"] for e in ed if "downbeat" in (e["after"] or {})
           and abs(e["after"]["downbeat"]["nudge_ms"]) > 2]
    if nud:
        rows.append(("Bar 1", f"Fine nudges, average {np.mean(nud):+.1f} ms", len(nud)))
        if len(nud) >= 3 and abs(np.mean(nud)) > 5:
            sug.append(f"Grids are consistently nudged {np.mean(nud):+.0f} ms - add that offset to the beat phase.")

    drops = [e["after"]["drop"] for e in ed if "drop" in (e["after"] or {})]
    mv = [d["moved_bars"] for d in drops if "moved_bars" in d]
    if mv:
        later = [m for m in mv if m > 0]
        earlier = [m for m in mv if m < 0]
        if later:
            rows.append(("Drop", f"Moved later (avg {np.mean(later):+.0f} bars)", len(later)))
        if earlier:
            rows.append(("Drop", f"Moved earlier (avg {np.mean(earlier):+.0f} bars)", len(earlier)))
        where = C(d.get("auto_position_was") for d in drops if d.get("auto_position_was"))
        for w, n in where.most_common(3):
            rows.append(("Drop", f"Real drop was at the app's '{w}'", n))
        if len(later) >= 2 and len(later) > len(earlier):
            sug.append(f"Drops are usually picked too early (by ~{np.median(later):.0f} bars) - require a bigger energy jump.")
        if len(earlier) >= 2 and len(earlier) > len(later):
            sug.append(f"Drops are usually picked too late (by ~{-np.median(earlier):.0f} bars) - accept smaller jumps.")
    none_found = sum(1 for d in drops if d.get("before_bar") is None)
    if none_found:
        rows.append(("Drop", "Added where the app found none", none_found))
    appr = [e["after"]["approved"] for e in ed if "approved" in (e["after"] or {})]
    if appr:
        kept = sum(1 for a in appr if a["drop_kept"])
        rows.append(("Drop", f"Approved as detected ({kept}/{len(appr)} kept unchanged)", len(appr)))
        confs = [a["auto_confidence"] for a in appr if a["drop_kept"] and a["auto_confidence"] is not None]
        if kept >= 3 and confs and np.median(confs) < 0.5:
            sug.append(f"Many flagged drops were right (median confidence {np.median(confs):.2f}) - lower the review threshold.")

    rl = C(r for e in ed for r in (e["after"] or {}).get("relabels", []))
    for r, n in rl.most_common(5):
        rows.append(("Sections", f"Relabelled {r}", n))
        if n >= 2:
            sug.append(f"Sections are often relabelled {r} - adjust the labelling rules.")
    bm = [m for e in ed for m in (e["after"] or {}).get("boundaries", {}).get("moved_bars", [])]
    if bm:
        rows.append(("Sections", f"Boundaries moved (avg {np.mean(bm):+.1f} bars)", len(bm)))
        if len(bm) >= 3 and abs(np.mean(bm)) >= 1:
            sug.append(f"Section edges are moved by about {np.mean(bm):+.0f} bars on average - shift boundary snapping.")

    if picks:
        off = [abs(p["after"]["click_offset_beats"]) for p in picks if p.get("after")]
        fixes = sum(1 for p in picks if (p.get("after") or {}).get("grid_fixed"))
        rows.append(("Drop picking", f"Smart picks (avg click {np.mean(off):.1f} beats away)", len(picks)))
        if fixes:
            rows.append(("Drop picking", "Grid shifted to put the drop on beat 1", fixes))

    import re

    def coarse(w):
        return re.sub(r"^\d+ bars into ", "inside ", w or "")
    moves = collections.defaultdict(list)
    for e in drags:
        if not (e.get("before") and e.get("after")):
            continue
        a, b = coarse(e["before"]["where"]), coarse(e["after"]["where"])
        sh = e["after"]["a_bar"] - e["before"]["a_bar"]
        key = (a, b) if a != b else (a, "later" if sh > 0 else "earlier")
        moves[key].append(sh)
    for (a, b), shs in sorted(moves.items(), key=lambda kv: -len(kv[1])):
        n = len(shs)
        if b in ("later", "earlier"):
            rows.append(("Timeline", f"Moved {b} {a.replace('inside', 'within')} (avg {np.mean(shs):+.0f} bars)", n))
            if n >= 2:
                what = ("let songs play longer before the next one comes in" if b == "later"
                        else "bring the next song in sooner")
                sug.append(f"Songs are often moved {b} {a.replace('inside', 'within')} (~{abs(np.mean(shs)):.0f} bars) - {what}.")
        else:
            rows.append(("Timeline", f"Drop placement: {a} → {b}", n))
            if n >= 2:
                sug.append(f"Songs are often moved from '{a}' to '{b}' - make that the default placement.")
    shifts = [e["after"]["a_bar"] - e["before"]["a_bar"] for e in drags if e.get("before") and e.get("after")]
    if shifts:
        rows.append(("Timeline", f"Songs moved {np.mean(shifts):+.0f} bars on average", len(shifts)))

    fades = [e for e in entries if e["kind"] == "fade_edit"]
    fo = [e["after"]["fade_out_bars"] for e in fades if (e.get("after") or {}).get("fade_out_bars")]
    fi = [e["after"]["fade_in_bars"] for e in fades if (e.get("after") or {}).get("fade_in_bars")]
    tr_ = [e["after"]["end_bar"] - e["before"]["auto_end_bar"] for e in fades
           if "end_bar" in (e.get("after") or {}) and (e.get("before") or {}).get("auto_end_bar") is not None]
    if fo:
        rows.append(("Fades", f"Fade-out drawn (avg {np.mean(fo):.0f} bars)", len(fo)))
        if len(fo) >= 2:
            sug.append(f"Fade-outs are often drawn by hand (~{np.median(fo):.0f} bars) - make the automatic fade-out that long.")
    if fi:
        rows.append(("Fades", f"Fade-in drawn (avg {np.mean(fi):.0f} bars)", len(fi)))
        if len(fi) >= 2:
            sug.append(f"Fade-ins are often drawn by hand (~{np.median(fi):.0f} bars) - bring songs in more gently.")
    if tr_:
        rows.append(("Fades", f"Songs trimmed to end earlier (avg {np.mean(tr_):+.0f} bars)", len(tr_)))
        if len(tr_) >= 2 and np.mean(tr_) < 0:
            sug.append(f"Songs are often cut ~{-np.mean(tr_):.0f} bars earlier - end the outgoing song sooner in transitions.")

    st = C((e["before"], e["after"]) for e in ovs if e.get("field") == "style")
    for (a, b), n in st.most_common(6):
        rows.append(("Style", f"{a} → {b}", n))
        if n >= 2:
            sug.append(f"'{a}' is often changed to '{b}' - lower its weight or prefer '{b}'.")
    fx = C((e["before"], e["after"]) for e in ovs if e.get("field") == "fx")
    for (a, b), n in fx.most_common(6):
        rows.append(("Effects", f"{a} → {b}", n))
    to_none = sum(n for (a, b), n in fx.items() if b in ("None", "none"))
    if to_none >= 2:
        sug.append(f"Effects were removed {to_none} times - lower the effect chance or default to Classic.")

    sc = C(k for e in exports for k in (e.get("after") or {}))
    for k, n in sc.most_common(8):
        vals = C(str(e["after"][k]) for e in exports if k in (e.get("after") or {}))
        top, cnt = vals.most_common(1)[0]
        rows.append(("Settings at export", f"{k} = {top}", cnt))
        if cnt >= 2 and cnt == len(exports):
            sug.append(f"Every export used {k} = {top} - consider making that the default.")

    md = ["# DJ AutoMix edit report", "",
          f"{len(entries)} logged edits ({len(ed)} editor saves, {len(picks)} drop picks, {len(drags)} timeline moves, "
          f"{len(ovs)} transition overrides, {len(fades)} fade/trim edits, {len(exports)} exports).", "",
          "## Repeated adjustments", "", "| Area | Pattern | Times |", "|---|---|---|"]
    md += [f"| {a} | {p} | {n} |" for a, p, n in rows] or ["| - | nothing logged yet | 0 |"]
    md += ["", "## Could be automated", ""] + ([f"- {x}" for x in dict.fromkeys(sug)] or ["- Not enough repeats yet."])
    md += ["", "## Log (newest first)", "", "| When | What | Song | Before | After |", "|---|---|---|---|---|"]
    for e in reversed(entries[-200:]):
        md.append(f"| {e['ts']} | {e['kind']} | {e['track'].get('title', '')[:40]} | "
                  f"{_short(e.get('before'))} | {_short(e.get('after'))} |")
    return rows, list(dict.fromkeys(sug)), "\n".join(md) + "\n"


def _short(v):
    if v is None:
        return ""
    if isinstance(v, dict):
        s = "; ".join(f"{k}: {_short(x)}" for k, x in v.items())
    elif isinstance(v, list):
        s = ", ".join(_short(x) for x in v)
    else:
        s = str(v)
    return s.replace("|", "/")[:120]
