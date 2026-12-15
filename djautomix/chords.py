"""Chord progression of a song, read bar by bar on Auto DJ's beat grid.

Each bar gets the diatonic triad (in the song's detected key) that best holds
its harmonic chroma, with the bass note counting extra toward the root. Then the
loop the song keeps coming back to (2, 4 or 8 bars) is found by voting, so
Studio Lab can play the same harmony under or over the original.
"""
import numpy as np
import librosa

SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"]
SR_C = 22050
HOP = 1024


def triad_pcs(key_pc, mode, d):
    sc = SCALES["minor" if mode == "minor" else "major"]
    return [(key_pc + sc[(d + k) % 7]) % 12 for k in (0, 2, 4)]


def roman(key_pc, mode, d):
    pcs = triad_pcs(key_pc, mode, d)
    third = (pcs[1] - pcs[0]) % 12
    fifth = (pcs[2] - pcs[0]) % 12
    r = ROMAN[d] if third == 4 else ROMAN[d].lower()
    return r + ("°" if fifth == 6 else "")


def bar_chroma(path, bar_times):
    y, _ = librosa.load(path, sr=SR_C, mono=True)
    yh = librosa.effects.harmonic(y, margin=3.0)
    C = librosa.feature.chroma_cqt(y=yh, sr=SR_C, hop_length=HOP, fmin=librosa.note_to_hz("C2"), n_octaves=5)
    B = np.abs(librosa.cqt(yh, sr=SR_C, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_bins=36))
    Bc = np.zeros((12, B.shape[1]))
    for i in range(36):
        Bc[i % 12] += B[i]
    fr = librosa.time_to_frames(np.asarray(bar_times), sr=SR_C, hop_length=HOP)
    out_c, out_b = [], []
    for a, b in zip(fr[:-1], fr[1:]):
        a, b = max(0, a), max(a + 1, min(C.shape[1], b))
        c = C[:, a:b].mean(axis=1) if b > a else np.zeros(12)
        bb = Bc[:, a:b].mean(axis=1) if b > a else np.zeros(12)
        out_c.append(c / (c.max() + 1e-9))
        out_b.append(bb / (bb.max() + 1e-9))
    return np.array(out_c), np.array(out_b)


def bar_chords(chroma, bass, key_pc, mode, with_score=False):
    """-> (degree per bar, confidence per bar[, total fit])."""
    degs, conf = [], []
    total = 0.0
    for c, b in zip(chroma, bass):
        scores = []
        for d in range(7):
            pcs = triad_pcs(key_pc, mode, d)
            inside = 1.0 * c[pcs[0]] + 0.8 * c[pcs[1]] + 0.7 * c[pcs[2]]
            outside = np.delete(c, pcs).mean()
            scores.append(inside - 1.2 * outside + 0.7 * b[pcs[0]] + (0.08 if d == 0 else 0))
        s = np.array(scores)
        order = np.argsort(s)[::-1]
        degs.append(int(order[0]))
        conf.append(float(s[order[0]] - s[order[1]]))
        total += float(s[order[0]])
    return (degs, conf, total) if with_score else (degs, conf)


def refine_key(chroma, bass, key_pc, mode):
    """The detected key, or the one a fifth up / down when its chords explain the song clearly better
    (key detection can land on a neighbour; then one chord of the loop can't be written)."""
    best = None
    for k, pc in enumerate((key_pc, (key_pc + 7) % 12, (key_pc + 5) % 12)):
        _, _, tot = bar_chords(chroma, bass, pc, mode, with_score=True)
        tot *= 1.0 if k == 0 else 0.97        # the detected key wins ties
        if best is None or tot > best[0]:
            best = (tot, pc)
    return best[1]


def find_loop(degs, conf, weight=None, anchor_bar=0):
    """Best repeating progression. Returns (prog list (one degree per bar), phase bar, agreement 0..1).
    prog[k] is the chord at bars anchor + k (mod len)."""
    n = len(degs)
    w = np.asarray(weight if weight is not None else np.ones(n), float) * (0.2 + np.clip(conf, 0, None))
    best = None
    for L in (2, 4, 8):
        if n < 2 * L:
            continue
        votes = np.zeros((L, 7))
        for i, d in enumerate(degs):
            votes[(i - anchor_bar) % L, d] += w[i]
        prog = [int(np.argmax(v)) for v in votes]
        agree = sum(votes[k, prog[k]] for k in range(L)) / max(1e-9, votes.sum())
        # a longer loop must earn its length
        score = agree - 0.04 * (L // 4)
        if best is None or score > best[0]:
            best = (score, prog, agree)
    if best is None:
        return [0], anchor_bar, 0.0
    prog = best[1]
    # collapse a loop that is really a shorter one repeated
    for L in (1, 2, 4):
        if len(prog) > L and len(prog) % L == 0 and all(prog[i] == prog[i % L] for i in range(len(prog))):
            prog = prog[:L]
            break
    return prog, anchor_bar % max(1, len(prog)), round(float(best[2]), 3)


def detect(track, path=None):
    """track: an Auto DJ analysis dict. -> dict(prog, phase, agreement, roman, bar_degrees)."""
    path = path or track["path"]
    bt = track["bar_times"]
    chroma, bass = bar_chroma(path, bt)
    pc, mode = refine_key(chroma, bass, track["pc"], track["mode"]), track["mode"]
    degs, conf = bar_chords(chroma, bass, pc, mode)
    energy = np.asarray(track.get("bar_energy") or np.ones(len(degs)))[:len(degs)]
    if len(energy) < len(degs):
        energy = np.pad(energy, (0, len(degs) - len(energy)), constant_values=energy.mean() if len(energy) else 1)
    weight = 0.4 + energy                   # the full sections say most about the harmony
    anchor = track.get("first_drop_bar") or 0
    prog, phase, agree = find_loop(degs, conf, weight, anchor)
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return {"prog": prog, "phase": int(phase), "agreement": agree,
            "roman": "-".join(roman(pc, mode, d) for d in prog),
            "pc": int(pc), "mode": mode, "key": names[pc] + ("m" if mode == "minor" else ""),
            "chords": "-".join(names[triad_pcs(pc, mode, d)[0]] + ("m" if (triad_pcs(pc, mode, d)[1] - triad_pcs(pc, mode, d)[0]) % 12 == 3 else "")
                                for d in prog),
            "bar_degrees": degs}
