"""Generate synthetic EDM-style test songs with known BPM, key and sections."""
import os
import sys
import numpy as np
import soundfile as sf

SR = 44100
rng = np.random.default_rng(1)


def kick(n):
    t = np.arange(n) / SR
    f = 50 + 100 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 8)


def hat(n):
    t = np.arange(n) / SR
    return rng.standard_normal(n) * np.exp(-t * 60) * 0.25


def snare(n):
    t = np.arange(n) / SR
    return (rng.standard_normal(n) * 0.5 + np.sin(2 * np.pi * 190 * t) * 0.5) * np.exp(-t * 20) * 0.5


def tone(freq, n, kind="saw"):
    t = np.arange(n) / SR
    if kind == "saw":
        return 2 * ((t * freq) % 1) - 1
    return np.sin(2 * np.pi * freq * t)


def song(bpm, root_midi, minor, layout, path):
    beat = 60 / bpm
    bar = 4 * beat
    nbars = sum(b for _, b in layout)
    N = int(nbars * bar * SR) + SR
    out = np.zeros(N)
    third = 3 if minor else 4
    prog = [0, 5, 7, 3] if minor else [0, 5, 7, 4]
    b0 = 0
    for name, length in layout:
        for k in range(length):
            bstart = (b0 + k) * bar
            prog_root = root_midi + prog[(b0 + k) % 4] - (12 if prog[(b0 + k) % 4] > 6 else 0)
            frac = k / max(1, length)
            for q in range(4):
                s = int((bstart + q * beat) * SR)
                L = int(beat * SR)
                seg = np.zeros(L)
                if name in ("intro", "drop", "outro", "verse"):
                    seg += kick(L) * 0.9
                if name in ("intro", "drop", "outro", "verse", "build"):
                    off = int(L / 2)
                    seg[off:] += hat(L - off)
                if name == "build":
                    sub = 4 if frac < 0.5 else 8
                    for r in range(sub // 4 * (1 if frac < 0.5 else 1)):
                        pass
                    step = L // (2 if frac < 0.5 else 4)
                    for r in range(0, L, step):
                        seg[r:] += snare(L - r) * (0.3 + 0.7 * frac)
                if name in ("drop",):
                    f = 440 * 2 ** ((prog_root - 69 - 24) / 12)
                    env = np.exp(-np.arange(L) / SR * 3)
                    seg += tone(f, L, "saw") * 0.35 * (1 - env * 0.8)
                if name in ("drop", "breakdown", "verse", "build"):
                    for iv in (0, third, 7):
                        f = 440 * 2 ** ((prog_root + iv - 69) / 12)
                        amp = 0.12 if name != "breakdown" else 0.16
                        seg += tone(f, L, "sin" if name == "breakdown" else "saw") * amp
                e = min(N, s + L)
                out[s:e] += seg[:e - s]
        b0 += length
    out /= np.abs(out).max() * 1.12
    st = np.stack([out, np.roll(out, 30) * 0.97], axis=1)
    sf.write(path, st.astype(np.float32), SR)


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "test_songs"
    os.makedirs(d, exist_ok=True)
    std = [("intro", 16), ("build", 8), ("drop", 16), ("breakdown", 16), ("build", 8), ("drop", 16), ("outro", 16)]
    specs = [(124, 57, True, "A_124_Am"), (126, 64, True, "B_126_Em"), (128, 60, False, "C_128_C"),
             (122, 62, True, "D_122_Dm"), (140, 55, True, "E_140_Gm")]
    for bpm, root, minor, name in specs:
        song(bpm, root, minor, std, os.path.join(d, name + ".wav"))
        print("wrote", name)
