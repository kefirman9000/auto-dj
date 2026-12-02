"""Renders a mix plan to audio (WAV / FLAC / MP3) plus a tracklist and CUE sheet."""
import os
import shutil
import subprocess
import tempfile

import numpy as np
import librosa
import soundfile as sf

from . import dsp
from .dsp import SR

FX_LEVEL = {"riser": 0.55, "snare_roll": 0.6}


class Cancelled(Exception):
    pass


def load_stereo(path):
    y, _ = librosa.load(path, sr=SR, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    y = y[:2]
    return np.ascontiguousarray(y.T.astype(np.float32))


def _env(points, t):
    if not points:
        return None
    pts = sorted(points)
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts]).astype(np.float32)


def fmt_time(sec):
    sec = max(0, sec)
    h, r = divmod(int(sec), 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def render(plan, out_path, keylock=True, progress=None, cancel=None):
    """Render plan -> out_path. Extension decides format (.wav/.flac/.mp3)."""
    def prog(frac, msg):
        if progress:
            progress(frac, msg)
        if cancel and cancel():
            raise Cancelled()

    total = plan["duration"] + 1.0
    N = int(total * SR)
    tmpdir = tempfile.mkdtemp(prefix="djautomix_")
    try:
        mm = np.lib.format.open_memmap(os.path.join(tmpdir, "mix.npy"), mode="w+",
                                       dtype=np.float32, shape=(N, 2))
        ntr = len(plan["tracks"])
        for i, P in enumerate(plan["tracks"]):
            tr = P["track"]
            prog(i / ntr * 0.9, f"Rendering {i + 1}/{ntr}: {tr['title']}")
            x = load_stereo(tr["path"])
            m0, m1 = P["mix_start_play"], P["mix_end"]
            y = dsp.render_track_audio(x, P["tmap"], m0, m1, keylock=keylock)
            if len(y) == 0:
                continue
            t = m0 + np.arange(len(y)) / SR
            e_lo, e_hi = _env(P["env"]["lo"], t), _env(P["env"]["hi"], t)
            if e_lo is not None or e_hi is not None:
                lo, hi = dsp.split_bands(y)
                y = lo * (e_lo[:, None] if e_lo is not None else 1) + hi * (e_hi[:, None] if e_hi is not None else 1)
            for f in P["filters"]:
                pts = sorted(f["points"])
                s0 = int(max(0, (pts[0][0] - m0) * SR))
                if s0 < len(y):
                    fr = np.interp(t[s0:], [p[0] for p in pts], [p[1] for p in pts])
                    y[s0:] = dsp.filter_sweep(y[s0:], f["kind"], fr)
            e_v = _env(P["env"]["vol"], t)
            if e_v is not None:
                y *= e_v[:, None]
            # click-free edges
            f = min(len(y) // 4, int(0.006 * SR))
            if f > 0:
                y[:f] *= dsp.fade(f, "in")[:, None]
                y[-f:] *= dsp.fade(f, "out")[:, None]
            g = 10 ** (P["gain_db"] / 20)
            y *= g
            i0 = int(round(m0 * SR))
            a, b = max(0, i0), min(N, i0 + len(y))
            if b > a:
                mm[a:b] += y[a - i0:b - i0]

            # effects owned by this track
            for e in plan["fx"]:
                if e.get("owner") != tr["path"]:
                    continue
                fxa = _make_fx(e, x) * (g if e["type"] not in FX_LEVEL else FX_LEVEL[e["type"]])
                j0 = int(round(e["mix_start"] * SR))
                a, b = max(0, j0), min(N, j0 + len(fxa))
                if b > a:
                    mm[a:b] += fxa[a - j0:b - j0]
            del x, y
        mm.flush()

        # --- master: soft-knee limiter + export
        prog(0.92, "Mastering")
        CH = SR * 30
        peak = 0.0
        for s in range(0, N, CH):
            peak = max(peak, float(np.abs(mm[s:s + CH]).max()))
        master = 1.0 if peak <= 1.6 else 1.6 / peak
        ext = os.path.splitext(out_path)[1].lower()
        wav_path = out_path if ext in (".wav", ".flac") else os.path.join(tmpdir, "mix.wav")
        subtype = "PCM_16" if ext != ".flac" else "PCM_24"
        with sf.SoundFile(wav_path, "w", SR, 2, subtype=subtype) as fo:
            for s in range(0, N, CH):
                c = mm[s:s + CH] * master
                c = _soft_clip(c)
                fo.write(c)
                prog(0.92 + 0.06 * s / N, "Writing audio")
        if ext == ".mp3":
            prog(0.98, "Encoding MP3")
            _to_mp3(wav_path, out_path)
        write_tracklist(plan, out_path)
        prog(1.0, "Done")
        return out_path
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _soft_clip(c, knee=0.85):
    a = np.abs(c)
    over = a > knee
    if np.any(over):
        c = c.copy()
        c[over] = np.sign(c[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return np.clip(c, -0.999, 0.999)


def _make_fx(e, x):
    n = int(round((e["mix_end"] - e["mix_start"]) * SR))
    beat = e["beat"]
    if n <= 0:
        return np.zeros((0, 2), np.float32)
    t = e["type"]
    if t == "riser":
        return dsp.fx_riser(n, beat)
    if t == "snare_roll":
        return dsp.fx_snare_roll(n, beat)
    i = int(round(e.get("src_nat", 0) * SR))
    if t == "stutter":
        src = x[i:i + n + SR]
        return dsp.fx_stutter(src, n, beat)
    if t == "rewind":
        src = x[max(0, i - 4 * SR):i]
        if len(src) < 10:
            return np.zeros((n, 2), np.float32)
        return dsp.fx_rewind(src, n)
    if t == "brake":
        return dsp.fx_brake(x[i:i + 2 * n], n)
    if t == "echo":
        L = int(e.get("src_len", beat) * SR)
        src = x[i:i + L].copy()
        f = min(len(src) // 4, 256)
        if f:
            src[-f:] *= dsp.fade(f, "out")[:, None]
        return dsp.fx_echo(src, n, beat)
    return np.zeros((n, 2), np.float32)


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def mp3_supported():
    return "MP3" in sf.available_formats() or find_ffmpeg() is not None


def _to_mp3(wav, mp3):
    if "MP3" in sf.available_formats():
        data, sr = sf.read(wav, dtype="float32")
        sf.write(mp3, data, sr, format="MP3")
        return
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("MP3 export needs ffmpeg. Export as WAV or FLAC instead.")
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", wav, "-b:a", "320k", mp3],
                   check=True, creationflags=flags)


def write_tracklist(plan, out_path):
    base = os.path.splitext(out_path)[0]
    lines = ["DJ AutoMix tracklist", ""]
    starts = [0.0] + [t["mix_anchor"] for t in plan["transitions"]]
    for i, (P, st) in enumerate(zip(plan["tracks"], starts)):
        tr = P["track"]
        lines.append(f"{i + 1:02d}. [{fmt_time(st)}] {tr['title']}  ({tr['bpm']:.1f} BPM, {tr['camelot']})")
        if i < len(plan["transitions"]):
            t = plan["transitions"][i]
            lines.append(f"      -> {t['label']} @ {t['tempo']:.1f} BPM" + ("  (BPM slide)" if t["slide"] else ""))
    with open(base + "_tracklist.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    cue = [f'TITLE "DJ AutoMix"', f'FILE "{os.path.basename(out_path)}" WAVE']
    for i, (P, st) in enumerate(zip(plan["tracks"], starts)):
        m, s = divmod(st, 60)
        fr = int((s - int(s)) * 75)
        cue += [f"  TRACK {i + 1:02d} AUDIO", f'    TITLE "{P["track"]["title"]}"',
                f"    INDEX 01 {int(m):02d}:{int(s):02d}:{fr:02d}"]
    with open(base + ".cue", "w", encoding="utf-8") as f:
        f.write("\n".join(cue) + "\n")
