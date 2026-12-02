"""
Stem separation.

Engines
  "dsp"    built-in, no downloads: drums / bass / music
           (harmonic-percussive separation + low-frequency split)
  "demucs" AI (Meta's Hybrid Transformer Demucs), optional: drums / bass /
           vocals / music. Needs the `demucs` package (AI build); the model
           (~80 MB) downloads on first use.

Every engine returns stems that sum exactly to the input (any residual is
folded into "music"), so untouched stems recombine to the original audio.
"""
import os
import threading

import numpy as np
import librosa

SR = 44100
STEM_NAMES = ("drums", "bass", "vocals", "music")
ENGINE_LABELS = {
    "off": "Off",
    "dsp": "Built-in (drums / bass / music)",
    "demucs": "AI - Demucs (drums / bass / vocals / music)",
}

_model = None
_model_lock = threading.Lock()


def demucs_available():
    import importlib.util
    try:
        return importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def engines():
    out = ["off", "dsp"]
    if demucs_available():
        out.append("demucs")
    return out


def engine_stems(engine):
    if engine == "demucs":
        return ("drums", "bass", "vocals", "music")
    if engine == "dsp":
        return ("drums", "bass", "music")
    return ()


def separate(y, engine="dsp"):
    """y: (n, 2) float32 @ 44.1 kHz -> dict(stem -> (n, 2) float32)."""
    if engine == "demucs":
        try:
            return _separate_demucs(y)
        except Exception as e:  # never let the AI engine break a render
            print("Demucs failed, using built-in stems:", e)
    return _separate_dsp(y)


def _finish(y, stems):
    total = sum(stems.values())
    stems["music"] = stems.get("music", 0) + (y - total)
    return {k: v.astype(np.float32) for k, v in stems.items()}


# ------------------------------------------------------------------ DSP
def _separate_dsp(y, n_fft=4096, hop=1024):
    n = len(y)
    Y = np.stack([librosa.stft(np.ascontiguousarray(y[:, c]), n_fft=n_fft, hop_length=hop)
                  for c in range(y.shape[1])])                   # (C, F, T)
    mag = np.abs(Y).mean(axis=0)
    H, P = librosa.decompose.hpss(mag, kernel_size=(17, 31), margin=1.0, power=2.0, mask=True)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
    wb = np.clip((260.0 - freqs) / (260.0 - 110.0), 0, 1)       # bass taper 110..260 Hz
    wb = (np.sin(wb * np.pi / 2) ** 2)[:, None]
    masks = {"drums": P, "bass": H * wb}
    stems = {}
    for name, M in masks.items():
        stems[name] = np.stack([librosa.istft(Y[c] * M, hop_length=hop, length=n)
                                for c in range(Y.shape[0])], axis=1)
    stems["music"] = np.zeros_like(y)
    return _finish(y, stems)


# ------------------------------------------------------------------ Demucs
def _get_model():
    global _model
    with _model_lock:
        if _model is None:
            from demucs.pretrained import get_model
            os.environ.setdefault("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".djautomix_cache", "torch"))
            m = get_model("htdemucs")
            m.eval()
            _model = m
    return _model


def _separate_demucs(y):
    import torch
    from demucs.apply import apply_model
    model = _get_model()
    wav = torch.from_numpy(np.ascontiguousarray(y.T)).float()
    if model.samplerate != SR:
        raise RuntimeError("unexpected model sample rate")
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, ((wav - mu) / sd)[None], split=True, overlap=0.25,
                          progress=False, num_workers=0)[0]
    out = out * sd + mu
    stems = {}
    for name, s in zip(model.sources, out):
        key = "music" if name == "other" else name
        stems[key] = s.numpy().T[: len(y)]
    return _finish(y, stems)
