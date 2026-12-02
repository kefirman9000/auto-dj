# PyInstaller spec - builds a one-folder app (fast start, easy self-update)
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files

datas, binaries, hiddenimports = [], [], []
for pkg in ("librosa", "soundfile", "soxr", "audioread", "lazy_loader", "certifi", "pedalboard"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
# Bundle the whole Python standard library: the optional AI add-on (PyTorch +
# Demucs) is loaded from outside the app and may import any stdlib module.
import sys as _sys
from PyInstaller.utils.hooks import collect_submodules as _cs
_SKIP = {"tkinter", "turtle", "turtledemo", "idlelib", "test", "ensurepip", "lib2to3", "venv",
         "pydoc_data", "this", "antigravity", "__phello__", "_tkinter", "msilib", "nis", "spwd",
         "crypt", "ossaudiodev", "readline", "curses", "_curses", "_curses_panel", "dbm", "_dbm", "_gdbm"}
for _m in sorted(getattr(_sys, "stdlib_module_names", ())):
    if _m in _SKIP or _m.startswith("_test"):
        continue
    try:
        hiddenimports += _cs(_m, filter=lambda n: ".test" not in n and "tests" not in n)
    except Exception:
        pass
    hiddenimports.append(_m)

hiddenimports += ["sklearn.utils._typedefs", "sklearn.neighbors._partition_nodes",
                  "scipy.special._cdflib", "djautomix.analysis", "djautomix.editor", "djautomix.stems"]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "pandas", "PIL", "cryptography", "pyarrow", "imageio_ffmpeg", "notebook", "jupyter_client", "test", "idlelib", "turtledemo"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="DJAutoMix",
    console=False,
    icon="assets/icon.ico",
)
coll = COLLECT(exe, a.binaries, a.datas, name="DJAutoMix")
