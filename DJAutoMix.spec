# PyInstaller spec - builds a one-folder app (fast start, easy self-update)
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files

datas, binaries, hiddenimports = [], [], []
for pkg in ("librosa", "soundfile", "soxr", "audioread", "lazy_loader", "certifi", "pedalboard"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += ["sklearn.utils._typedefs", "sklearn.neighbors._partition_nodes",
                  "scipy.special._cdflib", "djautomix.analysis", "djautomix.editor", "djautomix.stems"]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "pandas", "PIL", "cryptography", "pyarrow", "imageio_ffmpeg", "notebook", "jupyter_client"],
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
