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

# Studio Lab's generator (sgcore), checked out into ./studiolab by the release workflow.
# Compiled in like our own code, so every scipy module it uses is bundled too.
_SL = os.path.join("studiolab", "sgcore")
if os.path.isdir(_SL):
    _sys.path.insert(0, "studiolab")
    hiddenimports += [m for m in _cs("sgcore") if m not in ("sgcore.app", "sgcore.appwindow", "sgcore.cli")]
    datas += collect_data_files("sgcore")
    if os.path.exists(os.path.join("studiolab", "VERSION")):
        datas.append((os.path.join("studiolab", "VERSION"), "studiolab"))
    print("Bundling Studio Lab", open(os.path.join("studiolab", "VERSION")).read().strip()
          if os.path.exists(os.path.join("studiolab", "VERSION")) else "")
else:
    print("WARNING: ./studiolab not found - building without the remix generator")

hiddenimports += ["djautomix.remix", "djautomix.remix_gui", "djautomix.studiolab", "djautomix.chords", "djautomix.mashmix", "djautomix.remix_edits"]
hiddenimports += ["sklearn.utils._typedefs", "sklearn.neighbors._partition_nodes",
                  "scipy.special._cdflib", "djautomix.analysis", "djautomix.editor", "djautomix.stems"]

a = Analysis(
    ["main.py"],
    pathex=[".", "studiolab"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["webview", "tkinter", "matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "pandas", "PIL", "cryptography", "pyarrow", "imageio_ffmpeg", "notebook", "jupyter_client", "test", "idlelib", "turtledemo"],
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
