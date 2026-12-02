"""Self-updater: checks GitHub Releases for a newer Windows build and swaps it in."""
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

from . import __version__, GITHUB_REPO

API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"


def _ver(s):
    return tuple(int(x) for x in re.findall(r"\d+", s)[:4]) or (0,)


def is_frozen():
    return getattr(sys, "frozen", False)


def app_dir():
    return os.path.dirname(sys.executable) if is_frozen() else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _open(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "DJAutoMix-updater",
                                               "Accept": "application/vnd.github+json"})
    try:
        # system certificate store first (Windows cert store / corporate proxies)
        return urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context())
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLError):
            raise
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        return urllib.request.urlopen(req, timeout=timeout, context=ctx)


def flavor():
    """'ai' for the build that bundles Demucs, else 'standard'."""
    try:
        with open(os.path.join(app_dir(), "flavor.txt"), encoding="utf-8") as f:
            return f.read().strip() or "standard"
    except OSError:
        from .stems import demucs_available
        return "ai" if demucs_available() else "standard"


def check():
    """Returns dict(available, latest, current, url, asset_url, notes)."""
    with _open(API) as r:
        data = json.load(r)
    latest = data.get("tag_name", "0")
    names = [a for a in data.get("assets", []) if a["name"].lower().endswith("windows.zip")]
    want_ai = flavor() == "ai"
    asset = next((a for a in names if a["name"].lower().endswith("-ai-windows.zip") == want_ai), None)
    return {"available": _ver(latest) > _ver(__version__), "latest": latest, "current": __version__,
            "url": data.get("html_url"), "asset_url": asset["browser_download_url"] if asset else None,
            "asset_size": asset["size"] if asset else 0, "notes": data.get("body") or ""}


def download(info, progress=None):
    dst = os.path.join(tempfile.gettempdir(), "DJAutoMix_update.zip")
    with _open(info["asset_url"], timeout=60) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or info.get("asset_size") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done / total)
    return dst


def install_and_restart(zip_path):
    """Extracts the new build next to the app, then a helper script waits for
    this process to exit, copies the files over and relaunches."""
    if not (is_frozen() and os.name == "nt"):
        raise RuntimeError("Auto-install only works in the Windows app build.")
    stage = os.path.join(tempfile.gettempdir(), "DJAutoMix_update")
    if os.path.isdir(stage):
        import shutil
        shutil.rmtree(stage, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(stage)
    # zip contains a top-level "DJAutoMix" folder
    entries = os.listdir(stage)
    src = os.path.join(stage, entries[0]) if len(entries) == 1 and os.path.isdir(os.path.join(stage, entries[0])) else stage
    target = app_dir()
    exe = sys.executable
    pid = os.getpid()
    bat = os.path.join(tempfile.gettempdir(), "DJAutoMix_update.bat")
    with open(bat, "w", encoding="utf-8") as f:
        f.write(f"""@echo off
title Updating DJ AutoMix...
:wait
tasklist /FI "PID eq {pid}" 2>NUL | find "{pid}" >NUL
if not errorlevel 1 (
  timeout /t 1 /nobreak >NUL
  goto wait
)
robocopy "{src}" "{target}" /E /NFL /NDL /NJH /NJS /R:5 /W:1 >NUL
start "" "{exe}"
rmdir /S /Q "{stage}" >NUL 2>&1
del "{zip_path}" >NUL 2>&1
del "%~f0"
""")
    subprocess.Popen(["cmd", "/c", bat], creationflags=0x00000008 | 0x00000200,  # DETACHED | NEW_GROUP
                     close_fds=True)
