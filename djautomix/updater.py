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


def _app_asset(assets):
    """The app zip (not the AI add-on)."""
    for a in assets:
        n = a["name"].lower()
        if n.endswith("-windows.zip") and "addon" not in n and "-ai-" not in n:
            return a
    return None


def check():
    """Returns dict(available, latest, current, url, asset_url, notes)."""
    with _open(API) as r:
        data = json.load(r)
    latest = data.get("tag_name", "0")
    asset = _app_asset(data.get("assets", []))
    return {"available": _ver(latest) > _ver(__version__), "latest": latest, "current": __version__,
            "url": data.get("html_url"), "asset_url": asset["browser_download_url"] if asset else None,
            "asset_size": asset["size"] if asset else 0, "notes": data.get("body") or ""}


def find_addon():
    """The AI add-on built alongside this app version (falls back to the latest release)."""
    urls = [f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/v{__version__}", API]
    for u in urls:
        try:
            with _open(u) as r:
                data = json.load(r)
        except Exception:
            continue
        for a in data.get("assets", []):
            if "ai-addon" in a["name"].lower():
                return {"asset_url": a["browser_download_url"], "asset_size": a["size"],
                        "tag": data.get("tag_name")}
    return None


def download(info, progress=None, name="DJAutoMix_update.zip"):
    dst = os.path.join(tempfile.gettempdir(), name)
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


def _clean_env():
    """Environment for relaunching: drop PyInstaller's internal variables so the
    new copy starts as a fresh app instead of thinking it's our child process."""
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("_PYI") or k.startswith("_MEI") or k == "PYINSTALLER_RESET_ENVIRONMENT")}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def install_and_restart(zip_path):
    """Extracts the new build, then a helper script waits for this process to
    exit (killing it after 30 s if it hangs), copies the files over and relaunches.
    The caller must exit the app right after this returns."""
    if not (is_frozen() and os.name == "nt"):
        raise RuntimeError("Auto-install only works in the Windows app build.")
    import shutil
    tmp = tempfile.gettempdir()
    stage = os.path.join(tmp, "DJAutoMix_update")
    shutil.rmtree(stage, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(stage)
    # zip contains a top-level "DJAutoMix" folder
    entries = os.listdir(stage)
    src = os.path.join(stage, entries[0]) if len(entries) == 1 and os.path.isdir(os.path.join(stage, entries[0])) else stage
    if not os.path.exists(os.path.join(src, os.path.basename(sys.executable))):
        raise RuntimeError("The downloaded update doesn't contain the app.")
    target = app_dir()
    exe = sys.executable
    pid = os.getpid()
    log = os.path.join(tmp, "DJAutoMix_update.log")
    bat = os.path.join(tmp, "DJAutoMix_update.bat")
    with open(bat, "w", encoding="utf-8") as f:
        f.write(f"""@echo off
setlocal
set PYINSTALLER_RESET_ENVIRONMENT=1
echo [%date% %time%] update started, waiting for PID {pid} > "{log}"
set /a tries=0
:wait
tasklist /NH /FI "PID eq {pid}" 2>NUL | findstr /R /C:" {pid} " >NUL
if errorlevel 1 goto copy
set /a tries+=1
if %tries% GEQ 60 (
  echo [%time%] app still running after 30 s, closing it >> "{log}"
  taskkill /F /PID {pid} >> "{log}" 2>&1
  ping -n 3 127.0.0.1 >NUL
  goto copy
)
ping -n 2 -w 500 127.0.0.1 >NUL
goto wait
:copy
echo [%time%] copying new files >> "{log}"
robocopy "{src}" "{target}" /MIR /R:10 /W:1 /NFL /NDL /NJH /NJS >> "{log}" 2>&1
if %errorlevel% GEQ 8 echo [%time%] robocopy reported errors (%errorlevel%) >> "{log}"
echo [%time%] restarting >> "{log}"
start "" /D "{target}" "{exe}"
rmdir /S /Q "{stage}" >NUL 2>&1
del "{zip_path}" >NUL 2>&1
echo [%time%] done >> "{log}"
(goto) 2>NUL & del "%~f0"
""")
    CREATE_NO_WINDOW = 0x08000000
    CREATE_NEW_PROCESS_GROUP = 0x00000200
    subprocess.Popen(["cmd.exe", "/c", bat], env=_clean_env(), close_fds=True,
                     creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
