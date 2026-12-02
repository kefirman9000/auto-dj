"""Temporary-file housekeeping (old previews, click-track clips, update downloads, crashed renders)."""
import glob
import os
import shutil
import tempfile
import time

from .analysis import CACHE_DIR


def temp_dir():
    d = os.path.join(CACHE_DIR, "tmp")
    os.makedirs(d, exist_ok=True)
    return d


def _size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    total = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return total


def _candidates():
    sys_tmp = tempfile.gettempdir()
    pats = [
        os.path.join(sys_tmp, "djautomix_preview_*.wav"),     # previews from older versions
        os.path.join(sys_tmp, "djautomix_click_*.wav"),
        os.path.join(sys_tmp, "djautomix_*"),                  # crashed render scratch dirs
        os.path.join(sys_tmp, "DJAutoMix_update.zip"),
        os.path.join(sys_tmp, "DJAutoMix_ai_addon.zip"),
        os.path.join(sys_tmp, "DJAutoMix_update"),
        os.path.join(temp_dir(), "*"),
    ]
    seen = set()
    for pat in pats:
        for p in glob.glob(pat):
            if p not in seen:
                seen.add(p)
                yield p


def clean(min_age_s=0, analysis_cache=False):
    """Delete temporary files older than min_age_s. Returns bytes freed."""
    now = time.time()
    freed = 0
    for p in _candidates():
        try:
            if now - os.path.getmtime(p) < min_age_s:
                continue
            sz = _size(p)
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
            freed += sz
        except OSError:
            pass
    if analysis_cache:
        for p in glob.glob(os.path.join(CACHE_DIR, "*.json")):
            try:
                freed += os.path.getsize(p)
                os.remove(p)
            except OSError:
                pass
    return freed


def pending_bytes():
    return sum(_size(p) for p in _candidates())
