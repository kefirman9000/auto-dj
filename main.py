import multiprocessing
import os
import sys


def selftest(folder, out):
    """Headless end-to-end check: analyze -> plan -> render. Used by CI."""
    import glob
    from djautomix.analysis import analyze
    from djautomix.planner import build_plan, Settings
    from djautomix.renderer import render
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))
    tracks = [analyze(f) for f in files]
    for t in tracks:
        print(t["title"], t["bpm"], t["camelot"], [s["label"] for s in t["sections"]], flush=True)
    engine = os.environ.get("DJAUTOMIX_STEMS", "dsp")
    if engine == "demucs":
        # prove the AI engine really runs (it falls back silently during renders)
        import numpy as np
        from djautomix import stems
        from djautomix.renderer import load_stereo
        assert stems.demucs_available(), f"AI add-on not loadable from {stems.addon_dir()}"
        x = load_stereo(files[0])[: 44100 * 8]
        st = stems._separate_demucs(x)
        assert set(st) >= {"drums", "bass", "vocals", "music"}, st.keys()
        print("demucs OK", {k: float(np.abs(v).mean()) for k, v in st.items()}, flush=True)
    plan = build_plan(tracks, Settings(fx_chance=1.0, stems=engine))
    for t in plan["transitions"]:
        print("->", t["label"], t.get("key_note", ""), flush=True)
    render(plan, out)
    print("SELFTEST OK", os.path.getsize(out), flush=True)


def _fix_streams(log_path=None):
    """Windowed (no-console) builds have sys.stdout/stderr = None, which breaks
    libraries that print (e.g. PyTorch's model download). Send output to a log."""
    if sys.stdout is None or sys.stderr is None:
        if log_path is None:
            d = os.path.join(os.path.expanduser("~"), ".djautomix_cache")
            os.makedirs(d, exist_ok=True)
            log_path = os.path.join(d, "djautomix.log")
        f = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = f
        if sys.stderr is None:
            sys.stderr = f


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    marker = os.environ.get("DJAUTOMIX_UPDATE_MARKER")
    if marker and len(sys.argv) == 1:
        # started by the updater during the CI update test: prove we relaunched
        with open(marker, "w") as f:
            f.write(os.path.abspath(sys.executable))
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "--test-update":
        _fix_streams(sys.argv[2] + ".log")
        from djautomix import updater
        updater.install_and_restart(sys.argv[2])
        os._exit(0)
    if len(sys.argv) >= 4 and sys.argv[1] == "--selftest":
        _fix_streams(sys.argv[3] + ".log")
        try:
            selftest(sys.argv[2], sys.argv[3])
        except Exception:
            import traceback
            with open(sys.argv[3] + ".error.txt", "w") as f:
                traceback.print_exc(file=f)
            sys.exit(1)
        sys.exit(0)
    _fix_streams()
    from djautomix.gui import main
    main()
