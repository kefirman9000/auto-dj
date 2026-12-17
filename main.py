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


def remix_selftest(folder, out):
    """Headless check of the Remix tab's engine: Studio Lab parts locked to a song (layer), the song rebuilt
    (genre) and two songs mashed up. Used by CI on the built app."""
    import glob
    import numpy as np
    import soundfile as sf
    from djautomix import studiolab
    from djautomix.remix import RemixEngine, RemixSettings
    assert studiolab.available(), studiolab.error()
    print("Studio Lab", studiolab.version(), "-", len(studiolab.styles()), "genres", flush=True)
    files = sorted(glob.glob(os.path.join(folder, "*.wav")))
    files = [f for f in files if not os.path.basename(f).startswith(("out", "remix"))]
    eng = RemixEngine(progress=lambda f, m: print(f"  {f:4.2f} {m}", flush=True))
    base = os.path.splitext(out)[0]
    runs = [("layer", RemixSettings(mode="layer", style="house", add=["drums", "bass"]), files[0], None),
            ("genre", RemixSettings(mode="genre", style="house", add=["drums", "bass"], keep=["music"],
                                    switch_style="trap", switch_where="last", bar_edits="some"), files[0], None),
            ("switchup", RemixSettings(mode="layer", style="house", add=["drums"], switch_style="switchup_808",
                                       switch_where="half", into_drop="vocal", into_switch="rewind",
                                       into_return="rise", tags="drops"), files[0], None),
            ("mashup", RemixSettings(mode="mashup", style="house", add=[], a_keep=["music"],
                                     b_keep=["drums", "bass"]), files[0], files[1])]
    for name, s, a, b in runs:
        path = out if name == "layer" else f"{base}_{name}.wav"
        r = eng.render(s, a, b, path)
        x, _ = sf.read(path)
        rms = float(np.sqrt(np.mean(x ** 2)))
        print(name, "->", r["notes"], f"{r['duration']:.1f}s rms {rms:.3f}", flush=True)
        assert r["duration"] > 10 and rms > 0.01, f"{name}: empty remix"
        if s.add:
            assert any(n.startswith("new:") for n in r["notes"]), f"{name}: no new parts"
        if s.switch_where != "off":
            assert any(n.startswith("switch-up:") for n in r["notes"]), f"{name}: no switch-up"
            assert any(n.startswith("edits:") for n in r["notes"]), f"{name}: no edits"
            assert any(n.startswith("hook:") for n in r["notes"]), f"{name}: no hook found"
    from djautomix.screw import PRESETS
    for pre in ("classic", "dreamy"):
        path = f"{base}_screw_{pre}.wav"
        r = eng.render(RemixSettings(mode="screw", screw={k: v for k, v in PRESETS[pre].items() if k != "label"}),
                       files[0], None, path)
        x, _ = sf.read(path)
        rms = float(np.sqrt(np.mean(x ** 2)))
        print("screw", pre, "->", r["notes"], f"{r['duration']:.1f}s rms {rms:.3f}", flush=True)
        assert r["duration"] > 10 and rms > 0.01, f"screw {pre}: empty"
        assert np.isfinite(x).all(), f"screw {pre}: NaN"
    from djautomix.mashmix import MashupMix, MashMixSettings
    mpath = f"{base}_mashmix.wav"
    r = MashupMix(progress=lambda f, m: print(f"  {f:4.2f} {m}", flush=True)).render(
        files[:3], MashMixSettings(drop_bars=16, mash_bars=8), mpath)
    x, _ = sf.read(mpath)
    print("mashup mix ->", r["notes"], f"{r['duration']:.1f}s rms {float(np.sqrt(np.mean(x ** 2))):.3f}", flush=True)
    assert len(r["order"]) == 3 and r["duration"] > 30 and float(np.sqrt(np.mean(x ** 2))) > 0.01, "empty mashup mix"
    print("REMIX SELFTEST OK", flush=True)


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
    if len(sys.argv) >= 4 and sys.argv[1] == "--remix-selftest":
        _fix_streams(sys.argv[3] + ".log")
        try:
            remix_selftest(sys.argv[2], sys.argv[3])
        except Exception:
            import traceback
            with open(sys.argv[3] + ".error.txt", "w") as f:
                traceback.print_exc(file=f)
            sys.exit(1)
        sys.exit(0)
    _fix_streams()
    from djautomix.gui import main
    main()
