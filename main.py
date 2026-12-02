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
    plan = build_plan(tracks, Settings(fx_chance=1.0))
    for t in plan["transitions"]:
        print("->", t["label"], flush=True)
    render(plan, out)
    print("SELFTEST OK", os.path.getsize(out), flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) >= 4 and sys.argv[1] == "--selftest":
        try:
            selftest(sys.argv[2], sys.argv[3])
        except Exception:
            import traceback
            with open(sys.argv[3] + ".error.txt", "w") as f:
                traceback.print_exc(file=f)
            sys.exit(1)
        sys.exit(0)
    from djautomix.gui import main
    main()
