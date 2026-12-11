"""Grid-search discovery thresholds on cached scans (Semester 1-2 only!).

    python scripts/intake_calibrate.py --work <work_dir_with_cache> --sems "Semester 1,Semester 2"
Re-scans from the parse/embedding cache (no model calls), varying thresholds."""
import argparse, itertools, os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import intake_eval as ev
from brain import intake

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--root", default="D:/Study Material")
    ap.add_argument("--sems", default="Semester 1,Semester 2"); ap.add_argument("--mode", default="natural")
    ap.add_argument("--per", type=int, default=8); ap.add_argument("--grid", default="")
    a = ap.parse_args(); sems = a.sems.split(",")
    emb = ev.embedder()
    folders = [os.path.join(a.root, s) for s in sems]
    base = intake.scan(folders, a.work, emb)
    if a.mode == "flat":
        rnd = random.Random(0)
        allf = [f for c in base["courses"] for f in c["files"]] + base["unsorted"]
        byt = {}
        for f in allf: byt.setdefault(ev.truth_of(f["path"], a.root), []).append(f)
        pick = []
        for t in sorted(byt):
            fs = sorted(byt[t], key=lambda f: f["path"]); rnd.shuffle(fs); pick += [f["path"] for f in fs[:a.per]]
        folders = pick; work = os.path.join(a.work, "flat")
    else:
        work = a.work
    grid = json.loads(a.grid) if a.grid else {"T_FILE": [0.45, 0.5, 0.55, 0.6], "T_ATOM": [0.6]}
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        for k, v in zip(keys, vals): setattr(intake, k, v)
        p = intake.scan(folders, work, emb)
        print(dict(zip(keys, vals)), ev.score(p, a.root, sems), flush=True)
