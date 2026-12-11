"""Evaluate course discovery on a read-only study tree (ground truth = course folder).

    python scripts/intake_eval.py --root "D:/Study Material" --work <tmpdir> --variant natural
Variants: natural (scan the tree as-is), flat (sample N docs/course, flattened into
one loose pile; read-only: paths are passed, nothing is copied), renamed (flat with
opaque names via a temp dir of hard links is NOT used: we pass path lists, and
discovery never reads names for flat piles anyway).
"""
import argparse, json, os, random, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "3"); os.environ.setdefault("MKL_NUM_THREADS", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from brain import intake
from brain.metrics import adjusted_rand_index

_last = [0.0]
def prog(p):
    t = time.time()
    if t - _last[0] > 5 or p["stage"] == "done":
        _last[0] = t
        print(f'[{time.strftime("%H:%M:%S")}] {p["stage"]} {p["done"]}/{p["total"]} {p["detail"][:70]}', file=sys.stderr, flush=True)

def embedder():
    import torch; torch.set_num_threads(3)
    from brain.features import SentenceTransformerEmbedder
    return SentenceTransformerEmbedder(cache_dir=None)

TRUTH = {}   # path -> truth label (filled from the natural scan's origins)

def truth_of(f, root=None):
    """Ground truth = the course folder: first two parts of the file's origin path."""
    if isinstance(f, str):
        return TRUTH[f]
    p = f["origin"].split("/")
    return "/".join(p[:2]) if p[0].lower().startswith("semester") else p[0]

def score(prop, root, sems):
    pairs = []
    for ci, c in enumerate(prop["courses"]):
        for f in c["files"]:
            pairs.append((TRUTH.get(f["path"]) or truth_of(f), f"c{ci}"))
    for f in prop["unsorted"]:
        pairs.append((TRUTH.get(f["path"]) or truth_of(f), "unsorted"))
    pairs = [p for p in pairs if any(p[0].startswith(s) for s in sems)]
    if not pairs: return {}
    t, p = zip(*pairs)
    # purity
    from collections import Counter, defaultdict
    byc = defaultdict(list)
    for a, b in pairs: byc[b].append(a)
    pur = sum(Counter(v).most_common(1)[0][1] for k, v in byc.items() if k != "unsorted")
    n_assigned = sum(len(v) for k, v in byc.items() if k != "unsorted")
    return {"ari": round(adjusted_rand_index(list(t), list(p)), 4),
            "purity": round(pur / max(n_assigned, 1), 4),
            "files_scored": len(pairs), "unsorted": len(byc.get("unsorted", [])),
            "courses_found": len([k for k in byc if k != "unsorted"]),
            "courses_true": len(set(t))}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/Study Material")
    ap.add_argument("--work", required=True)
    ap.add_argument("--variant", default="natural")
    ap.add_argument("--sems", default="Semester 1,Semester 2,Semester 3")
    ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sems = a.sems.split(",")
    emb = embedder()
    t0 = time.time()
    folders = [os.path.join(a.root, s) for s in sems]
    if a.variant == "natural":
        prop = intake.scan(folders, a.work, emb, on_progress=prog)
        for c in prop["courses"]: [TRUTH.setdefault(f["path"], truth_of(f)) for f in c["files"]]
    else:
        # Derive ground truth from a natural scan, then rescan ONLY a path list
        # (read-only: nothing is copied from the study tree, except `renamed`
        # which copies <3 MB sample files into a temp dir under opaque names).
        base = intake.scan(folders, a.work, emb, on_progress=prog)
        rnd = random.Random(a.seed)
        allf = [f for c in base["courses"] for f in c["files"]] + base["unsorted"]
        byt = {}
        for f in allf:
            TRUTH[f["path"]] = truth_of(f); byt.setdefault(truth_of(f), []).append(f)
        pick = []
        for t in sorted(byt):
            fs = sorted(byt[t], key=lambda f: f["path"]); rnd.shuffle(fs)
            if a.variant == "renamed":
                fs = [f for f in fs if os.path.getsize(f["path"]) < 3 * 1024 * 1024]
            pick += [f["path"] for f in (fs if a.variant == "pile" else fs[:a.per])]
        if a.variant == "renamed":
            import shutil
            tmp = os.path.join(a.work, "renamed_src"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            new = []
            for i, p in enumerate(pick):
                q = os.path.join(tmp, "f%04d%s" % (i, os.path.splitext(p)[1].lower())); shutil.copy2(p, q)
                TRUTH[q] = TRUTH[p]; new.append(q)
            pick = new
        prop = intake.scan(pick, a.work, emb, on_progress=prog)
    for nm in ("last_scan.json", f"last_scan_{a.variant}.json"):
        open(os.path.join(a.work, nm), "w", encoding="utf-8").write(json.dumps(prop))
    res = {"variant": a.variant, "seconds": round(time.time() - t0, 1),
           "summary": prop["summary"], "score": score(prop, a.root, sems),
           "courses": [{"name": c["name"], "n": len(c["files"]), "conf": c["confidence"], "why": c["why"],
                        "truth": dict(__import__("collections").Counter(TRUTH.get(f["path"]) or truth_of(f) for f in c["files"]))}
                       for c in prop["courses"]]}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out: open(a.out, "w", encoding="utf-8").write(json.dumps(res, indent=1, ensure_ascii=False))
