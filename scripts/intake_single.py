"""Each course folder scanned ALONE as a root: must come out as exactly one course."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intake_eval as ev
from brain import intake
work, root = sys.argv[1], sys.argv[2]
emb = ev.embedder(); res = {}
for sem in sorted(os.listdir(root)):
    sp = os.path.join(root, sem)
    if not os.path.isdir(sp): continue
    for c in sorted(os.listdir(sp)):
        cp = os.path.join(sp, c)
        if not os.path.isdir(cp): continue
        p = intake.scan([cp], work, emb)
        sizes = sorted((len(x["files"]) for x in p["courses"]), reverse=True)
        res[f"{sem}/{c}"] = {"courses": len(p["courses"]), "sizes": sizes[:6], "unsorted": len(p["unsorted"]),
                             "names": [x["name"] for x in p["courses"]][:4]}
        print(sem, c, res[f"{sem}/{c}"], flush=True)
ok = sum(1 for v in res.values() if v["courses"] == 1)
print("exactly-one-course:", ok, "/", len(res))
json.dump({"single_course_root": res, "ok": ok, "total": len(res)}, open(os.path.join(work, "single.json"), "w"), indent=1)
