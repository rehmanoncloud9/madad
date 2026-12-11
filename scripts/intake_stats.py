"""Similarity statistics behind the discovery thresholds (read from a scan cache)."""
import json, os, sys, itertools, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain import intake
work, tag, sems = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
cache = os.path.join(work, "cache")
prop = json.load(open(os.path.join(work, "last_scan.json"), encoding="utf-8"))
rows = []
for c in prop["courses"] + [{"files": prop["unsorted"]}]:
    for f in c["files"]:
        m = intake._load_emb(cache, f["sha256"], tag)
        if m is None: continue
        v = m.mean(axis=0); v /= max(np.linalg.norm(v), 1e-9)
        o = f["origin"].split("/")
        truth = "/".join(o[:2])
        if not any(truth.startswith(s) for s in sems): continue
        rows.append((truth, "/".join(o[2:4]) if len(o) > 3 else "(direct)", v))
V = np.vstack([r[2] for r in rows]); T = [r[0] for r in rows]; S = [r[1] for r in rows]
def cen(idx): c = V[idx].mean(axis=0); return c / np.linalg.norm(c)
courses = sorted(set(T)); C = np.vstack([cen([i for i, t in enumerate(T) if t == c]) for c in courses])
M = C @ C.T; off = M[np.triu_indices(len(courses), 1)]
print("between-course CENTROID cos: min %.2f mean %.2f p90 %.2f max %.2f" % (off.min(), off.mean(), np.percentile(off, 90), off.max()))
for i, j in zip(*np.where(np.triu(M, 1) > np.percentile(off, 90))): print("  high:", courses[i], courses[j], round(M[i, j], 2))
w = []
for c in courses:
    idx = [i for i, t in enumerate(T) if t == c]
    groups = collections.defaultdict(list)
    for i in idx: groups[S[i]].append(i)
    big = [g for g in groups.values() if len(g) >= 3]
    for a, b in itertools.combinations(big, 2): w.append(float(cen(a) @ cen(b)))
w = np.array(w)
print("within-course sub-folder CENTROID cos: n=%d min %.2f p10 %.2f mean %.2f" % (len(w), w.min(), np.percentile(w, 10), w.mean()))
# file level
fs, fd = [], []
rng = np.random.RandomState(0)
for _ in range(20000):
    i, j = rng.randint(len(V), size=2)
    if i == j: continue
    (fs if T[i] == T[j] else fd).append(float(V[i] @ V[j]))
print("file-file cos same-course mean %.2f p25 %.2f | different-course mean %.2f p75 %.2f p95 %.2f" % (
    np.mean(fs), np.percentile(fs, 25), np.mean(fd), np.percentile(fd, 75), np.percentile(fd, 95)))
# file -> own centroid vs nearest other centroid
own, oth, lead = [], [], []
for i, t in enumerate(T):
    s = C @ V[i]; k = courses.index(t); own.append(s[k]); s2 = np.delete(s, k); oth.append(s2.max()); lead.append(s[k] - s2.max())
print("file->own centroid mean %.2f ; best other mean %.2f ; lead p10 %.2f p50 %.2f ; wrong-nearest %.1f%%" % (
    np.mean(own), np.mean(oth), np.percentile(lead, 10), np.percentile(lead, 50), 100 * np.mean(np.array(lead) < 0)))
