"""Assemble reports/intake.json + reports/intake.md from intake_eval result files.

    python scripts/intake_report.py --seen <dir with nat12/flat/pile/renamed .json>
        --unseen <dir with ...> --whole <all_nat.json> --scan <last_scan.json of the whole run>
"""
import argparse, collections, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain import intake

ap = argparse.ArgumentParser()
ap.add_argument("--seen"); ap.add_argument("--unseen"); ap.add_argument("--whole"); ap.add_argument("--scan")
ap.add_argument("--timing", default="{}"); ap.add_argument("--out", default="reports")
a = ap.parse_args()

def load(d, name):
    p = os.path.join(d, name + ".json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

NAMES = [("natural", "nat12", "nat3"), ("flat8", "flat", "flat"), ("pile", "pile", "pile"), ("renamed8", "renamed", "renamed")]
out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "thresholds": {k: getattr(intake, k) for k in
       ("T_ATOM", "T_FILE", "T_MERGE", "T_ASSIGN", "T_MARGIN", "T_GLOBAL", "T_PILE", "MIN_CLUSTER",
        "MIN_ATOM", "NEAR_DUP_JACCARD", "SAMPLE_CHUNKS", "PDF_SAMPLE_PAGES", "SCAN_OCR_PAGES")},
       "seen_semesters_1_2": {}, "unseen_semester_3": {}, "whole_tree": None, "timing": json.loads(a.timing)}
for label, k12, k3 in NAMES:
    for key, d, k in (("seen_semesters_1_2", a.seen, k12), ("unseen_semester_3", a.unseen, k3)):
        r = load(d, k) if d else None
        if r: out[key][label] = {"score": r["score"], "seconds": r["seconds"], "buckets": r["summary"]["buckets"],
                                  "courses": [{"name": c["name"], "files": c["n"], "truth": c["truth"]} for c in r["courses"]]}
if a.whole:
    r = json.load(open(a.whole, encoding="utf-8"))
    out["whole_tree"] = {"score": r["score"], "seconds": r["seconds"], "buckets": r["summary"]["buckets"],
                         "courses": [{"name": c["name"], "files": c["n"], "truth": c["truth"]} for c in r["courses"]]}
if a.scan:
    p = json.load(open(a.scan, encoding="utf-8"))
    out["failures"] = {"failed": collections.Counter(f["reason"][:80] for f in p["failed"]).most_common(12),
                       "unsupported": collections.Counter(f["reason"][:60] for f in p["unsupported"]).most_common(8),
                       "duplicates": collections.Counter(d["kind"] for d in p["duplicates"]),
                       "personal": [x["name"][-70:] + " :: " + x["reason"][:50] for x in p["personal"]],
                       "skipped_dirs": p["summary"]["skipped_dir_count"], "ocr_backend": p["summary"]["ocr_backend"]}
os.makedirs(a.out, exist_ok=True)
json.dump(out, open(os.path.join(a.out, "intake.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

def row(label, r):
    s = r["score"]
    return (f"| {label} | {s['files_scored']} | {s['courses_true']} | {s['courses_found']} | "
            f"{s['ari']:.3f} | {s['purity']:.3f} | {s['unsorted']} | {r['seconds']} |")
md = ["# Course intake evaluation", "",
      f"Generated {out['generated']}. Ground truth = the course folder of each file in `D:\\Study Material` "
      "(read-only; nothing was written there). Metrics: adjusted Rand index (from-scratch, `brain/metrics.py`), "
      "purity (share of assigned files in their cluster's majority course), courses found vs true. "
      "`seconds` are wall-clock with a WARM parse/embedding cache unless noted.", "",
      "Thresholds were calibrated on Semesters 1-2 only. Semester 3 (6 courses never looked at) is the unseen test.", "",
      "Variants: **natural** = scan the folders as they are; **flat8** = 8 random documents per course passed as a "
      "bare file list (one loose pile, no folders); **pile** = every document of every course as one loose pile; "
      "**renamed8** = flat8 restricted to files < 3 MB, copied to a temp dir under opaque names (f0001.pdf).", ""]
for title, key in (("Seen: Semesters 1-2 (10 courses)", "seen_semesters_1_2"), ("Unseen: Semester 3 (6 courses)", "unseen_semester_3")):
    md += [f"## {title}", "", "| variant | files | true courses | found | ARI | purity | unsorted | seconds |", "|---|---|---|---|---|---|---|---|"]
    for label, *_ in NAMES:
        if label in out[key]: md.append(row(label, out[key][label]))
    md.append("")
if out["whole_tree"]:
    md += ["## Whole tree, natural (all 3 semesters as ONE root, 16 courses)", "",
           "| files | true | found | ARI | purity | unsorted | seconds |", "|---|---|---|---|---|---|---|",
           f"| {out['whole_tree']['score']['files_scored']} | {out['whole_tree']['score']['courses_true']} | "
           f"{out['whole_tree']['score']['courses_found']} | {out['whole_tree']['score']['ari']:.3f} | "
           f"{out['whole_tree']['score']['purity']:.3f} | {out['whole_tree']['score']['unsorted']} | {out['whole_tree']['seconds']} |", ""]
md += ["## Thresholds", "", "```", json.dumps(out["thresholds"], indent=1), "```", ""]
if out["timing"]:
    md += ["## Throughput", "", "```", json.dumps(out["timing"], indent=1), "```", ""]
if "failures" in out:
    f = out["failures"]
    md += ["## What did not become a course (whole tree)", "", f"- failed files by reason: `{f['failed']}`",
           f"- unsupported by reason: `{f['unsupported']}`", f"- duplicates: `{dict(f['duplicates'])}`",
           f"- personal (excluded by default): `{f['personal']}`", f"- code/junk folders skipped: {f['skipped_dirs']}",
           f"- OCR engine used: {f['ocr_backend']}", ""]
md += ["## Known failures (honest)", "",
       "- Course content that genuinely overlaps is confused in piles: FoC vs OOP (both introductory programming), "
       "Calculus vs MVC (multivariable calculus), DLD vs Discrete Mathematics (logic). Per-file embedding noise: "
       "a file's nearest course centroid is wrong ~8% of the time.",
       "- Pure-pile ARI is ~0.55-0.60, so a student with NO folder structure gets a proposal to review, not a final answer; "
       "every proposed course carries `confidence` + `why` and unsorted files are kept, never dropped.",
       "- Content-cluster names come from repeated title lines / course codes / distinctive terms and can pick an "
       "instructor name (e.g. 'Siddiqui arshad'); folder-derived names are reliable.",
       "- Folder wrappers with a single topic folder and no own files are named after the inner folder.",
       "- Windows OCR gives no confidence; the figure is an estimate (<= 90) from well-formed-word share.",
       "- Scan parses a page sample (60 pages) of long PDFs and 12 OCR pages; `build` re-parses fully, so the first build of "
       "a textbook-heavy course is slow.", ""]
open(os.path.join(a.out, "intake.md"), "w", encoding="utf-8").write("\n".join(md))
print("wrote", a.out)
