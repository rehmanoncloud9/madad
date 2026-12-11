"""Measure the quiz engine: are verified questions better than raw ones?

    python -m brain.quiz_eval gen   [--per-course 10] [--seed 11]   # writes the blind sheet + a hidden log
    python -m brain.quiz_eval score                                  # joins labels, writes reports/quiz.{json,md}

gen draws passages from the "label" half of each course (passage hash parity); thresholds are tuned on the other
half, so the labelled sample never informs the checks. The blind sheet shows passage, question, options and the
model's claimed key in shuffled order, with nothing about which questions the checks accepted. Labels come from
evaluation/quiz_labels.jsonl, one JSON object per line:
    {"id", "key_correct", "one_correct", "self_contained", "answerable", "worth_asking", "good"}
and are written by an AI labeller, not a human.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter

from . import quizgen
from .interface_files import read_chunk_file

COURSES = ("OOP", "DBS", "DLD", "ICT")
BLIND = os.path.join("evaluation", "quiz_blind.json")
LOG = os.path.join("evaluation", "quiz_gen_log.json")
LABELS = os.path.join("evaluation", "quiz_labels.jsonl")


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def label_half(passages: list, half: int) -> list:
    return [p for p in passages if int(quizgen.passage_hash(p["text"]), 16) % 2 == half]


def _embedder():
    try:
        from .features import SentenceTransformerEmbedder
        e = SentenceTransformerEmbedder(cache_dir=None)
        return (lambda t: e.embed([t])[0]), "all-MiniLM-L6-v2"
    except Exception:  # noqa: BLE001 - fall back, and say so in the report
        return None, "hashed character trigrams (no model)"


def gen(per_course: int, seed: int, data_dir: str = "data") -> None:
    from .slm import LocalSLM
    slm = LocalSLM(data_dir)
    embed, embed_name = _embedder()
    rows, hidden, stats, t_all = [], [], Counter(), time.time()
    rng = random.Random(seed)
    try:
        slm.start()
        for course in COURSES:
            ps = quizgen.passages_from_chunks(read_chunk_file(os.path.join(data_dir, "courses", course, "chunks.jsonl")))
            sink, cs = [], Counter()
            t0 = time.time()
            list(quizgen.generate(label_half(ps, 1), slm, embed, 10 ** 6, kinds=["mcq"], seed=seed,
                                  cancel=lambda: len(sink) >= per_course, stats=cs, sink=sink))
            stats.update(cs)
            for c in sink:
                opts = [c["answer_text"]] + c["distractors"]
                order = list(range(len(opts)))
                rng.shuffle(order)
                cid = quizgen._qid("raw", c["question"], c["answer_text"], c["passage_id"])
                rows.append({"id": cid, "course": course, "passage": c["passage"], "question": c["question"],
                             "options": [opts[i] for i in order], "claimed_key": order.index(0)})
                hidden.append({"id": cid, "course": course, "accepted": c["accepted"], "reject_reason": c["reject_reason"],
                               "checks": c["checks"]})
            print(f"{course}: {len(sink)} raw in {time.time() - t0:.0f}s", flush=True)
    finally:
        slm.stop()
    rng.shuffle(rows)
    os.makedirs("evaluation", exist_ok=True)
    with open(BLIND, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    with open(LOG, "w", encoding="utf-8") as f:
        json.dump({"hidden": hidden, "seconds": time.time() - t_all, "stats": dict(stats), "embedder": embed_name,
                   "seed": seed, "per_course": per_course, "model": slm.name}, f)
    print(f"wrote {len(rows)} blind items; do not open {LOG} before labelling")


def _rate(rows: list) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r["good"])
    lo, hi = wilson(k, n)
    return {"n": n, "good": k, "rate": round(k / n, 3) if n else None, "ci95": [round(lo, 3), round(hi, 3)]}


def score() -> dict:
    with open(LOG, encoding="utf-8") as f:
        log = json.load(f)
    labels = {}
    with open(LABELS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                labels[r["id"]] = r
    hidden = {h["id"]: h for h in log["hidden"]}
    missing = [i for i in hidden if i not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} generated items have no label yet")
    rows = [{**hidden[i], **labels[i]} for i in hidden]
    acc = [r for r in rows if r["accepted"]]
    rej = [r for r in rows if not r["accepted"]]
    rubric = {k: sum(1 for r in rows if r[k]) for k in ("key_correct", "one_correct", "self_contained", "answerable", "worth_asking")}
    by_reason = {}
    for r in rej:
        d = by_reason.setdefault(r["reject_reason"], {"dropped": 0, "were_good": 0})
        d["dropped"] += 1
        d["were_good"] += bool(r["good"])
    out = {"labeller": "AI, blinded and shuffled; not a human", "labelled": len(rows),
           "raw": _rate(rows), "verified": _rate(acc), "rejected": _rate(rej),
           "acceptance_rate": round(len(acc) / len(rows), 3) if rows else None,
           "acceptance_ci95": [round(x, 3) for x in wilson(len(acc), len(rows))],
           "seconds_per_raw_question": round(log["seconds"] / len(rows), 1) if rows else None,
           "seconds_per_verified_question": round(log["seconds"] / len(acc), 1) if acc else None,
           "rubric_failures_raw": {k: len(rows) - v for k, v in rubric.items()},
           "rejected_by_reason": by_reason, "per_course": {}, "model": log["model"], "embedder": log["embedder"],
           "seed": log["seed"], "total_seconds": round(log["seconds"])}
    for c in sorted({r["course"] for r in rows}):
        sub = [r for r in rows if r["course"] == c]
        out["per_course"][c] = {"raw": _rate(sub), "verified": _rate([r for r in sub if r["accepted"]])}
    os.makedirs("reports", exist_ok=True)
    with open(os.path.join("reports", "quiz.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join("reports", "quiz.md"), "w", encoding="utf-8") as f:
        f.write(_md(out))
    return out


def _pct(d: dict) -> str:
    if not d["n"]:
        return "n/a (no questions)"
    return f"{d['good']}/{d['n']} = {d['rate']:.0%} (95% CI {d['ci95'][0]:.0%} to {d['ci95'][1]:.0%})"


def _md(o: dict) -> str:
    lines = ["# Quiz engine: raw versus verified multiple-choice questions", "",
             f"Model: {o['model']}. Embedder for near-duplicate checks: {o['embedder']}. Seed {o['seed']}.", "",
             f"**Labels are by an AI labeller, not a human.** It read each passage and question blind, in shuffled order, "
             f"before seeing which questions the checks accepted. A question counts as good only if all five rubric items hold: "
             f"the marked key is correct, exactly one option is correct, the question is self-contained, it is answerable from the "
             f"passage, and it is worth asking. Intervals are Wilson 95%.", "",
             f"| Set | Good | ", "|---|---|",
             f"| Raw (every question the model wrote) | {_pct(o['raw'])} |",
             f"| Verified (accepted by all checks) | {_pct(o['verified'])} |",
             f"| Rejected by the checks | {_pct(o['rejected'])} |", "",
             f"Acceptance rate: {o['acceptance_rate']:.0%} (95% CI {o['acceptance_ci95'][0]:.0%} to {o['acceptance_ci95'][1]:.0%}) "
             f"of {o['labelled']} raw questions.",
             f"Cost on a shared Ryzen 5 4500U, CPU only: {o['seconds_per_raw_question']} s per raw question, "
             f"{o['seconds_per_verified_question']} s per verified question ({o['total_seconds']} s total).", "",
             "## Rubric failures among the raw questions", ""]
    lines += [f"- {k}: {v} of {o['labelled']} failed" for k, v in o["rubric_failures_raw"].items()]
    lines += ["", "## Rejections by reason (dropped / of those, labelled good)", ""]
    lines += [f"- {k}: {v['dropped']} / {v['were_good']}" for k, v in sorted(o["rejected_by_reason"].items(), key=lambda x: -x[1]["dropped"])]
    lines += ["", "## Per course", "", "| Course | Raw good | Verified good |", "|---|---|---|"]
    lines += [f"| {c} | {_pct(v['raw'])} | {_pct(v['verified'])} |" for c, v in o["per_course"].items()]
    lines += ["", "With so few labelled questions the intervals are wide; read the difference, not the point values."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "score"))
    ap.add_argument("--per-course", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a.per_course, a.seed)
    else:
        print(json.dumps(score(), indent=1)[:1500])


if __name__ == "__main__":
    main()
