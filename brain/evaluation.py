"""Evaluation suite (R12): make every retrieval change measurable with one
command, and double as the weekly integration test — it exercises the real
Engine subprocess through the query protocol, never a mock.

The standing dataset lives in evaluation/question_NN.json (repo-versioned):

    {"question": "...", "course": "DBS", "expected_chunk_ids": ["..."],
     "expected_document": "lec3.pdf", "expected_topic": "normalization"}

Metrics (recall@5, MRR) are from scratch in brain/metrics.py.
"""

from __future__ import annotations

import glob
import json
import os

from .engine_client import EngineClientError, query_engine_batch
from .metrics import (average_precision, hit_rate_at_k, mean, ndcg_at_k,
                      percentile, precision_at_k, recall_at_k,
                      reciprocal_rank)

# "rerank" runs hybrid through the Engine's feature-based re-ranker
# (contract A.4) with the Brain's saved weights — the F7 comparison mode.
# "rrf" runs hybrid with Reciprocal Rank Fusion (contract A.4b) — the
# fusion-method A/B against plain weighted hybrid.
DEFAULT_MODES = ("keyword", "semantic", "hybrid")
KNOWN_MODES = ("keyword", "semantic", "hybrid", "rerank", "rrf")


class EvaluationError(Exception):
    pass


def load_questions(eval_dir: str = "evaluation") -> list:
    paths = sorted(glob.glob(os.path.join(eval_dir, "question_*.json")))
    if not paths:
        raise EvaluationError(
            f"no question_*.json files in {eval_dir} — author the standing "
            f"dataset first (see evaluation/README.md)")
    questions = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            try:
                q = json.load(f)
            except ValueError as e:
                raise EvaluationError(f"{path}: not valid JSON: {e}") from e
        for field in ("question", "course", "expected_chunk_ids"):
            if not q.get(field):
                raise EvaluationError(f"{path}: missing or empty {field!r}")
        q["_file"] = os.path.basename(path)
        questions.append(q)
    return questions


def evaluate(modes=DEFAULT_MODES, eval_dir: str = "evaluation",
             data_dir: str = "data", engine_path: str = "engine/build/madad_engine.exe",
             embedder=None, k: int = 5) -> dict:
    """Run every question through the Engine per mode; return the report dict."""
    questions = load_questions(eval_dir)
    needs_embedder = any(m in ("semantic", "hybrid", "rrf") for m in modes)
    if needs_embedder and embedder is None:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    rerank_weights = None
    if "rerank" in modes:
        from .ranking import load_weights
        rerank_weights = load_weights(data_dir)

    report = {"k": k, "question_count": len(questions), "modes": {}}
    for mode in modes:
        if mode not in KNOWN_MODES:
            raise EvaluationError(
                f"unknown mode {mode!r} (known: {', '.join(KNOWN_MODES)})")
        rows = []
        # Batch protocol (contract §7 batch mode): every question for this
        # mode goes through ONE Engine process — the course index loads once,
        # not once per question.
        if mode == "rerank":
            engine_mode = "hybrid"
        elif mode == "rrf":
            engine_mode = "hybrid"
        else:
            engine_mode = mode
        requests = []
        for q in questions:
            request = {"mode": engine_mode, "course": q["course"], "k": k,
                       "query_text": q["question"]}
            if engine_mode in ("semantic", "hybrid"):
                vector = embedder.embed([q["question"]])[0]
                request["query_embedding"] = [float(x) for x in vector]
            if mode == "rerank":
                request["rerank"] = {"weights": rerank_weights}
            if mode == "rrf":
                request["fusion"] = {"method": "rrf"}
            requests.append(request)
        try:
            responses = query_engine_batch(requests, engine_path=engine_path,
                                           data_dir=data_dir)
        except EngineClientError as e:
            raise EvaluationError(
                f"{mode}: engine batch call failed: {e}") from e

        for q, request, response in zip(questions, requests, responses):
            if not response.get("ok"):
                err = response.get("error", {})
                raise EvaluationError(
                    f"{q['_file']} ({mode}): engine call failed: "
                    f"{err.get('code', 'unknown')}: "
                    f"{err.get('message', 'no message')}")
            retrieved = [r["chunk_id"] for r in response.get("results", [])]
            rows.append({
                "file": q["_file"],
                "topic": q.get("expected_topic", "untagged"),
                "latency_ms": float(response.get("latency_ms", 0.0)),
                "recall": recall_at_k(q["expected_chunk_ids"], retrieved, k),
                "precision": precision_at_k(q["expected_chunk_ids"], retrieved, k),
                "hit": hit_rate_at_k(q["expected_chunk_ids"], retrieved, k),
                "ap": average_precision(q["expected_chunk_ids"], retrieved),
                "rr": reciprocal_rank(q["expected_chunk_ids"], retrieved),
                "ndcg": ndcg_at_k(q["expected_chunk_ids"], retrieved, k),
            })

        latencies = [r["latency_ms"] for r in rows]
        by_topic: dict = {}
        for row in rows:
            by_topic.setdefault(row["topic"], []).append(row)
        report["modes"][mode] = {
            "recall_at_k": mean([r["recall"] for r in rows]),
            "precision_at_k": mean([r["precision"] for r in rows]),
            "hit_rate": mean([r["hit"] for r in rows]),
            "map": mean([r["ap"] for r in rows]),
            "mrr": mean([r["rr"] for r in rows]),
            "ndcg_at_k": mean([r["ndcg"] for r in rows]),
            "latency_ms_p50": percentile(latencies, 50),
            "latency_ms_p95": percentile(latencies, 95),
            # Per-question rows kept so mode comparisons (bootstrap
            # significance) and baselines can align across runs.
            "per_question": [{"file": r["file"], "recall": r["recall"],
                              "ap": r["ap"], "rr": r["rr"],
                              "ndcg": r["ndcg"]} for r in rows],
            "per_topic": {
                topic: {"recall_at_k": mean([r["recall"] for r in topic_rows]),
                        "mrr": mean([r["rr"] for r in topic_rows]),
                        "ndcg_at_k": mean([r["ndcg"] for r in topic_rows]),
                        "questions": len(topic_rows)}
                for topic, topic_rows in sorted(by_topic.items())
            },
            "misses": [r["file"] for r in rows if r["recall"] == 0.0],
        }
    return report


def save_report(report: dict, reports_dir: str = "reports",
                stamp: str | None = None) -> str:
    """Persist a formatted report under reports/ and return its path."""
    import datetime
    import os

    os.makedirs(reports_dir, exist_ok=True)
    if stamp is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%d_%H%M%S")
    path = os.path.join(reports_dir, f"evaluation_{stamp}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_report(report) + "\n")
    return path


# ---------------------------------------------------------------------------
# Baselines + regression gates + significance (F-eval-ci)
# ---------------------------------------------------------------------------

BASELINE_METRICS = ("recall_at_k", "ndcg_at_k", "map")


def save_baseline(report: dict, path: str) -> str:
    """Freeze the per-mode headline metrics for later regression gating."""
    import json
    import os

    baseline = {mode: {m: stats[m] for m in BASELINE_METRICS}
                for mode, stats in report["modes"].items()}
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=1)
    return path


def load_baseline(path: str) -> dict:
    import json

    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise EvaluationError(f"{path}: baseline must be a JSON object")
    return doc


def check_gate(report: dict, baseline: dict,
               max_regression: float = 0.02) -> list[dict]:
    """Regressions where a mode's metric dropped more than the allowed
    amount vs. the frozen baseline. Empty list == gate passes."""
    regressions = []
    for mode, old in baseline.items():
        new = report["modes"].get(mode)
        if new is None:
            continue  # mode not re-run: not a regression
        for metric in BASELINE_METRICS:
            if metric in old and metric in new:
                drop = old[metric] - new[metric]
                if drop > max_regression + 1e-9:
                    regressions.append({
                        "mode": mode, "metric": metric,
                        "baseline": old[metric], "now": new[metric],
                        "drop": round(drop, 4)})
    return regressions


def compare_modes(report: dict, mode_a: str, mode_b: str,
                  metric: str = "recall_at_k", iters: int = 2000) -> dict:
    """Paired-bootstrap significance between two evaluated modes
    (Smucker et al., SIGIR 2007). Positive mean_delta favors A."""
    from .metrics import paired_bootstrap

    modes = report.get("modes", {})
    for name in (mode_a, mode_b):
        if name not in modes:
            raise EvaluationError(
                f"cannot compare: mode '{name}' was not evaluated "
                f"(evaluated: {', '.join(sorted(modes))})")
    rows_a = {q["file"]: q for q in modes[mode_a]["per_question"]}
    rows_b = {q["file"]: q for q in modes[mode_b]["per_question"]}
    shared = sorted(set(rows_a) & set(rows_b))
    if not shared:
        raise EvaluationError("no shared questions between the two modes")
    scores_a = [rows_a[f][metric] for f in shared]
    scores_b = [rows_b[f][metric] for f in shared]
    result = paired_bootstrap(scores_a, scores_b, iters=iters)
    result.update({"mode_a": mode_a, "mode_b": mode_b, "metric": metric})
    return result


def format_comparison(comparison: dict) -> str:
    verdict = ("significant" if comparison["p_value"] < 0.05
               else "not significant")
    arrow = ">" if comparison["mean_delta"] > 0 else (
        "<" if comparison["mean_delta"] < 0 else "=")
    return (f"{comparison['mode_a']} vs {comparison['mode_b']} on "
            f"{comparison['metric']}: {comparison['mode_a']} {arrow} "
            f"{comparison['mode_b']} by {abs(comparison['mean_delta']):.4f} "
            f"(p={comparison['p_value']:.4f}, {verdict}, "
            f"{comparison['queries']} questions)")


def format_report(report: dict) -> str:
    lines = [f"Evaluation: {report['question_count']} questions, "
             f"k={report['k']} (target recall@{report['k']} >= 0.8)"]
    for mode, stats in report["modes"].items():
        lines.append(f"\n{mode:>9}: recall@{report['k']} = {stats['recall_at_k']:.3f}, "
                     f"MRR = {stats['mrr']:.3f}, "
                     f"nDCG@{report['k']} = {stats['ndcg_at_k']:.3f}")
        lines.append(f"           MAP = {stats['map']:.3f}, "
                     f"P@{report['k']} = {stats['precision_at_k']:.3f}, "
                     f"hit rate = {stats['hit_rate']:.3f}, "
                     f"latency p50/p95 = "
                     f"{stats['latency_ms_p50']:.1f}/"
                     f"{stats['latency_ms_p95']:.1f} ms")
        for topic, t in stats["per_topic"].items():
            lines.append(f"           {topic}: recall {t['recall_at_k']:.2f}, "
                         f"MRR {t['mrr']:.2f}, nDCG {t['ndcg_at_k']:.2f} "
                         f"({t['questions']} q)")
        if stats["misses"]:
            lines.append(f"           misses: {', '.join(stats['misses'])}")
    return "\n".join(lines)
