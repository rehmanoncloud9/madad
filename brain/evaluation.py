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

from .engine_client import EngineClientError, search
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank

# "rerank" runs hybrid through the Engine's feature-based re-ranker
# (contract A.4) with the Brain's saved weights — the F7 comparison mode.
DEFAULT_MODES = ("keyword", "semantic", "hybrid")
KNOWN_MODES = ("keyword", "semantic", "hybrid", "rerank")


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
    needs_embedder = any(m in ("semantic", "hybrid") for m in modes)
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
        for q in questions:
            engine_mode = "hybrid" if mode == "rerank" else mode
            rerank = {"weights": rerank_weights} if mode == "rerank" else None
            try:
                response = search(q["question"], q["course"], mode=engine_mode,
                                  k=k, embedder=embedder,
                                  engine_path=engine_path, data_dir=data_dir,
                                  rerank=rerank)
            except EngineClientError as e:
                raise EvaluationError(
                    f"{q['_file']} ({mode}): engine call failed: {e}") from e
            retrieved = [r["chunk_id"] for r in response.get("results", [])]
            rows.append({
                "file": q["_file"],
                "topic": q.get("expected_topic", "untagged"),
                "recall": recall_at_k(q["expected_chunk_ids"], retrieved, k),
                "rr": reciprocal_rank(q["expected_chunk_ids"], retrieved),
                "ndcg": ndcg_at_k(q["expected_chunk_ids"], retrieved, k),
            })

        by_topic: dict = {}
        for row in rows:
            by_topic.setdefault(row["topic"], []).append(row)
        report["modes"][mode] = {
            "recall_at_k": mean([r["recall"] for r in rows]),
            "mrr": mean([r["rr"] for r in rows]),
            "ndcg_at_k": mean([r["ndcg"] for r in rows]),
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


def format_report(report: dict) -> str:
    lines = [f"Evaluation: {report['question_count']} questions, "
             f"k={report['k']} (target recall@{report['k']} >= 0.8)"]
    for mode, stats in report["modes"].items():
        lines.append(f"\n{mode:>9}: recall@{report['k']} = {stats['recall_at_k']:.3f}, "
                     f"MRR = {stats['mrr']:.3f}, "
                     f"nDCG@{report['k']} = {stats['ndcg_at_k']:.3f}")
        for topic, t in stats["per_topic"].items():
            lines.append(f"           {topic}: recall {t['recall_at_k']:.2f}, "
                         f"MRR {t['mrr']:.2f}, nDCG {t['ndcg_at_k']:.2f} "
                         f"({t['questions']} q)")
        if stats["misses"]:
            lines.append(f"           misses: {', '.join(stats['misses'])}")
    return "\n".join(lines)
