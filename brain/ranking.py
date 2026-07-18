"""Ranking v2 (DESIGN_V2 F7): RRF baseline and coordinate-ascent weight
fitting for the Engine's feature-based hybrid re-ranker (contract A.4).

The Engine evaluates the linear model at query time; this module owns the
weights. Fitting never re-queries the Engine per candidate weight vector:
candidates are fetched ONCE per question with `explain_features: true`, and
coordinate ascent re-scores the cached feature vectors in memory, maximizing
nDCG@k directly (from-scratch, no optimizer library). The fitted weights are
a Brain-private artifact (data/ranking_weights.json) — not an interface file.

Baselines the fitted weights must beat (both computed from the same cache):
- plain hybrid = weights {bm25: 0.5, semantic: 0.5, rest 0} (same pool and
  normalization as the Engine's classic fusion);
- RRF (reciprocal rank fusion), the tuning-free standard.

`weakness` is deliberately excluded from fitting and pinned to 0: it is
opt-in personalization (study mode), not a relevance signal, and letting it
chase relevance judgments would fit noise.
"""

from __future__ import annotations

import json
import os

from .engine_client import EngineClientError, search
from .evaluation import EvaluationError, load_questions
from .metrics import mean, ndcg_at_k

FEATURES = ("bm25", "semantic", "topic_match", "type_prior", "ocr_conf",
            "weakness", "quality_prior")
FITTED_FEATURES = ("bm25", "semantic", "topic_match", "type_prior", "ocr_conf")
DEFAULT_WEIGHTS = {"bm25": 0.4, "semantic": 0.4, "topic_match": 0.1,
                   "type_prior": 0.05, "ocr_conf": 0.05, "weakness": 0.0,
                   "quality_prior": 0.0}
HYBRID_BASELINE_WEIGHTS = {"bm25": 0.5, "semantic": 0.5, "topic_match": 0.0,
                           "type_prior": 0.0, "ocr_conf": 0.0, "weakness": 0.0,
                           "quality_prior": 0.0}
# Default quality-prior weight when feedback learning is switched on (opt-in,
# like weakness/study mode). Kept small: the prior only nudges chunks that
# actually have feedback (all others sit at the neutral 0.5), so a light touch
# is enough to sink repeatedly-unhelpful chunks without swamping relevance.
DEFAULT_QUALITY_WEIGHT = 0.15
WEIGHTS_FILE = "ranking_weights.json"
GRID = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


class RankingError(Exception):
    pass


# ---------------------------------------------------------------------------
# Weights artifact (Brain-private)
# ---------------------------------------------------------------------------

def weights_path(data_dir: str = "data") -> str:
    return os.path.join(data_dir, WEIGHTS_FILE)


def load_weights(data_dir: str = "data") -> dict:
    """Fitted weights when present, contract defaults otherwise."""
    path = weights_path(data_dir)
    if not os.path.exists(path):
        return dict(DEFAULT_WEIGHTS)
    with open(path, "r", encoding="utf-8") as f:
        try:
            stored = json.load(f)
        except ValueError as e:
            raise RankingError(f"{path} is not valid JSON: {e} — delete it or "
                               f"re-run `python -m brain fit-ranking`") from e
    weights = stored.get("weights")
    if not isinstance(weights, dict) or not weights:
        raise RankingError(f"{path} has no 'weights' object — re-run "
                           f"`python -m brain fit-ranking`")
    unknown = sorted(set(weights) - set(FEATURES))
    if unknown:
        raise RankingError(f"{path} has unknown feature(s) {unknown} — "
                           f"fitted by a newer Brain? Re-run fit-ranking")
    merged = dict(DEFAULT_WEIGHTS)
    merged.update({f: float(weights[f]) for f in weights})
    return merged


def save_weights(weights: dict, data_dir: str = "data",
                 report: dict | None = None) -> str:
    path = weights_path(data_dir)
    payload = {"weights": {f: weights[f] for f in FEATURES}}
    if report:
        payload["fit_report"] = report
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def rerank_with_quality(course: str, data_dir: str = "data",
                        weights: dict | None = None,
                        quality_weight: float = DEFAULT_QUALITY_WEIGHT,
                        query_topics: list | None = None,
                        explain_features: bool = False) -> dict:
    """Assemble a `rerank` object (contract A.4) that folds this course's
    Beta-smoothed feedback into the ranker (DESIGN_V2 F13b, level 1).

    The quality-prior map is PERSONAL (feedback.jsonl) and passed per query —
    it never becomes an interface file. With no feedback yet, the map is
    omitted and the quality weight is dropped to 0, so the ranker behaves
    exactly as before (retrieval improves only once the user starts rating).
    """
    from .feedback import quality_priors

    weights = dict(weights) if weights else load_weights(data_dir)
    priors = quality_priors(data_dir, course)
    rerank: dict = {"weights": weights}
    if priors:
        weights["quality_prior"] = quality_weight
        rerank["quality_priors"] = priors
    else:
        weights["quality_prior"] = 0.0
    if query_topics:
        rerank["query_topics"] = list(query_topics)
    if explain_features:
        rerank["explain_features"] = True
    return rerank


# ---------------------------------------------------------------------------
# RRF baseline
# ---------------------------------------------------------------------------

def rrf(rank_lists: list, c: int = 60) -> list:
    """Reciprocal rank fusion: score(d) = Σ_lists 1 / (c + rank_d).

    `rank_lists` are ranked ID lists (best first). Returns fused IDs, best
    first, ties broken lexically for determinism.
    """
    scores: dict = {}
    for ranked in rank_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (c + rank)
    return [doc for doc, _ in
            sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


# ---------------------------------------------------------------------------
# Candidate fetching (one Engine round-trip set per question)
# ---------------------------------------------------------------------------

def fetch_candidates(questions: list, data_dir: str = "data",
                     engine_path: str = "engine/build/madad_engine.exe",
                     embedder=None, pool_k: int = 50) -> list:
    """Per question: rerank candidates with feature vectors (for fitting)
    plus the keyword and semantic ranked lists (for the RRF baseline).
    """
    fetched = []
    for q in questions:
        try:
            reranked = search(q["question"], q["course"], mode="hybrid",
                              k=pool_k, embedder=embedder,
                              engine_path=engine_path, data_dir=data_dir,
                              rerank={"weights": DEFAULT_WEIGHTS,
                                      "explain_features": True})
            keyword = search(q["question"], q["course"], mode="keyword",
                             k=pool_k, engine_path=engine_path,
                             data_dir=data_dir)
            semantic = search(q["question"], q["course"], mode="semantic",
                              k=pool_k, embedder=embedder,
                              engine_path=engine_path, data_dir=data_dir)
        except EngineClientError as e:
            raise RankingError(
                f"{q.get('_file', q['question'])}: engine call failed: {e}") from e
        candidates = []
        for r in reranked.get("results", []):
            if "features" not in r:
                raise RankingError(
                    f"{q.get('_file', '?')}: engine returned no features — "
                    f"rebuild the Engine (needs >= 0.5.0)")
            candidates.append({"chunk_id": r["chunk_id"],
                               "features": r["features"]})
        fetched.append({
            "file": q.get("_file", ""),
            "expected": list(q["expected_chunk_ids"]),
            "candidates": candidates,
            "keyword_ranked": [r["chunk_id"] for r in keyword.get("results", [])],
            "semantic_ranked": [r["chunk_id"] for r in semantic.get("results", [])],
        })
    return fetched


# ---------------------------------------------------------------------------
# Offline re-scoring and fitting
# ---------------------------------------------------------------------------

def rescore(candidates: list, weights: dict) -> list:
    """Rank candidate chunk IDs by the linear model — must mirror the
    Engine's scoring exactly (same features, same tie-break by stable order).
    """
    scored = [(sum(weights.get(f, 0.0) * c["features"].get(f, 0.0)
                   for f in FEATURES), i, c["chunk_id"])
              for i, c in enumerate(candidates)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [chunk_id for _, _, chunk_id in scored]


def mean_ndcg(fetched: list, weights: dict, k: int) -> float:
    return mean([ndcg_at_k(f["expected"], rescore(f["candidates"], weights), k)
                 for f in fetched])


def coordinate_ascent(fetched: list, k: int, start: dict | None = None,
                      grid: tuple = GRID, max_rounds: int = 20) -> dict:
    """Maximize mean nDCG@k one weight at a time over a fixed grid, looping
    until a full round improves nothing. Ties keep the current value, so the
    result never drifts without evidence. `weakness` is pinned (see module
    docstring).
    """
    weights = dict(start or DEFAULT_WEIGHTS)
    weights["weakness"] = 0.0
    best = mean_ndcg(fetched, weights, k)
    for _ in range(max_rounds):
        improved = False
        for feature in FITTED_FEATURES:
            current = weights[feature]
            for value in grid:
                if value == current:
                    continue
                trial = dict(weights)
                trial[feature] = value
                score = mean_ndcg(fetched, trial, k)
                if score > best + 1e-12:
                    best = score
                    weights = trial
                    improved = True
        if not improved:
            break
    return weights


def leave_one_out(fetched: list, k: int) -> float:
    """Unbiased estimate for a small question set: fit on n−1, score the
    held-out question, average. The honest number to report next to the
    (optimistic) fit-set nDCG.
    """
    if len(fetched) < 2:
        raise RankingError("leave-one-out needs at least 2 questions")
    scores = []
    for i, held_out in enumerate(fetched):
        train = fetched[:i] + fetched[i + 1:]
        w = coordinate_ascent(train, k)
        scores.append(ndcg_at_k(held_out["expected"],
                                rescore(held_out["candidates"], w), k))
    return mean(scores)


def fit_ranking(eval_dir: str = "evaluation", data_dir: str = "data",
                engine_path: str = "engine/build/madad_engine.exe",
                embedder=None, k: int = 5, pool_k: int = 50) -> dict:
    """Fetch candidates once, fit weights, compare against both baselines,
    save the artifact. Returns the report dict.
    """
    try:
        questions = load_questions(eval_dir)
    except EvaluationError as e:
        raise RankingError(str(e)) from e
    if embedder is None:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    fetched = fetch_candidates(questions, data_dir=data_dir,
                               engine_path=engine_path, embedder=embedder,
                               pool_k=pool_k)

    hybrid_baseline = mean_ndcg(fetched, HYBRID_BASELINE_WEIGHTS, k)
    rrf_baseline = mean([
        ndcg_at_k(f["expected"],
                  rrf([f["keyword_ranked"], f["semantic_ranked"]]), k)
        for f in fetched])
    fitted = coordinate_ascent(fetched, k)
    fitted_ndcg = mean_ndcg(fetched, fitted, k)
    loo_ndcg = leave_one_out(fetched, k)

    report = {
        "k": k,
        "pool_k": pool_k,
        "question_count": len(fetched),
        "ndcg": {"hybrid_baseline": hybrid_baseline, "rrf": rrf_baseline,
                 "fitted": fitted_ndcg, "fitted_loo": loo_ndcg},
        "weights": fitted,
    }
    report["path"] = save_weights(fitted, data_dir, report={
        k2: v for k2, v in report.items() if k2 != "weights"})
    return report


def format_fit_report(report: dict) -> str:
    n = report["ndcg"]
    lines = [
        f"Ranking fit: {report['question_count']} questions, "
        f"nDCG@{report['k']}, pool {report['pool_k']}",
        f"  hybrid baseline (0.5/0.5): {n['hybrid_baseline']:.3f}",
        f"  RRF baseline:              {n['rrf']:.3f}",
        f"  fitted (on fit set):       {n['fitted']:.3f}",
        f"  fitted (leave-one-out):    {n['fitted_loo']:.3f}  <- honest number",
        "  weights: " + ", ".join(f"{f}={report['weights'][f]:g}"
                                  for f in FEATURES),
        f"  saved: {report['path']}",
    ]
    return "\n".join(lines)
