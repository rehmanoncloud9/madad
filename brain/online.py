"""Online learning-to-rank (DESIGN_V2 F13b, level 2): nudge the F7 ranking
weights from user feedback, one bounded pairwise step at a time, with the
standing evaluation set as a *regression test for learning itself*.

The pieces, all cheap and no retraining:

1. **Preference pairs** — within one logged query, a 👎 on a shown result and a
   👍 on another give an ordered pair (φ⁺ should outrank φ⁻). Feature vectors
   φ come from re-querying the Engine with `explain_features` (contract A.4),
   so this module never recomputes features itself.
2. **Pairwise SGD** — a linear mini-RankNet: `w ← w + η·σ(−w·(φ⁺−φ⁻))·(φ⁺−φ⁻)`,
   with per-weight clamps so a burst of feedback can't run a weight away. Only
   the *relevance* weights (`FITTED_FEATURES`) move; `weakness`/`quality_prior`
   are personal policy knobs, not relevance signals, so they stay pinned.
3. **Position-bias debiasing** — items shown higher get clicked/rated more, so
   each pair is down-weighted by inverse propensity `1/log2(1+rank)` on the
   rank at which the feedback was given (logged by F13a).
4. **Safety rail** — after applying the updates, re-run the evaluation set; if
   nDCG@k fell below the frozen pre-update baseline, roll the weights back.
   Learning that hurts retrieval is rejected, automatically.

Everything is a pure function over the append-only feedback log, so replaying
the log reproduces the same weights (idempotent, like ingestion).
"""

from __future__ import annotations

import math

from .feedback import read_feedback
from .ranking import (DEFAULT_WEIGHTS, FITTED_FEATURES, load_weights,
                      mean_ndcg, save_weights)

# Bounded SGD hyperparameters. Kept deliberately conservative: single-user
# feedback is sparse, so we want small, safe nudges, not fast convergence.
DEFAULT_ETA = 0.05
CLAMP_MIN = 0.0        # relevance weights stay non-negative (interpretable)
CLAMP_MAX = 2.0


class OnlineError(Exception):
    pass


def sigmoid(x: float) -> float:
    # Numerically stable both ways so a large |margin| never overflows exp.
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def inverse_propensity(rank: int) -> float:
    """Position-bias weight 1/log2(1+rank). Rank is 1-based; rank 0 (unknown)
    is treated as rank 1 (no discount)."""
    r = rank if rank and rank > 0 else 1
    return 1.0 / math.log2(1.0 + r)


# ---------------------------------------------------------------------------
# Preference pairs from the feedback log
# ---------------------------------------------------------------------------

def preference_pairs(entries: list) -> list:
    """Ordered (👍, 👎) pairs within the same (course, query). Each pair is a
    dict with the two chunk_ids and the rank each was shown at.

    A single query with one 👍 and one 👎 yields one pair; multiple of each
    yield the full cross-product (every liked item should beat every disliked
    one). Queries lacking both signals produce nothing.
    """
    groups: dict = {}
    for e in entries:
        key = (e.get("course", ""), e.get("query", ""))
        groups.setdefault(key, {"up": [], "down": []})
        sig = e.get("signal")
        if sig in ("up", "down"):
            groups[key][sig].append(e)
    pairs = []
    for (course, query), g in groups.items():
        if not query or not g["up"] or not g["down"]:
            continue
        for up in g["up"]:
            for down in g["down"]:
                if up["chunk_id"] == down["chunk_id"]:
                    continue
                pairs.append({
                    "course": course,
                    "query": query,
                    "plus_id": up["chunk_id"],
                    "minus_id": down["chunk_id"],
                    "plus_rank": int(up.get("rank", 0)),
                    "minus_rank": int(down.get("rank", 0)),
                })
    return pairs


def attach_features(pairs: list, _search) -> list:
    """Fill each pair's φ⁺/φ⁻ from an Engine `explain_features` query. `_search`
    is injected (course, query) -> {chunk_id: {feature: value}} so this stays
    testable without a live Engine. Pairs whose chunks aren't both in the
    returned pool are dropped (can't compare what wasn't retrieved).
    """
    out = []
    feature_cache: dict = {}
    for p in pairs:
        key = (p["course"], p["query"])
        if key not in feature_cache:
            feature_cache[key] = _search(p["course"], p["query"])
        feats = feature_cache[key]
        if p["plus_id"] not in feats or p["minus_id"] not in feats:
            continue
        enriched = dict(p)
        enriched["phi_plus"] = feats[p["plus_id"]]
        enriched["phi_minus"] = feats[p["minus_id"]]
        out.append(enriched)
    return out


# ---------------------------------------------------------------------------
# Pairwise SGD (pure)
# ---------------------------------------------------------------------------

def pairwise_step(weights: dict, phi_plus: dict, phi_minus: dict,
                  eta: float = DEFAULT_ETA, ips: float = 1.0) -> dict:
    """One bounded RankNet step for a single preference φ⁺ ≻ φ⁻. Returns new
    weights; only FITTED_FEATURES move, each clamped to [CLAMP_MIN, CLAMP_MAX].
    """
    margin = sum(weights.get(f, 0.0) *
                 (phi_plus.get(f, 0.0) - phi_minus.get(f, 0.0))
                 for f in FITTED_FEATURES)
    gate = eta * ips * sigmoid(-margin)
    updated = dict(weights)
    for f in FITTED_FEATURES:
        delta = gate * (phi_plus.get(f, 0.0) - phi_minus.get(f, 0.0))
        v = updated.get(f, 0.0) + delta
        updated[f] = CLAMP_MIN if v < CLAMP_MIN else (CLAMP_MAX if v > CLAMP_MAX else v)
    return updated


def apply_pairs(weights: dict, pairs: list, eta: float = DEFAULT_ETA,
                debias: bool = True) -> dict:
    """Fold every feature-carrying pair into the weights, in log order."""
    w = dict(weights)
    for p in pairs:
        ips = inverse_propensity(p.get("minus_rank", 0)) if debias else 1.0
        w = pairwise_step(w, p["phi_plus"], p["phi_minus"], eta=eta, ips=ips)
    return w


# ---------------------------------------------------------------------------
# Guarded fit: apply updates, keep them only if the eval set didn't regress
# ---------------------------------------------------------------------------

def guarded_online_fit(fetched: list, base_weights: dict, pairs: list,
                       k: int = 10, eta: float = DEFAULT_ETA,
                       debias: bool = True) -> dict:
    """Apply the pairwise updates, then use the evaluation set as a safety
    rail: if mean nDCG@k dropped below the pre-update baseline, roll back.

    `fetched` is ranking.fetch_candidates() output (cached feature vectors);
    `base_weights` are the current live weights. Returns a report dict with
    the accepted weights and both nDCG numbers.
    """
    baseline = mean_ndcg(fetched, base_weights, k)
    updated = apply_pairs(base_weights, pairs, eta=eta, debias=debias)
    updated_ndcg = mean_ndcg(fetched, updated, k)
    accepted = updated_ndcg >= baseline - 1e-12
    return {
        "k": k,
        "pairs": len(pairs),
        "eta": eta,
        "baseline_ndcg": baseline,
        "updated_ndcg": updated_ndcg,
        "accepted": accepted,
        "weights": updated if accepted else dict(base_weights),
    }


def format_online_report(report: dict) -> str:
    verdict = "ACCEPTED" if report["accepted"] else "ROLLED BACK (eval regressed)"
    lines = [
        f"Online update: {report['pairs']} preference pair(s), "
        f"eta={report['eta']:g}, nDCG@{report['k']}",
        f"  baseline: {report['baseline_ndcg']:.4f}",
        f"  updated:  {report['updated_ndcg']:.4f}  -> {verdict}",
    ]
    if "path" in report:
        lines.append(f"  saved: {report['path']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point (thin: wires the log, the Engine, and the safety rail)
# ---------------------------------------------------------------------------

def learn_online(eval_dir: str = "evaluation", data_dir: str = "data",
                 engine_path: str = "engine/build/madad_engine.exe",
                 embedder=None, k: int = 10, eta: float = DEFAULT_ETA,
                 pool_k: int = 50, course: str | None = None) -> dict:
    """End-to-end: build pairs from the feedback log, fetch their feature
    vectors from the Engine, run the guarded update against the eval set, and
    persist the weights only if accepted. Returns the report.
    """
    from .engine_client import search
    from .evaluation import EvaluationError, load_questions
    from .ranking import fetch_candidates

    entries = read_feedback(data_dir, course)
    pairs = preference_pairs(entries)
    if not pairs:
        raise OnlineError(
            "no preference pairs in the feedback log yet — rate some results "
            "with `brain feedback` (a 👍 and a 👎 on the same query) first")

    if embedder is None:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    def _search(course_id: str, query: str) -> dict:
        resp = search(query, course_id, mode="hybrid", k=pool_k,
                      embedder=embedder, engine_path=engine_path,
                      data_dir=data_dir,
                      rerank={"weights": DEFAULT_WEIGHTS,
                              "explain_features": True})
        return {r["chunk_id"]: r["features"]
                for r in resp.get("results", []) if "features" in r}

    pairs = attach_features(pairs, _search)
    if not pairs:
        raise OnlineError(
            "feedback exists but none of the rated chunks are still retrievable "
            "for their queries — nothing to learn from")

    try:
        questions = load_questions(eval_dir)
    except EvaluationError as e:
        raise OnlineError(str(e)) from e
    fetched = fetch_candidates(questions, data_dir=data_dir,
                               engine_path=engine_path, embedder=embedder,
                               pool_k=pool_k)

    base = load_weights(data_dir)
    report = guarded_online_fit(fetched, base, pairs, k=k, eta=eta)
    if report["accepted"]:
        report["path"] = save_weights(report["weights"], data_dir)
    return report
