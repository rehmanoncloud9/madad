"""Pseudo-relevance feedback (PRF) query expansion — Rocchio (1971).

Classic relevance feedback moves the query vector toward the centroid of
relevant documents (Manning, Raghavan & Schütze, *Introduction to IR*, ch. 9):

    q_m = alpha * q_0 + beta * mean(D_r) - gamma * mean(D_nr)

Pseudo-relevance feedback assumes the top-k first-pass results are relevant
(no user judgments; gamma = 0). The literature defaults are alpha = 1.0,
beta = 0.75 — kept here as the constants of record.

The Brain owns ALL text->vector work (the Engine never embeds), so PRF is a
Brain-side second pass: search once, pull the top docs' full texts, embed,
blend, search again with the expanded vector.
"""

from __future__ import annotations

import numpy as np

ALPHA = 1.0   # weight on the original query vector
BETA = 0.75   # weight on the mean of the assumed-relevant top-k vectors


class PrfError(Exception):
    pass


def rocchio_expand(query_vec: np.ndarray, doc_vectors: np.ndarray,
                   alpha: float = ALPHA, beta: float = BETA) -> np.ndarray:
    """Rocchio expansion with no negative set: L2-normalized blend."""
    if doc_vectors.shape[0] == 0:
        return _normalize(query_vec)
    expanded = alpha * np.asarray(query_vec, dtype=np.float32) \
        + beta * doc_vectors.mean(axis=0, dtype=np.float32)
    return _normalize(expanded)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return np.asarray(v, dtype=np.float32)
    return np.asarray(v, dtype=np.float32) / n


def search_with_prf(query_text: str, course: str, mode: str = "hybrid",
                    k: int = 5, embedder=None, feedback_docs: int = 3,
                    data_dir: str = "data",
                    engine_path: str = "engine/build/madad_engine.exe",
                    alpha: float = ALPHA, beta: float = BETA,
                    _search=None, _full_texts=None) -> dict:
    """Two-pass search: retrieve, expand the query toward the top docs'
    centroid (Rocchio with weights `alpha`/`beta`), retrieve again. Falls
    back to the plain result when the first pass returns nothing usable
    (PRF never manufactures results)."""
    if _search is None:
        from .engine_client import search as _search
    if _full_texts is None:
        from .ask import _full_texts as _full_texts

    if embedder is None and mode in ("semantic", "hybrid"):
        raise PrfError("mode needs an embedder (the Engine never embeds)")

    first = _search(query_text, course, mode=mode, k=max(k, feedback_docs),
                    embedder=embedder, engine_path=engine_path,
                    data_dir=data_dir)
    sources = first.get("results", [])
    if not sources or embedder is None or feedback_docs <= 0:
        trimmed = dict(first)
        trimmed["results"] = sources[:k]
        trimmed["prf"] = {"expanded": False}
        return trimmed

    top_ids = [s["chunk_id"] for s in sources[:feedback_docs]]
    texts = _full_texts(course, data_dir, top_ids)
    bodies = [texts.get(cid, s["snippet"]) for cid, s in zip(top_ids, sources)]
    q_vec = np.asarray(embedder.embed([query_text])[0], dtype=np.float32)
    d_vecs = np.asarray(embedder.embed(bodies), dtype=np.float32)

    expanded = rocchio_expand(q_vec, d_vecs, alpha=alpha, beta=beta)
    second = _search(query_text, course, mode=mode, k=k + len(top_ids),
                     embedder=embedder, engine_path=engine_path,
                     data_dir=data_dir, query_vector_override=expanded)
    merged = dict(second)
    results = merged.get("results", [])
    seen = {s["chunk_id"] for s in results[:k]}
    # First-pass hits that the second pass dropped still deserve a chance.
    for s in sources:
        if len(results) >= k + feedback_docs:
            break
        if s["chunk_id"] not in seen:
            results.append(s)
            seen.add(s["chunk_id"])
    merged["results"] = results[:k]
    merged["prf"] = {"expanded": True, "feedback_docs": len(top_ids),
                     "alpha": float(alpha), "beta": float(beta)}
    return merged


def search_with_rf(query_text: str, course: str, mode: str = "hybrid",
                   k: int = 5, embedder=None, data_dir: str = "data",
                   engine_path: str = "engine/build/madad_engine.exe",
                   alpha: float = ALPHA, beta: float = BETA,
                   _search=None, _full_texts=None,
                   _read_feedback=None) -> dict:
    """True RELEVANCE feedback (the PRF upgrade): the Rocchio positive set
    is your own 👍-rated chunks for this course (F13 feedback log) instead of
    assumed-relevant top hits. Falls back to the plain result when no
    positive feedback exists — RF never manufactures results either."""
    if _search is None:
        from .engine_client import search as _search
    if _full_texts is None:
        from .ask import _full_texts as _full_texts
    if _read_feedback is None:
        from .feedback import read_feedback as _read_feedback

    try:
        entries = _read_feedback(data_dir=data_dir, course=course)
    except Exception:  # noqa: BLE001 - a broken log must not kill the query
        entries = []
    liked_ids = [e.get("chunk_id") for e in entries
                 if e.get("signal") == "up" and e.get("chunk_id")]
    if not liked_ids:
        raise PrfError(
            "no 👍 feedback recorded for this course yet — rate results with "
            "`brain feedback --signal up` first, or use --prf instead")
    if embedder is None:
        raise PrfError("mode needs an embedder (the Engine never embeds)")

    texts = _full_texts(course, data_dir, liked_ids[:8])
    bodies = [texts.get(cid) or "" for cid in liked_ids[:8]]
    bodies = [b for b in bodies if b]
    if not bodies:
        raise PrfError("liked chunks could not be loaded — re-ingest first")

    q_vec = np.asarray(embedder.embed([query_text])[0], dtype=np.float32)
    d_vecs = np.asarray(embedder.embed(bodies), dtype=np.float32)
    expanded = rocchio_expand(q_vec, d_vecs, alpha=alpha, beta=beta)

    response = _search(query_text, course, mode=mode, k=k, embedder=embedder,
                       engine_path=engine_path, data_dir=data_dir,
                       query_vector_override=expanded)
    merged = dict(response)
    merged["rf"] = {"expanded": True, "positives": len(bodies),
                    "alpha": float(alpha), "beta": float(beta)}
    return merged
