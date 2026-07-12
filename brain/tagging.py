"""Auto-tagging (R11 wiring): the production classifier tags every chunk of a
course; hand labels always override predictions and survive re-tagging.

Rules:
- The model predicts a primary topic per chunk; a secondary topic is added
  when the model is genuinely torn (softmax of its scores puts >= 0.30 on the
  runner-up) — multi-tag chunks are what give the concept graph its
  co-occurrence edges.
- Chunks whose chunk_id appears in labels/<course>.jsonl get exactly the
  hand-assigned topic (provenance `manual` in topics.json); everything else
  is `auto`. Re-running re-applies manual labels last, so corrections are
  never lost (contract §5).
- Chunk order is preserved exactly: the embedding file's row alignment
  depends on it. Only topic_tags change.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .interface_files import InterfaceFileError, read_chunk_file, write_chunk_file
from .labeling import read_labels

SECONDARY_TAG_THRESHOLD = 0.30


class TaggingError(Exception):
    pass


def load_production(models_dir: str):
    """Return (model, feature_kind, vectorizer_or_None, model_name)."""
    import joblib

    meta_path = os.path.join(models_dir, "production.json")
    if not os.path.exists(meta_path):
        raise TaggingError(
            f"no trained model at {models_dir} — run `python -m brain train` first")
    with open(meta_path, "r", encoding="utf-8") as f:
        name = json.load(f)["model"]
    model = joblib.load(os.path.join(models_dir, f"{name}.joblib"))
    if name.endswith("_tfidf"):
        vectorizer = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.joblib"))
        return model, "tfidf", vectorizer, name
    return model, "embeddings", None, name


def _scores(model, features) -> np.ndarray:
    """(n, classes) score matrix from whatever interface the model has."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features))
    scores = np.asarray(model.decision_function(features))
    if scores.ndim == 1:  # binary: one column per class expected downstream
        scores = np.stack([-scores, scores], axis=1)
    return scores


def _softmax(row: np.ndarray) -> np.ndarray:
    # Temperature = the row's own spread: SVM margins have arbitrary scale
    # and would otherwise saturate to 1.0, never yielding a secondary tag.
    temperature = max(float(row.std()), 1e-6)
    scaled = (row - row.max()) / temperature
    e = np.exp(scaled)
    return e / e.sum()


def tag_course(course_id: str, data_dir: str = "data", models_dir: str = None,
               embedder=None) -> dict:
    """Tag every chunk; returns a summary dict. Rewrites chunks.jsonl in place
    (same order — row alignment with the embedding file is preserved)."""
    if models_dir is None:
        models_dir = os.path.join("data", "models", course_id)
    model, kind, vectorizer, model_name = load_production(models_dir)

    chunk_path = os.path.join(data_dir, "courses", course_id, "chunks.jsonl")
    chunks = read_chunk_file(chunk_path)
    if not chunks:
        raise TaggingError(f"{course_id} has no chunks to tag")

    texts = [c.text for c in chunks]
    if kind == "tfidf":
        features = vectorizer.transform(texts)
    else:
        if embedder is None:
            from .features import SentenceTransformerEmbedder
            embedder = SentenceTransformerEmbedder()
        features = embedder.embed(texts)

    classes = list(model.classes_)
    scores = _scores(model, features)

    manual = {l["chunk_id"]: l["topic"] for l in read_labels(course_id)}
    counts: dict = {}
    auto_count = manual_count = multi_tag = 0
    for i, chunk in enumerate(chunks):
        if chunk.chunk_id in manual:
            chunk.topic_tags = [manual[chunk.chunk_id]]
            manual_count += 1
        else:
            probs = _softmax(scores[i])
            order = probs.argsort()[::-1]
            tags = [classes[order[0]]]
            if len(classes) > 1 and probs[order[1]] >= SECONDARY_TAG_THRESHOLD:
                tags.append(classes[order[1]])
                multi_tag += 1
            chunk.topic_tags = tags
            auto_count += 1
        for t in chunk.topic_tags:
            counts[t] = counts.get(t, 0) + 1

    write_chunk_file(chunk_path, chunks)
    return {"course": course_id, "model": model_name, "chunks": len(chunks),
            "auto": auto_count, "manual": manual_count, "multi_tag": multi_tag,
            "topic_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}
