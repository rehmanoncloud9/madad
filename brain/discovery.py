"""Automatic topic discovery (DESIGN_V2 F2): cluster a course's chunk
embeddings, name each cluster from its distinctive terms, and (on --apply)
write topics.json and chunk tags — so any ingested course gets what only
hand-labeled DBS/OOP have today.

Pipeline: stored embeddings → from-scratch PCA (power iteration) →
from-scratch k-means (k-means++ seeding, Lloyd's iterations, silhouette-based
k selection) → c-TF-IDF labels → medoid example chunks. The algorithms are
implemented here on numpy array primitives — no scikit-learn clustering or
decomposition; cluster-quality metrics (ARI/NMI) are from scratch in
brain/metrics.py per the no-metric-libraries rule.

Discovery needs no embedder: it reads the vectors the course was ingested
with (contract §2), so it runs on any machine that holds the index.

Provenance rules (contract §5): discovered topics/tags are `auto`; manual
labels (labels/<course>.jsonl) always override the cluster assignment and
keep `manual` provenance, so a correction survives re-discovery.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from .interface_files import (
    InterfaceFileError,
    read_chunk_file,
    read_embedding_file,
    read_registry,
    write_chunk_file,
    write_json_family,
)
from .metrics import adjusted_rand_index, normalized_mutual_info

# Small English stopword list for c-TF-IDF labeling only (not retrieval).
STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been
before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers him
his how i if in into is it its just me more most my no nor not now of off
on once only or other our out over own same she should so some such than
that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will
with would you your
""".split())

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_+-]{2,}")


class DiscoveryError(Exception):
    pass


# ---------------------------------------------------------------------------
# From-scratch PCA (power iteration with deflation)
# ---------------------------------------------------------------------------

def pca_reduce(X: np.ndarray, n_components: int = 10, iters: int = 60,
               seed: int = 0) -> np.ndarray:
    """Project X (n × d) onto its top principal components (n × k).

    Power iteration on the implicit covariance (via X^T (X v), never forming
    d × d), Hotelling deflation between components.
    """
    n_components = min(n_components, X.shape[0], X.shape[1])
    R = (X - X.mean(axis=0)).astype(np.float64)
    rng = np.random.RandomState(seed)
    components = []
    for _ in range(n_components):
        v = rng.randn(R.shape[1])
        v /= np.linalg.norm(v)
        for _ in range(iters):
            v_new = R.T @ (R @ v)
            norm = np.linalg.norm(v_new)
            if norm < 1e-12:  # no variance left
                break
            v_new /= norm
            if abs(float(v_new @ v)) > 1.0 - 1e-10:  # converged
                v = v_new
                break
            v = v_new
        components.append(v)
        R = R - np.outer(R @ v, v)  # deflate
    W = np.stack(components, axis=1)
    return ((X - X.mean(axis=0)) @ W).astype(np.float64)


# ---------------------------------------------------------------------------
# From-scratch k-means (k-means++ seeding, Lloyd's iterations)
# ---------------------------------------------------------------------------

def _sq_dists_to(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """(n × k) squared distances via ||x||² + ||c||² − 2x·c (no n×k×d blowup)."""
    x2 = (X * X).sum(axis=1)[:, None]
    c2 = (centers * centers).sum(axis=1)[None, :]
    return np.maximum(x2 + c2 - 2.0 * (X @ centers.T), 0.0)

def kmeans(X: np.ndarray, k: int, seed: int = 0,
           max_iter: int = 100) -> tuple:
    """Lloyd's algorithm with k-means++ seeding.

    Returns (assignments, centers, inertia). Empty clusters are reseeded to
    the point farthest from its center, so k is honored.
    """
    n = X.shape[0]
    if k < 1 or k > n:
        raise DiscoveryError(f"k must be in [1, {n}], got {k}")
    rng = np.random.RandomState(seed)

    # k-means++: spread the seeds proportionally to squared distance.
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    centers[0] = X[rng.randint(n)]
    d2 = _sq_dists_to(X, centers[:1])[:, 0]
    for j in range(1, k):
        total = d2.sum()
        if total < 1e-12:  # all points identical to chosen seeds
            centers[j] = X[rng.randint(n)]
        else:
            centers[j] = X[rng.choice(n, p=d2 / total)]
        d2 = np.minimum(d2, _sq_dists_to(X, centers[j:j + 1])[:, 0])

    assign = np.full(n, -1)
    for _ in range(max_iter):
        dists = _sq_dists_to(X, centers)
        new_assign = dists.argmin(axis=1)
        if (new_assign == assign).all():
            break
        assign = new_assign
        for j in range(k):
            members = X[assign == j]
            if len(members):
                centers[j] = members.mean(axis=0)
            else:  # reseed an empty cluster to the worst-served point
                centers[j] = X[dists.min(axis=1).argmax()]
    inertia = float(_sq_dists_to(X, centers).min(axis=1).sum())
    return assign, centers, inertia


def silhouette_score(X: np.ndarray, assign: np.ndarray, seed: int = 0,
                     sample_cap: int = 1500) -> float:
    """Mean silhouette (cohesion vs. separation, in [−1, 1]); computed on a
    fixed-seed sample when n is large — pairwise distances are O(n²).
    """
    labels = np.unique(assign)
    if len(labels) < 2:
        return -1.0
    n = X.shape[0]
    idx = np.arange(n)
    if n > sample_cap:
        idx = np.random.RandomState(seed).choice(n, sample_cap, replace=False)
    S, s_assign = X[idx], assign[idx]
    scores = []
    for i in range(len(S)):
        d = np.sqrt(((X - S[i]) ** 2).sum(axis=1))
        own = assign == s_assign[i]
        own_count = own.sum() - 1
        if own_count == 0:
            scores.append(0.0)
            continue
        a = d[own].sum() / own_count  # own distance, excluding self (d=0)
        b = min(d[assign == other].mean()
                for other in labels if other != s_assign[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def choose_k(X: np.ndarray, k_min: int = 4, k_max: int = 16,
             seeds: tuple = (0, 1, 2)) -> tuple:
    """Best (k, assignments): per k, keep the lowest-inertia run across
    seeds; across k, keep the highest silhouette.
    """
    n = X.shape[0]
    k_max = min(k_max, max(k_min, n // 20))  # ≥ ~20 chunks per topic
    k_max = min(k_max, n - 1)
    if n < k_min + 1:
        raise DiscoveryError(
            f"only {n} chunks — too few to discover topics (need > {k_min})")
    best = None
    for k in range(k_min, k_max + 1):
        run = min((kmeans(X, k, seed=s) for s in seeds), key=lambda r: r[2])
        score = silhouette_score(X, run[0])
        if best is None or score > best[0]:
            best = (score, k, run[0])
    return best[1], best[2], best[0]


# ---------------------------------------------------------------------------
# c-TF-IDF labeling and medoid examples
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _display_safe(text: str) -> str:
    """Snippets are console output: PDF extraction leaves private-use glyphs
    (Wingdings bullets etc.) that Windows code pages cannot encode."""
    return "".join(ch if ch.isprintable() or ch == " " else " "
                   for ch in text)


def c_tf_idf_labels(texts: list, assign: np.ndarray, top_n: int = 3) -> dict:
    """Distinctive terms per cluster: tf within the cluster (normalized by
    cluster length) × log(1 + avg cluster tokens / corpus tf of the term).
    """
    clusters = sorted(set(int(a) for a in assign))
    cluster_tf: dict = {c: {} for c in clusters}
    corpus_tf: dict = {}
    cluster_tokens = {c: 0 for c in clusters}
    for text, a in zip(texts, assign):
        c = int(a)
        for tok in tokenize(text):
            cluster_tf[c][tok] = cluster_tf[c].get(tok, 0) + 1
            corpus_tf[tok] = corpus_tf.get(tok, 0) + 1
            cluster_tokens[c] += 1
    avg_tokens = sum(cluster_tokens.values()) / max(len(clusters), 1)
    labels = {}
    for c in clusters:
        total = max(cluster_tokens[c], 1)
        scored = sorted(
            ((tf / total) * np.log(1.0 + avg_tokens / corpus_tf[t]), t)
            for t, tf in cluster_tf[c].items())
        labels[c] = [t for _, t in scored[-top_n:]][::-1]
    return labels


def medoid_indices(X: np.ndarray, assign: np.ndarray, cluster: int,
                   count: int = 3) -> list:
    members = np.where(assign == cluster)[0]
    center = X[members].mean(axis=0)
    order = ((X[members] - center) ** 2).sum(axis=1).argsort()
    return [int(members[i]) for i in order[:count]]


# ---------------------------------------------------------------------------
# Course-level pipeline
# ---------------------------------------------------------------------------

def _course_paths(course: str, data_dir: str) -> dict:
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        known = ", ".join(sorted(registry)) or "none"
        raise DiscoveryError(f"course '{course}' not in registry "
                             f"(known: {known})")
    rel = registry[course]["index_paths"]
    return {name: os.path.join(data_dir, path) for name, path in rel.items()}


def discover(course: str, data_dir: str = "data", k: int | None = None,
             n_components: int = 10, seed: int = 0) -> dict:
    """Cluster a course's chunks into a topic proposal (pure function of the
    index files; applies nothing).
    """
    paths = _course_paths(course, data_dir)
    chunks = read_chunk_file(paths["chunks"])
    embeddings = read_embedding_file(paths["embeddings"])
    if len(chunks) != embeddings.shape[0]:
        raise DiscoveryError(
            f"course '{course}': {len(chunks)} chunks but "
            f"{embeddings.shape[0]} embeddings — re-ingest")

    reduced = pca_reduce(embeddings, n_components=n_components, seed=seed)
    if k is None:
        k, assign, sil = choose_k(reduced)
    else:
        assign, _, _ = kmeans(reduced, k, seed=seed)
        sil = silhouette_score(reduced, assign)

    texts = [c.text for c in chunks]
    term_labels = c_tf_idf_labels(texts, assign)
    topics = []
    for cluster in sorted(term_labels):
        members = np.where(assign == cluster)[0]
        name = "-".join(term_labels[cluster][:2]) or f"topic-{cluster}"
        topics.append({
            "cluster": int(cluster),
            "name": name,
            "terms": term_labels[cluster],
            "size": int(len(members)),
            "examples": [
                {"chunk_id": chunks[i].chunk_id,
                 "source_file": chunks[i].source_file,
                 "snippet": _display_safe(chunks[i].text[:120])}
                for i in medoid_indices(reduced, assign, cluster)],
        })
    # Duplicate names get their cluster id appended — names must be unique
    # because they become topic tags.
    seen: dict = {}
    for t in topics:
        if t["name"] in seen:
            t["name"] = f"{t['name']}-{t['cluster']}"
        seen[t["name"]] = True
    return {"course": course, "k": int(k), "silhouette": float(sil),
            "chunk_count": len(chunks), "topics": topics,
            "_assign": assign, "_chunks": chunks, "_embeddings": embeddings}


def validate_against_labels(proposal: dict, course: str) -> dict | None:
    """ARI/NMI of the discovered clustering vs. hand labels on the labeled
    subset — the honest quality number (None when no labels exist).
    """
    from .labeling import read_labels
    manual = {i["chunk_id"]: i["topic"] for i in (read_labels(course) or [])}
    if not manual:
        return None
    truth, predicted = [], []
    for chunk, a in zip(proposal["_chunks"], proposal["_assign"]):
        if chunk.chunk_id in manual:
            truth.append(manual[chunk.chunk_id])
            predicted.append(int(a))
    if len(truth) < 2:
        return None
    return {"labeled": len(truth),
            "ari": adjusted_rand_index(truth, predicted),
            "nmi": normalized_mutual_info(truth, predicted)}


def apply_proposal(proposal: dict, data_dir: str = "data") -> dict:
    """Write topics.json (provenance auto) and tag every chunk with its
    cluster's topic name. Manual labels override their chunk's tag and are
    recorded with manual provenance (contract §5). Idempotent.
    """
    from .labeling import read_labels
    course = proposal["course"]
    paths = _course_paths(course, data_dir)
    chunks, assign = proposal["_chunks"], proposal["_assign"]
    embeddings = proposal["_embeddings"]
    name_of = {t["cluster"]: t["name"] for t in proposal["topics"]}
    manual = {i["chunk_id"]: i["topic"] for i in (read_labels(course) or [])}

    labels_out, manual_applied = [], 0
    for chunk, a in zip(chunks, assign):
        if chunk.chunk_id in manual:
            topic, provenance = manual[chunk.chunk_id], "manual"
            manual_applied += 1
        else:
            topic, provenance = name_of[int(a)], "auto"
        chunk.topic_tags = [topic]
        labels_out.append({"chunk_id": chunk.chunk_id, "topic": topic,
                           "provenance": provenance})

    topic_names = sorted({entry["topic"] for entry in labels_out})
    centroids = {}
    for name in topic_names:
        rows = [i for i, e in enumerate(labels_out) if e["topic"] == name]
        centroid = embeddings[rows].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        centroids[name] = [round(float(x), 6) for x in
                           (centroid / norm if norm > 0 else centroid)]

    payload = json.dumps({"topics": topic_names, "centroids": centroids,
                          "labels": labels_out},
                         ensure_ascii=False, indent=1).encode("utf-8")
    write_json_family(os.path.join(os.path.dirname(paths["chunks"]),
                                   "topics.json"), payload, "topics")
    write_chunk_file(paths["chunks"], chunks)
    return {"topics": len(topic_names), "chunks": len(chunks),
            "manual": manual_applied}


def format_proposal(proposal: dict, validation: dict | None = None) -> str:
    lines = [f"{proposal['course']}: {proposal['k']} topics over "
             f"{proposal['chunk_count']} chunks "
             f"(silhouette {proposal['silhouette']:.3f})"]
    for t in sorted(proposal["topics"], key=lambda t: -t["size"]):
        lines.append(f"  {t['name']:<32} {t['size']:>5} chunks   "
                     f"terms: {', '.join(t['terms'])}")
        for ex in t["examples"][:2]:
            lines.append(f"      e.g. [{ex['source_file']}] {ex['snippet']}")
    if validation:
        lines.append(f"  vs. {validation['labeled']} hand labels: "
                     f"ARI {validation['ari']:.3f}, "
                     f"NMI {validation['nmi']:.3f}")
    return "\n".join(lines)
