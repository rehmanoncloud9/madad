"""From-scratch evaluation metrics (graded CS272 artifact — no metric
libraries, per docs/ENGINEERING_RULES.md).

IR metrics (retrieval evaluation): recall@K, MRR, nDCG@K.
ML metrics (classifier evaluation): accuracy, per-class precision/recall/F1
(macro-averaged), confusion matrix.
"""

from __future__ import annotations

import math


# ---------------------------------------------------------------------------
# IR metrics
# ---------------------------------------------------------------------------

def recall_at_k(expected_ids: list, retrieved_ids: list, k: int) -> float:
    """Fraction of expected items present in the top-k retrieved."""
    if not expected_ids:
        raise ValueError("recall@k needs at least one expected item")
    top = set(retrieved_ids[:k])
    hits = sum(1 for e in expected_ids if e in top)
    return hits / len(expected_ids)


def reciprocal_rank(expected_ids: list, retrieved_ids: list) -> float:
    """1/rank of the first relevant result; 0 when none is retrieved."""
    expected = set(expected_ids)
    for i, r in enumerate(retrieved_ids, start=1):
        if r in expected:
            return 1.0 / i
    return 0.0


def ndcg_at_k(expected_ids: list, retrieved_ids: list, k: int) -> float:
    """Binary-relevance nDCG@K: rewards putting relevant items EARLY, unlike
    recall@K which only checks presence. DCG = Σ rel_i / log2(i + 1) over
    ranks i = 1..K; normalized by the ideal DCG (all relevant items first).
    """
    if not expected_ids:
        raise ValueError("nDCG@k needs at least one expected item")
    expected = set(expected_ids)
    dcg = sum(1.0 / math.log2(i + 1)
              for i, r in enumerate(retrieved_ids[:k], start=1) if r in expected)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(expected), k) + 1))
    return dcg / ideal


def precision_at_k(expected_ids: list, retrieved_ids: list, k: int) -> float:
    """Fraction of the top-k retrieved that are relevant."""
    if not expected_ids:
        raise ValueError("precision@k needs at least one expected item")
    if k <= 0:
        raise ValueError("k must be positive")
    top = retrieved_ids[:k]
    hits = sum(1 for r in top if r in set(expected_ids))
    return hits / len(top)


def hit_rate_at_k(expected_ids: list, retrieved_ids: list, k: int) -> float:
    """1 if ANY expected item appears in the top-k, else 0 — the strictest
    per-question success signal (a question either got help or didn't)."""
    top = set(retrieved_ids[:k])
    return 1.0 if any(e in top for e in expected_ids) else 0.0


def average_precision(expected_ids: list, retrieved_ids: list,
                      k: int | None = None) -> float:
    """AP: precision averaged over each relevant hit's rank (standard
    non-interpolated form). AP = (1/R) Σ_{i: rel} P@i. The base of MAP."""
    expected = set(expected_ids)
    if not expected:
        raise ValueError("average precision needs at least one expected item")
    cutoff = len(retrieved_ids) if k is None else min(k, len(retrieved_ids))
    seen_relevant = 0
    score = 0.0
    for i, r in enumerate(retrieved_ids[:cutoff], start=1):
        if r in expected:
            seen_relevant += 1
            score += seen_relevant / i
    return score / len(expected)


def mean_average_precision(ranked_lists: list, expected_lists: list,
                           k: int | None = None) -> float:
    """MAP over query/result pairs."""
    aps = [average_precision(exp, got, k)
           for exp, got in zip(expected_lists, ranked_lists)]
    return mean(aps)


def percentile(values: list, p: float) -> float:
    """Nearest-rank percentile on a sorted copy (latency reporting)."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    if p <= 0:
        return ordered[0]
    if p >= 100:
        return ordered[-1]
    import math as _math
    rank = _math.ceil(p / 100.0 * len(ordered))
    return ordered[max(0, rank - 1)]


def paired_bootstrap(scores_a: list, scores_b: list, iters: int = 2000,
                     seed: int = 42) -> dict:
    """Significance of A-vs-B over per-query metric values.

    Paired bootstrap resampling after Smucker, Allan & Carterette,
    "A Comparison of Statistical Significance Tests for Information
    Retrieval Evaluation" (SIGIR 2007): resample the query set with
    replacement `iters` times; the two-sided p-value is twice the smaller
    tail fraction of resampled mean deltas. Deterministic via seed.
    """
    import random as _random

    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("paired bootstrap needs equal-length score lists")
    n = len(scores_a)
    deltas = [a - b for a, b in zip(scores_a, scores_b)]
    if not any(d != 0.0 for d in deltas):
        # Degenerate: identical systems on every query carry no evidence of
        # difference either way — the honest p-value is 1.
        return {"p_value": 1.0,
                "mean_delta": 0.0, "resamples_positive": 0.0, "queries": n}
    rng = _random.Random(seed)
    positive = 0
    for _ in range(iters):
        sample = (deltas[rng.randrange(n)] for _ in range(n))
        if sum(sample) > 0:
            positive += 1
    frac = positive / iters
    p_value = 2.0 * min(frac, 1.0 - frac)
    mean_delta = sum(deltas) / n
    return {"p_value": p_value, "mean_delta": mean_delta,
            "resamples_positive": frac, "queries": n}


def mean(values: list) -> float:
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# ML metrics
# ---------------------------------------------------------------------------

def confusion_matrix(y_true: list, y_pred: list, labels: list) -> list:
    """Rows = true label, columns = predicted label, in `labels` order."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} true vs {len(y_pred)} predicted")
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        matrix[index[t]][index[p]] += 1
    return matrix


def accuracy(y_true: list, y_pred: list) -> float:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("accuracy needs equal-length, non-empty label lists")
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def per_class_metrics(y_true: list, y_pred: list, labels: list) -> dict:
    """{label: {precision, recall, f1, support}} from the confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels)
    out = {}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels))) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        out[label] = {"precision": precision, "recall": recall, "f1": f1,
                      "support": sum(matrix[i])}
    return out


def macro_f1(y_true: list, y_pred: list, labels: list) -> float:
    per_class = per_class_metrics(y_true, y_pred, labels)
    return mean([m["f1"] for m in per_class.values()])


# ---------------------------------------------------------------------------
# Clustering metrics (topic discovery, DESIGN_V2 F2): label-permutation-
# invariant agreement between two partitions of the same items.
# ---------------------------------------------------------------------------

def _contingency(labels_a: list, labels_b: list) -> tuple:
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("clustering metrics need equal-length, non-empty "
                         "label lists")
    table: dict = {}
    counts_a: dict = {}
    counts_b: dict = {}
    for a, b in zip(labels_a, labels_b):
        table[(a, b)] = table.get((a, b), 0) + 1
        counts_a[a] = counts_a.get(a, 0) + 1
        counts_b[b] = counts_b.get(b, 0) + 1
    return table, counts_a, counts_b


def adjusted_rand_index(labels_a: list, labels_b: list) -> float:
    """ARI: pair-counting agreement, chance-corrected (0 ≈ random, 1 =
    identical partitions up to renaming). Hubert & Arabie 1985.
    """
    table, counts_a, counts_b = _contingency(labels_a, labels_b)
    n = len(labels_a)

    def comb2(x: int) -> float:
        return x * (x - 1) / 2.0

    index = sum(comb2(v) for v in table.values())
    sum_a = sum(comb2(v) for v in counts_a.values())
    sum_b = sum(comb2(v) for v in counts_b.values())
    expected = sum_a * sum_b / comb2(n) if n > 1 else 0.0
    max_index = (sum_a + sum_b) / 2.0
    if max_index == expected:  # both partitions degenerate (all-one-cluster)
        return 1.0
    return (index - expected) / (max_index - expected)


def normalized_mutual_info(labels_a: list, labels_b: list) -> float:
    """NMI with sqrt normalization: MI / sqrt(H(A)·H(B)), in [0, 1]."""
    table, counts_a, counts_b = _contingency(labels_a, labels_b)
    n = len(labels_a)
    mi = 0.0
    for (a, b), n_ab in table.items():
        mi += (n_ab / n) * math.log((n * n_ab) /
                                    (counts_a[a] * counts_b[b]))

    def entropy(counts: dict) -> float:
        return -sum((c / n) * math.log(c / n) for c in counts.values())

    h_a, h_b = entropy(counts_a), entropy(counts_b)
    if h_a == 0.0 or h_b == 0.0:
        # A constant partition carries no information; identical constants
        # agree perfectly, anything else not at all.
        return 1.0 if len(counts_a) == len(counts_b) == 1 else 0.0
    return mi / math.sqrt(h_a * h_b)
