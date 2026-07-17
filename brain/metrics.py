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
