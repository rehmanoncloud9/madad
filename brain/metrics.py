"""From-scratch evaluation metrics (graded CS272 artifact — no metric
libraries, per docs/ENGINEERING_RULES.md).

IR metrics (retrieval evaluation): recall@K, MRR.
ML metrics (classifier evaluation): accuracy, per-class precision/recall/F1
(macro-averaged), confusion matrix.
"""

from __future__ import annotations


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
