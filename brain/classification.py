"""Topic classification — the AI centerpiece (R11, CLO-2/CLO-3).

Trains and compares, on the hand-labeled seed set:
  - Logistic Regression, Linear SVM, Random Forest — each on TF-IDF features
    AND on embeddings (scikit-learn machinery; training/evaluation is ours),
  - an MLP (TF-IDF input → topic) trained epoch-by-epoch so loss and
    train/validation accuracy curves are recorded (CLO-3 deliverable),
  - the embedding-cosine-to-centroid baseline (no training — the comparison
    that shows why trained models earn their keep).

All evaluation uses the from-scratch metrics in brain/metrics.py. Outputs:
a comparison report (reports/classifier_comparison.json + .md), saved model
artifacts, and per-course topics.json with centroid vectors and label
provenance (contract §5).
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone

import numpy as np

from . import metrics
from .labeling import read_labels

HOLDOUT_FRACTION = 0.2
SPLIT_SEED = 42
MLP_EPOCHS = 120


class ClassificationError(Exception):
    pass


def load_dataset(courses: list) -> tuple:
    """(texts, topics, course_ids) pooled across courses, deterministic order."""
    texts, y, origins = [], [], []
    for course in courses:
        for item in read_labels(course):
            texts.append(item["text"])
            y.append(item["topic"])
            origins.append(course)
    if not texts:
        raise ClassificationError(
            f"no labels found for {', '.join(courses)} — label chunks first "
            f"with `python -m brain label --course <id>`")
    return texts, y, origins


def train_test_split_indices(n: int, y: list) -> tuple:
    """Stratified-ish held-out split: per class, ~20% goes to test (at least
    one item when the class has 2+), so rare topics appear in both sides."""
    rng = random.Random(SPLIT_SEED)
    by_class: dict = {}
    for i, label in enumerate(y):
        by_class.setdefault(label, []).append(i)
    train_idx, test_idx = [], []
    for label, idxs in sorted(by_class.items()):
        rng.shuffle(idxs)
        n_test = max(1, round(len(idxs) * HOLDOUT_FRACTION)) if len(idxs) > 1 else 0
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def evaluate_predictions(y_true: list, y_pred: list, labels: list) -> dict:
    return {
        "accuracy": metrics.accuracy(y_true, y_pred),
        "macro_f1": metrics.macro_f1(y_true, y_pred, labels),
        "per_class": metrics.per_class_metrics(y_true, y_pred, labels),
        "confusion_matrix": metrics.confusion_matrix(y_true, y_pred, labels),
    }


class CentroidBaseline:
    """Cosine similarity to per-topic embedding centroids. No training."""

    def __init__(self):
        self.labels_ = []
        self.centroids_ = None

    def fit(self, embeddings: np.ndarray, y: list) -> "CentroidBaseline":
        self.labels_ = sorted(set(y))
        centroids = []
        for label in self.labels_:
            rows = embeddings[[i for i, t in enumerate(y) if t == label]]
            centroid = rows.mean(axis=0)
            norm = np.linalg.norm(centroid)
            centroids.append(centroid / norm if norm > 0 else centroid)
        self.centroids_ = np.stack(centroids)
        return self

    def predict(self, embeddings: np.ndarray) -> list:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        unit = embeddings / np.where(norms > 0, norms, 1.0)
        sims = unit @ self.centroids_.T
        return [self.labels_[i] for i in sims.argmax(axis=1)]


def train_mlp_with_curves(x_train, y_train, x_test, y_test, labels: list,
                          epochs: int = None) -> tuple:
    """MLP trained with partial_fit so per-epoch curves exist (CLO-3)."""
    from sklearn.neural_network import MLPClassifier

    if epochs is None:
        epochs = MLP_EPOCHS  # resolved at call time so tests can shrink it

    n_train = x_train.shape[0] if hasattr(x_train, "shape") else len(x_train)
    mlp = MLPClassifier(hidden_layer_sizes=(128,), random_state=SPLIT_SEED,
                        learning_rate_init=0.001,
                        batch_size=min(32, max(1, n_train)))
    curves = {"loss": [], "train_accuracy": [], "val_accuracy": []}
    classes = np.array(labels)
    for _ in range(epochs):
        mlp.partial_fit(x_train, y_train, classes=classes)
        curves["loss"].append(float(mlp.loss_))
        curves["train_accuracy"].append(
            metrics.accuracy(list(y_train), list(mlp.predict(x_train))))
        curves["val_accuracy"].append(
            metrics.accuracy(list(y_test), list(mlp.predict(x_test))))
    return mlp, curves


def default_models_dir(courses: list) -> str:
    """Each course set gets its own artifact directory — per-course models
    must not overwrite each other (tagging loads data/models/<course>)."""
    return os.path.join("data", "models", "-".join(sorted(courses)))


def train_all(courses: list, embedder=None, reports_dir: str = "reports",
              models_dir: str = None) -> dict:
    if models_dir is None:
        models_dir = default_models_dir(courses)
    """Train every model, evaluate on the held-out split, write the report.

    Returns the comparison dict (model name → metrics)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    texts, y, _ = load_dataset(courses)
    labels = sorted(set(y))
    if len(labels) < 2:
        raise ClassificationError(
            f"need at least 2 topics to classify, found {labels}")
    train_idx, test_idx = train_test_split_indices(len(y), y)
    if not test_idx:
        raise ClassificationError("held-out split is empty — label more items")

    texts_train = [texts[i] for i in train_idx]
    texts_test = [texts[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]

    # Features. TF-IDF is fit on train only (no test leakage).
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english",
                                 max_features=20000)
    tfidf_train = vectorizer.fit_transform(texts_train)
    tfidf_test = vectorizer.transform(texts_test)

    if embedder is None:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    emb_train = embedder.embed(texts_train)
    emb_test = embedder.embed(texts_test)

    comparison: dict = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "courses": courses,
        "labels": labels,
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "models": {},
    }
    fitted = {}

    classical = [
        # class_weight="balanced": real label sets skew (some topics have
        # far fewer examples), which drags macro-F1 down even when accuracy
        # looks fine. Balanced weighting re-normalizes per class so rare
        # topics stay learnable; on balanced data it is a no-op.
        ("logreg", lambda: LogisticRegression(max_iter=2000,
                                              class_weight="balanced")),
        ("svm", lambda: LinearSVC(class_weight="balanced")),
        ("random_forest", lambda: RandomForestClassifier(
            n_estimators=200, random_state=SPLIT_SEED,
            class_weight="balanced_subsample")),
    ]
    for name, make in classical:
        for feat, x_train, x_test in (("tfidf", tfidf_train, tfidf_test),
                                      ("embeddings", emb_train, emb_test)):
            model = make().fit(x_train, y_train)
            key = f"{name}_{feat}"
            comparison["models"][key] = evaluate_predictions(
                y_test, list(model.predict(x_test)), labels)
            fitted[key] = model

    mlp, curves = train_mlp_with_curves(tfidf_train, y_train, tfidf_test,
                                        y_test, labels)
    comparison["models"]["mlp_tfidf"] = evaluate_predictions(
        y_test, list(mlp.predict(tfidf_test)), labels)
    comparison["models"]["mlp_tfidf"]["curves"] = curves
    fitted["mlp_tfidf"] = mlp

    baseline = CentroidBaseline().fit(emb_train, y_train)
    comparison["models"]["centroid_baseline"] = evaluate_predictions(
        y_test, baseline.predict(emb_test), labels)

    best = max(comparison["models"].items(),
               key=lambda kv: kv[1]["accuracy"])
    comparison["best_model"] = best[0]

    _write_reports(comparison, reports_dir)
    _save_artifacts(fitted, vectorizer, best[0], comparison, models_dir)
    _write_topics_json(courses, texts, y, embedder, models_dir)
    return comparison


def _write_reports(comparison: dict, reports_dir: str) -> None:
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "classifier_comparison.json"), "w",
              encoding="utf-8") as f:
        json.dump(comparison, f, indent=1)

    lines = [f"# Topic Classifier Comparison ({comparison['trained_at']})",
             "",
             f"Courses: {', '.join(comparison['courses'])} — "
             f"{comparison['train_size']} train / {comparison['test_size']} test, "
             f"{len(comparison['labels'])} topics",
             "",
             "| Model | Accuracy | Macro F1 |",
             "|---|---|---|"]
    ordered = sorted(comparison["models"].items(),
                     key=lambda kv: -kv[1]["accuracy"])
    for name, m in ordered:
        marker = " **(best)**" if name == comparison["best_model"] else ""
        lines.append(f"| {name}{marker} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    lines.append("")
    lines.append(f"Target: >=0.75 accuracy (stretch 0.85). "
                 f"Best: {comparison['best_model']}.")
    with open(os.path.join(reports_dir, "classifier_comparison.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _save_artifacts(fitted: dict, vectorizer, best: str, comparison: dict,
                    models_dir: str) -> None:
    import joblib

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(models_dir, "tfidf_vectorizer.joblib"))
    for name, model in fitted.items():
        joblib.dump(model, os.path.join(models_dir, f"{name}.joblib"))
    with open(os.path.join(models_dir, "production.json"), "w",
              encoding="utf-8") as f:
        json.dump({"model": best,
                   "accuracy": comparison["models"][best]["accuracy"],
                   "trained_at": comparison["trained_at"]}, f, indent=1)


def _write_topics_json(courses: list, texts: list, y: list, embedder,
                       models_dir: str) -> None:
    """Per-course topics.json (contract §5): topic list, centroid vectors,
    label provenance. Consumed by the Engine only for topic names."""
    from .interface_files import write_json_family
    from .labeling import read_labels

    for course in courses:
        items = read_labels(course)
        if not items:
            continue
        topics = sorted({i["topic"] for i in items})
        centroids = {}
        for topic in topics:
            topic_texts = [i["text"] for i in items if i["topic"] == topic]
            vecs = embedder.embed(topic_texts)
            centroid = vecs.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            centroids[topic] = [round(float(x), 6) for x in
                                (centroid / norm if norm > 0 else centroid)]
        payload = json.dumps({
            "topics": topics,
            "centroids": centroids,
            "labels": [{"chunk_id": i["chunk_id"], "topic": i["topic"],
                        "provenance": "manual"} for i in items],
        }, ensure_ascii=False, indent=1).encode("utf-8")
        write_json_family(os.path.join("data", "courses", course, "topics.json"),
                          payload, "topics")
