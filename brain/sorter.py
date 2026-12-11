"""A Sorter for any student: learns their own courses in seconds, on the laptop.

Softmax regression, written from scratch, over the passage embeddings that
indexing already produced. It also learns how far real course files sit from
the student's notes, so a grocery list is left alone instead of misfiled.
Same interface as organizer.SorterClassifier; retrains when courses change.
"""

from __future__ import annotations

import os

import numpy as np

from .interface_files import read_embedding_file, read_chunk_file, read_registry

PER_FILE = 24          # passages per file, so one huge book cannot dominate
REJECT_QUANTILE = 0.03


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def fit(X, y, n_classes, weight, steps=220, lr=3.0, l2=2e-4):
    """Full-batch Nesterov descent on weighted cross-entropy."""
    W = np.zeros((X.shape[1] + 1, n_classes), np.float32)
    X1 = np.hstack([X, np.ones((len(X), 1), np.float32)]).astype(np.float32)
    Y = np.eye(n_classes, dtype=np.float32)[y]
    w = (weight / weight.sum()).astype(np.float32)[:, None]
    V = W.copy()
    for t in range(steps):
        Z = X1 @ V
        P = np.exp(Z - Z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        G = X1.T @ ((P - Y) * w)
        G[:-1] += l2 * V[:-1]
        W_new = V - lr * n_classes * G
        V = W_new + t / (t + 3) * (W_new - W)
        W = W_new
    return W


class LiveSorter:
    threshold = 0.60

    def __init__(self, files: list, courses: list, embed):
        """files: [(course, unit embedding matrix)] one entry per document."""
        self.courses, self.embed = list(courses), embed
        idx = {c: i for i, c in enumerate(self.courses)}
        rng = np.random.RandomState(0)
        Xs, ys, ws, fid, groups = [], [], [], [], []
        per = {c: sum(1 for k, _ in files if k == c) for c in self.courses}
        for k, (c, X) in enumerate(files):
            if len(X) > PER_FILE:
                X = X[np.sort(rng.choice(len(X), PER_FILE, False))]
            Xs.append(X)
            ys += [idx[c]] * len(X)
            fid += [k] * len(X)
            ws += [1 / (len(X) * per[c])] * len(X)
            groups.append(idx[c])
        X, y = np.vstack(Xs), np.array(ys)
        self.X, self.y, self.fid = X, y, np.array(fid)
        self.W = fit(X, y, len(self.courses), np.array(ws))
        # How close is a real course file to the OTHER files of its course?
        near = []
        for k in rng.permutation(len(files))[:250]:
            me = self.fid == k
            rest = (y == groups[k]) & ~me
            if rest.any():
                near.append(float((X[me] @ X[rest].T).max(1).mean()))
        self.floor = (float(np.quantile(near, REJECT_QUANTILE))
                      if len(near) >= 12 else 0.45)

    def classify(self, name: str, texts: list) -> dict:
        E = self.embed(list(texts))
        Z = np.hstack([E, np.ones((len(E), 1), np.float32)]) @ self.W
        P = np.exp(Z - Z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        p = np.exp(np.log(P + 1e-6).mean(0))
        p /= p.sum()
        best = int(p.argmax())
        self._last = float((E @ self.X[self.y == best].T).max(1).mean())
        probs = {c: float(p[i]) for i, c in enumerate(self.courses)}
        return {"probs": probs, "evidence": [], "near": self._last}

    def looks_out_of_course(self, texts: list, course: str):
        return ("doesn't look like any of your courses"
                if self._last < self.floor else None)


_CACHE: dict = {}


def for_student(data_dir: str, embed) -> LiveSorter:
    path = os.path.join(data_dir, "registry.json")
    stamp = (os.path.abspath(path), os.path.getmtime(path))
    if stamp in _CACHE:
        return _CACHE[stamp]
    files, courses = [], []
    for cid, entry in sorted(read_registry(path).items()):
        if cid == "DEMO":
            continue
        paths = entry["index_paths"]
        chunks = read_chunk_file(os.path.join(data_dir, paths["chunks"]))
        X = _unit(read_embedding_file(os.path.join(data_dir, paths["embeddings"])))
        groups: dict = {}
        for i, c in enumerate(chunks):
            groups.setdefault(c.source_file, []).append(i)
        files += [(cid, X[i]) for i in groups.values()]
        courses.append(cid)
    _CACHE.clear()
    _CACHE[stamp] = LiveSorter(files, courses, embed)
    return _CACHE[stamp]
