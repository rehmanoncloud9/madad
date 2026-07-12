"""Generate every report figure from measured artifacts — one command, rerunnable.

Inputs (all produced by other one-command tools, never hand-edited):
  reports/bench_raw/keyword.txt   engine\\build\\bench_keyword.exe
  reports/bench_raw/vector.txt    engine\\build\\bench_vector.exe
  reports/bench_raw/vocab.txt     engine\\build\\bench_vocab.exe
  reports/bench_raw/load.txt      engine\\build\\bench_load.exe
  reports/classifier_comparison_{DBS,OOP}.json   python -m brain train --courses <c>
  reports/retrieval_baseline_*.txt               python -m brain evaluate

Output: reports/figures/*.png

Usage: python scripts/make_plots.py
"""

import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "reports", "bench_raw")
OUT = os.path.join(ROOT, "reports", "figures")

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def _read(name: str) -> str:
    with open(os.path.join(RAW, name), encoding="utf-8") as f:
        return f.read()


def _save(fig, name: str) -> None:
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, ROOT)}")


def keyword_scaling() -> None:
    rows = re.findall(r"(\d+) chunks \| build\s+([\d.]+) ms \| indexed median\s+"
                      r"([\d.]+) ms \| linear median\s+([\d.]+) ms \| speedup\s+(\d+)x",
                      _read("keyword.txt"))
    n = [int(r[0]) for r in rows]
    indexed = [float(r[2]) for r in rows]
    linear = [float(r[3]) for r in rows]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(n, linear, "o-", label="linear scan (baseline)")
    ax.plot(n, indexed, "s-", label="inverted index + BM25")
    ax.axhline(50, color="red", ls="--", lw=1, label="50 ms budget")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("chunks")
    ax.set_ylabel("median query time (ms)")
    ax.set_title("Keyword search: indexed vs linear scan")
    for x, y, r in zip(n, indexed, rows):
        ax.annotate(f"{r[4]}x", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    ax.legend()
    _save(fig, "keyword_scaling.png")


def vector_kd_vs_lsh() -> None:
    rows = re.findall(r"(\d+) x\s+(\d+) \| build kd\s+(\d+) ms, lsh\s+(\d+) ms \| "
                      r"query kd\s+(-?[\d.]+) ms \(r@10 ([\d.]+), visit\s+(\d+)\) \| "
                      r"lsh\s+([\d.]+) ms \(r@10 ([\d.]+), cand\s+(\d+)\) \| "
                      r"brute\s+([\d.]+) ms", _read("vector.txt"))
    big = [r for r in rows if r[0] == "10000"]
    dims = [int(r[1]) for r in big]
    kd = [max(float(r[4]), 1e-3) for r in big]  # clamp timer-resolution zeros
    lsh = [float(r[7]) for r in big]
    brute = [float(r[10]) for r in big]
    lsh_recall = [float(r[8]) for r in big]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    ax.plot(dims, kd, "o-", label="KD-tree (exact)")
    ax.plot(dims, lsh, "s-", label="LSH (approximate)")
    ax.plot(dims, brute, "^-", label="brute force (exact)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.set_xlabel("embedding dimension")
    ax.set_ylabel("avg query time (ms)")
    ax.set_title("k-NN query time at 10k vectors")
    ax.legend()

    ax2.plot(dims, [1.0] * len(dims), "o-", label="KD-tree / brute (exact)")
    ax2.plot(dims, lsh_recall, "s-", label="LSH")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(dims, [str(d) for d in dims])
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("embedding dimension")
    ax2.set_ylabel("recall@10")
    ax2.set_title("Accuracy cost of the LSH speedup")
    ax2.legend()
    fig.suptitle("KD-tree vs LSH: the curse of dimensionality", y=1.02)
    _save(fig, "vector_kd_vs_lsh.png")


def vocab_structures() -> None:
    text = _read("vocab.txt")
    lookups = dict(re.findall(r"(hash table|trie|AVL)\s+\| build.*?\| lookup\s+"
                              r"([\d.]+) us", text))
    fig, ax = plt.subplots(figsize=(5, 4))
    names = ["hash table", "trie", "AVL"]
    vals = [float(lookups[k]) for k in names]
    bars = ax.bar(names, vals, color=["#4c72b0", "#dd8452", "#55a868"])
    ax.bar_label(bars, fmt="%.2f us")
    ax.set_ylabel("lookup time (microseconds)")
    ax.set_title("Vocabulary lookup, 20k terms")
    _save(fig, "vocab_lookup.png")

    avl_h = int(re.search(r"AVL.*height (\d+)", text).group(1))
    bst_h = int(re.search(r"BST.*height (\d+)", text).group(1))
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["plain BST", "AVL"], [bst_h, avl_h], color=["#c44e52", "#55a868"])
    ax.bar_label(bars)
    ax.set_yscale("log")
    ax.set_ylabel("tree height (log scale)")
    ax.set_title("Sorted insert, 20k terms: why AVL exists")
    _save(fig, "bst_vs_avl_height.png")

    sorts = re.findall(r"(random|sorted|reverse) x (\d+) \| quicksort\s+([\d.]+) ms"
                       r" \| heapsort\s+([\d.]+) ms", text)
    labels = [s[0] for s in sorts]
    quick = [float(s[2]) for s in sorts]
    heap = [float(s[3]) for s in sorts]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    b1 = ax.bar([i - 0.2 for i in x], quick, width=0.4, label="quicksort")
    b2 = ax.bar([i + 0.2 for i in x], heap, width=0.4, label="heapsort")
    ax.bar_label(b1, fmt="%.0f")
    ax.bar_label(b2, fmt="%.0f")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("time (ms)")
    ax.set_title(f"Sorting {sorts[0][1]} scores (median-of-3 quicksort)")
    ax.legend()
    _save(fig, "sorts.png")


def load_times() -> None:
    rows = re.findall(r"(\d+) chunks x \d+ dims \| cold build\s+(\d+) ms \| "
                      r"serialize\s+(\d+) ms \| warm load\s+(\d+) ms", _read("load.txt"))
    labels = [f"{int(r[0]) // 1000}k chunks" for r in rows]
    cold = [int(r[1]) for r in rows]
    warm = [int(r[3]) for r in rows]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    b1 = ax.bar([i - 0.2 for i in x], cold, width=0.4, label="cold rebuild")
    b2 = ax.bar([i + 0.2 for i in x], warm, width=0.4, label="warm load (engine_index.bin)")
    ax.bar_label(b1, fmt="%d ms")
    ax.bar_label(b2, fmt="%d ms")
    ax.axhline(1000, color="red", ls="--", lw=1, label="1 s budget")
    ax.set_yscale("log")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("time (ms, log scale)")
    ax.set_title("Index load: binary serialization vs rebuild")
    ax.legend()
    _save(fig, "load_times.png")


def classifier_figures(course: str) -> None:
    path = os.path.join(ROOT, "reports", f"classifier_comparison_{course}.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    models = d["models"]
    order = sorted(models, key=lambda m: models[m]["accuracy"], reverse=True)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(order))
    acc = [models[m]["accuracy"] for m in order]
    f1 = [models[m]["macro_f1"] for m in order]
    colors = ["#c44e52" if m == "centroid_baseline" else "#4c72b0" for m in order]
    b1 = ax.bar([i - 0.2 for i in x], acc, width=0.4, label="accuracy", color=colors)
    ax.bar([i + 0.2 for i in x], f1, width=0.4, label="macro F1", color="#dd8452")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.set_xticks(list(x), [m.replace("_", "\n") for m in order], fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title(f"{course}: topic classifiers on the held-out split "
                 f"({d['train_size']} train / {d['test_size']} test) — "
                 f"baseline in red")
    ax.legend()
    _save(fig, f"classifiers_{course}.png")

    mlp = models.get("mlp_tfidf", {})
    curves = mlp.get("curves")
    if curves:
        epochs = range(1, len(curves["loss"]) + 1)
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
        ax.plot(epochs, curves["loss"], "-")
        ax.set_xlabel("epoch")
        ax.set_ylabel("training loss")
        ax.set_title(f"{course} MLP: loss")
        ax2.plot(epochs, curves["train_accuracy"], "-", label="train")
        ax2.plot(epochs, curves["val_accuracy"], "-", label="validation")
        ax2.set_xlabel("epoch")
        ax2.set_ylabel("accuracy")
        ax2.set_ylim(0, 1.05)
        ax2.set_title(f"{course} MLP: accuracy")
        ax2.legend()
        _save(fig, f"mlp_curves_{course}.png")

    best = d["best_model"]
    cm = models[best]["confusion_matrix"]
    labels = models[best]["per_class"]
    if isinstance(labels, dict):
        labels = list(labels.keys())
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                        color="white" if v > max(map(max, cm)) / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{course}: confusion matrix — {best}")
    fig.colorbar(im, shrink=0.8)
    ax.grid(False)
    _save(fig, f"confusion_{course}.png")


def retrieval_baseline() -> None:
    paths = sorted(glob.glob(os.path.join(ROOT, "reports", "retrieval_baseline_*.txt")))
    with open(paths[-1], encoding="utf-8") as f:
        text = f.read()
    rows = re.findall(r"(keyword|semantic|hybrid): recall@5 = ([\d.]+), MRR = ([\d.]+)",
                      text)
    modes = [r[0] for r in rows]
    recall = [float(r[1]) for r in rows]
    mrr = [float(r[2]) for r in rows]
    nq = re.search(r"(\d+) questions", text).group(1)
    x = range(len(modes))
    fig, ax = plt.subplots(figsize=(6, 4))
    b1 = ax.bar([i - 0.2 for i in x], recall, width=0.4, label="recall@5")
    b2 = ax.bar([i + 0.2 for i in x], mrr, width=0.4, label="MRR")
    ax.bar_label(b1, fmt="%.2f")
    ax.bar_label(b2, fmt="%.2f")
    ax.axhline(0.8, color="red", ls="--", lw=1, label="recall@5 target")
    ax.set_xticks(list(x), modes)
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Retrieval modes on the standing set ({nq} questions)")
    ax.legend()
    _save(fig, "retrieval_baseline.png")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    keyword_scaling()
    vector_kd_vs_lsh()
    vocab_structures()
    load_times()
    for course in ("DBS", "OOP"):
        classifier_figures(course)
    retrieval_baseline()
    return 0


if __name__ == "__main__":
    sys.exit(main())
