"""Prerequisite predictor (DESIGN_V2 F5 part 2): score directed topic pairs
(A, B) meaning "learn A before B" and write the result into a course's
concept graph file as directed edges (contract A.5 v2) — the input the
Engine's topological order, prerequisite lookups, and confidence-weighted
Dijkstra paths (F5 part 1, already shipped) consume.

Three signals, combined by logistic regression:

  - temporal precedence: lecture/document ordering is free supervision — a
    topic whose chunks concentrate earlier in the course likely precedes a
    topic concentrated later. Ordinal position per chunk comes from a date in
    its source path when one parses (`"19 January"` etc.), else from the
    file's position in a natural-sorted file list plus its page/slide number.
  - asymmetric mention: a topic's distinctive terms show up far more often in
    material that DEPENDS on it than the reverse (every "transactions"
    lecture says "database"; the intro lecture never says "ACID").
  - generality gradient: foundational topics use broader, more frequent
    vocabulary than the specific topics built on them.

Ground truth (CURRICULUM_RANK below): an authored total order over the two
hand-labeled courses' topic vocabularies (labels/DBS.topics.json,
labels/OOP.topics.json), reflecting standard database-systems and intro-Java-
OOP curriculum sequencing. Agent-authored, consistent with this project's
already-disclosed agent-assisted labeling (see docs/TASKS.md) — not scraped
or invented data, but a defensible domain-knowledge ordering, deliberately
NOT tied to either course's actual week-by-week pacing (the real DBS corpus
teaches SQL and the relational model before formal ER modeling — a legitimate
"practical-first" choice this ground truth intentionally disagrees with, so
cross-course evaluation is an honest test of whether the three signals
generalize past one offering's pacing quirks rather than memorizing it).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

from .classification import evaluate_predictions, train_test_split_indices
from .discovery import tokenize
from .interface_files import (
    read_chunk_file,
    read_json_family,
    read_registry,
    write_json_family,
)

CURRICULUM_RANK = {
    # 7 of these 10: labels/DBS.topics.json hand-labeled 10 (also including
    # indexing, recovery, transactions), but only 7 survived into the
    # production tagger's topic set actually applied to data/courses/DBS —
    # keeping the missing 3 here would silently zero out ~half of DBS's
    # labeled pairs (pair_features short-circuits to (0,0,0) when a topic has
    # no tagged chunks), diluting both training and held-out evaluation.
    "DBS": ["db-fundamentals", "er-model", "relational-model", "normalization",
            "sql", "concurrency", "access-control"],
    "OOP": ["java-basics", "arrays", "classes-objects", "uml", "inheritance",
            "polymorphism", "interfaces", "exceptions", "collections-generics",
            "algorithms", "file-io", "gui", "jdbc", "concurrency"],
}

DEFAULT_THRESHOLD = 0.6   # min P(prerequisite) to propose an edge
DEFAULT_MARGIN = 0.15     # …and the winning direction must beat the reverse by this


class PrerequisiteError(Exception):
    pass


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def labeled_pairs(courses: list | None = None) -> list:
    """All ordered (course, from, to, label) pairs derived from
    CURRICULUM_RANK: rank(from) < rank(to) => label 1 ("from before to")."""
    courses = courses or sorted(CURRICULUM_RANK)
    pairs = []
    for course in courses:
        if course not in CURRICULUM_RANK:
            raise PrerequisiteError(
                f"no curriculum rank authored for {course!r} "
                f"(known: {', '.join(sorted(CURRICULUM_RANK))})")
        order = CURRICULUM_RANK[course]
        for i, a in enumerate(order):
            for j, b in enumerate(order):
                if a == b:
                    continue
                pairs.append({"course": course, "from": a, "to": b,
                             "label": 1 if i < j else 0})
    return pairs


# ---------------------------------------------------------------------------
# Per-course statistics (computed once, reused for every pair)
# ---------------------------------------------------------------------------

_MONTHS = {m: i + 1 for i, m in enumerate((
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december"))}
_MONTH_ALT = "|".join(_MONTHS)
# Real course folders name weeks "19 January - 25 January" (day before month);
# also accept the reverse "January 19" for robustness to other conventions.
_DATE_DAY_MONTH_RE = re.compile(
    r"(\d{1,2})\s+(" + _MONTH_ALT + r")", re.IGNORECASE)
_DATE_MONTH_DAY_RE = re.compile(
    r"(" + _MONTH_ALT + r")\s+(\d{1,2})", re.IGNORECASE)
_PAGE_NUM_RE = re.compile(r"\d+")


def _chunk_ordinal(source_file: str, page_or_slide: str,
                   file_rank: dict) -> float:
    """A within-course ordinal position: a parsed date when the path has one
    (month-day resolution — good enough for relative ordering within a single
    course's timeline, and avoids needing a possibly-absent year), else the
    file's natural-sort rank plus its page/slide number.
    """
    m = _DATE_DAY_MONTH_RE.search(source_file)
    if m:
        return float(_MONTHS[m.group(2).lower()] * 31 + int(m.group(1)))
    m = _DATE_MONTH_DAY_RE.search(source_file)
    if m:
        return float(_MONTHS[m.group(1).lower()] * 31 + int(m.group(2)))
    base = file_rank.get(source_file, 0) * 10000.0
    page_m = _PAGE_NUM_RE.search(page_or_slide or "")
    return base + (int(page_m.group()) if page_m else 0)


class CourseStats:
    """Per-topic position, term-frequency, and distinctiveness statistics for
    one course's tagged chunks — computed once, queried per pair."""

    def __init__(self, chunks: list):
        self.chunks_by_topic: dict = {}
        for c in chunks:
            for t in c.topic_tags:
                self.chunks_by_topic.setdefault(t, []).append(c)
        if not self.chunks_by_topic:
            raise PrerequisiteError(
                "no tagged chunks — run discover-topics or tag first")

        file_rank = {f: i for i, f in
                    enumerate(sorted({c.source_file for c in chunks}))}
        self.positions = {
            topic: sorted(_chunk_ordinal(c.source_file, c.page_or_slide,
                                         file_rank)
                         for c in members)
            for topic, members in self.chunks_by_topic.items()}
        all_positions = [p for ps in self.positions.values() for p in ps]
        self.max_pos = max(all_positions) if all_positions else 1.0
        if self.max_pos <= 0:
            self.max_pos = 1.0

        self.term_freq_by_topic: dict = {}
        self.corpus_freq: Counter = Counter()
        for topic, members in self.chunks_by_topic.items():
            counts = Counter()
            for c in members:
                counts.update(tokenize(c.text))
            self.term_freq_by_topic[topic] = counts
            self.corpus_freq.update(counts)

        # Distinctive terms per topic: c-TF-IDF-shaped (term's share of the
        # topic's tokens, weighted by rarity across topics) — same idea F2
        # uses for cluster labels, applied here to already-tagged topics.
        total_tokens = sum(self.corpus_freq.values()) or 1
        self.distinctive_terms: dict = {}
        for topic, counts in self.term_freq_by_topic.items():
            topic_total = sum(counts.values()) or 1
            scored = sorted(
                ((freq / topic_total) *
                 math.log(1.0 + total_tokens / self.corpus_freq[term]), term)
                for term, freq in counts.items())
            self.distinctive_terms[topic] = [t for _, t in scored[-15:]]

    def median_position(self, topic: str) -> float | None:
        positions = self.positions.get(topic)
        if not positions:
            return None
        mid = len(positions) // 2
        return (positions[mid] if len(positions) % 2
                else (positions[mid - 1] + positions[mid]) / 2.0)

    def mentions(self, terms: list, topic: str) -> int:
        counts = self.term_freq_by_topic.get(topic, Counter())
        return sum(counts.get(t, 0) for t in terms)

    def generality(self, topic: str) -> float:
        """Average corpus frequency of the topic's own distinctive terms —
        higher means its vocabulary recurs broadly (foundational)."""
        terms = self.distinctive_terms.get(topic, [])
        if not terms:
            return 0.0
        return sum(self.corpus_freq[t] for t in terms) / len(terms)


def pair_features(stats: CourseStats, a: str, b: str) -> tuple:
    """3 signed features, each roughly in [-1, 1]; positive = evidence FOR
    "a before b". A topic entirely absent from this course's tagged chunks
    carries no evidence at all — short-circuit to (0, 0, 0) rather than let
    the difference formulas below divide-to-certainty against nothing."""
    if a not in stats.chunks_by_topic or b not in stats.chunks_by_topic:
        return (0.0, 0.0, 0.0)

    pos_a, pos_b = stats.median_position(a), stats.median_position(b)
    temporal = max(-1.0, min(1.0, (pos_b - pos_a) / stats.max_pos))

    a_terms = stats.distinctive_terms.get(a, [])
    b_terms = stats.distinctive_terms.get(b, [])
    b_mentions_a = stats.mentions(a_terms, b)   # b's material citing a's terms
    a_mentions_b = stats.mentions(b_terms, a)   # a's material citing b's terms
    total_mentions = b_mentions_a + a_mentions_b
    asymmetric = ((b_mentions_a - a_mentions_b) / total_mentions
                 if total_mentions else 0.0)

    gen_a, gen_b = stats.generality(a), stats.generality(b)
    denom = gen_a + gen_b
    generality = (gen_a - gen_b) / denom if denom else 0.0

    return (temporal, asymmetric, generality)


FEATURE_NAMES = ("temporal", "asymmetric_mention", "generality")


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def _load_course_chunks(course: str, data_dir: str) -> list:
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        known = ", ".join(sorted(registry)) or "none"
        raise PrerequisiteError(
            f"course '{course}' not in registry (known: {known})")
    path = os.path.join(data_dir, registry[course]["index_paths"]["chunks"])
    return read_chunk_file(path)


def course_stats(course: str, data_dir: str = "data") -> CourseStats:
    return CourseStats(_load_course_chunks(course, data_dir))


def build_dataset(courses: list | None = None, data_dir: str = "data") -> tuple:
    """(X, y, meta) over labeled_pairs(courses); one CourseStats pass per
    course regardless of how many pairs it contributes."""
    pairs = labeled_pairs(courses)
    stats_cache: dict = {}
    X, y, meta = [], [], []
    for row in pairs:
        course = row["course"]
        if course not in stats_cache:
            stats_cache[course] = course_stats(course, data_dir)
        X.append(list(pair_features(stats_cache[course], row["from"], row["to"])))
        y.append(row["label"])
        meta.append(row)
    return X, y, meta


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_predictor(courses: list | None = None, data_dir: str = "data"):
    """Fit LogisticRegression on the labeled pairs; held-out metrics via the
    same stratified split and from-scratch metrics as the topic classifiers.
    """
    from sklearn.linear_model import LogisticRegression

    X, y, _ = build_dataset(courses, data_dir)
    train_idx, test_idx = train_test_split_indices(len(y), y)
    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]

    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_pred = list(model.predict(X_test))
    report = evaluate_predictions(y_test, y_pred, [0, 1])
    report["n_train"] = len(X_train)
    report["n_test"] = len(X_test)
    report["coefficients"] = dict(zip(FEATURE_NAMES,
                                      (float(c) for c in model.coef_[0])))
    report["coefficients"]["intercept"] = float(model.intercept_[0])
    return model, report


def cross_course_eval(data_dir: str = "data") -> dict:
    """Train on one course's pairs, test on the other course's — the honest
    number for whether the three signals generalize past one offering's
    pacing, rather than a same-course split that can't catch that failure.
    """
    from sklearn.linear_model import LogisticRegression

    courses = sorted(CURRICULUM_RANK)
    if len(courses) < 2:
        raise PrerequisiteError("cross-course eval needs >= 2 authored courses")
    results = {}
    for i, train_course in enumerate(courses):
        for test_course in courses[i + 1:]:
            for src, dst in ((train_course, test_course),
                             (test_course, train_course)):
                X_tr, y_tr, _ = build_dataset([src], data_dir)
                X_te, y_te, _ = build_dataset([dst], data_dir)
                model = LogisticRegression()
                model.fit(X_tr, y_tr)
                y_pred = list(model.predict(X_te))
                results[f"{src}->{dst}"] = evaluate_predictions(
                    y_te, y_pred, [0, 1])
    return results


def format_train_report(report: dict, cross: dict | None = None) -> str:
    lines = [
        f"Prerequisite predictor: {report['n_train']} train / "
        f"{report['n_test']} test pairs",
        f"  held-out accuracy: {report['accuracy']:.3f}",
        "  coefficients: " + ", ".join(
            f"{k}={v:+.3f}" for k, v in report["coefficients"].items()),
    ]
    if cross:
        lines.append("  cross-course generalization (train on one, test on "
                     "the other — the honest number):")
        for pair, stats in sorted(cross.items()):
            lines.append(f"    {pair}: accuracy {stats['accuracy']:.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Proposing and writing directed edges
# ---------------------------------------------------------------------------

def propose_prerequisites(course: str, model, data_dir: str = "data",
                          min_cooccur: int = 1,
                          threshold: float = DEFAULT_THRESHOLD,
                          margin: float = DEFAULT_MARGIN) -> list:
    """Score every co-occurring topic pair in `course` in both directions;
    propose a directed edge only when one direction clears both the absolute
    threshold and the margin over its reverse — confident AND unambiguous,
    same gating philosophy as F1 course detection.
    """
    stats = course_stats(course, data_dir)
    chunks = _load_course_chunks(course, data_dir)
    cooccur: Counter = Counter()
    for c in chunks:
        tags = sorted(set(c.topic_tags))
        for i in range(len(tags)):
            for j in range(i + 1, len(tags)):
                cooccur[(tags[i], tags[j])] += 1

    proposals = []
    for (a, b), n in cooccur.items():
        if n < min_cooccur:
            continue
        p_ab = float(model.predict_proba([list(pair_features(stats, a, b))])[0][1])
        p_ba = float(model.predict_proba([list(pair_features(stats, b, a))])[0][1])
        if p_ab >= threshold and p_ab - p_ba >= margin:
            proposals.append({"from": a, "to": b, "confidence": round(p_ab, 3)})
        elif p_ba >= threshold and p_ba - p_ab >= margin:
            proposals.append({"from": b, "to": a, "confidence": round(p_ba, 3)})
    proposals.sort(key=lambda p: (-p["confidence"], p["from"], p["to"]))
    return proposals


def _course_dir(data_dir: str, course: str) -> str:
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        raise PrerequisiteError(f"course '{course}' not in registry")
    return os.path.dirname(
        os.path.join(data_dir, registry[course]["index_paths"]["chunks"]))


def write_prerequisites(course: str, proposals: list,
                        data_dir: str = "data") -> dict:
    """Merge proposed directed edges into the course's concept_graph.json
    (contract A.5 v2). Manual entries are never overwritten — same rule the
    Engine enforces at merge time (concept_graph.cpp add_prerequisite)."""
    course_dir = _course_dir(data_dir, course)
    graph_path = os.path.join(course_dir, "concept_graph.json")

    doc = {"nodes": [], "edges": [], "prerequisites": []}
    if os.path.exists(graph_path):
        _, payload = read_json_family(graph_path, "concept_graph")
        doc = json.loads(payload.decode("utf-8"))
        doc.setdefault("nodes", [])
        doc.setdefault("edges", [])
        doc.setdefault("prerequisites", [])

    manual_pairs = {(p["from"], p["to"]) for p in doc["prerequisites"]
                    if p.get("provenance") == "manual"}
    kept = [p for p in doc["prerequisites"] if p.get("provenance") == "manual"]
    written = 0
    for prop in proposals:
        key = (prop["from"], prop["to"])
        if key in manual_pairs:
            continue
        kept.append({"from": prop["from"], "to": prop["to"],
                    "confidence": prop["confidence"], "provenance": "inferred"})
        written += 1
    doc["prerequisites"] = kept

    payload = json.dumps(doc, ensure_ascii=False, indent=1).encode("utf-8")
    write_json_family(graph_path, payload, "concept_graph")
    return {"course": course, "written": written,
           "skipped_manual": len(manual_pairs), "path": graph_path}
