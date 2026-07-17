"""Adaptive learning engine (DESIGN_V2 F6): spaced repetition, weakness
propagation over the F5 concept graph, and priority-based session packing.
Composes existing machinery only — quiz history, the Engine's graph ops
(topological order, PageRank importance, weighted neighbors, all shipped
with F5), and a new small append-only review log — the same "no new
machinery" model the P1 revision pack established.

Four signals combine into one priority per topic:

    mastery / weakness   EWMA of quiz + standalone review outcomes
                         (sequential, lambda=0.3); weakness W = 1 - mastery.
    retention            SM-2-family forgetting curve: R(dt) = exp(-dt/S).
                         Stability S (days) grows on a correct review and
                         shrinks on a wrong one.
    weakness propagation an untested topic inherits some weakness from a
                         graph-adjacent weak topic (bounded 2-hop spread
                         over the Engine's weighted relatedness graph).
    importance           PageRank (Engine) x chunk mass — a big, central,
                         never-reviewed topic still has to surface.
    urgency               exam-proximity, exp(-days_to_exam / 7).

    Priority(topic) = W' . (1 - R) . Importance . (1 + U)

A topic with NO review history at all gets W'=1 (no evidence of mastery)
and R=0 (nothing reviewed, nothing to retain) — Priority collapses to
Importance x (1+U), the designed cold-start fallback, not a special case in
the code.

Session packing is greedy by priority-per-minute (a fractional-knapsack
heuristic): optimal packing under a hard time budget is NP-hard, so this is
the documented approximation, not a claim of optimality. Topological
position (from the F5 prerequisite DAG) breaks close ties so prerequisites
surface before what depends on them.

Standalone reviews (flashcards, companion-session answers — anything not
tied to a formal graded quiz) are logged to data/personal/reviews.jsonl,
append-only, never exported — same privacy split as F13a feedback.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import date

from .engine_client import DEFAULT_ENGINE, EngineClientError, query_engine
from .interface_files import InterfaceFileError, read_chunk_file
from .quizzes import read_quizzes

EWMA_LAMBDA = 0.3
STABILITY_GROWTH = 0.6          # a in S <- S*(1 + a*q)
STABILITY_MIN_DAYS = 1.0        # S0: floor after a failure, seed for the first review
FAIL_QUALITY_THRESHOLD = 0.5
PROPAGATION_BETA = 0.7
PROPAGATION_HOPS = 2
URGENCY_HALFLIFE_DAYS = 7.0
# est_minutes = MINUTES_SCALE * log1p(chunk_mass) * weakness. Sub-linear in
# chunk mass deliberately: a "chunk" here is often a slide/paragraph
# fragment, and real courses have topics spanning 1000+ of them (e.g. a
# catch-all "basics" tag) — linear-in-chunk-count time estimates blow past
# any real study-session budget for exactly the topics that most need
# scheduling. log1p gives diminishing returns (reviewing 1000 similar
# fragments isn't 1000x the work of reviewing one) while still ranking
# bigger topics as needing more time than smaller ones.
MINUTES_SCALE = 8.0
MIN_SESSION_MINUTES = 2.0              # floor so a thin topic never rounds to 0
COMPANION_RETENTION_THRESHOLD = 0.7

REVIEWS_FILE = "reviews.jsonl"
PERSONAL_DIR = "personal"


class SchedulerError(Exception):
    pass


# ---------------------------------------------------------------------------
# Standalone review log (personal, never exported — mirrors F13a feedback.py)
# ---------------------------------------------------------------------------

def reviews_path(data_dir: str = "data") -> str:
    return os.path.join(data_dir, PERSONAL_DIR, REVIEWS_FILE)


def log_review(data_dir: str, course: str, topic: str, correct: bool,
               quality: float | None = None) -> dict:
    """Append one standalone review event (flashcard, companion-session
    answer). `quality` defaults to 1.0/0.0 from `correct` when not given."""
    if not course or not topic:
        raise SchedulerError("course and topic are required")
    if quality is None:
        quality = 1.0 if correct else 0.0
    if not (0.0 <= quality <= 1.0):
        raise SchedulerError(f"quality must be in [0,1], got {quality}")
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "course": course, "topic": topic,
        "correct": bool(correct), "quality": float(quality),
    }
    path = reviews_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read_reviews(data_dir: str = "data", course: str | None = None) -> list:
    path = reviews_path(data_dir)
    if not os.path.exists(path):
        return []
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError as e:
                raise SchedulerError(
                    f"{path}:{lineno}: corrupt review entry: {e}") from e
            if course is None or entry.get("course") == course:
                entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# Chronological observation history (the input EWMA/stability walk over)
# ---------------------------------------------------------------------------

def _parse_date_like(s: str) -> int:
    """'YYYY-MM-DD' or an ISO timestamp with that prefix -> a date ordinal."""
    try:
        return date(int(s[0:4]), int(s[5:7]), int(s[8:10])).toordinal()
    except (ValueError, IndexError) as e:
        raise SchedulerError(f"not a YYYY-MM-DD-prefixed date: {s!r}") from e


def quiz_observations(course: str, data_dir: str = "data") -> dict:
    """{topic: [(date, quality), ...]} from graded assessments (marks_obtained
    is not None) whose question chunks are tagged with that topic — same
    source weakness.cpp's topic_scores() uses, but keeping the SEQUENCE
    (needed for EWMA/stability), not just the mean."""
    assessments = read_quizzes(data_dir, course)
    chunk_path = os.path.join(data_dir, "courses", course, "chunks.jsonl")
    if not os.path.exists(chunk_path):
        raise SchedulerError(f"course '{course}' has no chunks.jsonl — ingest first")
    chunks_by_id = {c.chunk_id: c for c in read_chunk_file(chunk_path)}

    obs: dict = {}
    for a in assessments:
        if a.get("marks_obtained") is None or not a.get("marks_total"):
            continue
        quality = max(0.0, min(1.0, a["marks_obtained"] / a["marks_total"]))
        topics_touched = set()
        for cid in a.get("question_chunk_ids", []):
            chunk = chunks_by_id.get(cid)
            if chunk:
                topics_touched.update(chunk.topic_tags)
        for topic in topics_touched:
            obs.setdefault(topic, []).append((a.get("date", ""), quality))
    for topic in obs:
        obs[topic].sort(key=lambda t: t[0])
    return obs


def review_observations(course: str, data_dir: str = "data") -> dict:
    """{topic: [(ts, quality), ...]} from the standalone review log."""
    obs: dict = {}
    for entry in read_reviews(data_dir, course):
        obs.setdefault(entry["topic"], []).append(
            (entry["ts"], float(entry["quality"])))
    for topic in obs:
        obs[topic].sort(key=lambda t: t[0])
    return obs


def topic_observations(course: str, data_dir: str = "data") -> dict:
    """Both sources merged and re-sorted per topic. ISO-8601 dates and
    timestamps share a sortable string prefix, so a plain string sort keeps
    quiz and review events in true chronological order together."""
    quiz_obs = quiz_observations(course, data_dir)
    review_obs = review_observations(course, data_dir)
    merged = {}
    for topic in set(quiz_obs) | set(review_obs):
        combined = quiz_obs.get(topic, []) + review_obs.get(topic, [])
        combined.sort(key=lambda t: t[0])
        merged[topic] = combined
    return merged


# ---------------------------------------------------------------------------
# Mastery (EWMA) and retention (forgetting curve)
# ---------------------------------------------------------------------------

def compute_topic_state(course: str, data_dir: str = "data",
                        reference_date: str | None = None) -> dict:
    """{topic: {mastery, weakness, stability_days, retention,
    days_since_review, samples}} — only for topics with >=1 observation
    (the cold-start default for everything else is applied by the caller,
    compute_priorities, since it needs the full topic universe from the
    Engine's graph, not just what has history)."""
    today_ordinal = (date.today().toordinal() if reference_date is None
                     else _parse_date_like(reference_date))

    state = {}
    for topic, observations in topic_observations(course, data_dir).items():
        mastery = None
        stability = STABILITY_MIN_DAYS
        last_ordinal = None
        for date_str, quality in observations:
            mastery = (quality if mastery is None else
                      EWMA_LAMBDA * quality + (1 - EWMA_LAMBDA) * mastery)
            stability = (max(STABILITY_MIN_DAYS, stability * 0.5)
                        if quality < FAIL_QUALITY_THRESHOLD
                        else stability * (1.0 + STABILITY_GROWTH * quality))
            last_ordinal = _parse_date_like(date_str)

        days_since = max(0, today_ordinal - last_ordinal)
        retention = math.exp(-days_since / stability)
        state[topic] = {
            "mastery": mastery, "weakness": 1.0 - mastery,
            "stability_days": stability, "retention": retention,
            "days_since_review": days_since, "samples": len(observations),
        }
    return state


# ---------------------------------------------------------------------------
# Weakness propagation over the concept graph
# ---------------------------------------------------------------------------

def propagate_weakness(base_weakness: dict, topology: dict,
                       beta: float = PROPAGATION_BETA,
                       hops: int = PROPAGATION_HOPS) -> dict:
    """W'_i = max(W_i, beta * max_{j in N(i)} sim_ij * W'_j), relaxed over a
    bounded number of hops (an iterative fixed-hop-count relaxation of the
    recursive definition — cheap and adequate at course-graph scale).
    `topology`: {topic: [(neighbor_topic, weight), ...]}. Edge weights are
    raw co-occurrence counts, not similarities in [0,1]; normalize by the
    graph's max weight once, up front.
    """
    all_topics = set(topology) | set(base_weakness)
    max_weight = max((w for edges in topology.values() for _, w in edges),
                     default=1.0) or 1.0
    w_prime = {t: base_weakness.get(t, 1.0) for t in all_topics}

    for _ in range(hops):
        nxt = dict(w_prime)
        for topic in all_topics:
            best = 0.0
            for neighbor, weight in topology.get(topic, []):
                sim = weight / max_weight
                best = max(best, sim * w_prime.get(neighbor, 1.0))
            nxt[topic] = max(w_prime[topic], beta * best)
        w_prime = nxt
    return w_prime


# ---------------------------------------------------------------------------
# Engine graph queries (importance, topology, topological order)
# ---------------------------------------------------------------------------

def _graph_query(course: str, op: str | None = None, from_topic: str | None = None,
                 engine_path: str = DEFAULT_ENGINE, data_dir: str = "data") -> dict:
    request = {"mode": "graph", "course": course, "k": 1, "query_text": ""}
    if op:
        request["op"] = op
    if from_topic:
        request["from"] = from_topic
    try:
        return query_engine(request, engine_path=engine_path, data_dir=data_dir)
    except EngineClientError as e:
        raise SchedulerError(f"engine graph query failed: {e}") from e


def fetch_graph(course: str, engine_path: str = DEFAULT_ENGINE,
                data_dir: str = "data") -> dict:
    """One bundle of Engine graph queries: topics, weighted adjacency per
    topic, PageRank importance, and topological position (tie-breaking)."""
    summary = _graph_query(course, engine_path=engine_path, data_dir=data_dir)
    topics = summary.get("topics", [])
    if not topics:
        return {"topics": [], "topology": {}, "importance": {}, "topo_position": {}}

    importance_resp = _graph_query(course, op="importance",
                                   engine_path=engine_path, data_dir=data_dir)
    importance = {row["topic"]: row["score"]
                 for row in importance_resp.get("importance", [])}

    order_resp = _graph_query(course, op="order", engine_path=engine_path,
                              data_dir=data_dir)
    topo_position = {t: i for i, t in enumerate(order_resp.get("order", []))}

    topology = {}
    for topic in topics:
        n_resp = _graph_query(course, op="neighbors", from_topic=topic,
                              engine_path=engine_path, data_dir=data_dir)
        topology[topic] = [(row["topic"], row["weight"])
                           for row in n_resp.get("neighbors", [])]

    return {"topics": topics, "topology": topology, "importance": importance,
           "topo_position": topo_position}


def chunk_mass(course: str, data_dir: str = "data") -> dict:
    """{topic: chunk count} — how much material a topic covers."""
    chunks = read_chunk_file(
        os.path.join(data_dir, "courses", course, "chunks.jsonl"))
    mass: dict = {}
    for c in chunks:
        for t in c.topic_tags:
            mass[t] = mass.get(t, 0) + 1
    return mass


# ---------------------------------------------------------------------------
# Priority and session packing
# ---------------------------------------------------------------------------

def compute_priorities(course: str, data_dir: str = "data",
                       engine_path: str = DEFAULT_ENGINE,
                       exam_date: str | None = None,
                       reference_date: str | None = None) -> list:
    """One priority row per topic, highest first. See module docstring for
    the formula; a topic with zero review history gets the documented
    cold-start fallback (weakness=1, retention=0) rather than a code branch.
    """
    graph = fetch_graph(course, engine_path, data_dir)
    topics = graph["topics"]
    if not topics:
        raise SchedulerError(
            f"course '{course}' has no concept-graph topics yet — tag "
            f"chunks first (discover-topics or tag)")

    state = compute_topic_state(course, data_dir, reference_date)
    mass = chunk_mass(course, data_dir)

    base_weakness = {t: state[t]["weakness"] if t in state else 1.0
                     for t in topics}
    w_prime = propagate_weakness(base_weakness, graph["topology"])

    urgency = 0.0
    if exam_date:
        today_ordinal = (date.today().toordinal() if reference_date is None
                        else _parse_date_like(reference_date))
        days_to_exam = max(0, _parse_date_like(exam_date) - today_ordinal)
        urgency = math.exp(-days_to_exam / URGENCY_HALFLIFE_DAYS)

    rows = []
    for topic in topics:
        retention = state[topic]["retention"] if topic in state else 0.0
        weakness = w_prime.get(topic, 1.0)
        importance = graph["importance"].get(topic, 0.0) * mass.get(topic, 0)
        priority = weakness * (1.0 - retention) * importance * (1.0 + urgency)
        est_minutes = max(MIN_SESSION_MINUTES,
                          MINUTES_SCALE * math.log1p(mass.get(topic, 0)) *
                          weakness)
        rows.append({
            "topic": topic, "priority": priority, "weakness": weakness,
            "retention": retention, "importance": importance,
            "chunk_mass": mass.get(topic, 0),
            "samples": state.get(topic, {}).get("samples", 0),
            "est_minutes": est_minutes,
            "topo_position": graph["topo_position"].get(topic, len(topics)),
        })
    rows.sort(key=lambda r: -r["priority"])
    return rows


def pack_session(rows: list, minutes_budget: float) -> tuple:
    """Greedy by priority-per-minute — a fractional-knapsack heuristic, not
    an optimal packer (exact packing under a hard time budget is NP-hard;
    this is the documented approximation, DESIGN_V2 F6). Topological
    position breaks ties so prerequisites are offered before what depends
    on them. Returns (chosen_rows, minutes_left)."""
    ranked = sorted(
        rows,
        key=lambda r: (-(r["priority"] / r["est_minutes"]), r["topo_position"]))
    chosen, remaining = [], minutes_budget
    for r in ranked:
        if r["est_minutes"] <= remaining:
            chosen.append(r)
            remaining -= r["est_minutes"]
    return chosen, remaining


def plan_days(course: str, data_dir: str = "data", engine_path: str = DEFAULT_ENGINE,
             exam_date: str | None = None, minutes_per_day: float = 45.0,
             days: int = 1, reference_date: str | None = None) -> list:
    """A list of `days` packed sessions; each day draws from what's left
    after prior days (no repeats across the plan)."""
    rows = compute_priorities(course, data_dir, engine_path, exam_date,
                              reference_date)
    plan, pool = [], list(rows)
    for _ in range(days):
        if not pool:
            break
        chosen, _ = pack_session(pool, minutes_per_day)
        plan.append(chosen)
        chosen_topics = {c["topic"] for c in chosen}
        pool = [r for r in pool if r["topic"] not in chosen_topics]
    return plan


def due_for_review(course: str, data_dir: str = "data",
                   reference_date: str | None = None, limit: int = 3) -> list:
    """Study-companion candidates: previously reviewed topics whose
    retention has now dropped below threshold — "you studied X a while ago,
    quick review?" Topics never reviewed are NOT companion candidates (there
    is nothing to "review"; that's what `plan` is for)."""
    state = compute_topic_state(course, data_dir, reference_date)
    due = [{"topic": t, "retention": s["retention"],
           "days_since_review": s["days_since_review"]}
          for t, s in state.items()
          if s["samples"] > 0 and s["retention"] < COMPANION_RETENTION_THRESHOLD]
    due.sort(key=lambda d: d["retention"])
    return due[:limit]


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_plan(plan: list, exam_date: str | None = None) -> str:
    lines = []
    if exam_date:
        lines.append(f"Preparing for an exam on {exam_date}:")
    for day_idx, session in enumerate(plan, start=1):
        lines.append(f"Day {day_idx}:" if len(plan) > 1 else "Today:")
        if not session:
            lines.append("  (nothing fits the time budget)")
        for row in session:
            tag = "" if row["samples"] else " [never reviewed]"
            lines.append(
                f"  {row['topic']:<24} ~{row['est_minutes']:.0f} min  "
                f"(priority {row['priority']:.3f}, weakness "
                f"{row['weakness']:.2f}, retention {row['retention']:.2f})"
                f"{tag}")
    return "\n".join(lines)


def format_due(due: list) -> str:
    if not due:
        return "nothing due for review right now"
    lines = ["Due for review:"]
    for d in due:
        lines.append(f"  {d['topic']:<24} retention {d['retention']:.2f}  "
                     f"({d['days_since_review']} day(s) since last review)")
    return "\n".join(lines)
