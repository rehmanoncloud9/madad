"""Feedback logging (DESIGN_V2 F13a): capture 👍/👎 on search results and
tutor answers from day one, so the online-learning stage (F13b) has data the
moment it ships.

Design rules:
- Append-only JSONL under data/<personal dir>/ — PERSONAL data, never part of
  any interface file or future .madad package export (privacy by
  construction, DESIGN_V2 §4).
- Replayable: aggregation is a pure function over the log, so re-deriving
  state is always safe (same philosophy as idempotent ingestion).
- The rank at feedback time is recorded for position-bias handling later.

The Beta-smoothed quality prior is the F13b hook: (α + up) / (α + β + up +
down), with α = β = 3 so a single 👎 cannot sink a chunk.
"""

from __future__ import annotations

import json
import os
import time

PERSONAL_DIR = "personal"
FEEDBACK_FILE = "feedback.jsonl"
SIGNALS = ("up", "down")


class FeedbackError(Exception):
    pass


def feedback_path(data_dir: str = "data") -> str:
    return os.path.join(data_dir, PERSONAL_DIR, FEEDBACK_FILE)


def log_feedback(data_dir: str, course: str, chunk_id: str, signal: str,
                 query: str = "", mode: str = "", rank: int = 0) -> dict:
    """Append one feedback event; returns the entry as written."""
    if signal not in SIGNALS:
        raise FeedbackError(f"signal must be one of {SIGNALS}, got {signal!r}")
    if not course or not chunk_id:
        raise FeedbackError("course and chunk_id are required")
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "course": course,
        "chunk_id": chunk_id,
        "signal": signal,
        "query": query,
        "mode": mode,
        "rank": int(rank),
    }
    path = feedback_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read_feedback(data_dir: str = "data", course: str | None = None) -> list:
    """All logged events (optionally one course's). Missing log → empty list;
    a corrupt line is a loud error with its line number, never skipped.
    """
    path = feedback_path(data_dir)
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
                raise FeedbackError(
                    f"{path}:{lineno}: corrupt feedback entry: {e}") from e
            if course is None or entry.get("course") == course:
                entries.append(entry)
    return entries


def quality_priors(data_dir: str = "data", course: str | None = None,
                   alpha: float = 3.0, beta: float = 3.0) -> dict:
    """Beta-smoothed helpfulness per chunk: (α + up) / (α + β + up + down).

    No feedback → 0.5 (the prior mean), so unrated chunks are unaffected
    when this becomes a ranking feature (F13b).
    """
    counts: dict = {}
    for entry in read_feedback(data_dir, course):
        up, down = counts.get(entry["chunk_id"], (0, 0))
        if entry["signal"] == "up":
            up += 1
        else:
            down += 1
        counts[entry["chunk_id"]] = (up, down)
    return {chunk_id: (alpha + up) / (alpha + beta + up + down)
            for chunk_id, (up, down) in counts.items()}
