"""Small cross-module utilities: reading-time estimates, result export,
and the personal activity log that powers study streaks.

The activity log is append-only JSONL under data/personal/ — the same
privacy split as quizzes (course data portable, personal data never leaves
the machine).
"""

from __future__ import annotations

import json
import os
import time

WORDS_PER_MINUTE = 220  # average silent-reading rate for study material


class UtilError(Exception):
    pass


def reading_minutes(text: str) -> float:
    """Estimated minutes to read `text` at WORDS_PER_MINUTE; min one line."""
    words = len(text.split())
    if words == 0:
        return 0.0
    return max(round(words / WORDS_PER_MINUTE, 1), 0.1)


# ---------------------------------------------------------------------------
# Markdown export (study notes / shareable result sets)
# ---------------------------------------------------------------------------

def results_to_markdown(query: str, response: dict,
                        include_scores: bool = True) -> str:
    """Render Engine search results as a clean markdown study sheet."""
    lines = [f"# Study notes — “{query}”", ""]
    mode = response.get("mode", "search")
    course = response.get("course", "")
    if course:
        lines.append(f"*Course:* {course} · *mode:* {mode}")
        lines.append("")
    for i, r in enumerate(response.get("results", []), start=1):
        head = f"## {i}. {r.get('source_file', '?')} ({r.get('page_or_slide', '?')})"
        if include_scores and "score" in r:
            head += f" — score {r['score']:.3f}"
        lines.append(head)
        snippet = (r.get("snippet") or "").replace("\n", " ").strip()
        lines.append("")
        lines.append(snippet)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_markdown(markdown: str, path: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(markdown)
    return path


# ---------------------------------------------------------------------------
# Activity log + streaks (personal store)
# ---------------------------------------------------------------------------

def log_activity(kind: str, data_dir: str = "data",
                 detail: str | None = None) -> None:
    """Append {date, ts, kind[, detail]} to data/personal/activity.jsonl."""
    path = _activity_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    entry = {"date": time.strftime("%Y-%m-%d"),
             "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "kind": kind}
    if detail:
        entry["detail"] = str(detail)[:200]
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def read_activity(data_dir: str = "data") -> list:
    path = _activity_path(data_dir)
    if not os.path.exists(path):
        return []
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue  # a torn trailing line must not kill the dashboard
    return entries


def current_streak(data_dir: str = "data", today: str | None = None) -> int:
    """Consecutive days with activity ending today (or yesterday — a streak
    survives until the day is actually missed)."""
    dates = sorted({e.get("date") for e in read_activity(data_dir)
                    if e.get("date")}, reverse=True)
    if not dates:
        return 0
    import datetime
    day = datetime.date.fromisoformat(today or time.strftime("%Y-%m-%d"))
    day_set = set(dates)
    # A streak stays alive until today passes with nothing logged.
    if day.isoformat() not in day_set:
        day -= datetime.timedelta(days=1)
    streak = 0
    while day.isoformat() in day_set:
        streak += 1
        day -= datetime.timedelta(days=1)
    return streak


def _activity_path(data_dir: str) -> str:
    return os.path.join(data_dir, "personal", "activity.jsonl")
