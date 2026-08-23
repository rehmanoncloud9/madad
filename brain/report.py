"""Weekly progress report (F-report): one markdown page answering
"how did my studying go this week?"

Pulls only from existing stores — the activity log (streaks, session
counts), BKT knowledge states (mastery deltas over each topic's own recent
trajectory), and the quizzes file (upcoming assessments). No new state, no
LLM: the report is deterministic and free to regenerate.
"""

from __future__ import annotations

import os
import time
from collections import Counter


class ReportError(Exception):
    pass


def weekly_report(course: str = "", data_dir: str = "data",
                  today: str | None = None) -> str:
    from .bkt import knowledge_state
    from .study import StudyError, topic_trends, upcoming_assessments
    from .util import current_streak, read_activity

    entries = read_activity(data_dir)
    day = today or time.strftime("%Y-%m-%d")
    last7 = _last_n_days(day, 7)
    week = [e for e in entries if e.get("date") in last7]
    by_kind = Counter(e.get("kind", "?") for e in week)

    lines = [f"# Study report — week of {min(last7)} … {day}", ""]

    streak = current_streak(data_dir=data_dir, today=day)
    lines += ["## At a glance", "",
              f"- Study streak: **{streak}** day(s)",
              f"- Sessions this week: **{len(week)}** "
              f"({', '.join(f'{k}×{v}' for k, v in sorted(by_kind.items())) or 'none'})",
              ""]

    # Daily rhythm: sessions per day across the window.
    per_day = Counter(e.get("date") for e in week)
    lines += ["## Activity", ""]
    for d in last7:
        n = per_day.get(d, 0)
        bar = "#" * min(n, 30)
        lines.append(f"- {d}: {n} {bar}")
    lines.append("")

    # Mastery movement: delta across each topic's own trajectory.
    try:
        rows = topic_trends(course, data_dir) if course else []
    except Exception:  # noqa: BLE001 - reports degrade, never crash
        rows = []
    if rows:
        lines += [f"## Mastery — {course}" + ("" if course else ""), ""]
        rising = [r for r in rows if r["delta"] > 0.01]
        falling = [r for r in rows if r["delta"] < -0.01]
        if rising:
            lines.append("**Improving:** " +
                         ", ".join(f"{r['topic']} ({r['delta']:+.2f})"
                                   for r in rising))
        if falling:
            lines.append("**Needs attention:** " +
                         ", ".join(f"{r['topic']} ({r['delta']:+.2f})"
                                   for r in falling))
        flat = len(rows) - len(rising) - len(falling)
        if flat:
            lines.append(f"*{flat} topic(s) holding steady.*")
        lines.append("")

    if course:
        try:
            up = upcoming_assessments(course, data_dir, within_days=14)
        except StudyError:
            up = []
        if up:
            lines += ["## On the horizon", ""]
            for a in up:
                lines.append(f"- **{a['title']}** on {a['date']} "
                             f"— {a['days_left']} day(s) away")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_report(markdown: str, path: str) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(markdown)
    return path


def _last_n_days(today_iso: str, n: int) -> list[str]:
    import datetime

    try:
        end = datetime.date.fromisoformat(today_iso)
    except ValueError as e:
        raise ReportError(f"bad date {today_iso!r}") from e
    out = []
    for i in range(n - 1, -1, -1):
        out.append((end - datetime.timedelta(days=i)).isoformat())
    return out
