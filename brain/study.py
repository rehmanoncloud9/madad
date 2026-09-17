"""Study extras (F-study): the small high-value helpers around a course.

- Reading list: a FIFO queue of chunks to revisit ("save for later").
- Citations: an essay-ready reference line for any chunk.
- Upcoming: assessment countdown.
- Trends: ASCII mastery sparklines from BKT trajectories.
- Glossary: definition mining exported as a clean markdown glossary.
- Summary: a one-page course dashboard in markdown.

All read-only over course data except the reading list, which lives in the
personal store like every other private artifact.
"""

from __future__ import annotations

import json
import os
import re
import time


class StudyError(Exception):
    pass


# ---------------------------------------------------------------------------
# Reading list (personal FIFO queue)
# ---------------------------------------------------------------------------

def _readlist_path(data_dir: str) -> str:
    return os.path.join(data_dir, "personal", "readlist.jsonl")


def add_to_readlist(course: str, chunk_id: str, note: str = "",
                    data_dir: str = "data") -> dict:
    if not chunk_id.strip():
        raise StudyError("chunk_id is required")
    entry = {"course": course,
             "chunk_id": chunk_id.strip(),
             "note": note.strip(),
             "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = _readlist_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def list_readlist(course: str = "", data_dir: str = "data") -> list:
    out = []
    for entry in _read_jsonl(_readlist_path(data_dir)):
        if course and entry.get("course") != course:
            continue
        out.append(entry)
    return out


def pop_readlist(data_dir: str = "data", n: int = 1) -> list:
    """Remove and return the n oldest queued items."""
    path = _readlist_path(data_dir)
    entries = _read_jsonl(path)
    taken, kept = entries[:max(0, n)], entries[max(0, n):]
    if taken:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for e in kept:
                f.write(json.dumps(e) + "\n")
        os.replace(tmp, path)
    return taken


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------

_DOC_TYPE_NOUNS = {"lecture": "lecture slides", "notes": "course notes",
                   "past_paper": "past paper", "quiz": "quiz",
                   "handout_image": "handout"}


def format_citation(chunk) -> str:
    """An essay-ready inline-reference line for one chunk. No author is
    implied — this is YOUR course material, cited as teaching material."""
    noun = _DOC_TYPE_NOUNS.get(chunk.doc_type, chunk.doc_type)
    year_m = re.search(r"(20\d{2})", chunk.source_file or "")
    year = year_m.group(1) if year_m else time.strftime("%Y")
    return (f"{chunk.course_id} ({year}). {noun}, {chunk.page_or_slide}, "
            f"{chunk.source_file}.")


# ---------------------------------------------------------------------------
# Upcoming assessments
# ---------------------------------------------------------------------------

def upcoming_assessments(course: str, data_dir: str = "data",
                         within_days: int | None = None) -> list[dict]:
    from .interface_files import InterfaceFileError
    from .quizzes import read_quizzes

    try:
        entries = read_quizzes(data_dir, course)
    except InterfaceFileError as e:
        raise StudyError(str(e)) from None
    today = time.strftime("%Y-%m-%d")
    out = []
    for a in entries:
        if a.get("marks_obtained") is not None:
            continue  # already taken
        days_left = _days_between(today, a.get("date", ""))
        if days_left is None:
            continue
        if within_days is not None and days_left > within_days:
            continue
        out.append({"assessment_id": a.get("assessment_id", ""),
                    "title": a.get("title") or a.get("type", ""),
                    "date": a.get("date", ""), "days_left": days_left})
    out.sort(key=lambda x: x["days_left"])
    return out


# ---------------------------------------------------------------------------
# Mastery trends (ASCII sparklines over BKT trajectories)
# ---------------------------------------------------------------------------

_BLOCKS = "▁▂▃▄▅▆▇█"


def mastery_sparkline(values: list) -> str:
    """Render [0..1] values as an 8-level block sparkline. A constant series
    renders as a mid block rather than crashing on zero range."""
    if not values:
        return ""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return _BLOCKS[3] * len(values)
    span = hi - lo
    out = []
    for v in values:
        idx = int(round((v - lo) / span * (len(_BLOCKS) - 1)))
        out.append(_BLOCKS[idx])
    return "".join(out)


def topic_trends(course: str, data_dir: str = "data") -> list[dict]:
    from .bkt import knowledge_state

    state = knowledge_state(course, data_dir)
    rows = []
    for topic, s in sorted(state.items()):
        traj = s.get("trajectory", [])
        delta = (traj[-1] - traj[0]) if len(traj) >= 2 else 0.0
        rows.append({"topic": topic,
                     "sparkline": mastery_sparkline(traj),
                     "delta": round(delta, 3),
                     "p_known": s["p_known"]})
    rows.sort(key=lambda r: -r["delta"])
    return rows


# ---------------------------------------------------------------------------
# Glossary (definition mining → markdown)
# ---------------------------------------------------------------------------

def glossary_entries(course: str, data_dir: str = "data",
                     max_entries: int = 40) -> list[tuple[str, str]]:
    """Mine 'X is/are Y' definitions across lecture chunks; returns
    (term_question, answer) pairs suitable for a glossary sheet."""
    chunks = _load_chunks(course, data_dir)
    if not chunks:
        return []
    from .flashcards import make_definition_cards

    seen: set[str] = set()
    entries: list[tuple[str, str]] = []
    for c in chunks:
        topic = c.topic_tags[0] if c.topic_tags else ""
        for card in make_definition_cards(c, topic):
            key = card["question"].lower()
            if key in seen:
                continue
            seen.add(key)
            entries.append((card["question"], card["answer"]))
            if len(entries) >= max_entries:
                return entries
    return entries


def glossary_markdown(course: str, data_dir: str = "data") -> str:
    entries = glossary_entries(course, data_dir)
    lines = [f"# Glossary — {course}", ""]
    if not entries:
        lines.append("*No definitions mined yet — ingest and tag the "
                     "course first.*")
    for question, answer in entries:
        lines.append(f"- **{question.rstrip('?').strip()}** — {answer}")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# One-page course summary
# ---------------------------------------------------------------------------

def course_summary_markdown(course: str, data_dir: str = "data") -> str:
    from .interface_files import InterfaceFileError, read_registry
    from .util import current_streak, reading_minutes

    lines = [f"# {course} — study dashboard", ""]
    try:
        registry = read_registry(os.path.join(data_dir, "registry.json"))
        entry = registry.get(course)
        if entry:
            lines.append(f"*Semester:* {entry.get('semester', '?')} · "
                         f"*chunks:* {entry.get('chunk_count', '?')} · "
                         f"*last indexed:* {entry.get('last_indexed', '?')}")
            lines.append("")
    except InterfaceFileError:
        pass

    try:
        rows = topic_trends(course, data_dir)
    except Exception:  # noqa: BLE001 - analytics are best-effort here
        rows = []
    if rows:
        lines += ["## Mastery trend", ""]
        for r in rows:
            arrow = "↑" if r["delta"] > 0.01 else (
                "↓" if r["delta"] < -0.01 else "→")
            lines.append(f"- `{r['sparkline']}` **{r['topic']}** "
                         f"P(known)={r['p_known']:.2f} {arrow}")
        lines.append("")

    try:
        up = upcoming_assessments(course, data_dir, within_days=30)
    except StudyError:
        up = []
    if up:
        lines += ["## Next up", ""]
        for a in up[:5]:
            lines.append(f"- **{a['title']}** — {a['date']} "
                         f"({a['days_left']} day(s))")
        lines.append("")

    rl = list_readlist(course=course, data_dir=data_dir)
    lines += ["## Reading list", "",
              (f"{len(rl)} chunk(s) saved for later."
               if rl else "*empty*"), ""]
    streak = current_streak(data_dir=data_dir)
    lines.append(f"Study streak: **{streak} day(s)** · "
                 f"reading pace ≈ {reading_minutes('word ' * 220)}/220-word page")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _load_chunks(course: str, data_dir: str):
    from .interface_files import InterfaceFileError, read_chunk_file

    path = os.path.join(data_dir, "courses", course, "chunks.jsonl")
    if not os.path.exists(path):
        return []
    try:
        return read_chunk_file(path)
    except InterfaceFileError as e:
        raise StudyError(str(e)) from None


def _days_between(from_day: str, to_day: str) -> int | None:
    import datetime

    try:
        d1 = datetime.date.fromisoformat(from_day)
        d2 = datetime.date.fromisoformat(to_day)
    except ValueError:
        return None
    return (d2 - d1).days
