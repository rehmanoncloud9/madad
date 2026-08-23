"""Study sessions: conversation memory for Ask Mode and the tutor.

A session is a durable list of turns (question + answer + sources) stored as
JSONL under the personal store, so follow-ups like "and how does that differ
from BCNF?" can resolve their referents across CLI/GUI invocations. Sessions
hold NO business logic — they are memory only; retrieval still goes through
the Engine every turn.
"""

from __future__ import annotations

import json
import os
import time


class SessionError(Exception):
    pass


class StudySession:
    """Ordered Q/A memory. `max_context` turns replay into prompts."""

    def __init__(self, course: str, max_context: int = 3):
        self.course = course
        self.max_context = max_context
        self.turns: list[dict] = []

    def add(self, question: str, answer: str,
            sources: list | None = None) -> dict:
        turn = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "question": question,
            "answer": answer,
            "source_ids": [s.get("chunk_id") for s in (sources or [])],
        }
        self.turns.append(turn)
        return turn

    def prompt_history(self) -> list[dict]:
        """The last `max_context` turns, oldest first — the replay block."""
        return self.turns[-self.max_context:]

    def __len__(self) -> int:
        return len(self.turns)


def save_session(session: StudySession, data_dir: str = "data",
                 session_id: str = "last") -> str:
    path = _session_path(data_dir, session.course, session_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"course": session.course,
                   "turns": session.turns}, f, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def load_session(course: str, data_dir: str = "data",
                 session_id: str = "last") -> StudySession:
    path = _session_path(data_dir, course, session_id)
    if not os.path.exists(path):
        return StudySession(course)  # fresh session — nothing to resume
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except ValueError as e:
        raise SessionError(f"{path}: corrupt session file: {e}") from e
    session = StudySession(doc.get("course", course))
    session.turns = list(doc.get("turns", []))
    return session


def clear_session(course: str, data_dir: str = "data",
                  session_id: str = "last") -> bool:
    path = _session_path(data_dir, course, session_id)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


def _session_path(data_dir: str, course: str, session_id: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_"
                   for c in f"{course}_{session_id}")
    return os.path.join(data_dir, "personal", "sessions", safe + ".json")
