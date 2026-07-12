"""Quiz metadata (R10): stored assessments with marks, linked to the quiz's
question chunks so past assessments become searchable study material.

The quiz file itself is ingested like any course file (doc_type quiz or
past_paper, usually inferred from its name). This module records the
assessment metadata — type, date, marks — and resolves which chunk IDs came
from that file. Idempotent per assessment_id: re-adding replaces the entry.
"""

from __future__ import annotations

import json
import os

from .interface_files import (
    InterfaceFileError,
    read_chunk_file,
    read_json_family,
    write_json_family,
)

ASSESSMENT_TYPES = ("quiz", "midterm", "final", "past_paper", "assignment")


def _quiz_path(data_dir: str, course_id: str) -> str:
    return os.path.join(data_dir, "courses", course_id, "quizzes.json")


def read_quizzes(data_dir: str, course_id: str) -> list:
    path = _quiz_path(data_dir, course_id)
    if not os.path.exists(path):
        return []
    _, payload = read_json_family(path, "quiz")
    doc = json.loads(payload.decode("utf-8"))
    assessments = doc.get("assessments")
    if not isinstance(assessments, list):
        raise InterfaceFileError(f"{path}: payload has no 'assessments' list")
    return assessments


def add_quiz(data_dir: str, course_id: str, source_file: str, quiz_type: str,
             date: str, marks_obtained: float, marks_total: float,
             assessment_id: str | None = None) -> dict:
    """Record one assessment; returns the stored entry."""
    if quiz_type not in ASSESSMENT_TYPES:
        raise InterfaceFileError(
            f"type must be one of {', '.join(ASSESSMENT_TYPES)}, got {quiz_type!r}")
    if marks_total <= 0 or marks_obtained < 0 or marks_obtained > marks_total:
        raise InterfaceFileError(
            f"marks {marks_obtained}/{marks_total} are not sensible")

    chunk_path = os.path.join(data_dir, "courses", course_id, "chunks.jsonl")
    chunks = read_chunk_file(chunk_path)
    question_ids = [c.chunk_id for c in chunks if c.source_file == source_file]
    if not question_ids:
        known = sorted({c.source_file for c in chunks
                        if c.doc_type in ("quiz", "past_paper")})
        raise InterfaceFileError(
            f"no chunks came from {source_file!r} in course {course_id} — "
            f"ingested quiz/past-paper files: {', '.join(known) or 'none'}")

    entry = {
        "assessment_id": assessment_id or f"{course_id}:{source_file}",
        "course_id": course_id,
        "type": quiz_type,
        "date": date,
        "marks_obtained": marks_obtained,
        "marks_total": marks_total,
        "source_file": source_file,
        "question_chunk_ids": question_ids,
        # Filled by weakness tracking (P1) once the classifier tags questions.
        "topic_scores": {},
    }

    _replace_entry(data_dir, course_id, entry)
    return entry


def register_assessment(data_dir: str, course_id: str, title: str,
                        quiz_type: str, date: str) -> dict:
    """Register an upcoming assessment (contract A.6: marks_obtained null).
    Recording real marks later with add_quiz replaces it (same id)."""
    if quiz_type not in ASSESSMENT_TYPES:
        raise InterfaceFileError(
            f"type must be one of {', '.join(ASSESSMENT_TYPES)}, got {quiz_type!r}")
    entry = {
        "assessment_id": f"{course_id}:{title}",
        "title": title,
        "course_id": course_id,
        "type": quiz_type,
        "date": date,
        "marks_obtained": None,
        "marks_total": 0,
        "source_file": "",
        "question_chunk_ids": [],
        "topic_scores": {},
    }
    _replace_entry(data_dir, course_id, entry)
    return entry


def _replace_entry(data_dir: str, course_id: str, entry: dict) -> None:
    assessments = read_quizzes(data_dir, course_id)
    assessments = [a for a in assessments
                   if a.get("assessment_id") != entry["assessment_id"]]
    assessments.append(entry)
    assessments.sort(key=lambda a: (a.get("date", ""), a.get("assessment_id", "")))

    payload = json.dumps({"assessments": assessments}, ensure_ascii=False,
                         indent=1).encode("utf-8")
    write_json_family(_quiz_path(data_dir, course_id), payload, "quiz")
