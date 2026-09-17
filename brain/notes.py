"""Personal notes & highlights (F-notes): attach your own words to chunks.

A lightweight JSONL store under data/personal/ — course data stays portable,
personal data never leaves the machine (the project's standing privacy
split). Notes are searchable by substring and filterable by tag/course, so
"what did I write about indexing?" is one command. The Engine is never
involved.
"""

from __future__ import annotations

import hashlib
import json
import os
import time


class NoteError(Exception):
    pass


def _store_path(data_dir: str) -> str:
    return os.path.join(data_dir, "personal", "notes.jsonl")


def _note_id(course: str, text: str) -> str:
    digest = hashlib.sha1(
        f"{course}\x00{text}\x00{time.time_ns()}".encode("utf-8")).hexdigest()
    return digest[:12]


def add_note(text: str, course: str = "", chunk_id: str = "",
             quote: str = "", tags: list | None = None,
             data_dir: str = "data") -> dict:
    if not text.strip():
        raise NoteError("note text is empty")
    note = {
        "id": _note_id(course, text),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "course": course,
        "chunk_id": chunk_id,
        "quote": quote.strip(),
        "text": text.strip(),
        "tags": sorted({t.strip() for t in (tags or []) if t.strip()}),
    }
    path = _store_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(note, ensure_ascii=False) + "\n")
    return note


def list_notes(course: str = "", tag: str = "",
               data_dir: str = "data") -> list:
    out = []
    for note in _read_all(data_dir):
        if course and note.get("course") != course:
            continue
        if tag and tag not in note.get("tags", []):
            continue
        out.append(note)
    return out


def search_notes(query: str, course: str = "",
                 data_dir: str = "data") -> list:
    needle = query.lower().strip()
    if not needle:
        return []
    hits = []
    for note in list_notes(course=course, data_dir=data_dir):
        haystack = (note.get("text", "") + "\n" +
                    note.get("quote", "")).lower()
        if needle in haystack:
            hits.append(note)
    return hits


def delete_note(note_id: str, data_dir: str = "data") -> bool:
    path = _store_path(data_dir)
    if not os.path.exists(path):
        return False
    remaining = [n for n in _read_all(data_dir) if n.get("id") != note_id]
    removed = len(remaining) < len(_read_all(data_dir))
    if removed:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for note in remaining:
                f.write(json.dumps(note, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    return removed


def _read_all(data_dir: str) -> list:
    path = _store_path(data_dir)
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
                continue  # torn trailing line must not kill the store
    return out
