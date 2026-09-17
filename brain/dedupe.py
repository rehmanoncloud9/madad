"""Duplicate-content report for a course (study-material hygiene).

Scanned copies of the same slide deck, re-uploads, and OCR of the same page
all produce near-identical chunks that waste revision time. Exact-duplicate
detection here (sha256 of normalized text) is the cheap, zero-false-positive
first pass; the Engine's `mode: "duplicates"` (cosine via LSH buckets) is
the fuzzy second opinion. Nothing is deleted — this reports, the user decides.
"""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict

from .interface_files import InterfaceFileError, read_chunk_file


class DedupeError(Exception):
    pass


def _normalized_text(text: str) -> str:
    """Case/punctuation-insensitive, whitespace-collapsed fingerprint input.

    Word boundaries are preserved: normalization strips punctuation WITHIN
    each whitespace-separated word, so 'Redundancy!' and 'redundancy' match
    while the word count stays meaningful."""
    return " ".join(
        "".join(ch.lower() for ch in word if ch.isalnum())
        for word in text.split())


def find_duplicates(course: str, data_dir: str = "data") -> dict:
    """Returns {"chunks": n, "duplicate_groups": [[chunk_id, ...], ...],
    "duplicate_chunks": n, "wasted_tokens": approx}."""
    path = os.path.join(data_dir, "courses", course, "chunks.jsonl")
    if not os.path.exists(path):
        raise DedupeError(
            f"no chunk file for course '{course}' at {path} — ingest first")
    try:
        chunks = read_chunk_file(path)
    except InterfaceFileError as e:
        raise DedupeError(str(e)) from e

    by_fingerprint: dict[str, list] = defaultdict(list)
    for c in chunks:
        by_fingerprint[hashlib.sha256(
            _normalized_text(c.text).encode("utf-8")).hexdigest()].append(c)

    groups = [sorted(cs.chunk_id for cs in members)
              for members in by_fingerprint.values() if len(members) > 1]
    groups.sort()
    duplicate_chunk_count = sum(len(g) - 1 for g in groups)
    wasted_words = sum(len(_normalized_text(c.text).split())
                       for members in by_fingerprint.values()
                       if len(members) > 1 for c in members[1:])
    return {
        "chunks": len(chunks),
        "duplicate_groups": groups,
        "duplicate_chunks": duplicate_chunk_count,
        "wasted_words": wasted_words,
    }


def format_duplicates(course: str, report: dict) -> str:
    lines = [f"Duplicates in {course}: {report['duplicate_groups']} group(s), "
             f"{report['duplicate_chunks']} redundant chunk(s) "
             f"(~{report['wasted_words']} wasted words)"]
    if not report["duplicate_groups"]:
        lines.append("  clean — no exact duplicates.")
    for group in report["duplicate_groups"]:
        lines.append("  " + " = ".join(group))
    return "\n".join(lines)
