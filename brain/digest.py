"""Topic digest: an extractive summary of everything a course says about
one topic — TextRank sentence selection (the tutor's extractive floor)
over exactly the chunks tagged with that topic.

Zero LLM involvement; deterministic given the same index. This is the
"give me the topic in six sentences before the exam" command.
"""

from __future__ import annotations

import os

from .interface_files import InterfaceFileError, read_chunk_file


class DigestError(Exception):
    pass


def topic_chunks(course: str, topic: str, data_dir: str = "data") -> list:
    """All chunks whose topic_tags include `topic`, in index order."""
    path = os.path.join(data_dir, "courses", course, "chunks.jsonl")
    if not os.path.exists(path):
        raise DigestError(
            f"no chunk file for '{course}' at {path} — ingest first")
    try:
        chunks = read_chunk_file(path)
    except InterfaceFileError as e:
        raise DigestError(str(e)) from e
    return [c for c in chunks if any(t == topic for t in c.topic_tags)]


def topic_digest(course: str, topic: str, sentences: int = 6,
                 data_dir: str = "data",
                 _textrank=None) -> dict:
    """Returns {"topic", "sentences": [str], "chunk_count", "reading_minutes"}."""
    if _textrank is None:
        from .tutor import textrank_sentences as _textrank
    chunks = topic_chunks(course, topic, data_dir)
    if not chunks:
        raise DigestError(
            f"no chunks tagged '{topic}' in {course} — tag the course first "
            "(brain tag) or check the spelling against brain topics")
    picked = _textrank(chunks, n_sentences=sentences, reorder=True)
    # tutor's TextRank returns Sentence objects; keep the plain text so the
    # digest stays a pure-data report.
    sentences_out = [getattr(s, "text", str(s)) for s in picked]
    words = sum(len(c.text.split()) for c in chunks)
    from .util import reading_minutes
    return {
        "course": course,
        "topic": topic,
        "sentences": sentences_out,
        "chunk_count": len(chunks),
        "reading_minutes": reading_minutes(" ".join(["word"] * words)),
    }


def format_digest(report: dict) -> str:
    lines = [
        f"Topic digest — {report['course']}/{report['topic']} "
        f"({report['chunk_count']} chunk(s), "
        f"~{report['reading_minutes']} min of source material)",
        "",
    ]
    for i, s in enumerate(report["sentences"], start=1):
        lines.append(f"{i}. {s}")
    return "\n".join(lines)
