"""Past-paper MCQ extraction (F-practice): turn REAL exam chunks into
practice cards.

Heuristic, line-based parser for the formats that dominate ingested quizzes
and past papers:

    1. What does 3NF remove?
    A) partial dependencies   B) transitive dependencies
    C) multivalued facts      D) none of these
    Answer: B

Also accepts `A.` / `(A)` option bullets, `Q:` stems, answers spelled
`Answer - b`, and answer keys declared once per chunk ("Answers: 1-B 2-D").
Guard rails: a stem needs >= 8 characters and an item needs >= 2 options;
anything else stays prose. `correct_index` is None when no answer key is
found — practice then falls back to self-grading.
"""

from __future__ import annotations

import re

_OPTION_START = re.compile(r"\(?\s*([A-Da-d])\s*[).\]:]\s*")
_STEM_NUMBERED = re.compile(r"^(?:Q(?:uestion)?\s*)?(\d{1,2})\s*[.)\]:]\s+(.+)$",
                            re.IGNORECASE)
_ANSWER_INLINE = re.compile(
    r"(?:answer|ans|correct\s+(?:answer|option))\s*(?:is)?\s*[:\-]?\s*\(?\s*"
    r"([A-Da-d])\s*\)?", re.IGNORECASE)
_ANSWER_KEY_ENTRY = re.compile(r"(\d{1,2})\s*[-–—.:)]?\s*\(?([A-Da-d])\)?")
_MIN_STEM_CHARS = 8


class QuizParseError(Exception):
    pass


def _split_options(line: str) -> list[tuple[str, str]]:
    """All (letter, text) option pairs on ONE line — real slides pack
    'A) x  B) y' side by side. Each option's body runs until the next
    option marker or end of line."""
    matches = list(_OPTION_START.finditer(line))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        letter = m.group(1).upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
        body = line[m.end():end].strip()
        if body:
            out.append((letter, body))
    return out


def parse_mcqs(text: str, topic: str = "", chunk_id: str = "",
               source_file: str = "") -> list[dict]:
    """Extract multiple-choice items from one chunk's text."""
    if not text or not text.strip():
        return []
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    # Pre-scan for a trailing answer KEY block ("Answers: 1-B 2-D ...").
    key_map: dict[int, int] = {}
    for ln in lines:
        low = ln.lower()
        if low.startswith(("answers", "answer key")) and ":" in ln:
            for entry in _ANSWER_KEY_ENTRY.finditer(ln.split(":", 1)[1]):
                key_map[int(entry.group(1))] = (
                    ord(entry.group(2).upper()) - ord("A"))

    cards: list[dict] = []
    stem: str | None = None
    stem_number: int | None = None
    options: dict[str, str] = {}
    order: list[str] = []
    answer_idx: int | None = None

    def flush():
        nonlocal stem, stem_number, options, order, answer_idx
        if stem and len(stem) >= _MIN_STEM_CHARS and len(order) >= 2:
            idx = answer_idx
            if idx is None and stem_number is not None:
                idx = key_map.get(stem_number)
            cards.append({
                "type": "past_paper_mcq",
                "topic": topic,
                "question": stem,
                "options": [options[l] for l in order],
                "correct_index": idx,
                "chunk_id": chunk_id,
                "source_file": source_file,
            })
        stem, stem_number = None, None
        options, order = {}, []
        answer_idx = None

    for ln in lines:
        low = ln.lower()

        # Inline answer mentions close their item ("Answer: C").
        m = _ANSWER_INLINE.search(ln)
        if m and stem and order:
            letter = m.group(1).upper()
            if letter in options:
                answer_idx = order.index(letter)
                flush()
                continue

        # Option lines — real slides pack several options on ONE line.
        pairs = _split_options(ln) if stem else []
        if pairs:
            if any(letter in options for letter, _ in pairs):
                # A repeated letter means the parser missed the new item's
                # stem (unnumbered format): close what we have.
                flush()
            for letter, body in pairs:
                if letter in options or not stem:
                    continue
                options[letter] = body
                order.append(letter)
            continue

        num = _STEM_NUMBERED.match(ln)
        if num:
            flush()  # a new numbered stem always starts a fresh item
            stem_number = int(num.group(1))
            stem = num.group(2).strip()
            continue

        if stem and not order and (ln.endswith("?") or low.startswith("q:")):
            # Continuation or Q:-style stem line before any options.
            if low.startswith("q:") and len(stem) < _MIN_STEM_CHARS:
                stem = ln[2:].strip()
                continue
            stem += " " + ln
            continue
        # Bare stem line while collecting options of an unanswered item can
        # only be noise; ignore it.
    flush()

    return cards


def parse_course_chunks(chunks: list) -> list[dict]:
    """Run the parser over doc_type quiz/past_paper chunks that carry text.
    Returns cards tagged from each chunk's own topic_tags."""
    cards: list[dict] = []
    for c in chunks:
        if c.doc_type not in ("quiz", "past_paper"):
            continue
        topic = c.topic_tags[0] if c.topic_tags else ""
        cards.extend(parse_mcqs(c.text, topic=topic, chunk_id=c.chunk_id,
                                source_file=c.source_file))
    return cards
