"""From-scratch chunking (graded pipeline work).

Strategy is an open PRD question (fixed ~300 tokens vs. slide/heading
boundaries) to be resolved against the evaluation set — so the chunker is
swappable behind one function signature. Initial strategy (recorded decision):
respect page/slide boundaries, and split oversized units into ~300-word pieces
at sentence boundaries. Tokens are whitespace words; no overlap in v1.

Chunk IDs are deterministic over (course, source file, provenance, sequence,
text) so unchanged content keeps its ID across re-ingestions — this keeps the
standing evaluation dataset's expected-chunk references stable (contract A.3).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

DEFAULT_MAX_TOKENS = 300
MIN_CHUNK_TOKENS = 5  # drop fragments too small to be searchable

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class ChunkPiece:
    """A chunk of cleaned text plus its provenance, before interface fields are attached."""
    page_or_slide: str
    text: str
    ocr_confidence: Optional[float] = None


def make_chunk_id(course_id: str, source_file: str, page_or_slide: str,
                  seq: int, text: str) -> str:
    key = f"{course_id}|{source_file}|{page_or_slide}|{seq}|{text}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _split_long(text: str, max_tokens: int) -> list:
    """Greedily pack sentences into ≤max_tokens pieces; hard-split any single
    sentence longer than the window."""
    pieces, current, current_len = [], [], 0
    for sentence in _SENTENCE_END.split(text):
        words = sentence.split()
        if not words:
            continue
        if len(words) > max_tokens:
            if current:
                pieces.append(" ".join(current))
                current, current_len = [], 0
            for i in range(0, len(words), max_tokens):
                pieces.append(" ".join(words[i:i + max_tokens]))
            continue
        if current_len + len(words) > max_tokens and current:
            pieces.append(" ".join(current))
            current, current_len = [], 0
        current.append(" ".join(words))
        current_len += len(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_units(units: list, max_tokens: int = DEFAULT_MAX_TOKENS) -> list:
    """Default chunker: one ParsedUnit (page/slide) → one or more ChunkPieces.

    `units` is a list of objects with .page_or_slide, .text, .ocr_confidence
    (cleaned upstream). Empty units are dropped here; callers report them.
    """
    pieces = []
    for unit in units:
        text = unit.text.strip()
        if not text:
            continue
        if len(text.split()) <= max_tokens:
            parts = [text]
        else:
            parts = _split_long(text, max_tokens)
        for part in parts:
            if len(part.split()) < MIN_CHUNK_TOKENS:
                continue
            pieces.append(ChunkPiece(page_or_slide=unit.page_or_slide, text=part,
                                     ocr_confidence=unit.ocr_confidence))
    return pieces
