"""From-scratch text cleaning (graded pipeline work — no NLP libraries here).

Normalizes parser output into searchable text: fixes hyphenated line breaks,
strips control characters and bullet artifacts, collapses whitespace.
"""

from __future__ import annotations

import re

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_BULLET = re.compile(r"^[\s]*[•▪◦●‣·*\-–—]+[\s]+", re.MULTILINE)
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{2,}")


def clean_text(text: str) -> str:
    text = _CONTROL.sub(" ", text)
    # "data-\nbase" → "database": undo PDF line-break hyphenation
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _BULLET.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NEWLINE.sub("\n", text)
    return text.strip()
