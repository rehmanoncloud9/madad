"""From-scratch text cleaning (graded pipeline work — no NLP libraries here).

Normalizes parser output into searchable text: fixes hyphenated line breaks,
strips control characters and bullet artifacts, collapses whitespace.
"""

from __future__ import annotations

import re
from collections import Counter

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


# Publishers' legal notices: they repeat on every page of a textbook, and a
# search for "content" or "learning" would otherwise find nothing else.
_LEGAL = re.compile(
    r"(?:[^.\n]*\ball rights reserved\b\.?|"
    r"[^.\n]*may not be copied, scanned,? or duplicated[^.]*\.|"
    r"due to electronic rights,[^.]*\.|"
    r"editorial review has deemed[^.]*\.|"
    r"[^.\n]*reserves the right to remove additional content[^.]*\.|"
    r"[^.\n]*no part of this (?:publication|book) may be reproduced[^.]*\.)", re.I)
_PAGE_NO = re.compile(r"^(?:page|p\.?|slide)?\s*\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$", re.I)
_DIGITS = re.compile(r"\d+")


# PDF fonts store "fi" as one glyph; left alone, "finite" is searched as "nite".
_LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
                            "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st", "\u00ad": ""})


def strip_legal(text: str) -> str:
    text = text.translate(_LIGATURES)
    return _MULTI_SPACE.sub(" ", _LEGAL.sub(" ", text)).strip()


def _edge(line: str) -> str:
    """A running header with its page number removed, so every page matches."""
    return _DIGITS.sub("#", line.strip().lower())


def strip_running_lines(pages: list, edge: int = 2, share: float = 0.04) -> list:
    """Remove headers and footers: lines that open or close many pages of one
    file. `pages` is a list of texts in page order; returns the same length."""
    split = [t.split("\n") for t in pages]
    seen: Counter = Counter()
    for lines in split:
        seen.update({_edge(x) for x in lines[:edge] + lines[-edge:] if len(x) < 140})
    many = max(6, share * len(pages)) if len(pages) >= 30 else max(4, 0.3 * len(pages))
    running = {x for x, n in seen.items() if n >= many and x}
    out = []
    for lines in split:
        last = len(lines) - edge
        out.append("\n".join(
            x for i, x in enumerate(lines)
            if not ((i < edge or i >= last)
                    and (_edge(x) in running or _PAGE_NO.match(x.strip())))).strip())
    return out
