"""OCR post-correction (DESIGN_V2 F15): BK-tree over the course vocabulary.

Burkhard & Keller, "Some approaches to best-match file searching", CACM 1973:
a metric tree over Levenshtein distance. Insert walks the child edge labeled
with the distance to the node's word; search prunes every child outside
[d - n, d + n] by the triangle inequality — sublinear dictionary scans for
spell-class errors, which is exactly what OCR noise is.

Correction policy (conservative by design):
- Only tokens that are MISSING from the vocabulary are candidates.
- A token shorter than 4 characters is never corrected (too ambiguous).
- Corrections need a unique nearest neighbor within `max_dist`; ties refuse.
- Numbers and mixed alphanumerics pass through untouched.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)  # letter/digit runs


def levenshtein(a: str, b: str, cap: int | None = None) -> int:
    """Two-row DP with optional early-exit cap."""
    if a == b:
        return 0
    if cap is not None and abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(v)
            if v < row_min:
                row_min = v
        if cap is not None and row_min > cap:
            return cap + 1
        prev = cur
    return prev[-1]


class _Node:
    __slots__ = ("word", "children")

    def __init__(self, word: str):
        self.word = word
        self.children: dict[int, "_Node"] = {}


class BKTree:
    """From-scratch Burkhard-Keller tree over any integer-valued metric."""

    def __init__(self, dist=levenshtein):
        self._dist = dist
        self._root: _Node | None = None
        self.size = 0

    def add(self, word: str) -> None:
        self.size += 1
        if self._root is None:
            self._root = _Node(word)
            return
        node = self._root
        while True:
            d = self._dist(node.word, word)
            if d == 0:
                self.size -= 1  # duplicate insert
                return
            child = node.children.get(d)
            if child is None:
                node.children[d] = _Node(word)
                return
            node = child

    def query(self, word: str, max_dist: int) -> list[tuple[str, int]]:
        """All (word, distance) within max_dist — triangle-inequality pruning."""
        out: list[tuple[str, int]] = []
        if self._root is None:
            return out
        stack = [self._root]
        while stack:
            node = stack.pop()
            d = self._dist(node.word, word)
            if d <= max_dist:
                out.append((node.word, d))
            lo, hi = d - max_dist, d + max_dist
            for edge, child in node.children.items():
                if lo <= edge <= hi:
                    stack.append(child)
        out.sort(key=lambda wd: (wd[1], wd[0]))
        return out

    def correct(self, word: str, max_dist: int = 2) -> str | None:
        """Unique nearest neighbor within max_dist, else None (ties refuse)."""
        hits = self.query(word, max_dist)
        exact = [w for w, d in hits if d == 0]
        if exact:
            return exact[0]
        near = [w for w, _ in hits]
        if len(near) == 1:
            return near[0]
        return None


def build_vocabulary_tree(vocab: list[str]) -> BKTree:
    tree = BKTree()
    for term in vocab:
        if term:
            tree.add(term)
    return tree


def correct_text(text: str, tree: BKTree, max_dist: int = 2,
                 min_token_len: int = 4) -> tuple[str, int]:
    """Correct alphabetic tokens against the tree; returns (text, n_fixed).

    Guard rails: tokens below min_token_len, digits, and mixed alphanumeric
    runs are never touched. Multi-token phrases are left alone — only whole
    single-token misses are corrected, so a wrong fix can never silently
    merge two concepts.
    """
    fixed = 0

    def repl(match: re.Match) -> str:
        nonlocal fixed
        token = match.group(0)
        if len(token) < min_token_len or not token.isalpha():
            return token
        corrected = tree.correct(token.lower(), max_dist)
        if corrected is None or corrected == token.lower():
            return token
        fixed += 1
        return corrected

    return _TOKEN_RE.sub(repl, text), fixed
