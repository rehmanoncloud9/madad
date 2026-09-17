"""Keyphrase extraction, KeyBERT-style (F-keys).

After Grootendorst's KeyBERT (2020): candidate phrases are ranked not by
frequency alone but by embedding similarity to the document they describe,
then diversified with Maximal Marginal Relevance (Carbonell & Goldstein,
SIGIR 1998) so the top-10 isn't ten paraphrases of the same idea.

Pipeline (all offline, existing embedder):
 1. Candidate 1–2-grams from the chunk texts (frequency-pruned).
 2. One batched embed() call over unique candidates.
 3. Score = cosine(candidate, centroid of the texts' embeddings).
 4. MMR selection (λ=0.7) trades relevance against redundancy.
"""

from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}")

MAX_CANDIDATES = 150


class KeywordsError(Exception):
    pass


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else v


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def extract_candidates(texts: list, max_ngram: int = 2,
                       cap: int = MAX_CANDIDATES) -> list[str]:
    """Frequency-ranked candidate 1–2 grams across all texts."""
    counts: dict[str, int] = {}
    for text in texts:
        words = _TOKEN.findall((text or "").lower())
        for i, w in enumerate(words):
            counts[w] = counts.get(w, 0) + 1
            if max_ngram >= 2 and i + 1 < len(words):
                bigram = f"{w} {words[i + 1]}"
                counts[bigram] = counts.get(bigram, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [c for c, _ in ranked[:cap]]


def mmr_select(scored: list[tuple[str, float]], vectors: dict[str, list],
               lam: float, top_n: int) -> list[tuple[str, float]]:
    """MMR over pre-scored candidates with their vectors."""
    picked: list[str] = []
    out: list[tuple[str, float]] = []
    remaining = list(scored)
    while remaining and len(out) < top_n:
        best_i, best_mmr = 0, -1e9
        for i, (phrase, rel) in enumerate(remaining):
            redundancy = 0.0
            for p in picked:
                sim = _cosine(vectors[phrase], vectors[p])
                if sim > redundancy:
                    redundancy = sim
            mmr = lam * rel - (1.0 - lam) * redundancy
            if mmr > best_mmr:
                best_i, best_mmr = i, mmr
        phrase, rel = remaining.pop(best_i)
        picked.append(phrase)
        out.append((phrase, rel))
    return out


def keyphrases(texts: list, embedder=None, top_n: int = 10,
               lam: float = 0.7) -> list[tuple[str, float]]:
    """Top diversified keyphrases for a body of text. Raises KeywordsError
    without an embedder — this feature is meaningless without embeddings."""
    if embedder is None:
        raise KeywordsError(
            "keyphrases need an embedder (the Engine never embeds)")
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return []

    import numpy as np

    candidates = extract_candidates(texts)
    if not candidates:
        return []
    cand_vecs = embedder.embed(candidates)
    doc_vecs = embedder.embed(texts[:64])  # centroid sample keeps cost flat
    centroid = np.asarray(doc_vecs, dtype="float32").mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) or 1.0)

    scored: list[tuple[str, float]] = []
    vectors: dict[str, list] = {}
    for i, phrase in enumerate(candidates):
        vec = np.asarray(cand_vecs[i], dtype="float32")
        norm = float(np.linalg.norm(vec))
        unit = (vec / norm).tolist() if norm else [0.0] * len(vec)
        vectors[phrase] = unit
        scored.append((phrase, float(_cosine(unit, centroid.tolist()))))
    scored.sort(key=lambda sr: -sr[1])
    return mmr_select(scored, vectors, lam, top_n)


def format_keyphrases(title: str, phrases: list) -> str:
    lines = [f"Keyphrases — {title}", ""]
    if not phrases:
        lines.append("(no candidates found)")
    for phrase, score in phrases:
        bar = "#" * max(1, int(round(score * 30)))
        lines.append(f"  {phrase:<28} {score:.3f} {bar}")
    return "\n".join(lines)
