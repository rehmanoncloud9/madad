"""AI course detection (DESIGN_V2 F1): given a folder of mixed files, decide
which known course each belongs to — or that they form one or more new
courses — so a user never has to pre-declare `--course` or pre-sort files.

Three-stage cascade, cheapest first (design F1):

  1. Alias hit (no ML): a course code / id token from a course's signature
     appears in the file's text or path → assign directly, highest confidence.
  2. Signature match: score the file's sampled text against each course
     signature, blending embedding-centroid cosine with lexical (distinctive-
     term) cosine. Assign only if the best score clears a threshold AND beats
     the runner-up by a margin — margin gating refuses confident-but-ambiguous
     placements between similar courses.
  3. New course: files that match nothing are clustered (reusing the F2
     k-means) into proposed new courses, each named from its distinctive terms.

Nothing is ever assigned silently: every file lands in a matched course, a
proposed new course, or the skipped list (with a reason), and confidences are
always shown. Detection reads existing course signatures (registry) and only
needs an embedder to sample the candidate files.
"""

from __future__ import annotations

import os
import re

import numpy as np

from . import cleaning, parsers
from .discovery import (STOPWORDS, c_tf_idf_labels, choose_k, kmeans, tokenize)
from .interface_files import (
    read_chunk_file,
    read_embedding_file,
    read_registry,
    update_registry,
)

# Blend and gates (design F1). Tunable, kept conservative so the system asks
# rather than guesses.
EMBED_WEIGHT = 0.6           # alpha: embedding vs. lexical in the blended score
MATCH_THRESHOLD = 0.35       # best score must clear this to be a match
MARGIN = 0.08                # …and beat the runner-up by this
SIGNATURE_TOP_TERMS = 40     # distinctive terms kept per course signature
SAMPLE_CHARS = 4000          # candidate text sampled per file for detection
_CODE_RE = re.compile(r"^[a-z]{2,4}\d{2,4}$")   # course-code token, e.g. cs220
# PDF text extraction emits font/glyph pseudo-tokens (Wingdings, math glyphs,
# style names) that match the code pattern but never name a course.
_ALIAS_ARTIFACT_PREFIXES = ("uni", "alt", "bold", "ital", "sin", "cos", "tan",
                            "log", "ln", "min", "max", "sec", "of", "hs", "is")


class DetectionError(Exception):
    pass


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------

def _course_dir(data_dir: str, registry_entry: dict) -> str:
    return os.path.dirname(os.path.join(data_dir,
                                        registry_entry["index_paths"]["chunks"]))


def build_signature(course: str, data_dir: str = "data") -> dict:
    """Compute a course's detection fingerprint from its index files:
    normalized embedding centroid, distinctive term weights, and aliases.
    """
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        known = ", ".join(sorted(registry)) or "none"
        raise DetectionError(f"course '{course}' not in registry (known: {known})")
    entry = registry[course]
    paths = {name: os.path.join(data_dir, p)
             for name, p in entry["index_paths"].items()}
    chunks = read_chunk_file(paths["chunks"])
    embeddings = read_embedding_file(paths["embeddings"])
    if len(chunks) != embeddings.shape[0]:
        raise DetectionError(f"course '{course}': chunk/embedding count mismatch "
                             f"— re-ingest")

    centroid = embeddings.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0:
        centroid = centroid / norm

    # Distinctive terms: a single-cluster c-TF-IDF over the whole course gives
    # frequency weighting; here we want the terms that carry the course's
    # identity, so weight by corpus frequency and keep the top ones.
    term_freq: dict = {}
    for c in chunks:
        for tok in tokenize(c.text):
            term_freq[tok] = term_freq.get(tok, 0) + 1
    top = sorted(term_freq.items(), key=lambda kv: -kv[1])[:SIGNATURE_TOP_TERMS]
    total = sum(w for _, w in top) or 1
    top_terms = {t: round(w / total, 6) for t, w in top}

    # Aliases: the course id itself plus mined course-code tokens that recur.
    # Cross-course-shared codes (glyph artifacts, citation years) are pruned
    # later by build_all_signatures; a lone build keeps them as candidates.
    aliases = {course.lower()}
    for tok, freq in term_freq.items():
        if (_CODE_RE.match(tok) and freq >= 3
                and not tok.startswith(_ALIAS_ARTIFACT_PREFIXES)):
            aliases.add(tok)

    from datetime import datetime, timezone
    return {
        "embedding_centroid": [round(float(x), 6) for x in centroid],
        "embedding_dimension": int(embeddings.shape[1]),
        "top_terms": top_terms,
        "aliases": sorted(aliases),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def build_all_signatures(data_dir: str = "data",
                         courses: list | None = None) -> list:
    """Build and persist signatures for the given courses (all if None)."""
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    targets = courses or sorted(registry)
    signatures = {}
    for course in targets:
        if course not in registry:
            raise DetectionError(f"course '{course}' not in registry")
        signatures[course] = build_signature(course, data_dir)

    # A real course code is unique to one course; a token claimed as an alias
    # by several courses (shared glyph artifact, citation year, common code
    # like log10) is not identifying — prune it, but always keep the course id.
    alias_owners: dict = {}
    for course, sig in signatures.items():
        for alias in sig["aliases"]:
            alias_owners.setdefault(alias, set()).add(course)
    built = []
    for course in targets:
        sig = signatures[course]
        sig["aliases"] = sorted(
            a for a in sig["aliases"]
            if a == course.lower() or len(alias_owners[a]) == 1)
        entry = dict(registry[course])
        entry["signature"] = sig
        update_registry(os.path.join(data_dir, "registry.json"), course, entry)
        built.append({"course": course, "terms": len(sig["top_terms"]),
                      "aliases": sig["aliases"],
                      "dimension": sig["embedding_dimension"]})
    return built


def load_signatures(data_dir: str = "data") -> dict:
    """{course_id: signature} for every course that has one persisted."""
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    return {course: entry["signature"]
            for course, entry in registry.items() if entry.get("signature")}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _lexical_cosine(candidate_counts: dict, top_terms: dict) -> float:
    """Cosine between the candidate's term counts and a course's term weights,
    over the course's signature vocabulary (how much the file 'talks like'
    this course).
    """
    if not candidate_counts or not top_terms:
        return 0.0
    dot = sum(candidate_counts.get(t, 0) * w for t, w in top_terms.items())
    cand_norm = np.sqrt(sum(v * v for v in candidate_counts.values()))
    course_norm = np.sqrt(sum(w * w for w in top_terms.values()))
    if cand_norm == 0 or course_norm == 0:
        return 0.0
    return float(dot / (cand_norm * course_norm))


def _embedding_cosine(sample_embedding: np.ndarray, signature: dict) -> float:
    centroid = np.asarray(signature["embedding_centroid"], dtype=np.float64)
    if sample_embedding.shape[0] != centroid.shape[0]:
        return 0.0  # different embedding model → lexical only (dimension gate)
    v = sample_embedding.astype(np.float64)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return float(v @ centroid)


def score_file(sample: dict, signatures: dict) -> list:
    """Score one sampled file against every signature, best first. Each row:
    {course, score, embed, lexical, alias}.
    """
    scored = []
    for course, sig in signatures.items():
        emb = _embedding_cosine(sample["embedding"], sig)
        lex = _lexical_cosine(sample["counts"], sig["top_terms"])
        blended = EMBED_WEIGHT * emb + (1.0 - EMBED_WEIGHT) * lex
        alias = bool(sample["alias_tokens"] & set(sig.get("aliases", [])))
        scored.append({"course": course, "score": blended, "embed": emb,
                       "lexical": lex, "alias": alias})
    scored.sort(key=lambda r: (-r["score"], r["course"]))
    return scored


# ---------------------------------------------------------------------------
# Sampling candidate files
# ---------------------------------------------------------------------------

def sample_file(path: str, rel: str, embedder,
                max_chars: int = SAMPLE_CHARS) -> dict | None:
    """Parse, clean, and sample a file for detection. Returns None (caller
    records a skip) when the file has no parser or yields no text.
    """
    if not parsers.supported(path):
        return None
    try:
        units = parsers.parse_file(path)
    except parsers.ParseFailure:
        return None
    text = cleaning.clean_text(" ".join(u.text for u in units))[:max_chars]
    if not text.strip():
        return None
    counts: dict = {}
    for tok in tokenize(text):
        counts[tok] = counts.get(tok, 0) + 1
    # Alias tokens also look at the path (folder names often name the course).
    alias_tokens = set(counts)
    for part in re.split(r"[\\/ _.-]+", rel.lower()):
        if part and part not in STOPWORDS:
            alias_tokens.add(part)
    embedding = embedder.embed([text])[0]
    return {"rel": rel, "text": text, "counts": counts,
            "alias_tokens": alias_tokens,
            "embedding": np.asarray(embedding, dtype=np.float64)}


# ---------------------------------------------------------------------------
# Semester inference (light heuristic)
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(20[12]\d)\b")
_SEASONS = ("spring", "summer", "fall", "autumn", "winter")


def infer_semester(samples: list) -> str:
    """Most common year across file paths and sampled text, with a season
    word when one dominates; 'unknown' when there's no signal.
    """
    years: dict = {}
    seasons: dict = {}
    for s in samples:
        hay = (s["rel"] + " " + s["text"][:400]).lower()
        for y in _YEAR_RE.findall(hay):
            years[y] = years.get(y, 0) + 1
        for season in _SEASONS:
            if season in hay:
                seasons[season] = seasons.get(season, 0) + 1
    if not years:
        return "unknown"
    year = max(years, key=years.get)
    if seasons:
        season = max(seasons, key=seasons.get).capitalize()
        return f"{season} {year}"
    return year


# ---------------------------------------------------------------------------
# The cascade
# ---------------------------------------------------------------------------

def _cluster_new_courses(unmatched: list, seed: int = 0) -> list:
    """Group unmatched files into proposed new courses. Few files → one group;
    otherwise k-means (reused from F2) on their sample embeddings.
    """
    if not unmatched:
        return []
    texts = [s["text"] for s in unmatched]
    if len(unmatched) < 6:
        assign = np.zeros(len(unmatched), dtype=int)
        k = 1
    else:
        X = np.vstack([s["embedding"] for s in unmatched])
        try:
            k, assign, _ = choose_k(X, k_min=2,
                                    k_max=min(6, len(unmatched) // 3))
        except Exception:
            assign, _, _ = kmeans(X, 2, seed=seed)
            k = 2
    labels = c_tf_idf_labels(texts, assign)
    groups = []
    for cluster in sorted(set(int(a) for a in assign)):
        members = [unmatched[i] for i in range(len(unmatched))
                   if int(assign[i]) == cluster]
        name = "-".join(labels[cluster][:2]) or f"course-{cluster}"
        groups.append({"proposed_name": name, "terms": labels[cluster],
                       "files": [m["rel"] for m in members],
                       "count": len(members),
                       "semester": infer_semester(members)})
    return groups


def detect_folder(folder: str, data_dir: str = "data", embedder=None,
                  seed: int = 0) -> dict:
    """Run the three-stage cascade over a folder. Pure w.r.t. the index —
    proposes assignments, ingests nothing.
    """
    if not os.path.isdir(folder):
        raise DetectionError(f"detect folder not found: {folder}")
    if embedder is None:
        raise DetectionError("detection needs an embedder to sample files")
    signatures = load_signatures(data_dir)

    from .ingest import discover_files
    files, ignored = discover_files(folder)

    samples, skipped = [], []
    for rel in files:
        sample = sample_file(os.path.join(folder, rel), rel, embedder)
        if sample is None:
            skipped.append({"file": rel, "reason": "no parser or no text"})
        else:
            samples.append(sample)

    matched: dict = {}
    unmatched = []
    for sample in samples:
        if not signatures:
            unmatched.append(sample)
            continue
        ranked = score_file(sample, signatures)
        best = ranked[0]
        runner = ranked[1]["score"] if len(ranked) > 1 else 0.0
        # Stage 1: an unambiguous alias hit wins outright.
        alias_hits = [r for r in ranked if r["alias"]]
        if len(alias_hits) == 1:
            row = alias_hits[0]
            matched.setdefault(row["course"], []).append(
                {"file": sample["rel"], "score": round(row["score"], 3),
                 "method": "alias", "confidence": 1.0})
        # Stage 2: confident, unambiguous signature match.
        elif best["score"] >= MATCH_THRESHOLD and best["score"] - runner >= MARGIN:
            matched.setdefault(best["course"], []).append(
                {"file": sample["rel"], "score": round(best["score"], 3),
                 "method": "signature", "confidence": round(best["score"], 3),
                 "runner_up": ranked[1]["course"] if len(ranked) > 1 else None})
        else:
            sample["_ranked"] = ranked  # keep the near-miss for reporting
            unmatched.append(sample)

    new_courses = _cluster_new_courses(unmatched, seed=seed)
    return {
        "folder": folder,
        "known_courses": sorted(signatures),
        "matched": matched,
        "new_courses": new_courses,
        "skipped": skipped,
        "ignored_dirs": ignored,
        "sampled": len(samples),
    }


def format_detection(result: dict) -> str:
    lines = [f"Detected in {result['folder']} "
             f"({result['sampled']} files sampled):"]
    if not result["known_courses"]:
        lines.append("  (no course signatures yet — run `build-signatures`; "
                     "everything is proposed as new)")
    for course, files in sorted(result["matched"].items()):
        avg = sum(f["confidence"] for f in files) / len(files)
        lines.append(f"  [{course}]  {len(files)} file(s), "
                     f"avg confidence {avg:.2f}")
        for f in files[:4]:
            lines.append(f"      {f['method']:>9}: {f['file']} ({f['score']})")
        if len(files) > 4:
            lines.append(f"      … and {len(files) - 4} more")
    for group in result["new_courses"]:
        lines.append(f"  [NEW: {group['proposed_name']}]  {group['count']} "
                     f"file(s), semester {group['semester']}")
        lines.append(f"      terms: {', '.join(group['terms'])}")
        for f in group["files"][:4]:
            lines.append(f"      {f}")
        if group["count"] > 4:
            lines.append(f"      … and {group['count'] - 4} more")
    if result["skipped"]:
        lines.append(f"  skipped {len(result['skipped'])} file(s) "
                     f"(no parser or no text)")
    return "\n".join(lines)
