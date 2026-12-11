"""Ingestion pipeline: folder of course files → versioned interface files.

Idempotent by construction: everything is written to a temp directory and
swapped in only on success, so re-ingesting a course replaces its data cleanly
and a failed run leaves the previous index untouched. Every file is accounted
for in the status report — parsed, OCR-parsed (with confidence), failed, or
unsupported — silence is a bug.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field

from . import chunking, cleaning, parsers
from .features import build_tfidf_vocab
from .interface_files import (
    FORMAT_VERSIONS,
    Chunk,
    write_chunk_file,
    write_embedding_file,
    write_tfidf_vocab,
    update_registry,
)
from .parsers import OCR_LOW_CONFIDENCE_THRESHOLD


@dataclass
class FileStatus:
    path: str            # relative to the ingest folder
    status: str          # parsed | ocr | failed | unsupported | empty
    detail: str = ""
    ocr_confidence: float = -1.0


@dataclass
class IngestReport:
    course_id: str
    files: list = field(default_factory=list)
    chunk_count: int = 0
    low_confidence_chunks: int = 0
    embedding_dimension: int = 0
    ignored_dirs: dict = field(default_factory=dict)

    def summary_lines(self) -> list:
        lines = [f"Course {self.course_id}: {self.chunk_count} chunks "
                 f"from {sum(1 for f in self.files if f.status in ('parsed', 'ocr'))} files"]
        # Parse failures and empties stay by name (silence is a bug);
        # unsupported types are aggregated by extension to keep the report
        # readable when code projects live beside lecture folders.
        unsupported: dict = {}
        for f in self.files:
            if f.status == "unsupported":
                ext = os.path.splitext(f.path)[1].lower() or "(none)"
                unsupported[ext] = unsupported.get(ext, 0) + 1
                continue
            tag = f.status.upper()
            extra = ""
            if f.status == "ocr":
                extra = f" (confidence {f.ocr_confidence:.0f})"
            if f.detail:
                extra += f" — {f.detail}"
            lines.append(f"  [{tag}] {f.path}{extra}")
        if unsupported:
            counts = ", ".join(f"{ext}: {n}" for ext, n in sorted(unsupported.items()))
            lines.append(f"  [UNSUPPORTED] {sum(unsupported.values())} file(s) "
                         f"with no parser ({counts})")
        for path, count in sorted(self.ignored_dirs.items()):
            lines.append(f"  [SKIPPED] {path} ({count} files; ignored directory)")
        if self.low_confidence_chunks:
            lines.append(
                f"  WARNING: {self.low_confidence_chunks} low-confidence OCR chunk(s) "
                f"flagged (excluded from ranking by default)")
        return lines


def _infer_doc_type(rel_path: str, default: str) -> str:
    name = rel_path.lower()
    ext = os.path.splitext(name)[1]
    if ext in (".png", ".jpg", ".jpeg"):
        return "handout_image"
    if "past" in name and "paper" in name:
        return "past_paper"
    if "quiz" in name:
        return "quiz"
    if "note" in name:
        return "notes"
    return default


# Never course material; walking them wastes minutes on code projects that
# live next to lecture folders. Their skip is reported, never silent.
IGNORED_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "venv",
                "dist", "build", ".next", "target"}


def discover_files(folder: str) -> tuple[list, dict]:
    """(sorted relative paths, {ignored_dir_relpath: file_count}) under folder."""
    found = []
    ignored: dict = {}
    for root, dirs, names in os.walk(folder):
        skip = [d for d in dirs if d.lower() in IGNORED_DIRS]
        for d in skip:
            full = os.path.join(root, d)
            count = sum(len(fs) for _, _, fs in os.walk(full))
            ignored[os.path.relpath(full, folder)] = count
            dirs.remove(d)
        for name in names:
            found.append(os.path.relpath(os.path.join(root, name), folder))
    return sorted(found), ignored


def ingest_folder(folder: str, course_id: str, semester: str, data_dir: str,
                  embedder, default_doc_type: str = "lecture") -> IngestReport:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"ingest folder not found: {folder}")
    files, ignored = discover_files(folder)
    report = ingest_files([(os.path.join(folder, rel), rel) for rel in files],
                          course_id, semester, data_dir, embedder,
                          default_doc_type=default_doc_type,
                          source_label=folder)
    report.ignored_dirs = ignored
    return report


def ingest_files(files: list, course_id: str, semester: str, data_dir: str,
                 embedder, default_doc_type: str = "lecture", *,
                 parse_fn=None, registry_extra: dict | None = None,
                 doc_types: dict | None = None,
                 source_label: str = "the given files") -> IngestReport:
    """Index an explicit list of (full_path, rel_name) as one course.

    parse_fn(full_path) -> [ParsedUnit] lets callers supply cached parses;
    doc_types maps rel_name -> doc_type overrides. Everything else (temp-dir
    swap, preserved quizzes/graph, registry entry) is identical to ingest_folder.
    """
    parse = parse_fn or parsers.parse_file
    report = IngestReport(course_id=course_id)
    chunks = []

    for full, rel in files:
        if parse_fn is None and not parsers.supported(full):
            report.files.append(FileStatus(rel, "unsupported",
                                           f"no parser for {os.path.splitext(rel)[1]!r}"))
            continue
        try:
            units = parse(full)
        except parsers.ParseFailure as e:
            report.files.append(FileStatus(rel, "failed", str(e)))
            continue

        for unit in units:
            unit.text = cleaning.strip_legal(cleaning.clean_text(unit.text))
        for unit, text in zip(units, cleaning.strip_running_lines([u.text for u in units])):
            unit.text = text
        pieces = chunking.chunk_units(units)

        if not pieces:
            report.files.append(FileStatus(rel, "empty",
                                           "no extractable text (may need OCR)"))
            continue

        doc_type = (doc_types or {}).get(rel) or _infer_doc_type(rel, default_doc_type)
        ocr_confs = [u.ocr_confidence for u in units if u.ocr_confidence is not None]
        for seq, piece in enumerate(pieces):
            chunks.append(Chunk(
                chunk_id=chunking.make_chunk_id(course_id, rel, piece.page_or_slide,
                                                seq, piece.text),
                course_id=course_id,
                doc_type=doc_type,
                source_file=rel,
                page_or_slide=piece.page_or_slide,
                text=piece.text,
                ocr_confidence=piece.ocr_confidence,
            ))
            if (piece.ocr_confidence is not None
                    and piece.ocr_confidence < OCR_LOW_CONFIDENCE_THRESHOLD):
                report.low_confidence_chunks += 1

        if ocr_confs:
            report.files.append(FileStatus(rel, "ocr",
                                           ocr_confidence=sum(ocr_confs) / len(ocr_confs)))
        else:
            report.files.append(FileStatus(rel, "parsed"))

    if not chunks:
        raise parsers.ParseFailure(
            f"no chunks produced from {source_label} — nothing was ingestible")

    # Embeddings, row-aligned with the chunk file (contract invariant).
    embeddings = embedder.embed([c.text for c in chunks])
    if embeddings.shape[0] != len(chunks):
        raise RuntimeError(
            f"embedder returned {embeddings.shape[0]} rows for {len(chunks)} chunks — "
            f"row alignment is a contract invariant")
    report.chunk_count = len(chunks)
    report.embedding_dimension = int(embeddings.shape[1])

    # Write to a temp course dir, then swap — idempotent, never half-written.
    courses_dir = os.path.join(data_dir, "courses")
    final_dir = os.path.join(courses_dir, course_id)
    tmp_dir = final_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)
    try:
        write_chunk_file(os.path.join(tmp_dir, "chunks.jsonl"), chunks)
        write_embedding_file(os.path.join(tmp_dir, "embeddings.bin"), embeddings)
        write_tfidf_vocab(os.path.join(tmp_dir, "tfidf_vocab.json"),
                          build_tfidf_vocab([c.text for c in chunks]))
        # User-authored files are not ingestion's to destroy: quiz marks and
        # manual graph edges survive re-ingestion (chunk IDs are stable for
        # unchanged content, so their references stay valid).
        for keep in ("quizzes.json", "concept_graph.json"):
            src = os.path.join(final_dir, keep)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(tmp_dir, keep))
        old_dir = final_dir + ".old"
        if os.path.exists(old_dir):
            shutil.rmtree(old_dir)
        had_old = os.path.exists(final_dir)
        if had_old:
            os.rename(final_dir, old_dir)
        try:
            os.rename(tmp_dir, final_dir)
        except Exception:
            if had_old:
                os.rename(old_dir, final_dir)  # roll back: previous index intact
            raise
        shutil.rmtree(old_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    from datetime import datetime, timezone
    update_registry(os.path.join(data_dir, "registry.json"), course_id, {
        "semester": semester,
        "index_paths": {
            "chunks": f"courses/{course_id}/chunks.jsonl",
            "embeddings": f"courses/{course_id}/embeddings.bin",
            "tfidf_vocab": f"courses/{course_id}/tfidf_vocab.json",
        },
        "chunk_count": len(chunks),
        "last_indexed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format_version": FORMAT_VERSIONS["chunks"],
        # Extra fields (readers are forward-tolerant): which model produced
        # the embeddings and its dimension, for diagnostics only — consumers
        # must still read the dimension from the embedding file header.
        "embedding_model": getattr(embedder, "model_name", "unknown"),
        "embedding_dimension": report.embedding_dimension,
        **(registry_extra or {}),
    })
    return report


def reclean(course_id: str, data_dir: str, embedder) -> dict:
    """Apply today's cleaning to a course indexed by an older version, without
    its source files. Only changed passages are embedded again; a passage that
    was nothing but boilerplate is dropped. IDs stay, so saved references work."""
    from .interface_files import read_chunk_file, read_embedding_file, read_registry
    reg_path = os.path.join(data_dir, "registry.json")
    entry = read_registry(reg_path)[course_id]
    path = {k: os.path.join(data_dir, v) for k, v in entry["index_paths"].items()}
    chunks = read_chunk_file(path["chunks"])
    vectors = read_embedding_file(path["embeddings"])
    files: dict = {}
    for i, c in enumerate(chunks):
        files.setdefault(c.source_file, []).append(i)
    text = [c.text for c in chunks]
    for rows in files.values():
        legal = [cleaning.strip_legal(text[i]) for i in rows]
        for i, t in zip(rows, cleaning.strip_running_lines(legal)):
            text[i] = t
    keep = [i for i, t in enumerate(text) if len(t.split()) >= chunking.MIN_CHUNK_TOKENS]
    changed = [i for i in keep if text[i] != chunks[i].text]
    if not changed and len(keep) == len(chunks):
        return {"changed": 0, "dropped": 0}
    vectors = vectors.copy()
    if changed:
        vectors[changed] = embedder.embed([text[i] for i in changed])
    for i in changed:
        chunks[i].text = text[i]
    kept = [chunks[i] for i in keep]
    # Write all three beside the originals first, then swap them in together.
    write_chunk_file(path["chunks"] + ".new", kept)
    write_embedding_file(path["embeddings"] + ".new", vectors[keep])
    write_tfidf_vocab(path["tfidf_vocab"] + ".new", build_tfidf_vocab([c.text for c in kept]))
    for p in path.values():
        os.replace(p + ".new", p)
    update_registry(reg_path, course_id, {**entry, "chunk_count": len(kept)})
    return {"changed": len(changed), "dropped": len(chunks) - len(kept)}
