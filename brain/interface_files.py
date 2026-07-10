"""Readers/writers for the versioned interface files shared with the Engine.

Byte-level encodings are pinned in docs/INTERFACE_CONTRACT.md Appendix A:
JSON-family files carry a compact one-line JSON header followed by the payload
bytes; the checksum is CRC32 (zlib.crc32) of the exact payload bytes. The
binary embedding file layout is fixed in A.2. On any checksum or version
mismatch, readers raise InterfaceFileError naming the file and the expected
vs. found values — never a crash, never a silent partial load.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np

# Per-file-type format versions (bump per INTERFACE_CONTRACT.md rules).
FORMAT_VERSIONS = {
    "chunks": 1,
    "embeddings": 1,
    "tfidf_vocab": 1,
    "registry": 1,
    "quiz": 1,
    "topics": 1,
    "concept_graph": 1,
}

EMBEDDING_MAGIC = b"MDEB"
DOC_TYPES = ("lecture", "quiz", "notes", "past_paper", "handout_image")


class InterfaceFileError(Exception):
    """Corrupt, mismatched, or unreadable interface file. Always fatal, always named."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# JSON-family files (Appendix A.1): header line + payload bytes
# ---------------------------------------------------------------------------

def write_json_family(path: str, payload: bytes, file_type: str) -> None:
    header = {
        "format_version": FORMAT_VERSIONS[file_type],
        "checksum": crc32(payload),
        "created_at": _now_iso(),
    }
    header_line = json.dumps(header, separators=(",", ":")) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header_line.encode("utf-8"))
        f.write(payload)


def read_json_family(path: str, file_type: str) -> tuple[dict, bytes]:
    """Return (header, payload_bytes), verifying checksum and version."""
    if not os.path.exists(path):
        raise InterfaceFileError(f"{path}: file not found")
    with open(path, "rb") as f:
        raw = f.read()
    nl = raw.find(b"\n")
    if nl < 0:
        raise InterfaceFileError(f"{path}: missing header line")
    try:
        header = json.loads(raw[:nl].decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise InterfaceFileError(f"{path}: unreadable header line: {e}") from e
    payload = raw[nl + 1:]

    known = FORMAT_VERSIONS[file_type]
    found_version = header.get("format_version")
    if not isinstance(found_version, int):
        raise InterfaceFileError(f"{path}: header has no integer format_version")
    if found_version > known:
        raise InterfaceFileError(
            f"{path}: format_version {found_version} is newer than supported "
            f"{known} — upgrade Madad or re-ingest this course"
        )
    actual = crc32(payload)
    expected = header.get("checksum")
    if actual != expected:
        raise InterfaceFileError(
            f"{path}: checksum mismatch (expected {expected}, found {actual}) — "
            f"file is corrupt; re-ingest this course"
        )
    return header, payload


# ---------------------------------------------------------------------------
# Chunk file (JSONL)
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    course_id: str
    doc_type: str  # lecture | quiz | notes | past_paper | handout_image
    source_file: str
    page_or_slide: str
    text: str
    topic_tags: list = field(default_factory=list)
    ocr_confidence: Optional[float] = None  # only for OCR-derived chunks

    def to_json_obj(self) -> dict:
        obj = {
            "chunk_id": self.chunk_id,
            "course_id": self.course_id,
            "doc_type": self.doc_type,
            "source_file": self.source_file,
            "page_or_slide": self.page_or_slide,
            "text": self.text,
            "topic_tags": self.topic_tags,
        }
        if self.ocr_confidence is not None:
            obj["ocr_confidence"] = self.ocr_confidence
        return obj

    @staticmethod
    def from_json_obj(obj: dict) -> "Chunk":
        return Chunk(
            chunk_id=obj["chunk_id"],
            course_id=obj["course_id"],
            doc_type=obj["doc_type"],
            source_file=obj["source_file"],
            page_or_slide=str(obj["page_or_slide"]),
            text=obj["text"],
            topic_tags=list(obj.get("topic_tags", [])),
            ocr_confidence=obj.get("ocr_confidence"),
        )


def write_chunk_file(path: str, chunks: list) -> None:
    lines = []
    seen = set()
    for c in chunks:
        if c.doc_type not in DOC_TYPES:
            raise InterfaceFileError(f"chunk {c.chunk_id}: invalid doc_type {c.doc_type!r}")
        if c.chunk_id in seen:
            raise InterfaceFileError(f"duplicate chunk_id {c.chunk_id!r} in {path}")
        seen.add(c.chunk_id)
        lines.append(json.dumps(c.to_json_obj(), ensure_ascii=False, separators=(",", ":")))
    payload = ("\n".join(lines) + "\n" if lines else "").encode("utf-8")
    write_json_family(path, payload, "chunks")


def read_chunk_file(path: str) -> list:
    _, payload = read_json_family(path, "chunks")
    chunks = []
    for i, line in enumerate(payload.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            chunks.append(Chunk.from_json_obj(json.loads(line)))
        except (ValueError, KeyError) as e:
            raise InterfaceFileError(f"{path}: bad chunk on payload line {i + 1}: {e}") from e
    return chunks


# ---------------------------------------------------------------------------
# Embedding file (binary, Appendix A.2). Row i corresponds to chunk line i.
# ---------------------------------------------------------------------------

_EMB_HEADER = struct.Struct("<4sII24sII8s")  # magic, version, checksum, created_at, count, dim, dtype


def write_embedding_file(path: str, embeddings: np.ndarray) -> None:
    if embeddings.ndim != 2:
        raise InterfaceFileError(f"{path}: embeddings must be 2-D, got shape {embeddings.shape}")
    arr = np.ascontiguousarray(embeddings, dtype="<f4")
    payload = arr.tobytes()
    header = _EMB_HEADER.pack(
        EMBEDDING_MAGIC,
        FORMAT_VERSIONS["embeddings"],
        crc32(payload),
        _now_iso().encode("ascii").ljust(24, b"\x00"),
        arr.shape[0],
        arr.shape[1],
        b"float32".ljust(8, b"\x00"),
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(payload)


def read_embedding_file(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise InterfaceFileError(f"{path}: file not found")
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < _EMB_HEADER.size:
        raise InterfaceFileError(f"{path}: truncated header ({len(raw)} bytes)")
    magic, version, checksum, _created, count, dim, dtype = _EMB_HEADER.unpack_from(raw)
    if magic != EMBEDDING_MAGIC:
        raise InterfaceFileError(f"{path}: bad magic {magic!r}, expected {EMBEDDING_MAGIC!r}")
    if version > FORMAT_VERSIONS["embeddings"]:
        raise InterfaceFileError(
            f"{path}: format_version {version} newer than supported "
            f"{FORMAT_VERSIONS['embeddings']}"
        )
    if dtype.rstrip(b"\x00") != b"float32":
        raise InterfaceFileError(f"{path}: unsupported dtype {dtype!r}")
    payload = raw[_EMB_HEADER.size:]
    expected_len = count * dim * 4
    if len(payload) != expected_len:
        raise InterfaceFileError(
            f"{path}: payload is {len(payload)} bytes, header says {expected_len} "
            f"({count}×{dim} float32)"
        )
    actual = crc32(payload)
    if actual != checksum:
        raise InterfaceFileError(
            f"{path}: checksum mismatch (expected {checksum}, found {actual})"
        )
    return np.frombuffer(payload, dtype="<f4").reshape(count, dim)


# ---------------------------------------------------------------------------
# Registry (single source of truth: course_id → index files)
# ---------------------------------------------------------------------------

def read_registry(path: str) -> dict:
    """Return the courses mapping; empty registry if the file doesn't exist yet."""
    if not os.path.exists(path):
        return {}
    _, payload = read_json_family(path, "registry")
    try:
        doc = json.loads(payload.decode("utf-8"))
    except ValueError as e:
        raise InterfaceFileError(f"{path}: unreadable registry payload: {e}") from e
    courses = doc.get("courses")
    if not isinstance(courses, dict):
        raise InterfaceFileError(f"{path}: registry payload has no 'courses' object")
    return courses


def update_registry(path: str, course_id: str, entry: dict) -> None:
    """Insert or replace one course entry (idempotent re-ingestion)."""
    courses = read_registry(path)
    courses[course_id] = entry
    payload = json.dumps({"courses": courses}, ensure_ascii=False, indent=2).encode("utf-8")
    write_json_family(path, payload, "registry")


# ---------------------------------------------------------------------------
# TF-IDF vocabulary file (term → index; Brain-written, Engine never reads it)
# ---------------------------------------------------------------------------

def write_tfidf_vocab(path: str, vocab: dict) -> None:
    payload = json.dumps(vocab, ensure_ascii=False, sort_keys=True, indent=0).encode("utf-8")
    write_json_family(path, payload, "tfidf_vocab")


def read_tfidf_vocab(path: str) -> dict:
    _, payload = read_json_family(path, "tfidf_vocab")
    return json.loads(payload.decode("utf-8"))
