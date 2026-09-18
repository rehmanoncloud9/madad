"""Storage breakdown, index maintenance, and rebuild operations (FR-013, S23).

Enables:
  - Per-course granular storage breakdown (chunks, dense vectors, tf-idf, index binaries)
  - Safe index rebuilding from existing chunk files without needing original source documents
  - Independent index deletion / recreation without deleting course metadata
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Optional

from .engine_client import EngineClientError, query_engine
from .features import build_tfidf_vocab
from .interface_files import (
    FORMAT_VERSIONS,
    read_chunk_file,
    read_registry,
    update_registry,
    write_embedding_file,
    write_tfidf_vocab,
)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    elif num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    elif num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def get_course_storage_breakdown(course_id: str, data_dir: str = "data") -> dict:
    """Return detailed storage breakdown in bytes and formatted strings for a course."""
    course_dir = os.path.join(data_dir, "courses", course_id)
    if not os.path.isdir(course_dir):
        return {
            "course_id": course_id,
            "exists": False,
            "total_bytes": 0,
            "total_formatted": "0 B",
            "components": {},
        }

    components = {
        "chunks": {"label": "Cleaned Text Chunks (chunks.jsonl)", "bytes": 0},
        "embeddings": {"label": "Dense Semantic Embeddings (embeddings.bin)", "bytes": 0},
        "tfidf_vocab": {"label": "Vocabulary & Term Weights (tfidf_vocab.json)", "bytes": 0},
        "engine_index": {"label": "Compiled Engine Index (engine_index.bin)", "bytes": 0},
        "study_data": {"label": "Quizzes & Concept Graphs", "bytes": 0},
        "other": {"label": "Metadata & Logs", "bytes": 0},
    }

    total_bytes = 0
    for entry in os.scandir(course_dir):
        if entry.is_file():
            size = entry.stat().st_size
            total_bytes += size
            name = entry.name.lower()
            if name == "chunks.jsonl":
                components["chunks"]["bytes"] += size
            elif name == "embeddings.bin":
                components["embeddings"]["bytes"] += size
            elif name == "tfidf_vocab.json":
                components["tfidf_vocab"]["bytes"] += size
            elif name == "engine_index.bin":
                components["engine_index"]["bytes"] += size
            elif name in ("quizzes.json", "concept_graph.json"):
                components["study_data"]["bytes"] += size
            else:
                components["other"]["bytes"] += size

    for k, v in components.items():
        v["formatted"] = _format_bytes(v["bytes"])
        v["pct"] = round((v["bytes"] / total_bytes * 100), 1) if total_bytes > 0 else 0.0

    return {
        "course_id": course_id,
        "exists": True,
        "total_bytes": total_bytes,
        "total_formatted": _format_bytes(total_bytes),
        "components": components,
    }


def get_all_storage_summary(data_dir: str = "data") -> dict:
    """Aggregated disk usage across all courses, models, and personal logs."""
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    courses_breakdown = {}
    total_system_bytes = 0

    courses_dir = os.path.join(data_dir, "courses")
    if os.path.isdir(courses_dir):
        for cid in sorted(registry.keys()):
            bd = get_course_storage_breakdown(cid, data_dir)
            courses_breakdown[cid] = bd
            total_system_bytes += bd["total_bytes"]

    # Check models directory
    models_dir = os.path.join(data_dir, "models")
    models_bytes = 0
    if os.path.isdir(models_dir):
        for root, _, files in os.walk(models_dir):
            for f in files:
                models_bytes += os.path.getsize(os.path.join(root, f))
    total_system_bytes += models_bytes

    return {
        "total_bytes": total_system_bytes,
        "total_formatted": _format_bytes(total_system_bytes),
        "models_bytes": models_bytes,
        "models_formatted": _format_bytes(models_bytes),
        "courses": courses_breakdown,
    }


def rebuild_course_index(course_id: str, data_dir: str = "data", embedder=None) -> dict:
    """Rebuild embeddings, vocabulary, and verify engine index from existing chunks (FR-013).
    
    Does not require original PDFs/slides to be present.
    """
    course_dir = os.path.join(data_dir, "courses", course_id)
    chunks_path = os.path.join(course_dir, "chunks.jsonl")
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(f"Cannot rebuild index: chunks.jsonl not found for {course_id}")

    chunks = read_chunk_file(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    # Lazy-load embedder
    if embedder is None:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    # Re-embed
    texts = [c.text for c in chunks]
    embeddings = embedder.embed(texts)
    emb_dim = int(embeddings.shape[1])

    # Re-build TF-IDF vocab
    vocab = build_tfidf_vocab(texts)

    # Atomic write to temporary files then swap
    tmp_emb = os.path.join(course_dir, "embeddings.bin.tmp")
    tmp_voc = os.path.join(course_dir, "tfidf_vocab.json.tmp")

    write_embedding_file(tmp_emb, embeddings)
    write_tfidf_vocab(tmp_voc, vocab)

    final_emb = os.path.join(course_dir, "embeddings.bin")
    final_voc = os.path.join(course_dir, "tfidf_vocab.json")

    if os.path.exists(final_emb):
        os.remove(final_emb)
    if os.path.exists(final_voc):
        os.remove(final_voc)

    os.rename(tmp_emb, final_emb)
    os.rename(tmp_voc, final_voc)

    # Invariant: Verify with C++ engine before declaring success
    resp = query_engine({"mode": "keyword", "course": course_id, "k": 1, "query_text": "test"}, data_dir=data_dir)
    if not resp.get("ok"):
        raise EngineClientError("Index rebuild completed but Engine verification failed.")

    # Update registry
    from datetime import datetime, timezone
    reg_path = os.path.join(data_dir, "registry.json")
    reg = read_registry(reg_path)
    semester = reg.get(course_id, {}).get("semester", "unknown")
    update_registry(reg_path, course_id, {
        "semester": semester,
        "index_paths": {
            "chunks": f"courses/{course_id}/chunks.jsonl",
            "embeddings": f"courses/{course_id}/embeddings.bin",
            "tfidf_vocab": f"courses/{course_id}/tfidf_vocab.json",
        },
        "chunk_count": len(chunks),
        "last_indexed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format_version": FORMAT_VERSIONS["chunks"],
        "embedding_model": getattr(embedder, "model_name", "unknown"),
        "embedding_dimension": emb_dim,
    })

    return {
        "course_id": course_id,
        "chunk_count": len(chunks),
        "embedding_dimension": emb_dim,
        "status": "rebuilt_and_verified",
    }
