"""Course packages (DESIGN_V2 F3): export one course's derived index as a
portable `.madad` file and import it on another machine, so parsing, OCR,
embedding, and labeling are done once. Interface contract §9 / A.8.

A `.madad` is a ZIP of the course's interface files (chunks, embeddings, and
whatever of tfidf_vocab / topics / concept_graph exist) plus a `manifest.json`
that is authoritative for integrity (per-entry CRC32, embedding-model
identity, version window). Personal data never travels: quiz marks
(quizzes.json), the rebuildable engine cache (engine_index.bin), and the
personal store are all excluded — the privacy split by construction.

Import fails loud and whole: a bad archive, a version too new, a CRC
mismatch, or a broken row-alignment invariant aborts before any course
directory is touched (temp-dir swap, like ingestion). Never a partial course.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import zipfile

from .interface_files import (
    InterfaceFileError,
    crc32,
    read_chunk_file,
    read_embedding_file,
    read_registry,
    update_registry,
)

PACKAGE_FORMAT_VERSION = 1
READER_VERSION = 1               # highest package_format_version we can import
MANIFEST_NAME = "manifest.json"

# Course-data entries that may travel (in copy order). quizzes.json and
# engine_index.bin are deliberately absent — personal / rebuildable.
REQUIRED_ENTRIES = ("chunks.jsonl", "embeddings.bin")
OPTIONAL_ENTRIES = ("tfidf_vocab.json", "topics.json", "concept_graph.json")


class PackageError(Exception):
    pass


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _course_dir(data_dir: str, entry: dict) -> str:
    return os.path.dirname(os.path.join(data_dir, entry["index_paths"]["chunks"]))


def export_package(course: str, out_path: str, data_dir: str = "data",
                   author: str = "", package_version: str = "1.0.0") -> dict:
    """Write `<course>.madad`. Returns a summary of what was packaged."""
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        known = ", ".join(sorted(registry)) or "none"
        raise PackageError(f"course '{course}' not in registry (known: {known})")
    entry = registry[course]
    course_dir = _course_dir(data_dir, entry)

    # Collect entry bytes, computing CRC32 as we go (the manifest is the
    # integrity authority on import).
    payloads: dict = {}
    for name in REQUIRED_ENTRIES:
        path = os.path.join(course_dir, name)
        if not os.path.exists(path):
            raise PackageError(f"course '{course}' is missing {name} "
                               f"— re-ingest before packaging")
        with open(path, "rb") as f:
            payloads[name] = f.read()
    for name in OPTIONAL_ENTRIES:
        path = os.path.join(course_dir, name)
        if os.path.exists(path):
            with open(path, "rb") as f:
                payloads[name] = f.read()

    from datetime import datetime, timezone
    manifest = {
        "madad_package": True,
        "package_format_version": PACKAGE_FORMAT_VERSION,
        "min_reader_version": 1,
        "package_version": package_version,
        "course_id": course,
        "semester": entry.get("semester", "unknown"),
        "chunk_count": entry.get("chunk_count", len(payloads)),
        "embedding_model": {
            "name": entry.get("embedding_model", "unknown"),
            "dimension": entry.get("embedding_dimension"),
        },
        "author": author,
        "license": "unspecified — sharing is the exporter's responsibility",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "includes_sources": False,
        "entries": {name: {"crc32": crc32(data), "bytes": len(data)}
                    for name, data in payloads.items()},
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(MANIFEST_NAME,
                       json.dumps(manifest, ensure_ascii=False, indent=1))
            for name, data in payloads.items():
                z.writestr(name, data)
        os.replace(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return {"course": course, "path": out_path,
            "entries": sorted(payloads), "chunk_count": manifest["chunk_count"],
            "bytes": os.path.getsize(out_path)}


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

def read_manifest(package_path: str) -> dict:
    """Validate the archive and return its manifest (no extraction)."""
    if not os.path.exists(package_path):
        raise PackageError(f"package not found: {package_path}")
    if not zipfile.is_zipfile(package_path):
        raise PackageError(f"{package_path} is not a valid .madad (ZIP) file")
    with zipfile.ZipFile(package_path, "r") as z:
        if MANIFEST_NAME not in z.namelist():
            raise PackageError(f"{package_path} has no {MANIFEST_NAME} "
                               f"— not a Madad package")
        try:
            manifest = json.loads(z.read(MANIFEST_NAME).decode("utf-8"))
        except ValueError as e:
            raise PackageError(f"{package_path}: manifest is not valid JSON: "
                               f"{e}") from e
    if not manifest.get("madad_package"):
        raise PackageError(f"{package_path}: not a Madad package "
                           f"(missing madad_package flag)")
    min_reader = manifest.get("min_reader_version", 1)
    if min_reader > READER_VERSION:
        raise PackageError(
            f"{package_path} needs a newer Madad (min_reader_version "
            f"{min_reader} > {READER_VERSION}) — update before importing")
    if manifest.get("package_format_version", 1) > PACKAGE_FORMAT_VERSION:
        raise PackageError(
            f"{package_path}: package_format_version "
            f"{manifest['package_format_version']} is newer than this "
            f"reader understands ({PACKAGE_FORMAT_VERSION})")
    if "entries" not in manifest or "course_id" not in manifest:
        raise PackageError(f"{package_path}: manifest missing required fields "
                           f"(entries, course_id)")
    return manifest


def import_package(package_path: str, data_dir: str = "data",
                   course_id: str | None = None) -> dict:
    """Validate and unpack a `.madad` into data/courses/<id> + the registry.

    Whole or nothing: verified fully in memory, then swapped into place.
    """
    manifest = read_manifest(package_path)
    target = course_id or manifest["course_id"]

    with zipfile.ZipFile(package_path, "r") as z:
        names = set(z.namelist())
        for name in REQUIRED_ENTRIES:
            if name not in manifest["entries"] or name not in names:
                raise PackageError(f"{package_path}: missing required entry "
                                   f"{name}")
        payloads: dict = {}
        for name, meta in manifest["entries"].items():
            if name not in names:
                raise PackageError(f"{package_path}: manifest lists {name} "
                                   f"but the archive lacks it")
            data = z.read(name)
            found = crc32(data)
            if found != meta["crc32"]:
                raise PackageError(
                    f"{package_path}: {name} is corrupt — CRC32 "
                    f"{found} != manifest {meta['crc32']}")
            payloads[name] = data

    # Contract §2 invariant, checked before anything is written.
    dim = manifest.get("embedding_model", {}).get("dimension")
    registry_path = os.path.join(data_dir, "registry.json")

    courses_dir = os.path.join(data_dir, "courses")
    final_dir = os.path.join(courses_dir, target)
    tmp_dir = final_dir + ".import.tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)
    try:
        for name, data in payloads.items():
            with open(os.path.join(tmp_dir, name), "wb") as f:
                f.write(data)
        # Cross-check the two required files against each other and the manifest.
        chunks = read_chunk_file(os.path.join(tmp_dir, "chunks.jsonl"))
        embeddings = read_embedding_file(os.path.join(tmp_dir, "embeddings.bin"))
        if embeddings.shape[0] != len(chunks):
            raise PackageError(
                f"{package_path}: embedding rows ({embeddings.shape[0]}) != "
                f"chunk lines ({len(chunks)}) — package is corrupt")
        if dim is not None and int(embeddings.shape[1]) != int(dim):
            raise PackageError(
                f"{package_path}: embedding dimension {embeddings.shape[1]} != "
                f"manifest {dim}")
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir)
        os.rename(tmp_dir, final_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    index_paths = {"chunks": f"courses/{target}/chunks.jsonl",
                   "embeddings": f"courses/{target}/embeddings.bin"}
    if "tfidf_vocab.json" in payloads:
        index_paths["tfidf_vocab"] = f"courses/{target}/tfidf_vocab.json"
    from datetime import datetime, timezone
    update_registry(registry_path, target, {
        "semester": manifest.get("semester", "unknown"),
        "index_paths": index_paths,
        "chunk_count": len(chunks),
        "last_indexed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "format_version": 1,
        "embedding_model": manifest.get("embedding_model", {}).get("name",
                                                                   "unknown"),
        "embedding_dimension": int(embeddings.shape[1]),
        "imported_from": os.path.basename(package_path),
    })
    return {"course": target, "chunk_count": len(chunks),
            "entries": sorted(payloads),
            "embedding_model": manifest.get("embedding_model", {})}
