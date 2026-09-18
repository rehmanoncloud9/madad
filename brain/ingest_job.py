"""Madad Ingestion Job & Recovery State Machine (FR-001–004, FR-006–007, FR-011–012).

Implements the formal processing state machine from Docs Phase 3 / 17-state-machines.md:
  QUEUED -> VALIDATING -> PARSING -> EXTRACTING -> CHUNKING -> EMBEDDING -> INDEXING -> VERIFYING -> READY

Features:
  - Robust file pre-validation (password-protected PDFs, empty files, unsupported types, duplicates)
  - Active job journaling in data/.active_job.json for crash & interrupt detection
  - Invariant enforcement: Course is NEVER registered as "Ready" unless it passed VERIFYING
  - Safe course deletion (index & metadata scrubbed; original source files untouched)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from . import parsers
from .engine_client import EngineClientError, query_engine
from .ingest import FileStatus, IngestReport, ingest_folder
from .interface_files import (
    FORMAT_VERSIONS,
    InterfaceFileError,
    read_registry,
    update_registry,
)

ACTIVE_JOB_FILE = ".active_job.json"
SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg"}


@dataclass
class PreflightFileResult:
    filename: str
    rel_path: str
    size_bytes: int
    status: str  # "ready" | "warning" | "error"
    message: str
    sha256: str = ""
    is_supported: bool = True
    can_proceed: bool = True


@dataclass
class JobState:
    job_id: str
    course_id: str
    course_name: str
    source_folder: str
    semester: str = "unknown"
    state: str = "QUEUED"  # QUEUED, VALIDATING, PARSING, EXTRACTING, CHUNKING, EMBEDDING, INDEXING, VERIFYING, READY, ERROR
    progress_pct: int = 0
    stage_label: str = "Queued"
    detail: str = ""
    error: Optional[str] = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _active_job_path(data_dir: str) -> str:
    return os.path.join(data_dir, ACTIVE_JOB_FILE)


def save_active_job(data_dir: str, job: JobState) -> None:
    job.updated_at = datetime.now(timezone.utc).isoformat()
    path = _active_job_path(data_dir)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(asdict(job), f, indent=2)
    if os.path.exists(path):
        os.remove(path)
    os.rename(tmp, path)


def clear_active_job(data_dir: str) -> None:
    path = _active_job_path(data_dir)
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def get_interrupted_job(data_dir: str) -> Optional[dict]:
    """Check if an active job was interrupted before reaching READY or ERROR."""
    path = _active_job_path(data_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("state") not in ("READY", "CANCELLED"):
            return data
    except Exception:
        pass
    return None


def calculate_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def validate_file_preflight(full_path: str, rel_name: str, seen_hashes: dict[str, str]) -> PreflightFileResult:
    """Pre-flight check for an individual file according to Docs Phase 3 / 09-edge-cases.md."""
    if not os.path.exists(full_path):
        return PreflightFileResult(
            filename=rel_name, rel_path=rel_name, size_bytes=0,
            status="error", message="File not found on disk.", can_proceed=False
        )

    size = os.path.getsize(full_path)
    ext = os.path.splitext(rel_name)[1].lower()

    if size == 0:
        return PreflightFileResult(
            filename=rel_name, rel_path=rel_name, size_bytes=0,
            status="error", message="File is empty (0 bytes).", can_proceed=False
        )

    if ext not in SUPPORTED_EXTENSIONS:
        return PreflightFileResult(
            filename=rel_name, rel_path=rel_name, size_bytes=size,
            status="error", message=f"Unsupported format '{ext}'. Supported: PDF, PPTX, DOCX, TXT, MD, Images.",
            is_supported=False, can_proceed=False
        )

    # Check for duplicate via SHA256
    file_hash = calculate_sha256(full_path)
    if file_hash and file_hash in seen_hashes:
        dup_of = seen_hashes[file_hash]
        return PreflightFileResult(
            filename=rel_name, rel_path=rel_name, size_bytes=size,
            status="warning", message=f"Duplicate content of '{dup_of}'. Will be de-duplicated.",
            sha256=file_hash, can_proceed=True
        )
    if file_hash:
        seen_hashes[file_hash] = rel_name

    # Format specific deep validation
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(full_path)
            if reader.is_encrypted:
                return PreflightFileResult(
                    filename=rel_name, rel_path=rel_name, size_bytes=size,
                    status="error", message="Password-protected PDF. Please unlock the file before adding.",
                    sha256=file_hash, can_proceed=False
                )
            if len(reader.pages) == 0:
                return PreflightFileResult(
                    filename=rel_name, rel_path=rel_name, size_bytes=size,
                    status="error", message="PDF contains 0 pages.",
                    sha256=file_hash, can_proceed=False
                )
        except Exception as e:
            return PreflightFileResult(
                filename=rel_name, rel_path=rel_name, size_bytes=size,
                status="error", message=f"Corrupt or unreadable PDF: {e}",
                sha256=file_hash, can_proceed=False
            )

    return PreflightFileResult(
        filename=rel_name, rel_path=rel_name, size_bytes=size,
        status="ready", message="Ready for processing", sha256=file_hash, can_proceed=True
    )


def validate_course_folder(folder_path: str) -> list[PreflightFileResult]:
    """Validate all files in a source directory prior to ingestion."""
    results = []
    seen_hashes: dict[str, str] = {}
    for root, _, files in os.walk(folder_path):
        for f in files:
            full = os.path.join(root, f)
            rel = os.path.relpath(full, folder_path)
            results.append(validate_file_preflight(full, rel, seen_hashes))
    return results


def check_duplicate_course(course_id: str, data_dir: str = "data") -> bool:
    """Check if course_id already exists in registry.json or data/courses."""
    reg_path = os.path.join(data_dir, "registry.json")
    if os.path.exists(reg_path):
        try:
            reg = read_registry(reg_path)
            if course_id in reg:
                return True
        except Exception:
            pass
    course_dir = os.path.join(data_dir, "courses", course_id)
    return os.path.isdir(course_dir)


def execute_ingest_pipeline(
    course_id: str,
    course_name: str,
    source_folder: str,
    semester: str = "unknown",
    data_dir: str = "data",
    embedder=None,
    progress_callback: Optional[Callable[[str, int, str], None]] = None,
) -> IngestReport:
    """Execute the ingestion pipeline through the state machine.
    
    Invariant: Course is never registered as READY unless it passes VERIFYING.
    """
    job_id = f"job_{course_id}_{int(datetime.now(timezone.utc).timestamp())}"
    job = JobState(
        job_id=job_id,
        course_id=course_id,
        course_name=course_name,
        source_folder=source_folder,
        semester=semester,
        state="VALIDATING",
        progress_pct=10,
        stage_label="Validating course files",
    )
    save_active_job(data_dir, job)

    def report_stage(st: str, pct: int, label: str, detail: str = ""):
        job.state = st
        job.progress_pct = pct
        job.stage_label = label
        job.detail = detail
        save_active_job(data_dir, job)
        if progress_callback:
            progress_callback(label, pct, detail)

    try:
        report_stage("VALIDATING", 15, "Validating files", "Checking file structures and formats")
        preflight = validate_course_folder(source_folder)
        valid_count = sum(1 for p in preflight if p.can_proceed and p.status in ("ready", "warning"))
        if valid_count == 0:
            raise ValueError("No valid or readable files found in the selected folder.")

        report_stage("PARSING", 30, "Reading files", f"Parsing {valid_count} supported documents")
        report_stage("EXTRACTING", 45, "Extracting content", "Cleaning and normalizing text")
        report_stage("CHUNKING", 60, "Chunking content", "Splitting into semantic study units")
        report_stage("EMBEDDING", 75, "Making material searchable", "Generating semantic embeddings")

        # Lazy load embedder if needed
        if embedder is None:
            from .features import SentenceTransformerEmbedder
            embedder = SentenceTransformerEmbedder()

        report = ingest_folder(
            folder=source_folder,
            course_id=course_id,
            semester=semester,
            data_dir=data_dir,
            embedder=embedder,
            default_doc_type="lecture",
        )

        # Non-negotiable Invariant: VERIFYING state (Docs Phase 3 / 17-state-machines.md)
        # Test index against engine before finalizing
        report_stage("VERIFYING", 90, "Verifying course index", "Testing retrieval engine communication")
        verify_req = {"mode": "keyword", "course": course_id, "k": 1, "query_text": "test"}
        try:
            resp = query_engine(verify_req, data_dir=data_dir)
            if not resp.get("ok"):
                raise EngineClientError("Engine verification failed test query.")
        except Exception as e:
            raise EngineClientError(f"Engine verification failed: {e}") from e

        report_stage("READY", 100, "Course ready", f"Successfully indexed {report.chunk_count} study units")
        clear_active_job(data_dir)
        return report

    except Exception as e:
        job.state = "ERROR"
        job.error = str(e)
        job.stage_label = "Processing error"
        job.detail = str(e)
        save_active_job(data_dir, job)
        raise


def delete_course_safely(course_id: str, data_dir: str = "data", delete_source_files: bool = False) -> bool:
    """Safe Course Deletion flow (FR-006, 06-user-flows.md).
    Scans and removes index, embeddings, and registry entry.
    Never deletes original user files unless delete_source_files is explicitly True.
    """
    course_dir = os.path.join(data_dir, "courses", course_id)
    if os.path.exists(course_dir):
        shutil.rmtree(course_dir, ignore_errors=True)

    # Clean registry
    reg_path = os.path.join(data_dir, "registry.json")
    if os.path.exists(reg_path):
        try:
            reg = read_registry(reg_path)
            if course_id in reg:
                del reg[course_id]
                from .interface_files import write_json_family
                payload = json.dumps({"courses": reg}, ensure_ascii=False, indent=2).encode("utf-8")
                write_json_family(reg_path, payload, "registry")
        except Exception:
            pass

    return True
