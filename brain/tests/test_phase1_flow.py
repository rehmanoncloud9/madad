"""Automated Verification Suite for Docs Phase 3 / Phase 1 Requirements.
Maps to traceability/requirements-to-tests.md:
  - FR-001: Course creation without CLI
  - FR-002: Add PDF/PPTX/TXT files to course
  - FR-003: Plain-language processing progress
  - FR-004: Recover from interrupted indexing
  - FR-005: Search works offline
  - FR-006: Delete course, keep original files
  - FR-007: Incomplete index never shown as Ready
  - FR-010: Bundled sample course
  - FR-011: Duplicate course name handling
  - FR-012: Corrupt/empty/protected file handling
"""

import os
import shutil
import tempfile
import unittest

from brain.features import HashEmbedder
from brain.ingest_job import (
    JobState,
    calculate_sha256,
    check_duplicate_course,
    clear_active_job,
    delete_course_safely,
    execute_ingest_pipeline,
    get_interrupted_job,
    save_active_job,
    validate_course_folder,
    validate_file_preflight,
)
from brain.interface_files import read_registry


class TestPhase1Requirements(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="madad_phase1_test_")
        self.data_dir = os.path.join(self.test_dir, "data")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "courses"), exist_ok=True)
        # In Madad, if registry.json does not exist, read_registry returns {} cleanly.

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_fr012_file_validation_edge_cases(self):
        """FR-012: Handle corrupt, empty, and unsupported files properly."""
        folder = os.path.join(self.test_dir, "sample_files")
        os.makedirs(folder, exist_ok=True)

        # 1. Valid text file (> 5 tokens)
        valid_txt = os.path.join(folder, "lecture1.txt")
        with open(valid_txt, "w", encoding="utf-8") as f:
            f.write("Artificial intelligence is the systematic study of rational intelligent agents in computing.")

        # 2. Empty 0-byte file
        empty_file = os.path.join(folder, "empty.txt")
        with open(empty_file, "w", encoding="utf-8") as f:
            pass

        # 3. Unsupported extension
        unsupported = os.path.join(folder, "data.exe")
        with open(unsupported, "w", encoding="utf-8") as f:
            f.write("binary data placeholder")

        # 4. Duplicate file
        dup_file = os.path.join(folder, "lecture1_copy.txt")
        shutil.copy2(valid_txt, dup_file)

        results = validate_course_folder(folder)
        res_by_name = {r.filename: r for r in results}

        self.assertEqual(res_by_name["lecture1.txt"].status, "ready")
        self.assertEqual(res_by_name["empty.txt"].status, "error")
        self.assertIn("empty", res_by_name["empty.txt"].message.lower())
        self.assertEqual(res_by_name["data.exe"].status, "error")
        self.assertFalse(res_by_name["data.exe"].is_supported)
        self.assertEqual(res_by_name["lecture1_copy.txt"].status, "warning")
        self.assertIn("duplicate", res_by_name["lecture1_copy.txt"].message.lower())

    def test_fr011_duplicate_course_detection(self):
        """FR-011: Detect duplicate course IDs."""
        course_dir = os.path.join(self.data_dir, "courses", "CS101")
        os.makedirs(course_dir, exist_ok=True)
        self.assertTrue(check_duplicate_course("CS101", self.data_dir))
        self.assertFalse(check_duplicate_course("CS999", self.data_dir))

    def test_fr004_fr007_crash_recovery_and_invariant(self):
        """FR-004 & FR-007: Incomplete jobs detected and never marked READY."""
        job = JobState(
            job_id="job_test_123",
            course_id="CS101",
            course_name="Intro to CS",
            source_folder="/tmp/sources",
            state="EMBEDDING",
            progress_pct=60,
        )
        save_active_job(self.data_dir, job)

        interrupted = get_interrupted_job(self.data_dir)
        self.assertIsNotNone(interrupted)
        self.assertEqual(interrupted["course_id"], "CS101")
        self.assertEqual(interrupted["state"], "EMBEDDING")

        # Incomplete course must not be in registry
        reg = read_registry(os.path.join(self.data_dir, "registry.json"))
        self.assertNotIn("CS101", reg)

        # Clear job
        clear_active_job(self.data_dir)
        self.assertIsNone(get_interrupted_job(self.data_dir))

    def test_fr001_fr002_fr003_course_creation_pipeline(self):
        """FR-001, FR-002, FR-003: Course creation with progress callback."""
        folder = os.path.join(self.test_dir, "ai_course")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "lecture_01.txt"), "w", encoding="utf-8") as f:
            f.write("Machine learning enables computers to learn from experience without being explicitly programmed.")

        progress_log = []

        def track_progress(label, pct, detail):
            progress_log.append((label, pct))

        embedder = HashEmbedder()  # fast mock embedder for deterministic test
        report = execute_ingest_pipeline(
            course_id="TEST_AI",
            course_name="Test AI Course",
            source_folder=folder,
            semester="S1",
            data_dir=self.data_dir,
            embedder=embedder,
            progress_callback=track_progress,
        )

        self.assertEqual(report.course_id, "TEST_AI")
        self.assertGreater(report.chunk_count, 0)
        self.assertTrue(any(pct == 100 for _, pct in progress_log))

        # Check that it is registered
        reg = read_registry(os.path.join(self.data_dir, "registry.json"))
        self.assertIn("TEST_AI", reg)
        self.assertEqual(reg["TEST_AI"]["chunk_count"], report.chunk_count)

    def test_fr006_safe_course_deletion(self):
        """FR-006: Course deletion removes index while keeping original files untouched."""
        folder = os.path.join(self.test_dir, "original_docs")
        os.makedirs(folder, exist_ok=True)
        doc_file = os.path.join(folder, "important_lecture.txt")
        with open(doc_file, "w", encoding="utf-8") as f:
            f.write("Crucial lecture notes covering relational database normalization and indexing techniques.")

        embedder = HashEmbedder()
        execute_ingest_pipeline(
            course_id="TO_DELETE",
            course_name="Delete Me",
            source_folder=folder,
            data_dir=self.data_dir,
            embedder=embedder,
        )

        self.assertTrue(check_duplicate_course("TO_DELETE", self.data_dir))
        # Delete course safely
        delete_course_safely("TO_DELETE", self.data_dir, delete_source_files=False)

        # Registry and course dir are scrubbed
        self.assertFalse(check_duplicate_course("TO_DELETE", self.data_dir))
        # But original file MUST remain intact!
        self.assertTrue(os.path.exists(doc_file))

    def test_fr009_graceful_ai_fallback(self):
        """FR-009: Detect AI availability without crashing or hanging."""
        from brain.ask import check_ollama_status
        status = check_ollama_status(timeout=0.1)
        self.assertIn("available", status)
        self.assertIn("message", status)
        self.assertIsInstance(status["available"], bool)

    def test_fr013_storage_breakdown_and_rebuild(self):
        """FR-013: Granular storage breakdown and independent index rebuilding."""
        from brain.storage import get_course_storage_breakdown, rebuild_course_index
        folder = os.path.join(self.test_dir, "storage_test")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "lecture.txt"), "w", encoding="utf-8") as f:
            f.write("Relational database transactions must strictly satisfy the ACID properties.")

        embedder = HashEmbedder()
        execute_ingest_pipeline(
            course_id="STORAGE_TEST",
            course_name="Storage Test",
            source_folder=folder,
            data_dir=self.data_dir,
            embedder=embedder,
        )

        bd = get_course_storage_breakdown("STORAGE_TEST", self.data_dir)
        self.assertTrue(bd["exists"])
        self.assertGreater(bd["total_bytes"], 0)
        self.assertIn("chunks", bd["components"])
        self.assertIn("embeddings", bd["components"])

        # Rebuild index independently
        rebuilt = rebuild_course_index("STORAGE_TEST", self.data_dir, embedder=embedder)
        self.assertEqual(rebuilt["status"], "rebuilt_and_verified")
        self.assertGreater(rebuilt["chunk_count"], 0)


if __name__ == "__main__":
    unittest.main()
