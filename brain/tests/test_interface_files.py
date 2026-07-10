import os
import tempfile
import unittest

import numpy as np

from brain.interface_files import (
    Chunk,
    InterfaceFileError,
    read_chunk_file,
    read_embedding_file,
    read_json_family,
    read_registry,
    update_registry,
    write_chunk_file,
    write_embedding_file,
    write_json_family,
)


def make_chunk(i, **kw):
    base = dict(chunk_id=f"c{i:04d}", course_id="CS101", doc_type="lecture",
                source_file="lec1.pdf", page_or_slide=f"page {i}",
                text=f"chunk text number {i} about databases", topic_tags=[])
    base.update(kw)
    return Chunk(**base)


class TestJsonFamily(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def test_round_trip(self):
        p = self.path("f.json")
        write_json_family(p, b'{"hello": 1}', "registry")
        header, payload = read_json_family(p, "registry")
        self.assertEqual(payload, b'{"hello": 1}')
        self.assertEqual(header["format_version"], 1)

    def test_corruption_detected(self):
        p = self.path("f.json")
        write_json_family(p, b'{"hello": 1}', "registry")
        with open(p, "r+b") as f:
            f.seek(-3, os.SEEK_END)
            f.write(b"9")
        with self.assertRaisesRegex(InterfaceFileError, "checksum mismatch"):
            read_json_family(p, "registry")

    def test_newer_version_refused(self):
        p = self.path("f.json")
        write_json_family(p, b"x", "registry")
        with open(p, "rb") as f:
            content = f.read()
        content = content.replace(b'"format_version":1', b'"format_version":999')
        with open(p, "wb") as f:
            f.write(content)
        with self.assertRaisesRegex(InterfaceFileError, "newer than supported"):
            read_json_family(p, "registry")

    def test_missing_file_is_clear_error(self):
        with self.assertRaisesRegex(InterfaceFileError, "not found"):
            read_json_family(self.path("nope.json"), "registry")


class TestChunkFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.p = os.path.join(self.dir.name, "chunks.jsonl")

    def test_round_trip_with_unicode_and_ocr(self):
        chunks = [make_chunk(1, text="unicode: naïve café δ ≥ 0"),
                  make_chunk(2, doc_type="handout_image", ocr_confidence=42.5)]
        write_chunk_file(self.p, chunks)
        loaded = read_chunk_file(self.p)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].text, "unicode: naïve café δ ≥ 0")
        self.assertEqual(loaded[1].ocr_confidence, 42.5)
        self.assertIsNone(loaded[0].ocr_confidence)

    def test_duplicate_chunk_ids_rejected(self):
        with self.assertRaisesRegex(InterfaceFileError, "duplicate chunk_id"):
            write_chunk_file(self.p, [make_chunk(1), make_chunk(1)])

    def test_invalid_doc_type_rejected(self):
        with self.assertRaisesRegex(InterfaceFileError, "invalid doc_type"):
            write_chunk_file(self.p, [make_chunk(1, doc_type="essay")])


class TestEmbeddingFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.p = os.path.join(self.dir.name, "emb.bin")

    def test_round_trip(self):
        arr = np.random.default_rng(7).normal(size=(10, 384)).astype(np.float32)
        write_embedding_file(self.p, arr)
        loaded = read_embedding_file(self.p)
        self.assertEqual(loaded.shape, (10, 384))
        np.testing.assert_array_equal(loaded, arr)

    def test_corruption_detected(self):
        write_embedding_file(self.p, np.ones((4, 8), dtype=np.float32))
        with open(self.p, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            f.write(b"\xff")
        with self.assertRaisesRegex(InterfaceFileError, "checksum mismatch"):
            read_embedding_file(self.p)

    def test_truncation_detected(self):
        write_embedding_file(self.p, np.ones((4, 8), dtype=np.float32))
        with open(self.p, "rb") as f:
            content = f.read()
        with open(self.p, "wb") as f:
            f.write(content[:-10])
        with self.assertRaisesRegex(InterfaceFileError, "payload is"):
            read_embedding_file(self.p)


class TestRegistry(unittest.TestCase):
    def test_update_is_idempotent_replace(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "registry.json")
            entry = {"semester": "FA26", "chunk_count": 5}
            update_registry(p, "CS101", entry)
            update_registry(p, "CS101", {"semester": "FA26", "chunk_count": 9})
            update_registry(p, "CS202", entry)
            courses = read_registry(p)
            self.assertEqual(set(courses), {"CS101", "CS202"})
            self.assertEqual(courses["CS101"]["chunk_count"], 9)


if __name__ == "__main__":
    unittest.main()
