import json
import os
import tempfile
import unittest
import zipfile

import numpy as np

from brain.features import HashEmbedder
from brain.interface_files import (
    Chunk,
    read_registry,
    update_registry,
    write_chunk_file,
    write_embedding_file,
    write_json_family,
)
from brain.packaging import (
    PackageError,
    export_package,
    import_package,
    read_manifest,
)


def make_course(data_dir, course, texts, embedder, with_extras=True,
                with_personal=True):
    course_dir = os.path.join(data_dir, "courses", course)
    os.makedirs(course_dir, exist_ok=True)
    chunks = [Chunk(chunk_id=f"{course}-c{i:02d}", course_id=course,
                    doc_type="lecture", source_file=f"{course}.pdf",
                    page_or_slide=str(i), text=t, topic_tags=[],
                    ocr_confidence=None)
              for i, t in enumerate(texts)]
    write_chunk_file(os.path.join(course_dir, "chunks.jsonl"), chunks)
    write_embedding_file(os.path.join(course_dir, "embeddings.bin"),
                         embedder.embed(texts))
    if with_extras:
        write_json_family(os.path.join(course_dir, "topics.json"),
                          json.dumps({"topics": ["t"], "centroids": {},
                                      "labels": []}).encode("utf-8"), "topics")
    if with_personal:
        # These must NOT travel in a package.
        write_json_family(os.path.join(course_dir, "quizzes.json"),
                          json.dumps({"assessments": []}).encode("utf-8"),
                          "quiz")
        with open(os.path.join(course_dir, "engine_index.bin"), "wb") as f:
            f.write(b"CACHE-not-for-export")
    update_registry(os.path.join(data_dir, "registry.json"), course, {
        "semester": "Spring 2026",
        "index_paths": {"chunks": f"courses/{course}/chunks.jsonl",
                        "embeddings": f"courses/{course}/embeddings.bin",
                        "tfidf_vocab": f"courses/{course}/tfidf_vocab.json"},
        "chunk_count": len(chunks), "last_indexed": "2026-07-16T00:00:00Z",
        "format_version": 1, "embedding_model": "dev-hash-embedder",
        "embedding_dimension": int(embedder.embed(texts).shape[1])})
    return chunks


class TestPackaging(unittest.TestCase):
    TEXTS = [f"normalization keys schema tables relation v{i}" for i in range(12)]

    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self.embedder = HashEmbedder(dimension=32)
        self.chunks = make_course("data", "DBS", self.TEXTS, self.embedder)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_export_manifest_and_excludes_personal(self):
        summary = export_package("DBS", "DBS.madad")
        self.assertTrue(os.path.exists("DBS.madad"))
        with zipfile.ZipFile("DBS.madad") as z:
            names = set(z.namelist())
        self.assertIn("chunks.jsonl", names)
        self.assertIn("embeddings.bin", names)
        self.assertIn("topics.json", names)
        # Personal / rebuildable data must be absent.
        self.assertNotIn("quizzes.json", names)
        self.assertNotIn("engine_index.bin", names)

        manifest = read_manifest("DBS.madad")
        self.assertEqual(manifest["course_id"], "DBS")
        self.assertEqual(manifest["embedding_model"]["dimension"], 32)
        self.assertIn("chunks.jsonl", manifest["entries"])
        self.assertFalse(manifest["includes_sources"])

    def test_round_trip_new_course_id(self):
        export_package("DBS", "DBS.madad")
        summary = import_package("DBS.madad", course_id="DBS_COPY")
        self.assertEqual(summary["course"], "DBS_COPY")
        self.assertEqual(summary["chunk_count"], len(self.chunks))

        registry = read_registry(os.path.join("data", "registry.json"))
        self.assertIn("DBS_COPY", registry)
        self.assertEqual(registry["DBS_COPY"]["embedding_dimension"], 32)
        # Files landed and are byte-faithful.
        from brain.interface_files import read_chunk_file
        imported = read_chunk_file(
            os.path.join("data", "courses", "DBS_COPY", "chunks.jsonl"))
        self.assertEqual([c.chunk_id for c in imported],
                         [c.chunk_id for c in self.chunks])
        # Personal files were never created for the imported course.
        self.assertFalse(os.path.exists(
            os.path.join("data", "courses", "DBS_COPY", "quizzes.json")))

    def test_import_into_fresh_data_dir(self):
        export_package("DBS", "DBS.madad")
        os.makedirs("elsewhere")
        summary = import_package("DBS.madad", data_dir="elsewhere")
        self.assertEqual(summary["course"], "DBS")
        registry = read_registry(os.path.join("elsewhere", "registry.json"))
        self.assertIn("DBS", registry)

    def test_import_is_idempotent(self):
        export_package("DBS", "DBS.madad")
        import_package("DBS.madad", course_id="DBS_COPY")
        # Second import replaces cleanly, no leftover temp dir, same result.
        summary = import_package("DBS.madad", course_id="DBS_COPY")
        self.assertEqual(summary["chunk_count"], len(self.chunks))
        self.assertFalse(os.path.exists(
            os.path.join("data", "courses", "DBS_COPY.import.tmp")))

    def test_corrupt_entry_rejected(self):
        export_package("DBS", "DBS.madad")
        # Tamper with chunks.jsonl but keep the manifest's old CRC.
        with zipfile.ZipFile("DBS.madad") as z:
            items = {n: z.read(n) for n in z.namelist()}
        items["chunks.jsonl"] += b"\n{corrupted}\n"
        with zipfile.ZipFile("DBS.madad", "w") as z:
            for n, data in items.items():
                z.writestr(n, data)
        with self.assertRaises(PackageError) as ctx:
            import_package("DBS.madad", course_id="DBS_BAD")
        self.assertIn("corrupt", str(ctx.exception).lower())
        # Nothing partial left behind.
        self.assertFalse(os.path.exists(
            os.path.join("data", "courses", "DBS_BAD")))

    def test_version_too_new_rejected(self):
        export_package("DBS", "DBS.madad")
        with zipfile.ZipFile("DBS.madad") as z:
            items = {n: z.read(n) for n in z.namelist()}
        manifest = json.loads(items["manifest.json"])
        manifest["min_reader_version"] = 999
        items["manifest.json"] = json.dumps(manifest).encode("utf-8")
        with zipfile.ZipFile("DBS.madad", "w") as z:
            for n, data in items.items():
                z.writestr(n, data)
        with self.assertRaises(PackageError) as ctx:
            read_manifest("DBS.madad")
        self.assertIn("newer Madad", str(ctx.exception))

    def test_non_package_files_rejected(self):
        with open("random.madad", "wb") as f:
            f.write(b"not a zip at all")
        with self.assertRaises(PackageError):
            read_manifest("random.madad")
        # A valid zip without a manifest.
        with zipfile.ZipFile("plain.zip", "w") as z:
            z.writestr("hello.txt", "hi")
        with self.assertRaises(PackageError) as ctx:
            read_manifest("plain.zip")
        self.assertIn("manifest", str(ctx.exception).lower())

    def test_export_unknown_course_fails_loud(self):
        with self.assertRaises(PackageError) as ctx:
            export_package("GHOST", "GHOST.madad")
        self.assertIn("GHOST", str(ctx.exception))

    def test_dimension_mismatch_rejected(self):
        export_package("DBS", "DBS.madad")
        with zipfile.ZipFile("DBS.madad") as z:
            items = {n: z.read(n) for n in z.namelist()}
        manifest = json.loads(items["manifest.json"])
        manifest["embedding_model"]["dimension"] = 999  # lie about the dim
        items["manifest.json"] = json.dumps(manifest).encode("utf-8")
        with zipfile.ZipFile("DBS.madad", "w") as z:
            for n, data in items.items():
                z.writestr(n, data)
        with self.assertRaises(PackageError) as ctx:
            import_package("DBS.madad", course_id="DBS_DIM")
        self.assertIn("dimension", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
