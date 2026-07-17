import os
import tempfile
import unittest

import numpy as np

from brain.detection import (
    DetectionError,
    build_all_signatures,
    build_signature,
    detect_folder,
    infer_semester,
    load_signatures,
    score_file,
    _lexical_cosine,
)
from brain.features import HashEmbedder
from brain.interface_files import (
    Chunk,
    read_registry,
    update_registry,
    write_chunk_file,
    write_embedding_file,
)


DB_TEXTS = [f"cs220 database normalization keys schema relation tables v{i}"
            for i in range(14)]
OOP_TEXTS = [f"cs210 inheritance polymorphism class object method java v{i}"
             for i in range(14)]


def make_course(data_dir, course, texts, embedder):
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
    update_registry(os.path.join(data_dir, "registry.json"), course, {
        "semester": "test",
        "index_paths": {"chunks": f"courses/{course}/chunks.jsonl",
                        "embeddings": f"courses/{course}/embeddings.bin"},
        "chunk_count": len(chunks), "last_indexed": "2026-07-16T00:00:00Z",
        "format_version": 1})


class TestLexicalCosine(unittest.TestCase):
    def test_shared_vocabulary_scores_high(self):
        top = {"normalization": 0.5, "keys": 0.3, "schema": 0.2}
        near = {"normalization": 2, "keys": 1}
        far = {"inheritance": 3, "polymorphism": 2}
        self.assertGreater(_lexical_cosine(near, top),
                           _lexical_cosine(far, top))
        self.assertEqual(_lexical_cosine({}, top), 0.0)
        self.assertEqual(_lexical_cosine(near, {}), 0.0)


class TestSemesterInference(unittest.TestCase):
    def test_year_and_season_from_paths(self):
        samples = [{"rel": "Fall 2026/wk1.pdf", "text": "intro"},
                   {"rel": "Fall 2026/wk2.pdf", "text": "more in 2026"}]
        self.assertEqual(infer_semester(samples), "Fall 2026")

    def test_no_signal_is_unknown(self):
        self.assertEqual(
            infer_semester([{"rel": "a.pdf", "text": "no dates here"}]),
            "unknown")


class TestSignaturesAndDetection(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self.data_dir = "data"
        self.embedder = HashEmbedder(dimension=48)
        make_course(self.data_dir, "DBS", DB_TEXTS, self.embedder)
        make_course(self.data_dir, "OOP", OOP_TEXTS, self.embedder)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_build_signature_shape_and_aliases(self):
        sig = build_signature("DBS", self.data_dir)
        self.assertEqual(sig["embedding_dimension"], 48)
        self.assertEqual(len(sig["embedding_centroid"]), 48)
        self.assertAlmostEqual(
            float(np.linalg.norm(sig["embedding_centroid"])), 1.0, places=4)
        self.assertIn("cs220", sig["aliases"])   # mined course code
        self.assertIn("dbs", sig["aliases"])      # course id
        self.assertIn("normalization", sig["top_terms"])

    def test_build_all_persists_and_loads(self):
        build_all_signatures(self.data_dir)
        sigs = load_signatures(self.data_dir)
        self.assertEqual(set(sigs), {"DBS", "OOP"})
        # Persisted in the registry, forward-tolerant extra field.
        registry = read_registry(os.path.join(self.data_dir, "registry.json"))
        self.assertIn("signature", registry["DBS"])

    def test_unknown_course_fails_loud(self):
        with self.assertRaises(DetectionError):
            build_signature("GHOST", self.data_dir)

    def test_signature_scoring_ranks_right_course_first(self):
        build_all_signatures(self.data_dir)
        sigs = load_signatures(self.data_dir)
        text = "database normalization schema keys and relation tables"
        counts = {}
        for tok in text.split():
            counts[tok] = counts.get(tok, 0) + 1
        sample = {"rel": "mystery.pdf", "text": text, "counts": counts,
                  "alias_tokens": set(counts),
                  "embedding": np.asarray(self.embedder.embed([text])[0],
                                          dtype=np.float64)}
        ranked = score_file(sample, sigs)
        self.assertEqual(ranked[0]["course"], "DBS")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def _write_folder(self, files: dict) -> str:
        folder = os.path.join(self._tmp.name, "incoming")
        os.makedirs(folder, exist_ok=True)
        # Use .md (parsed as text) so no OCR/binary parsing is needed.
        import brain.parsers as parsers
        self.assertIn(".txt", parsers.PARSERS)
        for name, text in files.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(text)
        return folder

    def test_alias_hit_assigns_directly(self):
        build_all_signatures(self.data_dir)
        folder = self._write_folder({
            "lec.txt": "This CS220 lecture covers database normalization "
                       "and keys in detail across many relations and tables."})
        result = detect_folder(folder, self.data_dir, self.embedder)
        self.assertIn("DBS", result["matched"])
        self.assertEqual(result["matched"]["DBS"][0]["method"], "alias")

    def test_signature_match_without_alias(self):
        build_all_signatures(self.data_dir)
        # No course code, but clearly OOP vocabulary.
        folder = self._write_folder({
            "notes.txt": "inheritance and polymorphism let a class extend "
                         "another class; objects call methods in java."})
        result = detect_folder(folder, self.data_dir, self.embedder)
        self.assertIn("OOP", result["matched"])
        self.assertEqual(result["matched"]["OOP"][0]["method"], "signature")

    def test_unrelated_files_become_new_course(self):
        build_all_signatures(self.data_dir)
        folder = self._write_folder({
            f"chem{i}.txt": "organic chemistry benzene alkane reaction "
                            "molecule bond electron valence orbital compound"
            for i in range(6)})
        result = detect_folder(folder, self.data_dir, self.embedder)
        self.assertEqual(len(result["matched"]), 0)
        self.assertGreaterEqual(len(result["new_courses"]), 1)
        self.assertEqual(sum(g["count"] for g in result["new_courses"]), 6)

    def test_no_signatures_proposes_everything_new(self):
        # Signatures never built → every file is unmatched → new courses.
        folder = self._write_folder({
            f"f{i}.txt": "some lecture content about a brand new subject area"
            for i in range(6)})
        result = detect_folder(folder, self.data_dir, self.embedder)
        self.assertEqual(result["known_courses"], [])
        self.assertEqual(len(result["matched"]), 0)
        self.assertGreaterEqual(len(result["new_courses"]), 1)

    def test_unparsable_file_is_skipped_not_fatal(self):
        build_all_signatures(self.data_dir)
        folder = self._write_folder({
            "lec.txt": "CS220 database normalization keys schema relations"})
        # A file type with no parser lands in skipped.
        with open(os.path.join(folder, "archive.zip"), "wb") as f:
            f.write(b"\x00\x01\x02")
        result = detect_folder(folder, self.data_dir, self.embedder)
        self.assertTrue(any(s["file"] == "archive.zip"
                            for s in result["skipped"]))

    def test_missing_folder_fails_loud(self):
        with self.assertRaises(DetectionError):
            detect_folder("does-not-exist", self.data_dir, self.embedder)


if __name__ == "__main__":
    unittest.main()
