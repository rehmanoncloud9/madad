import os
import tempfile
import unittest

from brain.interface_files import Chunk, write_chunk_file
from brain.dedupe import DedupeError, find_duplicates


def _write(course, chunks):
    path = os.path.join("data", "courses", course, "chunks.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_chunk_file(path, chunks)


class TestDedupe(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._cwd)

    def test_exact_duplicates_grouped(self):
        _write("DBS", [
            Chunk(chunk_id="a", course_id="DBS", doc_type="lecture",
                  source_file="l.pdf", page_or_slide="1",
                  text="Normalization reduces redundancy."),
            Chunk(chunk_id="b", course_id="DBS", doc_type="lecture",
                  source_file="l2.pdf", page_or_slide="9",
                  text="Normalization  REDUCES redundancy!"),  # same normalized
            Chunk(chunk_id="c", course_id="DBS", doc_type="notes",
                  source_file="n.docx", page_or_slide="1",
                  text="Different content entirely about keys."),
        ])
        report = find_duplicates("DBS", data_dir="data")
        self.assertEqual(report["chunks"], 3)
        self.assertEqual(len(report["duplicate_groups"]), 1)
        self.assertEqual(report["duplicate_groups"][0], ["a", "b"])
        self.assertEqual(report["duplicate_chunks"], 1)
        # 'Normalization reduces redundancy' = 3 words wasted on the copy.
        self.assertEqual(report["wasted_words"], 3)

    def test_clean_course_has_no_groups(self):
        _write("OOP", [
            Chunk(chunk_id=f"c{i}", course_id="OOP", doc_type="lecture",
                  source_file=f"l{i}.pdf", page_or_slide="1",
                  text=f"Unique lesson number {i} about polymorphism.")
            for i in range(4)])
        report = find_duplicates("OOP", data_dir="data")
        self.assertEqual(report["duplicate_groups"], [])

    def test_missing_course_fails_loud(self):
        with self.assertRaisesRegex(DedupeError, "no chunk file"):
            find_duplicates("GHOST", data_dir="data")


if __name__ == "__main__":
    unittest.main()
