import os
import tempfile
import unittest

from brain.interface_files import Chunk, write_chunk_file
from brain.digest import DigestError, format_digest, topic_chunks, topic_digest


def _write(course, chunks):
    path = os.path.join("data", "courses", course, "chunks.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_chunk_file(path, chunks)


class TestTopicDigest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._cwd)

    def test_topic_filter(self):
        _write("DBS", [
            Chunk(chunk_id="a", course_id="DBS", doc_type="lecture",
                  source_file="l.pdf", page_or_slide="1",
                  text="Normalization is about redundancy.", topic_tags=["normalization"]),
            Chunk(chunk_id="b", course_id="DBS", doc_type="lecture",
                  source_file="l.pdf", page_or_slide="2",
                  text="Keys identify rows uniquely.", topic_tags=["keys"]),
        ])
        picked = topic_chunks("DBS", "normalization", data_dir="data")
        self.assertEqual([c.chunk_id for c in picked], ["a"])

    def test_digest_uses_injected_textrank(self):
        _write("DBS", [
            Chunk(chunk_id=f"c{i}", course_id="DBS", doc_type="lecture",
                  source_file="l.pdf", page_or_slide=str(i),
                  text=f"Sentence {i} explains normalization.",
                  topic_tags=["normalization"])
            for i in range(3)])
        fake_rank = lambda chunks, n_sentences=6, reorder=True: [
            "picked sentence"] * min(n_sentences, len(chunks))
        report = topic_digest("DBS", "normalization", sentences=2,
                              data_dir="data", _textrank=fake_rank)
        self.assertEqual(report["sentences"], ["picked sentence"] * 2)
        self.assertEqual(report["chunk_count"], 3)
        self.assertGreater(report["reading_minutes"], 0.0)
        text = format_digest(report)
        self.assertIn("normalization", text)
        self.assertIn("1. picked sentence", text)

    def test_unknown_topic_fails_loud_with_hint(self):
        _write("DBS", [
            Chunk(chunk_id="a", course_id="DBS", doc_type="lecture",
                  source_file="l.pdf", page_or_slide="1",
                  text="text here", topic_tags=["keys"])])
        with self.assertRaisesRegex(DigestError, "no chunks tagged"):
            topic_digest("DBS", "normalization", data_dir="data")

    def test_missing_course_fails_loud(self):
        with self.assertRaisesRegex(DigestError, "no chunk file"):
            topic_digest("GHOST", "anything", data_dir="data")


if __name__ == "__main__":
    unittest.main()
