import os
import tempfile
import unittest

from brain.chunking import ChunkPiece, chunk_units, make_chunk_id
from brain.cleaning import clean_text
from brain.features import HashEmbedder
from brain.ingest import ingest_folder
from brain.interface_files import read_chunk_file, read_embedding_file, read_registry
from brain.parsers import ParsedUnit


class TestCleaning(unittest.TestCase):
    def test_hyphenated_line_breaks_joined(self):
        self.assertEqual(clean_text("data-\nbase systems"), "database systems")

    def test_bullets_and_whitespace_collapsed(self):
        cleaned = clean_text("• First   point\n\n\n• Second\t point")
        self.assertEqual(cleaned, "First point\nSecond point")

    def test_control_chars_stripped(self):
        self.assertEqual(clean_text("a\x00b\x0cc"), "a b c")


class TestChunking(unittest.TestCase):
    def test_short_unit_is_one_chunk(self):
        units = [ParsedUnit("slide 1", "normalization removes redundancy from tables")]
        pieces = chunk_units(units)
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0].page_or_slide, "slide 1")

    def test_long_unit_split_at_sentence_boundaries(self):
        sentence = "The quick brown fox jumps over the lazy dog again. "
        units = [ParsedUnit("page 3", sentence * 80)]  # ~800 words
        pieces = chunk_units(units, max_tokens=300)
        self.assertGreater(len(pieces), 1)
        for p in pieces:
            self.assertLessEqual(len(p.text.split()), 300)
            self.assertEqual(p.page_or_slide, "page 3")

    def test_tiny_fragments_dropped_and_empty_units_skipped(self):
        units = [ParsedUnit("page 1", "too small"), ParsedUnit("page 2", "")]
        self.assertEqual(chunk_units(units), [])

    def test_chunk_ids_deterministic(self):
        a = make_chunk_id("CS101", "l.pdf", "page 1", 0, "same text")
        b = make_chunk_id("CS101", "l.pdf", "page 1", 0, "same text")
        c = make_chunk_id("CS101", "l.pdf", "page 1", 0, "different text")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class TestIngestEndToEnd(unittest.TestCase):
    """Folder of .txt notes → interface files, via the dev hash embedder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "material")
        self.data = os.path.join(self.tmp.name, "data")
        os.makedirs(self.src)
        with open(os.path.join(self.src, "lecture_notes.txt"), "w", encoding="utf-8") as f:
            f.write("Normalization reduces redundancy in relational databases. "
                    "First normal form requires atomic values in every column.")
        with open(os.path.join(self.src, "quiz_one.txt"), "w", encoding="utf-8") as f:
            f.write("Question one asks about primary keys and foreign keys in SQL.")
        with open(os.path.join(self.src, "diagram.xyz"), "w", encoding="utf-8") as f:
            f.write("binary-ish")

    def ingest(self):
        return ingest_folder(self.src, "DBS", "FA26", self.data, HashEmbedder(dimension=32))

    def test_ingest_writes_aligned_interface_files(self):
        report = self.ingest()
        statuses = {f.path: f.status for f in report.files}
        self.assertEqual(statuses["lecture_notes.txt"], "parsed")
        self.assertEqual(statuses["quiz_one.txt"], "parsed")
        self.assertEqual(statuses["diagram.xyz"], "unsupported")  # reported by name

        chunks = read_chunk_file(os.path.join(self.data, "courses", "DBS", "chunks.jsonl"))
        emb = read_embedding_file(os.path.join(self.data, "courses", "DBS", "embeddings.bin"))
        self.assertEqual(len(chunks), report.chunk_count)
        self.assertEqual(emb.shape, (len(chunks), 32))  # row alignment invariant

        doc_types = {c.source_file: c.doc_type for c in chunks}
        self.assertEqual(doc_types["quiz_one.txt"], "quiz")  # inferred from name

        courses = read_registry(os.path.join(self.data, "registry.json"))
        self.assertEqual(courses["DBS"]["chunk_count"], len(chunks))
        self.assertEqual(courses["DBS"]["embedding_dimension"], 32)

    def test_add_quiz_records_and_replaces(self):
        from brain.interface_files import InterfaceFileError
        from brain.quizzes import add_quiz, read_quizzes

        self.ingest()
        entry = add_quiz(self.data, "DBS", "quiz_one.txt", "quiz",
                         "2026-07-01", 7, 10)
        self.assertGreater(len(entry["question_chunk_ids"]), 0)

        # Idempotent: re-recording the same assessment replaces, not appends.
        add_quiz(self.data, "DBS", "quiz_one.txt", "quiz", "2026-07-01", 8, 10)
        quizzes = read_quizzes(self.data, "DBS")
        self.assertEqual(len(quizzes), 1)
        self.assertEqual(quizzes[0]["marks_obtained"], 8)

        # Unknown source file fails loud, naming the ingested quiz files.
        with self.assertRaisesRegex(InterfaceFileError, "quiz_one.txt"):
            add_quiz(self.data, "DBS", "missing.txt", "quiz", "2026-07-01", 5, 10)
        # Nonsense marks are rejected.
        with self.assertRaisesRegex(InterfaceFileError, "not sensible"):
            add_quiz(self.data, "DBS", "quiz_one.txt", "quiz", "2026-07-01", 12, 10)

    def test_reingest_is_idempotent(self):
        first = self.ingest()
        second = self.ingest()
        self.assertEqual(first.chunk_count, second.chunk_count)
        chunks1 = read_chunk_file(os.path.join(self.data, "courses", "DBS", "chunks.jsonl"))
        ids = [c.chunk_id for c in chunks1]
        self.assertEqual(len(ids), len(set(ids)))
        courses = read_registry(os.path.join(self.data, "registry.json"))
        self.assertEqual(list(courses), ["DBS"])  # replaced, not duplicated

    def test_reingest_preserves_user_authored_files(self):
        from brain.quizzes import add_quiz, read_quizzes

        self.ingest()
        add_quiz(self.data, "DBS", "quiz_one.txt", "quiz", "2026-07-01", 7, 10)
        graph_path = os.path.join(self.data, "courses", "DBS", "concept_graph.json")
        with open(graph_path, "w", encoding="utf-8") as f:
            f.write("{}")  # stand-in for hand-written prerequisite edges

        self.ingest()  # replaces generated data...
        quizzes = read_quizzes(self.data, "DBS")
        self.assertEqual(len(quizzes), 1)  # ...but never the user's quiz marks
        self.assertEqual(quizzes[0]["marks_obtained"], 7)
        self.assertTrue(os.path.exists(graph_path))


if __name__ == "__main__":
    unittest.main()
