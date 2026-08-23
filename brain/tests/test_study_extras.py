import os
import tempfile
import unittest


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._cwd)


class TestSparklineAndCitation(_Tmp):
    def test_sparkline_basics(self):
        from brain.study import _BLOCKS, mastery_sparkline

        self.assertEqual(mastery_sparkline([]), "")
        self.assertEqual(mastery_sparkline([0.5, 0.5]), _BLOCKS[3] * 2)
        rising = mastery_sparkline([0.1, 0.5, 0.9])
        self.assertEqual(len(rising), 3)
        self.assertEqual(rising[0], _BLOCKS[0])
        self.assertEqual(rising[-1], _BLOCKS[-1])

    def test_citation_line(self):
        from brain.study import format_citation

        class C:
            course_id = "DBS"
            doc_type = "lecture"
            page_or_slide = "slide 7"
            source_file = "final2025.pdf"

        line = format_citation(C())
        self.assertIn("DBS (2025)", line)
        self.assertIn("lecture slides, slide 7", line)
        self.assertIn("final2025.pdf", line)


class TestReadlist(_Tmp):
    def test_fifo_queue(self):
        from brain.study import add_to_readlist, list_readlist, pop_readlist

        add_to_readlist("DBS", "c2", note="before exam", data_dir="data")
        add_to_readlist("OOP", "c9", data_dir="data")
        self.assertEqual(len(list_readlist(data_dir="data")), 2)
        self.assertEqual(len(list_readlist(course="DBS", data_dir="data")), 1)

        taken = pop_readlist(data_dir="data", n=1)
        self.assertEqual(taken[0]["chunk_id"], "c2")  # FIFO
        self.assertEqual(taken[0]["note"], "before exam")
        rest = list_readlist(data_dir="data")
        self.assertEqual(rest[0]["chunk_id"], "c9")

    def test_empty_chunk_id_rejected(self):
        from brain.study import StudyError, add_to_readlist
        with self.assertRaises(StudyError):
            add_to_readlist("DBS", "  ", data_dir="data")


class TestUpcoming(_Tmp):
    def test_countdown_and_window(self):
        import datetime
        import json as _json
        import time as _time
        import zlib as _zlib

        from brain.study import StudyError, upcoming_assessments

        today = _time.strftime("%Y-%m-%d")

        def wrap(payload: bytes) -> bytes:
            hdr = {"format_version": 1,
                   "checksum": _zlib.crc32(payload) & 0xFFFFFFFF,
                   "created_at": f"{today}T00:00:00Z"}
            return (_json.dumps(hdr) + "\n").encode() + payload

        soon = (datetime.date.today() + datetime.timedelta(days=2)).isoformat()
        far = (datetime.date.today() + datetime.timedelta(days=40)).isoformat()
        doc = {"assessments": [
            {"assessment_id": "A", "course_id": "DBS", "type": "quiz",
             "title": "Quiz 3", "date": soon, "marks_obtained": None},
            {"assessment_id": "B", "course_id": "DBS", "type": "final",
             "title": "Final", "date": far, "marks_obtained": None},
            {"assessment_id": "C", "course_id": "DBS", "type": "quiz",
             "title": "old taken", "date": "2026-01-01",
             "marks_obtained": 8},
        ]}
        path = "data/courses/DBS/quizzes.json"
        os.makedirs("data/courses/DBS", exist_ok=True)
        with open(path, "wb") as f:
            f.write(wrap(_json.dumps(doc).encode()))

        rows = upcoming_assessments("DBS", data_dir="data", within_days=14)
        self.assertEqual([r["assessment_id"] for r in rows], ["A"])
        self.assertEqual(rows[0]["days_left"], 2)

        rows_all = upcoming_assessments("DBS", data_dir="data")
        self.assertEqual([r["assessment_id"] for r in rows_all], ["A", "B"])

        # Missing quiz files are tolerated by contract (A.6): an unknown
        # course simply has nothing upcoming.
        self.assertEqual(upcoming_assessments("GHOST", data_dir="data"), [])


class TestGlossary(_Tmp):
    def test_definitions_mined_to_markdown(self):
        from brain.interface_files import Chunk, write_chunk_file
        from brain.study import glossary_entries, glossary_markdown

        chunk = Chunk(chunk_id="g1", course_id="DBS", doc_type="lecture",
                      source_file="l.pdf", page_or_slide="1",
                      topic_tags=["keys"],
                      text=("A primary key is a column that uniquely "
                            "identifies each row in a table.\n"
                            "An index is a structure that speeds up "
                            "lookups."))
        path = "data/courses/DBS/chunks.jsonl"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_chunk_file(path, [chunk])

        entries = glossary_entries("DBS", data_dir="data")
        self.assertTrue(any("primary key" in q.lower() for q, _ in entries))
        md = glossary_markdown("DBS", data_dir="data")
        self.assertIn("# Glossary", md)
        self.assertIn("primary key", md)


if __name__ == "__main__":
    unittest.main()
