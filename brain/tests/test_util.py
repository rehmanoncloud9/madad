import os
import tempfile
import unittest

from brain.util import (current_streak, log_activity, read_activity,
                        reading_minutes, results_to_markdown, save_markdown)


class TestReadingMinutes(unittest.TestCase):
    def test_scales_with_words(self):
        one_page = reading_minutes(" ".join(["word"] * 220))
        self.assertAlmostEqual(one_page, 1.0, places=6)
        self.assertGreater(reading_minutes(" ".join(["w"] * 1100)), 4.0)

    def test_empty_is_zero(self):
        self.assertEqual(reading_minutes(""), 0.0)

    def test_tiny_text_not_zero(self):
        self.assertGreater(reading_minutes("one two"), 0.0)


class TestMarkdownExport(unittest.TestCase):
    def test_results_rendered_with_scores(self):
        response = {"mode": "hybrid", "course": "DBS", "results": [
            {"source_file": "lec1.pdf", "page_or_slide": "p3",
             "score": 0.87, "snippet": "line one\nline two"},
        ]}
        md = results_to_markdown("normal forms", response)
        self.assertIn("# Study notes", md)
        self.assertIn("lec1.pdf (p3) — score 0.870", md)
        self.assertIn("line one line two", md)  # newlines flattened

    def test_scores_optional_and_file_written(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = save_markdown(
            results_to_markdown("q", {"results": []}, include_scores=False),
            os.path.join(tmpdir.name, "sub", "notes.md"))
        self.assertTrue(os.path.exists(path))
        with open(path, encoding="utf-8") as f:
            body = f.read()
        self.assertNotIn("score", body)


class TestActivityLog(unittest.TestCase):
    def _in_tmp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, cwd)
        return tmp.name

    def test_append_read_round_trip(self):
        self._in_tmp()
        log_activity("query", data_dir="data", detail="DBS: normalization")
        log_activity("practice", data_dir="data")
        entries = read_activity(data_dir="data")
        self.assertEqual([e["kind"] for e in entries], ["query", "practice"])
        self.assertEqual(entries[0]["detail"], "DBS: normalization")

    def test_no_log_reads_empty(self):
        self._in_tmp()
        self.assertEqual(read_activity(data_dir="data"), [])

    def test_torn_line_ignored(self):
        self._in_tmp()
        log_activity("query", data_dir="data")
        with open("data/personal/activity.jsonl", "a") as f:
            f.write('{"date": "2026-08-21", "kind": "trun')  # crash mid-write
        entries = read_activity(data_dir="data")
        self.assertEqual(len(entries), 1)

    def test_streak_counts_consecutive_days(self):
        self._in_tmp()
        for day in ("2026-08-19", "2026-08-20", "2026-08-21"):
            log_activity("query", data_dir="data")
            # rewrite the date to control the clock
            lines = open("data/personal/activity.jsonl").readlines()
            lines[-1] = lines[-1].replace('"2026-08-2', '"2026-08-2')
            import json as _json
            entry = _json.loads(lines[-1])
            entry["date"] = day
            entry["ts"] = day + "T10:00:00Z"
            lines[-1] = _json.dumps(entry) + "\n"
            open("data/personal/activity.jsonl", "w").writelines(lines)
        self.assertEqual(current_streak(data_dir="data",
                                        today="2026-08-21"), 3)
        # Streak survives until the missed day is actually over.
        self.assertEqual(current_streak(data_dir="data",
                                        today="2026-08-22"), 3)
        self.assertEqual(current_streak(data_dir="data",
                                        today="2026-08-23"), 0)


if __name__ == "__main__":
    unittest.main()
