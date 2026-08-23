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


class TestIcs(unittest.TestCase):
    def test_minimal_calendar_structure(self):
        from brain.ics import build_calendar

        cal = build_calendar([{"date": "2026-09-01", "title": "Revise keys",
                               "minutes": 45}])
        self.assertTrue(cal.startswith("BEGIN:VCALENDAR\r\n"))
        self.assertIn("VERSION:2.0", cal)
        self.assertIn("DTSTART;VALUE=DATE:20260901", cal)
        self.assertIn("DTEND;VALUE=DATE:20260902", cal)
        self.assertIn("SUMMARY:Revise keys", cal)
        self.assertIn("planned 45 min", cal)
        self.assertTrue(cal.endswith("END:VCALENDAR\r\n"))

    def test_text_escaping(self):
        from brain.ics import build_calendar

        cal = build_calendar([{"date": "2026-09-01",
                               "title": "keys; normalization, ACID"}])
        self.assertIn("SUMMARY:keys\\; normalization\\, ACID", cal)

    def test_long_lines_folded(self):
        from brain.ics import build_calendar

        cal = build_calendar([{"date": "2026-09-01",
                               "description": "x" * 400}])
        for line in cal.split("\r\n"):
            if line:
                self.assertLessEqual(len(line.encode("utf-8")), 75)

    def test_bad_date_fails_loud(self):
        from brain.ics import IcsError, build_calendar
        with self.assertRaises(IcsError):
            build_calendar([{"date": "01-09-2026", "title": "x"}])

    def test_write_to_disk(self):
        from brain.ics import write_calendar

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = write_calendar(
            [{"date": "2026-09-01", "title": "s"}],
            os.path.join(tmp.name, "sub", "plan.ics"))
        with open(path, encoding="utf-8") as f:
            body = f.read()
        self.assertIn("BEGIN:VEVENT", body)


class TestWeeklyReport(_Tmp):
    def test_report_sections_render(self):
        from brain.report import weekly_report
        from brain.util import log_activity

        log_activity("query", data_dir="data", detail="DBS: q1")
        log_activity("practice", data_dir="data")
        md = weekly_report(course="", data_dir="data")
        self.assertIn("# Study report", md)
        self.assertIn("Study streak:", md)
        self.assertIn("Sessions this week:", md)
        self.assertIn("query", md)
        self.assertIn("practice", md)

    def test_save(self):
        from brain.report import save_report, weekly_report

        path = save_report(weekly_report(course=""), "reports/w.md")
        self.assertTrue(os.path.exists(path))


class TestBootstrapAndGate(unittest.TestCase):
    def test_clear_difference_is_significant(self):
        from brain.metrics import paired_bootstrap

        a = [0.8] * 20
        b = [0.4] * 20
        res = paired_bootstrap(a, b, iters=500, seed=7)
        self.assertAlmostEqual(res["mean_delta"], 0.4)
        self.assertEqual(res["p_value"], 0.0)

    def test_all_zero_deltas_report_no_evidence(self):
        from brain.metrics import paired_bootstrap

        res = paired_bootstrap([0.5] * 4, [0.5] * 4, iters=200)
        self.assertEqual(res["p_value"], 1.0)
        self.assertEqual(res["mean_delta"], 0.0)

    def test_gate_detects_regression(self):
        from brain.evaluation import check_gate

        baseline = {"hybrid": {"recall_at_k": 0.90, "ndcg_at_k": 0.80,
                               "map": 0.75}}
        report = {"modes": {"hybrid": {"recall_at_k": 0.85,
                                       "ndcg_at_k": 0.79,
                                       "map": 0.76}}}
        regressions = check_gate(report, baseline, max_regression=0.02)
        self.assertEqual(len(regressions), 1)
        self.assertEqual(regressions[0]["metric"], "recall_at_k")

        ok = check_gate({"modes": {"hybrid": baseline["hybrid"]}},
                        baseline)
        self.assertEqual(ok, [])

    def test_compare_modes_uses_per_question_rows(self):
        from brain.evaluation import compare_modes, format_comparison

        report = {"modes": {
            "a": {"per_question": [{"file": "q1", "recall": 1.0},
                                   {"file": "q2", "recall": 1.0}]},
            "b": {"per_question": [{"file": "q1", "recall": 0.0},
                                   {"file": "q2", "recall": 0.0}]},
        }}
        comp = compare_modes(report, "a", "b", metric="recall", iters=100)
        self.assertEqual(comp["queries"], 2)
        self.assertEqual(comp["mean_delta"], 1.0)
        text = format_comparison(comp)
        self.assertIn("a vs b on recall", text)


if __name__ == "__main__":
    unittest.main()
