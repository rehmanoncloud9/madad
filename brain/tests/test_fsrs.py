import unittest

from brain import fsrs


class TestForgettingCurve(unittest.TestCase):
    def test_retrievability_is_90pct_at_one_stability(self):
        # FSRS-4.5 construction: R(S, S) == 0.9 exactly.
        self.assertAlmostEqual(fsrs.retrievability(10.0, 10.0), 0.9, places=6)

    def test_monotone_decay(self):
        prev = 1.1
        for t in (0, 1, 5, 30, 365):
            r = fsrs.retrievability(t, 20.0)
            self.assertLess(r, prev)
            prev = r

    def test_zero_stability_safe(self):
        self.assertEqual(fsrs.retrievability(3.0, 0.0), 0.0)


class TestReviewDynamics(unittest.TestCase):
    def test_first_review_sets_state_by_grade(self):
        easy = fsrs.review(None, fsrs.GRADE_EASY)
        again = fsrs.review(None, fsrs.GRADE_AGAIN)
        self.assertGreater(easy["stability"], again["stability"])
        self.assertEqual(easy["reps"], 1)
        self.assertEqual(easy["interval_days"], fsrs.interval_for(
            easy["stability"]))

    def test_successful_review_grows_stability(self):
        st = fsrs.review(None, fsrs.GRADE_GOOD)
        after = fsrs.review(st, fsrs.GRADE_GOOD, last_ts=1000000.0,
                            now_ts=1000000.0 + 86400)  # 1 day later
        self.assertGreater(after["stability"], st["stability"])

    def test_lapse_shrinks_stability_and_counts(self):
        st = fsrs.review(None, fsrs.GRADE_GOOD)
        lapsed = fsrs.review(st, fsrs.GRADE_AGAIN, last_ts=st.get("last_ts", 0),
                             now_ts=(st.get("last_ts", 0) or 0) + 7 * 86400)
        self.assertLess(lapsed["stability"], st["stability"])
        self.assertEqual(lapsed["lapses"], st["lapses"] + 1)

    def test_lapse_matches_published_formula(self):
        # A 30-day memory keeps days, not minutes, after one lapse.
        got = fsrs._post_lapse_stability(5.0, 30.0, 0.9)
        self.assertAlmostEqual(
            got, 2.1072 * 5 ** -0.0793 * (31 ** 0.3246 - 1) * 2.718281828 ** 0.1587,
            places=4)
        self.assertLess(got, 30.0)

    def test_desirable_difficulty(self):
        # Reviewing at LOW retrievability grows stability more than reviewing
        # immediately (the spacing effect, encoded in the formula).
        st = fsrs.review(None, fsrs.GRADE_GOOD)
        stale = fsrs.review(st, fsrs.GRADE_HARD,
                            last_ts=1000000.0,
                            now_ts=1000000.0 + 60 * 86400)
        fresh = fsrs.review(st, fsrs.GRADE_HARD,
                            last_ts=1000000.0, now_ts=1000000.0 + 86400)
        self.assertGreater(stale["stability"], fresh["stability"])

    def test_grade_mapping(self):
        self.assertEqual(fsrs.grade_from_outcome(True), fsrs.GRADE_GOOD)
        self.assertEqual(fsrs.grade_from_outcome(False), fsrs.GRADE_AGAIN)
        self.assertEqual(fsrs.grade_from_outcome(True, "hard"), fsrs.GRADE_HARD)
        self.assertEqual(fsrs.grade_from_outcome(False, "easy"), fsrs.GRADE_HARD)


class TestStore(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._cwd)

    def test_round_trip_and_due_ordering(self):
        s_new = fsrs.record_review("DBS", "cardA", fsrs.GRADE_GOOD,
                                   data_dir="data", now_ts=1000.0)
        loaded = fsrs.load_states("DBS", data_dir="data")
        self.assertIn("cardA", loaded)
        self.assertAlmostEqual(loaded["cardA"]["stability"],
                               s_new["stability"], places=3)

        # cardB seen long ago -> less retrievable; never-seen cardC is due.
        fsrs.record_review("DBS", "cardB", fsrs.GRADE_GOOD, data_dir="data",
                           now_ts=1000.0)
        due = fsrs.due_cards(["cardC", "cardB"], "DBS", data_dir="data",
                             now_ts=1000.0 + 90 * 86400)
        self.assertIn("cardC", due)   # never seen: always due, first
        self.assertEqual(due[0], "cardC")

    def test_most_forgotten_card_comes_first(self):
        fsrs.record_review("DBS", "old", 3, data_dir="data", now_ts=0.0)
        fsrs.record_review("DBS", "recent", 3, data_dir="data",
                           now_ts=60 * 86400.0)
        self.assertEqual(
            fsrs.due_cards(["recent", "old"], "DBS", data_dir="data",
                           now_ts=90 * 86400.0), ["old", "recent"])

    def test_corrupt_store_fails_loud(self):
        from brain.fsrs import FSRSError, load_states
        import os
        path = fsrs.store_path("data", "BAD")
        os.makedirs("data/personal", exist_ok=True)
        with open(path, "w") as f:
            f.write("{nope")
        with self.assertRaises(FSRSError):
            load_states("BAD", data_dir="data")


if __name__ == "__main__":
    unittest.main()
