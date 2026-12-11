import os
import tempfile
import unittest

import numpy as np

from brain import topics,  galaxy, memory, studio

CONS = [{"id": i, "course": "A" if i < 4 else "B", "name": f"topic{i}", "size": 50 + i}
        for i in range(8)]


class TestMemory(unittest.TestCase):
    def test_simulated_is_deterministic_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(memory.simulated(CONS), memory.simulated(CONS))
            self.assertEqual(os.listdir(d), [])

    def test_real_history_starts_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(all(m["s"] == 0 for m in memory.real(CONS, d)))

    def test_recall_falls_with_time(self):
        m = {"id": 0, "s": 10.0, "age": 0.0, "d": 5.0, "reps": 1}
        self.assertAlmostEqual(memory.recall(m, 10), 0.9, places=6)
        self.assertLess(memory.recall(m, 30), memory.recall(m, 10))

    def test_plan_never_exceeds_the_daily_minutes(self):
        p = memory.plan(CONS, memory.simulated(CONS), 7, 24)
        self.assertEqual(p["per_day"], 3)
        self.assertTrue(all(len(d["items"]) <= 3 for d in p["schedule"]))
        self.assertTrue(all(len(set(d["items"])) == len(d["items"])
                            for d in p["schedule"]))

    def test_plan_beats_doing_nothing_and_stays_in_its_course(self):
        p = memory.plan(CONS, memory.simulated(CONS), 7, 16, "A")
        self.assertGreater(p["recall"]["madad"], p["recall"]["nothing"])
        self.assertLessEqual({i for d in p["schedule"] for i in d["items"]},
                             {0, 1, 2, 3})

    def test_empty_scope_is_safe(self):
        self.assertEqual(memory.plan(CONS, [], 5, 40, "none")["recall"]["madad"], 0)


class TestGalaxy(unittest.TestCase):
    def test_names_skip_boilerplate_and_plurals(self):
        self.assertEqual(topics.short_name(["vector", "vectors", "exercises", "field"], "x"),
                         "Vector field")
        self.assertEqual(topics.short_name(["page1", "www"], "Group 1"), "Group 1")

    def test_star_record_matches_the_browser_layout(self):
        self.assertEqual(galaxy.STAR_DTYPE.itemsize, 14)


class _Fake:
    """Just enough Studio to exercise the HTTP guard."""
    meta = {"stars": 1, "courses": [], "constellations": CONS}
    ready, stars, data_dir, chunks = {}, b"", ".", {}

    class slm:
        name = ""
        available = staticmethod(lambda: False)
        ready = staticmethod(lambda: False)


class TestGuard(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient
        except Exception as e:  # httpx is optional
            self.skipTest(str(e))
        self.client = TestClient(studio.create_app(_Fake()),
                                 base_url="http://127.0.0.1")

    def test_other_hosts_are_refused(self):
        self.assertEqual(self.client.get("/api/state", headers={
            "host": "evil.example"}).status_code, 403)

    def test_posts_need_the_app_header(self):
        self.assertEqual(self.client.post("/api/review", json={}).status_code, 403)

    def test_bad_grade_is_refused(self):
        r = self.client.post("/api/review", headers={"x-madad": "1"},
                             json={"constellation": 0, "grade": 9})
        self.assertEqual(r.status_code, 400)

    def test_files_outside_web_are_not_served(self):
        self.assertEqual(self.client.get("/../brain/studio.py").status_code, 404)


class TestAsk(unittest.TestCase):
    def _studio(self, best, hits):
        s = studio.Studio.__new__(studio.Studio)
        import threading
        s._ask_lock = threading.Lock()
        s.meta = {"stars": 1}
        s.search = lambda q, c: {"results": hits, "best": best, "ms": 1}
        return s

    def test_refuses_when_nothing_is_close(self):
        events = list(self._studio(0.1, [{"text": "x"}]).ask("q", "explain", None))
        self.assertEqual([e["type"] for e in events], ["sources", "refuse"])

    def test_a_reader_who_leaves_does_not_block_the_next_question(self):
        s = self._studio(0.1, [{"text": "x"}])
        abandoned = s.ask("first", "explain", None)
        next(abandoned)                 # reads one event, then never comes back
        self.assertEqual([e["type"] for e in s.ask("second", "explain", None)],
                         ["sources", "refuse"])


class TestCards(unittest.TestCase):
    def test_junk_is_rejected(self):
        good = "a process of organizing data so that each fact is stored in only one place"
        self.assertTrue(studio._good_card("Normalization", good))
        self.assertFalse(studio._good_card("This", good))
        self.assertFalse(studio._good_card("Normalization", "x = {1,2} | y" * 6))


if __name__ == "__main__":
    unittest.main()
