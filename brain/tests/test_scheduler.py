import math
import os
import tempfile
import unittest

from brain.interface_files import Chunk, update_registry, write_chunk_file
from brain.quizzes import add_quiz
from brain.scheduler import (
    SchedulerError,
    compute_topic_state,
    log_review,
    pack_session,
    propagate_weakness,
    quiz_observations,
    read_reviews,
    review_observations,
    reviews_path,
    topic_observations,
)


def make_chunk(chunk_id, course, topic, source_file, text="text"):
    return Chunk(chunk_id=chunk_id, course_id=course, doc_type="quiz",
                source_file=source_file, page_or_slide="1", text=text,
                topic_tags=[topic], ocr_confidence=None)


def register_course(data_dir, course, chunks):
    course_dir = os.path.join(data_dir, "courses", course)
    os.makedirs(course_dir, exist_ok=True)
    write_chunk_file(os.path.join(course_dir, "chunks.jsonl"), chunks)
    update_registry(os.path.join(data_dir, "registry.json"), course, {
        "semester": "test",
        "index_paths": {"chunks": f"courses/{course}/chunks.jsonl"},
        "chunk_count": len(chunks), "last_indexed": "2026-01-01T00:00:00Z",
        "format_version": 1})


class TestReviewLog(unittest.TestCase):
    def test_log_and_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = log_review(tmp, "DBS", "keys", correct=True)
            self.assertEqual(entry["quality"], 1.0)
            log_review(tmp, "DBS", "sql", correct=False)
            log_review(tmp, "OOP", "arrays", correct=True, quality=0.6)

            self.assertEqual(len(read_reviews(tmp)), 3)
            dbs_only = read_reviews(tmp, course="DBS")
            self.assertEqual(len(dbs_only), 2)

    def test_missing_log_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(read_reviews(tmp), [])

    def test_bad_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SchedulerError):
                log_review(tmp, "", "keys", correct=True)
            with self.assertRaises(SchedulerError):
                log_review(tmp, "DBS", "keys", correct=True, quality=1.5)

    def test_corrupt_line_fails_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_review(tmp, "DBS", "keys", correct=True)
            with open(reviews_path(tmp), "a", encoding="utf-8") as f:
                f.write("{corrupt\n")
            with self.assertRaises(SchedulerError) as ctx:
                read_reviews(tmp)
            self.assertIn(":2:", str(ctx.exception))


class TestObservationHistory(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        chunks = [make_chunk("q1", "SCHED", "keys", "quiz1.txt"),
                 make_chunk("q2", "SCHED", "sql", "quiz2.txt")]
        register_course("data", "SCHED", chunks)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_quiz_observations_from_graded_assessments(self):
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-01-10", 4, 10)
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-02-10", 8, 10,
                assessment_id="SCHED:quiz1b")
        obs = quiz_observations("SCHED", data_dir="data")
        self.assertEqual(obs["keys"], [("2026-01-10", 0.4), ("2026-02-10", 0.8)])
        self.assertNotIn("sql", obs)  # never quizzed

    def test_upcoming_ungraded_assessment_is_skipped(self):
        from brain.quizzes import register_assessment
        register_assessment("data", "SCHED", "final", "final", "2026-08-01")
        obs = quiz_observations("SCHED", data_dir="data")
        self.assertEqual(obs, {})

    def test_review_observations_from_log(self):
        from brain.scheduler import log_review
        log_review("data", "SCHED", "keys", correct=True)
        log_review("data", "SCHED", "keys", correct=False, quality=0.2)
        obs = review_observations("SCHED", data_dir="data")
        self.assertEqual(len(obs["keys"]), 2)
        self.assertEqual(obs["keys"][1][1], 0.2)

    def test_merged_history_is_chronologically_sorted(self):
        from brain.scheduler import log_review
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-01-10", 4, 10)
        log_review("data", "SCHED", "keys", correct=True)  # today, > Jan 10
        merged = topic_observations("SCHED", data_dir="data")
        dates = [d for d, _ in merged["keys"]]
        self.assertEqual(dates, sorted(dates))

    def test_missing_course_fails_loud(self):
        with self.assertRaises(SchedulerError):
            quiz_observations("GHOST", data_dir="data")


class TestMasteryAndRetention(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        chunks = [make_chunk("q1", "SCHED", "keys", "quiz1.txt")]
        register_course("data", "SCHED", chunks)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_ewma_and_stability_hand_computed(self):
        # First observation seeds mastery directly; a failing first review
        # (quality 0.4 < 0.5) floors stability; the second, passing review
        # (quality 0.8) both updates mastery via EWMA and grows stability.
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-01-10", 4, 10)
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-02-10", 8, 10,
                assessment_id="SCHED:quiz1b")
        state = compute_topic_state("SCHED", data_dir="data",
                                    reference_date="2026-02-17")
        keys = state["keys"]
        expected_mastery = 0.3 * 0.8 + 0.7 * 0.4
        self.assertAlmostEqual(keys["mastery"], expected_mastery, places=9)
        self.assertAlmostEqual(keys["weakness"], 1.0 - expected_mastery, places=9)
        expected_stability = 1.0 * (1.0 + 0.6 * 0.8)  # floored at 1.0, then grown
        self.assertAlmostEqual(keys["stability_days"], expected_stability, places=9)
        self.assertEqual(keys["days_since_review"], 7)  # Feb 10 -> Feb 17
        expected_retention = math.exp(-7 / expected_stability)
        self.assertAlmostEqual(keys["retention"], expected_retention, places=9)
        self.assertEqual(keys["samples"], 2)

    def test_single_observation_seeds_mastery_directly(self):
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-01-10", 7, 10)
        state = compute_topic_state("SCHED", data_dir="data",
                                    reference_date="2026-01-10")
        self.assertAlmostEqual(state["keys"]["mastery"], 0.7)
        self.assertEqual(state["keys"]["days_since_review"], 0)
        self.assertAlmostEqual(state["keys"]["retention"], 1.0)  # same-day, exp(0)

    def test_no_history_topic_is_simply_absent(self):
        # Zero observations for "keys" -> not in the returned dict at all;
        # the cold-start default is compute_priorities' job (it has the full
        # topic universe from the graph, this function doesn't).
        state = compute_topic_state("SCHED", data_dir="data")
        self.assertEqual(state, {})

    def test_repeated_failure_keeps_stability_floored(self):
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-01-01", 2, 10)
        add_quiz("data", "SCHED", "quiz1.txt", "quiz", "2026-01-08", 1, 10,
                assessment_id="SCHED:b")
        state = compute_topic_state("SCHED", data_dir="data",
                                    reference_date="2026-01-08")
        self.assertAlmostEqual(state["keys"]["stability_days"], 1.0)


class TestPropagation(unittest.TestCase):
    def test_two_hop_spread_through_a_shared_hub(self):
        # Hub-and-spoke: "a" is weak; "b"/"c" are NOT directly connected to
        # "a" at all (only to "hub") — any elevation in their weakness must
        # come from the second propagation hop, proving 2-hop spread and not
        # just direct-neighbor copying.
        topology = {
            "hub": [("a", 1.0), ("b", 1.0), ("c", 1.0)],
            "a": [("hub", 1.0)], "b": [("hub", 1.0)], "c": [("hub", 1.0)],
        }
        base = {"hub": 0.1, "a": 1.0, "b": 0.0, "c": 0.0}
        result = propagate_weakness(base, topology, beta=0.7, hops=2)
        # Hand-computed (see test file comment history / commit message).
        self.assertAlmostEqual(result["hub"], 0.7, places=9)
        self.assertAlmostEqual(result["a"], 1.0, places=9)
        self.assertAlmostEqual(result["b"], 0.49, places=9)
        self.assertAlmostEqual(result["c"], 0.49, places=9)

    def test_never_decreases_below_the_base_value(self):
        topology = {"x": [("y", 1.0)], "y": [("x", 1.0)]}
        base = {"x": 0.9, "y": 0.1}
        result = propagate_weakness(base, topology)
        self.assertGreaterEqual(result["x"], base["x"])
        self.assertGreaterEqual(result["y"], base["y"])

    def test_isolated_topic_is_unaffected(self):
        topology = {"lonely": [], "a": [("b", 1.0)], "b": [("a", 1.0)]}
        base = {"lonely": 0.2, "a": 1.0, "b": 0.0}
        result = propagate_weakness(base, topology)
        self.assertEqual(result["lonely"], 0.2)


class TestPackSession(unittest.TestCase):
    def test_greedy_by_priority_per_minute(self):
        rows = [
            {"topic": "x", "priority": 10, "est_minutes": 10, "topo_position": 2},
            {"topic": "y", "priority": 9, "est_minutes": 5, "topo_position": 0},
            {"topic": "z", "priority": 1, "est_minutes": 20, "topo_position": 1},
        ]
        chosen, remaining = pack_session(rows, minutes_budget=16)
        self.assertEqual([c["topic"] for c in chosen], ["y", "x"])
        self.assertAlmostEqual(remaining, 1.0)

    def test_ties_broken_by_topological_position(self):
        rows = [
            {"topic": "late", "priority": 4, "est_minutes": 10, "topo_position": 5},
            {"topic": "early", "priority": 4, "est_minutes": 10, "topo_position": 1},
        ]
        chosen, _ = pack_session(rows, minutes_budget=10)  # fits exactly one
        self.assertEqual(chosen[0]["topic"], "early")

    def test_empty_budget_chooses_nothing(self):
        rows = [{"topic": "x", "priority": 1, "est_minutes": 5, "topo_position": 0}]
        chosen, remaining = pack_session(rows, minutes_budget=0)
        self.assertEqual(chosen, [])
        self.assertEqual(remaining, 0)


if __name__ == "__main__":
    unittest.main()
