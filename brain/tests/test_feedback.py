import os
import tempfile
import unittest

from brain.feedback import (
    FeedbackError,
    feedback_path,
    log_feedback,
    quality_priors,
    read_feedback,
)


class TestFeedbackLog(unittest.TestCase):
    def test_log_and_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = log_feedback(tmp, "DBS", "chunk1", "up",
                                 query="what is normalization", mode="hybrid",
                                 rank=2)
            self.assertEqual(entry["signal"], "up")
            self.assertEqual(entry["rank"], 2)
            self.assertTrue(entry["ts"].endswith("Z"))
            log_feedback(tmp, "OOP", "chunk9", "down")

            self.assertEqual(len(read_feedback(tmp)), 2)
            dbs_only = read_feedback(tmp, course="DBS")
            self.assertEqual(len(dbs_only), 1)
            self.assertEqual(dbs_only[0]["chunk_id"], "chunk1")

    def test_missing_log_is_empty_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(read_feedback(tmp), [])
            self.assertEqual(quality_priors(tmp), {})

    def test_bad_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FeedbackError):
                log_feedback(tmp, "DBS", "chunk1", "meh")
            with self.assertRaises(FeedbackError):
                log_feedback(tmp, "", "chunk1", "up")
            with self.assertRaises(FeedbackError):
                log_feedback(tmp, "DBS", "", "up")

    def test_corrupt_line_fails_loud_with_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_feedback(tmp, "DBS", "chunk1", "up")
            with open(feedback_path(tmp), "a", encoding="utf-8") as f:
                f.write("{corrupt\n")
            with self.assertRaises(FeedbackError) as ctx:
                read_feedback(tmp)
            self.assertIn(":2:", str(ctx.exception))

    def test_quality_priors_beta_smoothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_feedback(tmp, "DBS", "liked", "up")
            log_feedback(tmp, "DBS", "disliked", "down")
            log_feedback(tmp, "DBS", "disliked", "down")
            priors = quality_priors(tmp, course="DBS", alpha=3.0, beta=3.0)
            # One 👍: (3+1)/(3+3+1) = 4/7. Two 👎: 3/(6+2) = 0.375 — smoothing
            # keeps single votes from sinking or crowning a chunk.
            self.assertAlmostEqual(priors["liked"], 4.0 / 7.0)
            self.assertAlmostEqual(priors["disliked"], 0.375)
            self.assertNotIn("unrated", priors)
            self.assertGreater(priors["liked"], 0.5)
            self.assertLess(priors["disliked"], 0.5)


if __name__ == "__main__":
    unittest.main()
