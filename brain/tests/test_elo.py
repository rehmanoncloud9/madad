import unittest

from brain import elo


class TestEloCore(unittest.TestCase):
    def test_equal_ratings_predict_half(self):
        self.assertAlmostEqual(elo.expected_correct(0.0, 0.0), 0.5)

    def test_stronger_student_predicted_correct(self):
        self.assertGreater(elo.expected_correct(2.0, -2.0), 0.9)
        self.assertLess(elo.expected_correct(-2.0, 2.0), 0.1)

    def test_update_directions(self):
        model = {"ability": 0.0, "items": {}}
        p_before = elo.record_answer(model, "q1", True)
        # Unexpected success: ability rises; the item's difficulty estimate
        # DROPS (higher d = harder in this parameterization).
        self.assertEqual(p_before, 0.5)
        self.assertGreater(model["ability"], 0.0)
        self.assertLess(model["items"]["q1"], 0.0)

        p2 = elo.record_answer(model, "q1", False)
        self.assertGreater(p2, 0.5)  # honest prediction BEFORE the update
        self.assertLess(model["ability"], model["ability"] + 1)  # sane


class TestAdaptiveSelection(unittest.TestCase):
    def setUp(self):
        self.model = {"ability": 0.0, "items": {
            "easy": -3.0, "mid": 0.4, "hard": 3.0}}

    def test_pick_next_targets_success_rate(self):
        key, _, p = elo.pick_next(
            [("easy", None), ("mid", None), ("hard", None)], self.model,
            target_success=0.75)
        self.assertEqual(key, "easy")  # only easy gives P >= .75 here
        self.assertGreaterEqual(p, 0.7)

    def test_queue_no_repeats_and_length(self):
        items = [(f"q{i}", {"i": i}) for i in range(8)]
        queue = elo.build_adaptive_queue(items, dict(self.model),
                                         length=5)
        self.assertEqual(len(queue), 5)
        keys = [k for k, _ in queue]
        self.assertEqual(len(set(keys)), 5)

    def test_full_queue_covers_all(self):
        items = [(f"q{i}", None) for i in range(6)]
        queue = elo.build_adaptive_queue(items, dict(self.model))
        self.assertEqual(len(queue), 6)


if __name__ == "__main__":
    unittest.main()
