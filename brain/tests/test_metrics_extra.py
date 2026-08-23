import unittest

from brain.metrics import (average_precision, hit_rate_at_k, mean_average_precision,
                           percentile, precision_at_k)


class TestPrecisionAtK(unittest.TestCase):
    def test_counts_relevant_in_top_k(self):
        expected = ["a", "b"]
        got = ["x", "a", "y", "b"]
        self.assertAlmostEqual(precision_at_k(expected, got, 1), 0.0)
        self.assertAlmostEqual(precision_at_k(expected, got, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(expected, got, 4), 0.5)

    def test_needs_expected_items(self):
        with self.assertRaises(ValueError):
            precision_at_k([], ["a"], 3)
        with self.assertRaises(ValueError):
            precision_at_k(["a"], ["a"], 0)


class TestHitRate(unittest.TestCase):
    def test_any_hit_is_success(self):
        self.assertEqual(hit_rate_at_k(["a"], ["x", "a"], 2), 1.0)
        self.assertEqual(hit_rate_at_k(["a"], ["x", "y"], 2), 0.0)
        # k=1 misses the hit at rank 2 — presence beyond cutoff doesn't count.
        self.assertEqual(hit_rate_at_k(["a"], ["x", "a"], 1), 0.0)


class TestAveragePrecision(unittest.TestCase):
    def test_perfect_and_terrible_rankings(self):
        expected = ["a", "b"]
        perfect = average_precision(expected, ["a", "b", "c"])
        self.assertAlmostEqual(perfect, 1.0)
        worst = average_precision(expected, ["c", "d", "e"])
        self.assertAlmostEqual(worst, 0.0)

    def test_earlier_hits_score_higher(self):
        expected = ["a"]
        early = average_precision(expected, ["a", "x", "y"])
        late = average_precision(expected, ["x", "y", "a"])
        self.assertAlmostEqual(early, 1.0)   # P@1
        self.assertAlmostEqual(late, 1 / 3)  # P@3

    def test_multi_relevant_ap(self):
        # hits at ranks 2 and 3: (1/2 + 2/3) / 2
        ap = average_precision(["a", "b"], ["x", "a", "b"])
        self.assertAlmostEqual(ap, (0.5 + 2 / 3) / 2)

    def test_map_over_queries(self):
        map_score = mean_average_precision(
            [["a", "x"], ["y", "z"]], [["a"], ["q"]])
        self.assertAlmostEqual(map_score, (1.0 + 0.0) / 2)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_percentiles(self):
        values = [3.0, 1.0, 4.0, 1.5, 5.0, 2.0]  # sorted: 1, 1.5, 2, 3, 4, 5
        self.assertAlmostEqual(percentile(values, 50), 2.0)
        self.assertAlmostEqual(percentile(values, 95), 5.0)
        self.assertAlmostEqual(percentile(values, 0), 1.0)
        self.assertAlmostEqual(percentile(values, 100), 5.0)

    def test_single_value(self):
        self.assertAlmostEqual(percentile([7.25], 99), 7.25)
        with self.assertRaises(ValueError):
            percentile([], 50)


if __name__ == "__main__":
    unittest.main()
