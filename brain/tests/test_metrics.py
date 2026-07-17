import unittest

from brain.metrics import (
    accuracy,
    confusion_matrix,
    macro_f1,
    mean,
    ndcg_at_k,
    per_class_metrics,
    recall_at_k,
    reciprocal_rank,
)


class TestIrMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["a"], ["a", "b", "c"], 5), 1.0)
        self.assertEqual(recall_at_k(["a"], ["b", "c", "a"], 2), 0.0)  # outside top-k
        self.assertEqual(recall_at_k(["a", "b"], ["a", "x", "y"], 3), 0.5)
        self.assertEqual(recall_at_k(["a", "b"], [], 5), 0.0)
        with self.assertRaises(ValueError):
            recall_at_k([], ["a"], 5)

    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["a"], ["a", "b"]), 1.0)
        self.assertEqual(reciprocal_rank(["a"], ["x", "y", "a"]), 1.0 / 3)
        self.assertEqual(reciprocal_rank(["a", "b"], ["b", "a"]), 1.0)  # first relevant
        self.assertEqual(reciprocal_rank(["a"], ["x", "y"]), 0.0)

    def test_mean(self):
        self.assertEqual(mean([1.0, 0.0, 0.5]), 0.5)
        self.assertEqual(mean([]), 0.0)

    def test_ndcg_perfect_and_empty(self):
        self.assertEqual(ndcg_at_k(["a"], ["a", "b", "c"], 5), 1.0)
        self.assertEqual(ndcg_at_k(["a", "b"], ["a", "b", "x"], 5), 1.0)
        self.assertEqual(ndcg_at_k(["a"], [], 5), 0.0)
        self.assertEqual(ndcg_at_k(["a"], ["x", "y"], 5), 0.0)
        with self.assertRaises(ValueError):
            ndcg_at_k([], ["a"], 5)

    def test_ndcg_rewards_early_placement(self):
        # Relevant at rank 2: DCG = 1/log2(3), IDCG = 1 → ≈ 0.6309.
        self.assertAlmostEqual(ndcg_at_k(["a"], ["b", "a"], 5),
                               0.63092975, places=6)
        # Unlike recall@k, order within the top-k changes the score.
        self.assertGreater(ndcg_at_k(["a"], ["a", "b"], 2),
                           ndcg_at_k(["a"], ["b", "a"], 2))
        self.assertEqual(recall_at_k(["a"], ["a", "b"], 2),
                         recall_at_k(["a"], ["b", "a"], 2))

    def test_ndcg_hand_computed_multi_relevant(self):
        # [a, x, b], expected {a, b}: DCG = 1 + 1/log2(4) = 1.5;
        # IDCG = 1 + 1/log2(3) ≈ 1.6309 → ≈ 0.9197.
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], ["a", "x", "b"], 3),
                               1.5 / (1.0 + 0.63092975), places=6)

    def test_ndcg_k_truncates_both_sides(self):
        # Relevant item outside the top-k contributes nothing…
        self.assertEqual(ndcg_at_k(["a"], ["x", "y", "a"], 2), 0.0)
        # …and the ideal only counts min(|expected|, k) slots, so filling
        # both of 2 slots with 3 expected items is still perfect.
        self.assertEqual(ndcg_at_k(["a", "b", "c"], ["a", "b"], 2), 1.0)


class TestMlMetrics(unittest.TestCase):
    # Hand-computed example: 6 samples, 3 classes.
    y_true = ["norm", "norm", "keys", "keys", "tx", "tx"]
    y_pred = ["norm", "keys", "keys", "keys", "tx", "norm"]
    labels = ["norm", "keys", "tx"]

    def test_confusion_matrix(self):
        matrix = confusion_matrix(self.y_true, self.y_pred, self.labels)
        self.assertEqual(matrix, [[1, 1, 0],
                                  [0, 2, 0],
                                  [1, 0, 1]])

    def test_accuracy(self):
        self.assertAlmostEqual(accuracy(self.y_true, self.y_pred), 4 / 6)

    def test_per_class_precision_recall_f1(self):
        m = per_class_metrics(self.y_true, self.y_pred, self.labels)
        # norm: tp=1, fp=1 (tx→norm), fn=1 (norm→keys)
        self.assertAlmostEqual(m["norm"]["precision"], 0.5)
        self.assertAlmostEqual(m["norm"]["recall"], 0.5)
        self.assertAlmostEqual(m["norm"]["f1"], 0.5)
        # keys: tp=2, fp=1, fn=0
        self.assertAlmostEqual(m["keys"]["precision"], 2 / 3)
        self.assertAlmostEqual(m["keys"]["recall"], 1.0)
        # tx: tp=1, fp=0, fn=1
        self.assertAlmostEqual(m["tx"]["precision"], 1.0)
        self.assertAlmostEqual(m["tx"]["recall"], 0.5)
        self.assertAlmostEqual(m["tx"]["f1"], 2 / 3)
        self.assertEqual(m["keys"]["support"], 2)

    def test_macro_f1_and_degenerate_class(self):
        # A label never predicted and never true → all zeros, no crash.
        m = per_class_metrics(["a", "b"], ["a", "a"], ["a", "b", "c"])
        self.assertEqual(m["c"], {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                                  "support": 0})
        self.assertGreater(macro_f1(self.y_true, self.y_pred, self.labels), 0.5)

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            accuracy(["a"], ["a", "b"])
        with self.assertRaises(ValueError):
            confusion_matrix(["a"], ["a", "b"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
