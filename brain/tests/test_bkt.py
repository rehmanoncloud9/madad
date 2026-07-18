import random
import unittest

from brain.bkt import (DEFAULT_PARAMS, MAX_GUESS, MAX_SLIP, BKTError, Fenwick,
                       apply_learning, baum_welch, build_event_fenwick,
                       ewma_next_answer_accuracy, forward_trajectory,
                       logistic_curve_fit, next_answer_accuracy,
                       posterior_known, predict_correct)


class TestForwardInference(unittest.TestCase):
    def test_predict_correct_bounds(self):
        # Fully known: correct with prob 1-slip. Fully unknown: prob guess.
        self.assertAlmostEqual(predict_correct(1.0, DEFAULT_PARAMS),
                               1.0 - DEFAULT_PARAMS["p_s"])
        self.assertAlmostEqual(predict_correct(0.0, DEFAULT_PARAMS),
                               DEFAULT_PARAMS["p_g"])

    def test_correct_raises_posterior_incorrect_lowers_it(self):
        p = 0.5
        up = posterior_known(p, True, DEFAULT_PARAMS)
        down = posterior_known(p, False, DEFAULT_PARAMS)
        self.assertGreater(up, p)
        self.assertLess(down, p)

    def test_learning_only_increases_knowledge(self):
        self.assertGreaterEqual(apply_learning(0.4, DEFAULT_PARAMS), 0.4)

    def test_trajectory_rises_on_a_learning_streak(self):
        traj = forward_trajectory([False, False, True, True, True, True],
                                  DEFAULT_PARAMS)
        # Ends more known than it started, and produces one value per obs.
        self.assertEqual(len(traj["post"]), 6)
        self.assertGreater(traj["p_known"], DEFAULT_PARAMS["p_l0"])

    def test_all_correct_pushes_toward_known(self):
        traj = forward_trajectory([True] * 10, DEFAULT_PARAMS)
        self.assertGreater(traj["p_known"], 0.9)


class TestFenwick(unittest.TestCase):
    def test_prefix_and_range_sums(self):
        fw = Fenwick(5)
        for i, v in enumerate([1, 2, 3, 4, 5]):
            fw.update(i, v)
        self.assertEqual(fw.prefix(5), 15)
        self.assertEqual(fw.range_sum(1, 4), 2 + 3 + 4)
        self.assertEqual(fw.range_sum(0, 1), 1)

    def test_range_clamps_and_empty(self):
        fw = Fenwick(3)
        fw.update(0, 1.0)
        fw.update(2, 1.0)
        self.assertEqual(fw.range_sum(-5, 99), 2.0)  # clamped to [0,3)
        self.assertEqual(fw.range_sum(2, 2), 0.0)     # empty window

    def test_event_fenwick_counts_correct_in_window(self):
        obs = [True, False, True, True, False, True]
        fw = build_event_fenwick(obs)
        self.assertEqual(fw.range_sum(0, 6), 4)       # four corrects total
        self.assertEqual(fw.range_sum(2, 4), 2)       # attempts 3-4 both correct


class TestBaumWelchRecovery(unittest.TestCase):
    def _generate(self, params, n_seq, length, seed):
        rng = random.Random(seed)
        seqs = []
        for _ in range(n_seq):
            known = rng.random() < params["p_l0"]
            seq = []
            for _ in range(length):
                if known:
                    seq.append(rng.random() > params["p_s"])   # slip
                else:
                    seq.append(rng.random() < params["p_g"])   # guess
                    if rng.random() < params["p_t"]:           # learn
                        known = True
            seqs.append(seq)
        return seqs

    def test_em_recovers_synthetic_parameters(self):
        truth = {"p_l0": 0.2, "p_t": 0.15, "p_s": 0.10, "p_g": 0.20}
        seqs = self._generate(truth, n_seq=400, length=10, seed=7)
        fitted = baum_welch(seqs, iterations=80)
        # EM on BKT is identifiable but noisy; recovery within a loose band.
        for key, tol in (("p_l0", 0.15), ("p_t", 0.10),
                         ("p_s", 0.10), ("p_g", 0.10)):
            self.assertAlmostEqual(fitted[key], truth[key], delta=tol,
                                   msg=f"{key}: {fitted[key]:.3f} vs {truth[key]}")

    def test_slip_and_guess_stay_below_caps(self):
        # A pathological all-wrong-then-all-right sequence must not let EM swap
        # the hidden-state meaning (slip/guess > 0.5).
        seqs = [[False] * 5 + [True] * 5 for _ in range(50)]
        fitted = baum_welch(seqs)
        self.assertLessEqual(fitted["p_s"], MAX_SLIP + 1e-9)
        self.assertLessEqual(fitted["p_g"], MAX_GUESS + 1e-9)

    def test_empty_sequences_return_defaults(self):
        self.assertEqual(baum_welch([]), DEFAULT_PARAMS)
        self.assertEqual(baum_welch([[]]), DEFAULT_PARAMS)


class TestNextAnswerMetrics(unittest.TestCase):
    def test_both_metrics_in_unit_interval(self):
        obs = [False, False, True, True, True, False, True, True]
        self.assertTrue(0.0 <= next_answer_accuracy(obs, DEFAULT_PARAMS) <= 1.0)
        self.assertTrue(0.0 <= ewma_next_answer_accuracy(obs) <= 1.0)

    def test_bkt_predicts_a_clear_mastery_pattern(self):
        # Once mastered, BKT should predict the sustained correct streak.
        obs = [False, False, True, True, True, True, True, True, True, True]
        self.assertGreaterEqual(next_answer_accuracy(obs, DEFAULT_PARAMS), 0.6)

    def test_empty_raises(self):
        with self.assertRaises(BKTError):
            next_answer_accuracy([], DEFAULT_PARAMS)
        with self.assertRaises(BKTError):
            ewma_next_answer_accuracy([])


class TestLogisticFit(unittest.TestCase):
    def test_learning_rate_is_positive_on_rising_curve(self):
        series = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
        k, t0 = logistic_curve_fit(series)
        self.assertGreater(k, 0.0)

    def test_needs_three_points(self):
        with self.assertRaises(BKTError):
            logistic_curve_fit([0.1, 0.9])


if __name__ == "__main__":
    unittest.main()
