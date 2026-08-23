import unittest

from brain.bkt import (DEFAULT_PARAMS, forward_trajectory,
                       forward_trajectory_partial, partial_credit_likelihoods,
                       posterior_known_partial)


class TestPartialCreditLikelihoods(unittest.TestCase):
    def test_extremes_recover_binary_bkt(self):
        s, g = DEFAULT_PARAMS["p_s"], DEFAULT_PARAMS["p_g"]
        lik_known, lik_unknown = partial_credit_likelihoods(1.0, DEFAULT_PARAMS)
        self.assertAlmostEqual(lik_known, 1 - s)
        self.assertAlmostEqual(lik_unknown, g)
        lik_known, lik_unknown = partial_credit_likelihoods(0.0, DEFAULT_PARAMS)
        self.assertAlmostEqual(lik_known, s)
        self.assertAlmostEqual(lik_unknown, 1 - g)

    def test_monotone_in_quality(self):
        prev = -1.0
        for q in (0.0, 0.25, 0.5, 0.75, 1.0):
            lik_known, _ = partial_credit_likelihoods(q, DEFAULT_PARAMS)
            self.assertGreaterEqual(lik_known, prev)
            prev = lik_known


class TestPartialCreditTrajectory(unittest.TestCase):
    def test_graded_evidence_beats_binarized_on_partial_answers(self):
        # A student who answers 0.7-correct three times knows more than the
        # binary model that sees three "incorrect" stamps.
        graded = [0.7, 0.7, 0.7]
        binary = [False, False, False]
        part = forward_trajectory_partial(graded, DEFAULT_PARAMS)
        binr = forward_trajectory(binary, DEFAULT_PARAMS)
        self.assertGreater(part["p_known"], binr["p_known"])

    def test_perfect_scores_match_classic_path(self):
        seq = [True, True, True]
        classic = forward_trajectory(seq, DEFAULT_PARAMS)
        soft = forward_trajectory_partial([1.0, 1.0, 1.0], DEFAULT_PARAMS)
        self.assertAlmostEqual(classic["p_known"], soft["p_known"], places=9)

    def test_out_of_range_quality_clamped(self):
        low = posterior_known_partial(0.3, -5.0, DEFAULT_PARAMS)
        zero = posterior_known_partial(0.3, 0.0, DEFAULT_PARAMS)
        high = posterior_known_partial(0.3, 42.0, DEFAULT_PARAMS)
        one = posterior_known_partial(0.3, 1.0, DEFAULT_PARAMS)
        self.assertAlmostEqual(low, zero)
        self.assertAlmostEqual(high, one)


if __name__ == "__main__":
    unittest.main()
