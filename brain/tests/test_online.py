import unittest

from brain.online import (CLAMP_MAX, apply_pairs, attach_features,
                          guarded_online_fit, inverse_propensity,
                          pairwise_step, preference_pairs, sigmoid)


def feats(bm25=0.0, semantic=0.0, topic_match=0.0, type_prior=0.0,
          ocr_conf=0.0, weakness=0.0, quality_prior=0.0):
    return {"bm25": bm25, "semantic": semantic, "topic_match": topic_match,
            "type_prior": type_prior, "ocr_conf": ocr_conf,
            "weakness": weakness, "quality_prior": quality_prior}


def weights(bm25=0.0, semantic=0.0, topic_match=0.0, type_prior=0.0,
            ocr_conf=0.0, weakness=0.0, quality_prior=0.0):
    return feats(bm25, semantic, topic_match, type_prior, ocr_conf,
                 weakness, quality_prior)


class TestSigmoidAndIPS(unittest.TestCase):
    def test_sigmoid_midpoint_and_monotonic(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertTrue(sigmoid(-2.0) < sigmoid(0.0) < sigmoid(2.0))

    def test_sigmoid_stable_at_extremes(self):
        # No overflow either way.
        self.assertAlmostEqual(sigmoid(1000.0), 1.0, places=6)
        self.assertAlmostEqual(sigmoid(-1000.0), 0.0, places=6)

    def test_inverse_propensity_discounts_lower_ranks(self):
        self.assertEqual(inverse_propensity(1), 1.0)
        self.assertTrue(inverse_propensity(10) < inverse_propensity(2) < 1.0)
        # Unknown rank (0) is treated as rank 1 — no discount.
        self.assertEqual(inverse_propensity(0), 1.0)


class TestPreferencePairs(unittest.TestCase):
    def test_up_and_down_on_same_query_make_a_pair(self):
        entries = [
            {"course": "DBS", "query": "normalization", "chunk_id": "good",
             "signal": "up", "rank": 3},
            {"course": "DBS", "query": "normalization", "chunk_id": "bad",
             "signal": "down", "rank": 1},
        ]
        pairs = preference_pairs(entries)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["plus_id"], "good")
        self.assertEqual(pairs[0]["minus_id"], "bad")
        self.assertEqual(pairs[0]["minus_rank"], 1)

    def test_different_queries_do_not_cross(self):
        entries = [
            {"course": "DBS", "query": "q1", "chunk_id": "a", "signal": "up"},
            {"course": "DBS", "query": "q2", "chunk_id": "b", "signal": "down"},
        ]
        self.assertEqual(preference_pairs(entries), [])

    def test_only_one_signal_yields_no_pair(self):
        entries = [
            {"course": "DBS", "query": "q", "chunk_id": "a", "signal": "up"},
            {"course": "DBS", "query": "q", "chunk_id": "b", "signal": "up"},
        ]
        self.assertEqual(preference_pairs(entries), [])

    def test_cross_product_of_multiple_signals(self):
        entries = [
            {"course": "DBS", "query": "q", "chunk_id": "u1", "signal": "up"},
            {"course": "DBS", "query": "q", "chunk_id": "u2", "signal": "up"},
            {"course": "DBS", "query": "q", "chunk_id": "d1", "signal": "down"},
        ]
        pairs = preference_pairs(entries)
        self.assertEqual(len(pairs), 2)  # 2 up × 1 down


class TestAttachFeatures(unittest.TestCase):
    def test_attaches_and_drops_unretrievable(self):
        pairs = [
            {"course": "DBS", "query": "q", "plus_id": "good", "minus_id": "bad",
             "plus_rank": 2, "minus_rank": 1},
            {"course": "DBS", "query": "q2", "plus_id": "x", "minus_id": "y",
             "plus_rank": 1, "minus_rank": 1},
        ]

        def fake_search(course, query):
            if query == "q":
                return {"good": feats(semantic=1.0), "bad": feats(bm25=1.0)}
            return {"x": feats(bm25=0.5)}  # y missing → pair dropped

        out = attach_features(pairs, fake_search)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["phi_plus"]["semantic"], 1.0)


class TestPairwiseStep(unittest.TestCase):
    def test_step_moves_weight_toward_the_preferred_feature(self):
        w = weights(bm25=0.5, semantic=0.5)
        # good was liked and is semantic-heavy; bad was disliked, bm25-heavy.
        w2 = pairwise_step(w, feats(semantic=1.0), feats(bm25=1.0), eta=0.2)
        self.assertGreater(w2["semantic"], w["semantic"])
        self.assertLess(w2["bm25"], w["bm25"])

    def test_personal_weights_are_pinned(self):
        w = weights(bm25=0.5, semantic=0.5, weakness=0.3, quality_prior=0.2)
        w2 = pairwise_step(w, feats(semantic=1.0, weakness=1.0),
                           feats(bm25=1.0), eta=0.2)
        # weakness/quality_prior are policy knobs, not relevance — never moved.
        self.assertEqual(w2["weakness"], 0.3)
        self.assertEqual(w2["quality_prior"], 0.2)

    def test_weights_stay_clamped(self):
        w = weights(bm25=CLAMP_MAX, semantic=0.0)
        # A huge push on bm25 cannot exceed the clamp.
        w2 = pairwise_step(w, feats(bm25=1.0), feats(semantic=1.0),
                           eta=100.0)
        self.assertLessEqual(w2["bm25"], CLAMP_MAX)
        self.assertGreaterEqual(w2["semantic"], 0.0)


class TestGuardedFit(unittest.TestCase):
    def _fetched(self):
        # One eval question: "good" is the relevant chunk. It is semantic-heavy;
        # a distractor is bm25-heavy.
        return [{
            "expected": ["good"],
            "candidates": [
                {"chunk_id": "good", "features": feats(semantic=1.0, bm25=0.0)},
                {"chunk_id": "dist", "features": feats(semantic=0.0, bm25=1.0)},
            ],
        }]

    def test_helpful_update_is_accepted(self):
        fetched = self._fetched()
        base = weights(bm25=1.0, semantic=0.0)  # ranks the distractor first
        # Feedback agrees with truth: liked the semantic chunk, disliked bm25.
        pairs = [{"phi_plus": feats(semantic=1.0), "phi_minus": feats(bm25=1.0),
                  "minus_rank": 1}]
        report = guarded_online_fit(fetched, base, pairs, k=10, eta=0.5)
        self.assertTrue(report["accepted"])
        self.assertGreaterEqual(report["updated_ndcg"], report["baseline_ndcg"])
        self.assertGreater(report["weights"]["semantic"], base["semantic"])

    def test_harmful_update_is_rolled_back(self):
        fetched = self._fetched()
        base = weights(bm25=0.0, semantic=1.0)  # already ranks "good" first
        # Misleading feedback: prefers the bm25 distractor over the good chunk.
        pairs = [{"phi_plus": feats(bm25=1.0), "phi_minus": feats(semantic=1.0),
                  "minus_rank": 1}]
        report = guarded_online_fit(fetched, base, pairs, k=10, eta=1.0)
        self.assertFalse(report["accepted"])
        # Rolled back to exactly the base weights.
        self.assertEqual(report["weights"]["semantic"], base["semantic"])
        self.assertEqual(report["weights"]["bm25"], base["bm25"])

    def test_apply_pairs_is_order_stable_and_bounded(self):
        base = weights(bm25=0.5, semantic=0.5)
        pairs = [{"phi_plus": feats(semantic=1.0), "phi_minus": feats(bm25=1.0),
                  "minus_rank": 2}] * 3
        out = apply_pairs(base, pairs, eta=0.1)
        for f in ("bm25", "semantic"):
            self.assertLessEqual(out[f], CLAMP_MAX)
            self.assertGreaterEqual(out[f], 0.0)


if __name__ == "__main__":
    unittest.main()
