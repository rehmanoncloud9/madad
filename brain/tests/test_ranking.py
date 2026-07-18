import os
import tempfile
import unittest

from brain.ranking import (
    DEFAULT_WEIGHTS,
    RankingError,
    coordinate_ascent,
    leave_one_out,
    load_weights,
    mean_ndcg,
    rescore,
    rrf,
    save_weights,
)


def cand(chunk_id, **features):
    return {"chunk_id": chunk_id, "features": features}


def question(expected, candidates):
    return {"file": "q", "expected": expected, "candidates": candidates,
            "keyword_ranked": [], "semantic_ranked": []}


# Synthetic fit set where `semantic` perfectly predicts relevance and `bm25`
# anti-predicts it. The irrelevant candidate comes FIRST so the default-weight
# tie (0.4·1 vs 0.4·1) resolves against relevance — fitting must fix it.
def misleading_bm25_questions(n=3):
    return [question([f"rel{i}"],
                     [cand(f"bad{i}", bm25=1.0, semantic=0.0),
                      cand(f"rel{i}", bm25=0.0, semantic=1.0)])
            for i in range(n)]


class TestRrf(unittest.TestCase):
    def test_fusion_and_deterministic_ties(self):
        # a and b have identical RRF mass (ranks 1+2 across the two lists);
        # the tie breaks lexically. Same for c and d at rank 3.
        fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
        self.assertEqual(fused, ["a", "b", "c", "d"])

    def test_appearing_in_more_lists_wins(self):
        fused = rrf([["x", "shared"], ["y", "shared"], ["z", "shared"]])
        self.assertEqual(fused[0], "shared")

    def test_empty(self):
        self.assertEqual(rrf([]), [])
        self.assertEqual(rrf([[], []]), [])


class TestRescore(unittest.TestCase):
    def test_weights_change_order(self):
        candidates = [cand("kw", bm25=1.0, semantic=0.0),
                      cand("sem", bm25=0.0, semantic=1.0)]
        self.assertEqual(rescore(candidates, {"bm25": 1.0})[0], "kw")
        self.assertEqual(rescore(candidates, {"semantic": 1.0})[0], "sem")

    def test_tie_keeps_candidate_order(self):
        # Mirrors the Engine's deterministic tie-break (its candidate order
        # is chunk-index order).
        candidates = [cand("first", bm25=0.5), cand("second", bm25=0.5)]
        self.assertEqual(rescore(candidates, {"bm25": 1.0}),
                         ["first", "second"])

    def test_missing_feature_counts_as_zero(self):
        candidates = [cand("no_feat"), cand("with_feat", topic_match=1.0)]
        ranked = rescore(candidates, {"topic_match": 1.0})
        self.assertEqual(ranked[0], "with_feat")


class TestCoordinateAscent(unittest.TestCase):
    def test_learns_to_trust_the_predictive_feature(self):
        fetched = misleading_bm25_questions()
        before = mean_ndcg(fetched, DEFAULT_WEIGHTS, 5)
        self.assertLess(before, 1.0)  # the fixture really is misleading
        fitted = coordinate_ascent(fetched, k=5)
        self.assertEqual(mean_ndcg(fetched, fitted, 5), 1.0)
        self.assertGreater(fitted["semantic"], fitted["bm25"])

    def test_weakness_is_pinned_to_zero(self):
        # Even when weakness would perfectly predict relevance, fitting must
        # not touch it: it is opt-in personalization, not a relevance signal.
        fetched = [question(["rel"],
                            [cand("bad", weakness=0.0, bm25=1.0),
                             cand("rel", weakness=1.0, bm25=1.0)])]
        fitted = coordinate_ascent(fetched, k=5)
        self.assertEqual(fitted["weakness"], 0.0)

    def test_leave_one_out_generalizes_on_consistent_data(self):
        self.assertEqual(leave_one_out(misleading_bm25_questions(4), 5), 1.0)
        with self.assertRaises(RankingError):
            leave_one_out(misleading_bm25_questions(1), 5)


class TestWeightsArtifact(unittest.TestCase):
    def test_missing_file_yields_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_weights(tmp), DEFAULT_WEIGHTS)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            fitted = dict(DEFAULT_WEIGHTS, bm25=0.8, topic_match=0.2)
            path = save_weights(fitted, tmp, report={"note": "test"})
            self.assertTrue(os.path.exists(path))
            self.assertEqual(load_weights(tmp), fitted)

    def test_corrupt_and_unknown_fail_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ranking_weights.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("not json{")
            with self.assertRaises(RankingError):
                load_weights(tmp)
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"weights": {"from_the_future": 1.0}}')
            with self.assertRaises(RankingError):
                load_weights(tmp)
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"no_weights": true}')
            with self.assertRaises(RankingError):
                load_weights(tmp)


class TestRerankWithQuality(unittest.TestCase):
    def test_no_feedback_disables_quality_prior(self):
        from brain.ranking import rerank_with_quality
        with tempfile.TemporaryDirectory() as tmp:
            rerank = rerank_with_quality("DBS", tmp)
            self.assertNotIn("quality_priors", rerank)
            self.assertEqual(rerank["weights"]["quality_prior"], 0.0)

    def test_feedback_folds_in_map_and_weight(self):
        from brain.feedback import log_feedback
        from brain.ranking import DEFAULT_QUALITY_WEIGHT, rerank_with_quality
        with tempfile.TemporaryDirectory() as tmp:
            log_feedback(tmp, "DBS", "c1", "up", query="normalization")
            log_feedback(tmp, "DBS", "c2", "down", query="normalization")
            rerank = rerank_with_quality("DBS", tmp)
            self.assertIn("quality_priors", rerank)
            # c1 up-voted → above 0.5; c2 down-voted → below 0.5.
            self.assertGreater(rerank["quality_priors"]["c1"], 0.5)
            self.assertLess(rerank["quality_priors"]["c2"], 0.5)
            self.assertEqual(rerank["weights"]["quality_prior"],
                             DEFAULT_QUALITY_WEIGHT)

    def test_other_courses_feedback_is_not_used(self):
        from brain.feedback import log_feedback
        from brain.ranking import rerank_with_quality
        with tempfile.TemporaryDirectory() as tmp:
            log_feedback(tmp, "OOP", "x", "up", query="jdbc")
            rerank = rerank_with_quality("DBS", tmp)
            self.assertNotIn("quality_priors", rerank)


if __name__ == "__main__":
    unittest.main()
