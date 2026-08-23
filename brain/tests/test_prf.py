import unittest

import numpy as np


class TestRocchioExpansion(unittest.TestCase):
    def test_expand_moves_toward_doc_centroid(self):
        from brain.prf import rocchio_expand

        q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        docs = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        dtype=np.float32)  # centroid = [0, .5, .5]
        out = rocchio_expand(q, docs, alpha=1.0, beta=0.75)
        # Direction check: the blend stays query-dominated and picks up
        # mass along both doc dimensions, then renormalizes to unit length.
        self.assertGreater(out[0], 0.85)  # still dominated by the query
        self.assertGreater(out[1], 0.0)
        self.assertGreater(out[2], 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0, places=5)
        # Beta=0 must return exactly the normalized original query.
        plain = rocchio_expand(q, docs, alpha=1.0, beta=0.0)
        self.assertAlmostEqual(plain[0], 1.0, places=6)

    def test_no_docs_returns_normalized_query(self):
        from brain.prf import rocchio_expand

        q = np.array([3.0, 4.0], dtype=np.float32)
        out = rocchio_expand(q, np.zeros((0, 2), dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0, places=5)

    def test_zero_vector_survives(self):
        from brain.prf import rocchio_expand

        out = rocchio_expand(np.zeros(3, dtype=np.float32),
                             np.zeros((2, 3), dtype=np.float32))
        self.assertEqual(out.shape, (3,))


class TestPrfSearch(unittest.TestCase):
    def _fake_search_factory(self, calls):
        def fake_search(text, course, mode="hybrid", k=5, embedder=None,
                        engine_path="", data_dir="",
                        query_vector_override=None):
            calls.append({"k": k, "override": query_vector_override})
            return {"results": [
                {"chunk_id": "c1", "snippet": "alpha beta"},
                {"chunk_id": "c2", "snippet": "gamma"},
            ][:k]}
        return fake_search

    def test_second_pass_uses_expanded_vector(self):
        from brain import prf

        class FakeEmbedder:
            model_name = "fake"

            def embed(self, texts):
                base = {"first query": [1.0, 0.0],
                        "alpha beta": [0.0, 1.0],
                        "gamma": [0.0, 0.0]}
                rows = [base.get(t, [0.0, 0.0]) for t in texts]
                return np.asarray(rows, dtype=np.float32)

        calls = []
        result = prf.search_with_prf(
            "first query", "DBS", mode="hybrid", k=2, feedback_docs=2,
            embedder=FakeEmbedder(),
            _search=self._fake_search_factory(calls),
            _full_texts=lambda c, d, ids: {"c1": "alpha beta",
                                           "c2": "gamma"})
        self.assertTrue(result["prf"]["expanded"])
        self.assertEqual(calls[0]["override"], None)     # pass 1: raw embed
        override = calls[1]["override"]                   # pass 2: expanded
        self.assertIsNotNone(override)
        self.assertGreater(override[1], 0.0)              # moved toward docs
        self.assertEqual(len(result["results"]), 2)

    def test_empty_first_pass_skips_expansion(self):
        from brain import prf

        calls = []

        def empty_search(*a, **kw):
            calls.append(kw.get("k"))
            return {"results": []}

        result = prf.search_with_prf(
            "q", "DBS", mode="keyword", k=3, embedder=None,
            _search=empty_search, _full_texts=lambda *a: {})
        self.assertFalse(result["prf"]["expanded"])
        self.assertEqual(result["results"], [])

    def test_missing_embedder_fails_loud(self):
        from brain import prf

        with self.assertRaisesRegex(prf.PrfError, "embedder"):
            prf.search_with_prf("q", "DBS", mode="hybrid", embedder=None,
                                _search=lambda *a, **kw: {"results": []},
                                _full_texts=lambda *a: {})


if __name__ == "__main__":
    unittest.main()
