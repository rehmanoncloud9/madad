import os
import tempfile
import unittest

from unittest import mock

import numpy as np


QUESTIONS = [
    {"question": "q1", "course": "DBS", "_file": "question_01.json",
     "expected_chunk_ids": ["a"], "expected_topic": "t1"},
    {"question": "q2", "course": "DBS", "_file": "question_02.json",
     "expected_chunk_ids": ["b", "c"], "expected_topic": "t2"},
]


HERE = os.getcwd()


class FakeEmbedder:
    """Deterministic model-free embedder — tests never load real models."""

    model_name = "fake"

    def embed(self, texts):
        return np.zeros((len(texts), 4), dtype=np.float32)


def fake_batch(requests, engine_path="", data_dir=""):
    responses = []
    for r in requests:
        if r["query_text"] == "q1":
            results = [{"chunk_id": "a", "score": 1.0},
                       {"chunk_id": "x", "score": 0.5}]
            latency = 12.5
        else:
            results = [{"chunk_id": "y", "score": 1.0},
                       {"chunk_id": "b", "score": 0.9}]
            latency = 40.0
        responses.append({"ok": True, "latency_ms": latency,
                          "results": results})
    return responses


class TestEvaluationExtras(unittest.TestCase):
    def _run(self, modes):
        from brain import evaluation

        with mock.patch.object(evaluation, "load_questions",
                               return_value=[dict(q) for q in QUESTIONS]), \
             mock.patch.object(evaluation, "query_engine_batch",
                               side_effect=fake_batch):
            return evaluation.evaluate(modes=modes, embedder=FakeEmbedder())

    def test_rrf_mode_builds_fusion_request(self):
        captured = []

        def spy_batch(requests, **kw):
            captured.extend(requests)
            return fake_batch(requests)

        from brain import evaluation
        with mock.patch.object(evaluation, "load_questions",
                               return_value=[dict(q) for q in QUESTIONS]), \
             mock.patch.object(evaluation, "query_engine_batch",
                               side_effect=spy_batch):
            evaluation.evaluate(modes=["rrf"], embedder=FakeEmbedder())
        self.assertEqual(len(captured), 2)
        for req in captured:
            self.assertEqual(req["mode"], "hybrid")
            self.assertEqual(req["fusion"], {"method": "rrf"})

    def test_new_metrics_and_latency_in_report(self):
        report = self._run(["keyword"])
        stats = report["modes"]["keyword"]
        # Each query retrieves 2 results (fewer than k): P@k counts
        # relevant-over-shown -> q1 1/2, q2 1/2.
        self.assertAlmostEqual(stats["precision_at_k"], 0.5)
        # q1: a at rank 1 -> recall 1.0; q2: b at rank 2 of two expected -> 0.5.
        self.assertAlmostEqual(stats["recall_at_k"], 0.75)
        self.assertAlmostEqual(stats["hit_rate"], 1.0)
        # AP q1: P@1 = 1.0; AP q2: single relevant hit at rank 2 -> (1/2)/2.
        self.assertAlmostEqual(stats["map"], (1.0 + 0.25) / 2)
        self.assertAlmostEqual(stats["latency_ms_p50"], 12.5)
        self.assertAlmostEqual(stats["latency_ms_p95"], 40.0)

    def test_save_report_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                from brain import evaluation
                report = self._run(["keyword"])
                path = evaluation.save_report(report, reports_dir="reports",
                                              stamp="STAMP")
                self.assertTrue(os.path.exists(path))
                with open(path, encoding="utf-8") as f:
                    body = f.read()
                self.assertIn("recall@", body)
            finally:
                os.chdir(HERE)

    def test_unknown_mode_still_rejected(self):
        with self.assertRaisesRegex(Exception, "unknown mode"):
            self._run(["bogus"])


if __name__ == "__main__":
    unittest.main()



if __name__ == "__main__":
    unittest.main()
