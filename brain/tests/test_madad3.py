import os
import random
import tempfile
import unittest

import numpy as np

from brain import concepts, nn, quizroom, sorter


class TestEncoder(unittest.TestCase):
    def test_numpy_and_onnx_agree(self):
        try:
            e = nn.NumpyEncoder()
        except (nn.ModelMissing, ImportError) as err:
            self.skipTest(str(err))
        if e.session is None:
            self.skipTest("no onnxruntime")
        texts = ["A class is a blueprint.", "x", "Derivatives measure change. " * 30]
        fast = e.embed(texts)
        e.session = None
        slow = e.embed(texts)
        self.assertGreater((fast * slow).sum(1).min(), 0.9999)


class TestSorter(unittest.TestCase):
    def test_learns_courses_and_rejects_strangers(self):
        rng = np.random.RandomState(0)
        hub = sorter._unit(rng.randn(3, 32))
        mk = lambda h: sorter._unit(h + rng.randn(12, 32) * 0.06)
        files = [(c, mk(hub[i]).astype(np.float32)) for i, c in enumerate("AB") for _ in range(10)]
        out = {"a": hub[0], "b": hub[1], "z": hub[2]}
        s = sorter.LiveSorter(files, ["A", "B"], lambda t: sorter._unit(
            np.vstack([out[x] for x in t])).astype(np.float32))
        p = s.classify("f", ["b"])["probs"]
        self.assertGreater(p["B"], 0.9)
        self.assertIsNone(s.looks_out_of_course(["b"], "B"))
        best = max(s.classify("f", ["z"])["probs"].items(), key=lambda kv: kv[1])[0]
        self.assertTrue(s.looks_out_of_course(["z"], best))


class TestConcepts(unittest.TestCase):
    def test_questions_have_one_right_option(self):
        rng = np.random.RandomState(1)
        vec = {}
        emb = lambda t: vec.setdefault(t, sorter._unit(rng.randn(1, 64))[0])
        entries = [{"id": str(i), "term": w, "text": f"a thing number {i}", "chunk": "c",
                    "file": "f", "where": "1"} for i, w in enumerate(
                        ["Stack", "Queue", "Heap", "Graph", "Trie"])]
        qs = concepts.questions(entries, emb, 5, random.Random(0))
        self.assertTrue(qs)
        for q in qs:
            self.assertEqual(len(set(q["options"])), 4)
            right = q["options"][q["answer"]]
            e = next(x for x in entries if q["id"][:-1] == x["id"])
            self.assertIn(right, (e["term"], e["text"]))

    def test_glossary_resumes(self):
        class C:
            chunk_id, source_file, page_or_slide = "c", "f", "1"

        class M:
            calls = 0

            def p_yes(self, *_):
                M.calls += 1
                return 0.99
        with tempfile.TemporaryDirectory() as d:
            found = [("Stack", "a structure that is last in first out", C)]
            concepts.Glossary(d, "X").build(found, "X", M())
            g = concepts.Glossary(d, "X")
            self.assertTrue(g.build(found, "X", M()))
            self.assertEqual((M.calls, len(g.entries)), (1, 1))


class TestPretty(unittest.TestCase):
    def test_maths(self):
        self.assertEqual(quizroom.pretty("3x^2*y + (1)xy + (-1)"), "3x²y + xy - 1")


if __name__ == "__main__":
    unittest.main()
