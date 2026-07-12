import unittest

from brain.ask import AskError, ask


class TestAskModeRules(unittest.TestCase):
    def test_no_retrieval_means_no_answer_and_no_llm_call(self):
        def empty_search(*a, **kw):
            return {"results": []}

        def must_not_be_called(prompt, model):
            raise AssertionError("LLM was called without retrieved sources")

        with self.assertRaisesRegex(AskError, "refusing to answer"):
            ask("what is love", "DBS", _search=empty_search,
                _generate=must_not_be_called)

    def test_answer_carries_engine_sources(self):
        def fake_search(*a, **kw):
            return {"results": [{"chunk_id": "nonexistent-id",
                                 "source_file": "lec.pdf",
                                 "page_or_slide": "page 3",
                                 "doc_type": "lecture",
                                 "snippet": "normalization removes redundancy",
                                 "score": 1.0}]}

        captured = {}

        def fake_generate(prompt, model):
            captured["prompt"] = prompt
            return "Normalization removes redundancy [1]."

        result = ask("what is normalization", "DBS", _search=fake_search,
                     _generate=fake_generate)
        self.assertIn("[1]", result["answer"])
        self.assertEqual(result["sources"][0]["source_file"], "lec.pdf")
        # The prompt contains the excerpt and the only-use-sources instruction.
        self.assertIn("normalization removes redundancy", captured["prompt"])
        self.assertIn("ONLY", captured["prompt"])

    def test_empty_llm_answer_fails_loud(self):
        def fake_search(*a, **kw):
            return {"results": [{"chunk_id": "x", "source_file": "a",
                                 "page_or_slide": "1", "doc_type": "notes",
                                 "snippet": "text", "score": 1.0}]}

        with self.assertRaisesRegex(AskError, "empty answer"):
            ask("q", "DBS", _search=fake_search, _generate=lambda p, m: "  ")


if __name__ == "__main__":
    unittest.main()
