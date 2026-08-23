import os
import tempfile
import unittest

from brain.flashcards import export_anki_tsv, run_quiz_session


CARDS = [
    {"type": "cloze", "topic": "normalization",
     "question": "The process is [normalization].",
     "answer": "normalization",
     "options": ["normalization", "keys", "indexing", "transactions"],
     "correct_index": 0},
    {"type": "definition", "topic": "keys",
     "question": "What is a primary key?", "answer": "A unique row identifier."},
    {"type": "cloze", "topic": "normalization",
     "question": "Another card.", "answer": "x"},
]


class TestAnkiExport(unittest.TestCase):
    def test_tsv_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_anki_tsv(CARDS, os.path.join(tmp, "deck.txt"),
                                   deck_name="DBS")
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        self.assertEqual(lines[0], "#separator:tab")
        self.assertEqual(lines[1], "#html:true")
        self.assertEqual(len(lines), 3 + len(CARDS))
        row = lines[3].split("\t")
        self.assertEqual(len(row), 4)
        self.assertIn("normalization", row[2])  # topic tag column

    def test_tabs_sanitized_in_fields(self):
        cards = [{"type": "cloze", "topic": "t", "question": "a\tb\nc",
                  "answer": "d"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = export_anki_tsv(cards, os.path.join(tmp, "d.txt"))
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        data_row = lines[3]
        self.assertNotIn("\n", data_row)
        # exactly 4 columns despite tabs/newlines inside the text
        self.assertEqual(len(data_row.split("\t")), 4)


class TestQuizSession(unittest.TestCase):
    def _print_silent(self, *_):
        pass

    def test_mcq_grading_and_scorecard(self):
        answers = iter(["1", "skip"])
        result = run_quiz_session(
            CARDS[:1], seed=1,
            input_fn=lambda _: next(answers),
            print_fn=self._print_silent)
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["correct"], 1)
        self.assertAlmostEqual(result["quality"], 1.0)
        self.assertEqual(result["per_topic"]["normalization"]["correct"], 1)

    def test_self_graded_card_flow(self):
        answers = iter(["", "y"])  # reveal, then admit correct
        result = run_quiz_session(
            CARDS[1:2], seed=1,
            input_fn=lambda _: next(answers),
            print_fn=self._print_silent)
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["correct"], 1)

    def test_empty_deck_is_clean_zero(self):
        result = run_quiz_session([], input_fn=lambda _: "",
                                  print_fn=self._print_silent)
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["quality"], 0.0)

    def test_deterministic_order_for_seed(self):
        orders = []
        for _ in range(2):
            seen = []
            run_quiz_session(
                CARDS, seed=9,
                input_fn=lambda _: "skip",
                print_fn=lambda text=None: seen.append(text))
            joined = " ".join(str(s) for s in seen)
            orders.append(joined)
        self.assertEqual(orders[0], orders[1])


if __name__ == "__main__":
    unittest.main()
