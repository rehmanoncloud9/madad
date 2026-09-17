import unittest

from brain.quizparse import parse_course_chunks, parse_mcqs


CANONICAL = """1. Which normal form removes transitive dependencies?
A) 1NF  B) 2NF
C) 3NF  D) BCNF
Answer: C

2. What does a foreign key reference?
A) a candidate key of another relation
B) its own table only
Answer: A"""

DOT_VARIANT = """Q1. Define entity integrity.
(A) Rows must have unique primary keys.
(B) Foreign keys may be null.
Answer - A"""


class TestParseMcqs(unittest.TestCase):
    def test_canonical_format(self):
        cards = parse_mcqs(CANONICAL, topic="normalization")
        self.assertEqual(len(cards), 2)
        first = cards[0]
        self.assertEqual(first["type"], "past_paper_mcq")
        self.assertEqual(len(first["options"]), 4)
        self.assertEqual(first["correct_index"], 2)  # C
        self.assertEqual(cards[0]["topic"], "normalization")

    def test_parenthesized_options_and_dash_answer(self):
        cards = parse_mcqs(DOT_VARIANT, topic="keys")
        self.assertEqual(len(cards), 1)
        self.assertEqual(len(cards[0]["options"]), 2)
        self.assertEqual(cards[0]["correct_index"], 0)
        # (A)-style bullets keep the letter out of the option text.
        self.assertNotIn("(A)", cards[0]["options"][0])

    def test_answer_key_block(self):
        text = ("3. Pick the aggregate function\n"
                "A) WHERE  B) COUNT  C) GROUP\n"
                "Answers: 3-B")
        cards = parse_mcqs(text, topic="sql")
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["correct_index"], 1)

    def test_no_answer_means_self_graded(self):
        text = ("4. What is a view?\n"
                "A) a virtual table\n"
                "B) an index\n")
        card = parse_mcqs(text)[0]
        self.assertIsNone(card["correct_index"])

    def test_prose_without_options_is_ignored(self):
        self.assertEqual(parse_mcqs("Just some lecture prose about keys."), [])


class TestCourseChunks(unittest.TestCase):
    class _Chunk:
        def __init__(self, doc_type, text, tags=("db",), cid="c"):
            self.doc_type = doc_type
            self.text = text
            self.topic_tags = list(tags)
            self.chunk_id = cid
            self.source_file = "quiz.pdf"

    def test_only_quiz_and_past_paper_parsed(self):
        mcq_text = "5. Choose one\nA) x B) y\nAnswer: B"
        chunks = [
            self._Chunk("lecture", mcq_text, cid="lec"),
            self._Chunk("past_paper", mcq_text, cid="pp"),
            self._Chunk("notes", "plain prose", cid="notes"),
        ]
        cards = parse_course_chunks(chunks)
        sources = {c["chunk_id"] for c in cards}
        self.assertEqual(sources, {"pp"})


if __name__ == "__main__":
    unittest.main()
