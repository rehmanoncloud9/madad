import os
import tempfile
import unittest

from brain.flashcards import (
    DIFFICULTY_FEATURE_NAMES,
    FlashcardError,
    count_syllables,
    difficulty_score,
    extract_definitions,
    extract_keyphrase,
    flesch_reading_ease,
    format_cards,
    generate_cards,
    generate_distractors,
    make_cloze_card,
    make_definition_cards,
    make_mcq,
    train_difficulty_model,
)
from brain.interface_files import Chunk, update_registry, write_chunk_file
from brain.prerequisites import CourseStats


def make_chunk(chunk_id, topic, text, source_file="lec.pdf"):
    return Chunk(chunk_id=chunk_id, course_id="T", doc_type="lecture",
                source_file=source_file, page_or_slide="1", text=text,
                topic_tags=[topic], ocr_confidence=None)


class TestKeyphraseAndCloze(unittest.TestCase):
    def test_extract_keyphrase_prefers_earliest_line_then_earliest_term(self):
        text = ("Keys identify rows uniquely in a relation.\n"
               "Normalization is discussed in a later section here.")
        terms = ["normalization", "keys"]
        line, term = extract_keyphrase(text, terms)
        self.assertEqual(term, "keys")
        self.assertIn("Keys identify rows", line)

    def test_extract_keyphrase_skips_short_bullet_fragments(self):
        # "27" and "? " lines are too short to be usable questions; the real
        # sentence containing "keys" should win instead.
        text = "27\n? \nPrimary keys enforce uniqueness across every row here."
        line, term = extract_keyphrase(text, ["keys"])
        self.assertEqual(term, "keys")
        self.assertIn("Primary keys enforce", line)

    def test_extract_keyphrase_none_when_no_match(self):
        self.assertIsNone(extract_keyphrase("nothing relevant here", ["sql"]))
        self.assertIsNone(extract_keyphrase("some text", []))

    def test_make_cloze_card_blanks_the_keyphrase(self):
        chunk = make_chunk("c1", "db", "Normalization removes redundancy from "
                           "relational tables by decomposing them carefully.")
        card = make_cloze_card(chunk, "db", ["normalization"])
        self.assertEqual(card["type"], "cloze")
        self.assertEqual(card["answer"], "normalization")
        self.assertIn("____", card["question"])
        self.assertNotIn("Normalization", card["question"])

    def test_make_cloze_card_none_on_short_chunk_or_no_keyphrase(self):
        short = make_chunk("c1", "db", "too short")
        self.assertIsNone(make_cloze_card(short, "db", ["normalization"]))
        long_no_match = make_chunk(
            "c2", "db", "a" * 60 + " nothing distinctive appears in this text")
        self.assertIsNone(make_cloze_card(long_no_match, "db", ["sql"]))


class TestDefinitionMining(unittest.TestCase):
    def test_is_a_pattern(self):
        text = "Normalization is a process that reduces data redundancy."
        found = extract_definitions(text)
        self.assertEqual(found[0][0], "Normalization")
        self.assertIn("reduces data redundancy", found[0][1])

    def test_refers_to_pattern(self):
        text = "ACID refers to atomicity, consistency, isolation, durability."
        found = extract_definitions(text)
        self.assertEqual(found[0][0], "ACID")

    def test_is_defined_as_pattern(self):
        text = "A trigger is defined as a stored procedure that runs automatically."
        found = extract_definitions(text)
        self.assertTrue(any("trigger" in t.lower() for t, _ in found))

    def test_rejects_instruction_and_question_fragments(self):
        # Real DBS/OOP-corpus false positives: lab/quiz text like "Retrieve
        # products that cost more" or "Who is the manager" fits the "X
        # is/are Y" shape but isn't a genuine definition.
        for text in ("Retrieve products that are out of stock in the list.",
                    "Who is responsible for this decision in the end.",
                    "If there is no match found in the table return null."):
            found = extract_definitions(text)
            self.assertEqual(found, [], f"false positive on: {text!r}")

    def test_rejects_single_letter_terms(self):
        # Real DBS-corpus false positive: relational-algebra notation like
        # "P is a determinant" matched a bare single capital letter as a
        # "term" before the minimum-length fix.
        text = "P is a determinant of the functional dependency shown here."
        found = extract_definitions(text)
        self.assertFalse(any(term == "P" for term, _ in found))

    def test_rejects_bad_openers_and_overlong_terms(self):
        text = ("This is a placeholder sentence that should not become a card. "
               "The quick brown fox jumping over is a long multi word phrase here.")
        found = extract_definitions(text)
        for term, _ in found:
            self.assertFalse(term.startswith(("This", "The quick")))

    def test_make_definition_cards_shape(self):
        chunk = make_chunk("c1", "db", "A schema is a blueprint describing "
                           "the structure of a database.")
        cards = make_definition_cards(chunk, "db")
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["type"], "definition")
        self.assertTrue(cards[0]["question"].startswith("What is"))


class TestDistractorsAndMcq(unittest.TestCase):
    def setUp(self):
        chunks = (
            [make_chunk(f"a{i}", "keys", "keys keys primary keys foreign keys "
                       "candidate keys unique constraint identify rows")
            for i in range(3)]
            + [make_chunk(f"b{i}", "normalization", "normalization removes "
                         "redundancy anomaly functional dependency schema")
              for i in range(3)]
            + [make_chunk(f"c{i}", "sql", "sql select insert update delete "
                         "query statement clause syntax")
              for i in range(3)])
        self.stats = CourseStats(chunks)

    def test_distractors_come_from_other_topics_only(self):
        distractors = generate_distractors("keys", "keys", self.stats, k=3)
        self.assertTrue(distractors)
        for d in distractors:
            self.assertNotIn(d, self.stats.distinctive_terms.get("keys", []))
        self.assertNotIn("keys", distractors)

    def test_distractors_deterministic_given_seed(self):
        d1 = generate_distractors("keys", "keys", self.stats, k=3, seed=7)
        d2 = generate_distractors("keys", "keys", self.stats, k=3, seed=7)
        self.assertEqual(d1, d2)

    def test_make_mcq_correct_index_points_at_the_answer(self):
        card = {"type": "cloze", "topic": "keys", "answer": "keys",
               "question": "____ identify rows uniquely.", "chunk_id": "a0",
               "source_file": "f"}
        mcq = make_mcq(card, self.stats, k=3, seed=1)
        self.assertEqual(mcq["options"][mcq["correct_index"]], "keys")
        self.assertEqual(len(mcq["options"]), mcq["distractor_count"] + 1)

    def test_make_mcq_definition_card_uses_term_not_definition_text(self):
        card = {"type": "definition", "topic": "sql", "term": "sql",
               "answer": "a language for managing relational data",
               "question": "What is sql?", "chunk_id": "c0", "source_file": "f"}
        mcq = make_mcq(card, self.stats, k=2, seed=1)
        self.assertEqual(mcq["options"][mcq["correct_index"]], "sql")


class TestReadability(unittest.TestCase):
    def test_syllable_counts(self):
        self.assertEqual(count_syllables("cat"), 1)
        self.assertEqual(count_syllables("code"), 1)
        self.assertEqual(count_syllables("the"), 1)
        self.assertEqual(count_syllables("normalization"), 5)

    def test_flesch_prefers_short_simple_sentences(self):
        simple = "Cats sit. Dogs run. Birds fly."
        complex_ = ("The multifaceted epistemological ramifications of "
                   "post-structuralist methodological frameworks necessitate "
                   "comprehensive interdisciplinary reconceptualization.")
        self.assertGreater(flesch_reading_ease(simple), flesch_reading_ease(complex_))

    def test_degenerate_text_returns_neutral_score(self):
        self.assertEqual(flesch_reading_ease(""), 50.0)
        self.assertEqual(flesch_reading_ease("...!!!"), 50.0)


class TestDifficulty(unittest.TestCase):
    def test_score_is_clamped_to_unit_interval(self):
        self.assertGreaterEqual(difficulty_score((0, 0, 0, 0)), 0.0)
        self.assertLessEqual(difficulty_score((10, 10, 10, 10)), 1.0)

    def test_higher_features_score_higher(self):
        low = difficulty_score((0.1, 0.1, 0.1, 0.1))
        high = difficulty_score((0.9, 0.9, 0.9, 0.9))
        self.assertLess(low, high)

    def test_train_needs_minimum_observations(self):
        with self.assertRaises(FlashcardError):
            train_difficulty_model([{"features": (0.5,) * 4, "correct": True}])

    def test_train_needs_both_classes(self):
        obs = [{"features": (0.5,) * 4, "correct": True} for _ in range(5)]
        with self.assertRaises(FlashcardError):
            train_difficulty_model(obs)

    def test_train_recovers_a_clear_signal(self):
        # High-rarity/high-distractor-closeness features consistently wrong;
        # low features consistently right — a trivially separable synthetic
        # set proving the training plumbing works end to end.
        obs = []
        for _ in range(6):
            obs.append({"features": (0.9, 0.9, 0.9, 0.9), "correct": False})
            obs.append({"features": (0.1, 0.1, 0.1, 0.1), "correct": True})
        model = train_difficulty_model(obs)
        hard_pred = model.predict([[0.9, 0.9, 0.9, 0.9]])[0]
        easy_pred = model.predict([[0.1, 0.1, 0.1, 0.1]])[0]
        self.assertEqual(hard_pred, 1)   # predicts "wrong"
        self.assertEqual(easy_pred, 0)   # predicts "correct"
        self.assertEqual(len(DIFFICULTY_FEATURE_NAMES), 4)


class TestGenerateCardsEndToEnd(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        chunks = []
        for i in range(6):
            chunks.append(make_chunk(
                f"db{i}", "db-fundamentals",
                f"A database is a structured collection of related data, "
                f"item {i}. Normalization removes redundancy from tables "
                f"across the whole schema design process here today.",
                source_file=f"lec{i}.pdf"))
        for i in range(6):
            chunks.append(make_chunk(
                f"sql{i}", "sql",
                f"SQL is a language used to query relational databases, "
                f"item {i}. A query retrieves rows matching some condition "
                f"from one or more tables joined together carefully.",
                source_file=f"sql{i}.pdf"))
        course_dir = os.path.join("data", "courses", "FC")
        os.makedirs(course_dir)
        write_chunk_file(os.path.join(course_dir, "chunks.jsonl"), chunks)
        update_registry(os.path.join("data", "registry.json"), "FC", {
            "semester": "test",
            "index_paths": {"chunks": "courses/FC/chunks.jsonl"},
            "chunk_count": len(chunks), "last_indexed": "2026-01-01T00:00:00Z",
            "format_version": 1})

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_generates_capped_mcq_cards_per_topic(self):
        cards = generate_cards("FC", data_dir="data", max_per_topic=2, seed=3)
        self.assertGreater(len(cards), 0)
        by_topic = {}
        for c in cards:
            by_topic.setdefault(c["topic"], []).append(c)
            self.assertIn(c["type"], ("cloze", "definition"))
            self.assertIn("options", c)
            self.assertEqual(c["options"][c["correct_index"]],
                            c["answer"] if c["type"] == "cloze" else c["term"])
        for topic_cards in by_topic.values():
            self.assertLessEqual(len(topic_cards), 2)

    def test_without_mcq_flag_cards_have_no_options(self):
        cards = generate_cards("FC", data_dir="data", max_per_topic=1, mcq=False)
        self.assertTrue(cards)
        for c in cards:
            self.assertNotIn("options", c)

    def test_unknown_course_fails_loud(self):
        with self.assertRaises(FlashcardError):
            generate_cards("GHOST", data_dir="data")

    def test_format_cards_smoke(self):
        cards = generate_cards("FC", data_dir="data", max_per_topic=1)
        text = format_cards(cards)
        self.assertIn(f"{len(cards)} card(s)", text)
        self.assertEqual(format_cards([]),
                         "no cards generated — needs tagged chunks "
                         "(discover-topics or tag)")


if __name__ == "__main__":
    unittest.main()
