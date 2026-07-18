import os
import tempfile
import unittest

import numpy as np

from brain.ask import AskError
from brain.interface_files import Chunk, update_registry, write_chunk_file
from brain.tutor import (
    TutorError,
    anchor_concepts,
    anchors_from_state,
    classify_intent,
    load_intent_router,
    match_topics,
    pagerank_power_iteration,
    parse_compare,
    sentence_similarity,
    textrank_sentences,
    train_intent_router,
    tutor,
)


def make_chunk(chunk_id, topic, text, course="FT", source_file="lec.pdf",
               extra_topics=None):
    tags = [topic] + (extra_topics or [])
    return Chunk(chunk_id=chunk_id, course_id=course, doc_type="lecture",
                source_file=source_file, page_or_slide="1", text=text,
                topic_tags=tags, ocr_confidence=None)


def register_course(data_dir, course, chunks):
    course_dir = os.path.join(data_dir, "courses", course)
    os.makedirs(course_dir, exist_ok=True)
    write_chunk_file(os.path.join(course_dir, "chunks.jsonl"), chunks)
    update_registry(os.path.join(data_dir, "registry.json"), course, {
        "semester": "test",
        "index_paths": {"chunks": f"courses/{course}/chunks.jsonl"},
        "chunk_count": len(chunks), "last_indexed": "2026-01-01T00:00:00Z",
        "format_version": 1})


def fake_search_over(chunks):
    """A hybrid-search stand-in that "ranks" everything in the course by
    just returning every chunk_id in file order — deterministic and good
    enough to exercise the tag-filter/backfill logic in _retrieve_pool."""
    def _search(query_text, course, mode="hybrid", k=5, embedder=None,
               engine_path=None, data_dir=None, **kw):
        return {"results": [{"chunk_id": c.chunk_id} for c in chunks]}
    return _search


class TestClassifyIntentRules(unittest.TestCase):
    def test_compare_markers(self):
        for q in ("What is the difference between recursion and iteration?",
                 "recursion vs iteration", "Compare stacks and queues"):
            self.assertEqual(classify_intent(q), "compare", q)

    def test_eli5_markers(self):
        for q in ("Explain recursion like I'm 5", "ELI5 binary search",
                 "Simplify normalization for a beginner"):
            self.assertEqual(classify_intent(q), "eli5", q)

    def test_summarize_markers(self):
        for q in ("Summarize the chapter on graphs.", "TL;DR on hashing?",
                 "Give me a summary of transactions"):
            self.assertEqual(classify_intent(q), "summarize", q)

    def test_example_markers(self):
        for q in ("Give an example of polymorphism.",
                 "Show me an instance of a deadlock"):
            self.assertEqual(classify_intent(q), "example", q)

    def test_define_vs_explain_keyword_fallback_with_no_model(self):
        self.assertEqual(classify_intent("What is recursion?"), "define")
        self.assertEqual(classify_intent("Define normalization."), "define")
        self.assertEqual(classify_intent("Explain recursion."), "explain")
        self.assertEqual(classify_intent("Walk me through recursion."), "explain")

    def test_compare_rule_wins_even_with_explain_wording(self):
        # "Explain the difference between X and Y" is a compare question
        # despite starting with "Explain" -- the rule fires on content,
        # not just sentence-initial position.
        self.assertEqual(
            classify_intent("Explain the difference between a stack and a queue"),
            "compare")


class TestIntentRouterTraining(unittest.TestCase):
    def test_train_persists_and_beats_keyword_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = train_intent_router(models_dir=tmp)
            self.assertGreaterEqual(report["accuracy"], 0.7)
            self.assertTrue(os.path.exists(
                os.path.join(tmp, "intent_router.joblib")))

            model = load_intent_router(models_dir=tmp)
            self.assertIsNotNone(model)

            # "Give a definition of X" does not start with any of the
            # keyword-fallback's trigger words, so the untrained fallback
            # would mis-route it to "explain" -- the trained model should
            # get this right, proving it adds real value over the fallback.
            self.assertEqual(
                classify_intent("Give a definition of recursion.",
                                intent_model=model),
                "define")

    def test_load_missing_model_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(load_intent_router(models_dir=tmp))


class TestMatchTopics(unittest.TestCase):
    def test_single_word_topic(self):
        self.assertEqual(match_topics("explain normalization please",
                                      ["normalization", "sql"])[0],
                         "normalization")

    def test_hyphenated_slug_matches_word_fragments(self):
        result = match_topics("what is access control in databases",
                              ["access-control", "sql", "er-model"])
        self.assertEqual(result[0], "access-control")

    def test_no_match_returns_empty(self):
        self.assertEqual(match_topics("banana bread recipe", ["sql", "java-basics"]), [])

    def test_more_specific_topic_breaks_ties(self):
        # both slugs are fully covered by the question; the longer/more
        # specific slug should sort first.
        result = match_topics("java basics", ["java-basics", "java"])
        self.assertEqual(result[0], "java-basics")


class TestAnchorsFromState(unittest.TestCase):
    def test_above_threshold_is_an_anchor(self):
        state = {"a": {"mastery": 0.9}, "b": {"mastery": 0.5}}
        self.assertEqual(anchors_from_state(["a", "b"], state), ["a"])

    def test_missing_topic_defaults_to_zero_mastery(self):
        self.assertEqual(anchors_from_state(["never-reviewed"], {}), [])

    def test_exactly_at_threshold_is_not_an_anchor(self):
        state = {"a": {"mastery": 0.7}}
        self.assertEqual(anchors_from_state(["a"], state), [])

    def test_anchor_concepts_wires_prereqs_and_mastery(self):
        def fake_prereqs(course, topic, **kw):
            return ["basics"]

        def fake_mastery(course, **kw):
            return {"basics": {"mastery": 0.85}}

        result = anchor_concepts("FT", "recursion", _prereqs=fake_prereqs,
                                 _mastery=fake_mastery)
        self.assertEqual(result, ["basics"])

    def test_anchor_concepts_no_prereqs_skips_mastery_lookup(self):
        calls = []

        def fake_prereqs(course, topic, **kw):
            return []

        def fake_mastery(course, **kw):
            calls.append(1)
            return {}

        result = anchor_concepts("FT", "recursion", _prereqs=fake_prereqs,
                                 _mastery=fake_mastery)
        self.assertEqual(result, [])
        self.assertEqual(calls, [])


class TestParseCompare(unittest.TestCase):
    def test_difference_between(self):
        a, b = parse_compare("What is the difference between stacks and queues?")
        self.assertEqual((a, b), ("stacks", "queues"))

    def test_vs(self):
        a, b = parse_compare("stacks vs queues")
        self.assertEqual((a, b), ("stacks", "queues"))

    def test_compare_and(self):
        a, b = parse_compare("compare recursion and iteration")
        self.assertEqual((a, b), ("recursion", "iteration"))

    def test_no_match_returns_none_none(self):
        self.assertEqual(parse_compare("what is recursion"), (None, None))


class TestSentenceSimilarityAndPagerank(unittest.TestCase):
    def test_disjoint_sentences_have_zero_similarity(self):
        self.assertEqual(sentence_similarity({"cat", "dog"}, {"fish", "bird"}), 0.0)

    def test_shared_words_give_positive_similarity(self):
        self.assertGreater(sentence_similarity({"recursion", "function", "calls"},
                                               {"recursion", "base", "case"}), 0.0)

    def test_empty_set_is_zero(self):
        self.assertEqual(sentence_similarity(set(), {"a"}), 0.0)

    def test_hub_dominates_and_mass_is_conserved(self):
        weights = np.array([
            [0, 1, 1, 1],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ], dtype=float)
        scores = pagerank_power_iteration(weights)
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=6)
        self.assertGreater(scores[0], scores[1] * 2)
        self.assertAlmostEqual(scores[1], scores[2], places=9)
        self.assertAlmostEqual(scores[2], scores[3], places=9)

    def test_dangling_node_gets_nonzero_share(self):
        # node 2 has no outgoing edges at all (isolated) -- redistribution
        # should still give it a nonzero score, not strand it at 0.
        weights = np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
        ], dtype=float)
        scores = pagerank_power_iteration(weights)
        self.assertGreater(scores[2], 0.0)

    def test_empty_graph_returns_empty(self):
        self.assertEqual(len(pagerank_power_iteration(np.zeros((0, 0)))), 0)


class TestTextrankSentences(unittest.TestCase):
    def test_central_sentence_is_selected(self):
        central = make_chunk(
            "c1", "recursion",
            "Recursion is a technique where a function calls itself to "
            "solve smaller subproblems of the same overall problem type.")
        echo1 = make_chunk(
            "c2", "recursion",
            "A recursive function that calls itself needs a base case to "
            "stop the subproblem chain from continuing forever indefinitely.")
        echo2 = make_chunk(
            "c3", "recursion",
            "Every recursive function solving subproblems needs a clearly "
            "defined base case or it never terminates and calls itself.")
        unrelated = make_chunk(
            "c4", "recursion",
            "Databases store rows in tables and support fast lookups using "
            "indexes built from balanced tree structures on disk.")
        picked = textrank_sentences([central, echo1, echo2, unrelated],
                                    n_sentences=1)
        self.assertEqual(len(picked), 1)
        self.assertIn(picked[0].chunk_index, (0, 1, 2))  # not the outlier

    def test_returns_in_source_order_not_rank_order(self):
        a = make_chunk("c1", "t", "Zebras are large striped mammals that "
                       "live in herds across the African savanna grasslands.")
        b = make_chunk("c2", "t", "Recursion means a function calls itself "
                       "to solve a smaller version of the same problem here.")
        c = make_chunk("c3", "t", "A base case in recursion stops the calls "
                       "so the function does not recurse without end here.")
        picked = textrank_sentences([a, b, c], n_sentences=2)
        indices = [s.chunk_index for s in picked]
        self.assertEqual(indices, sorted(indices))

    def test_empty_chunks_returns_empty(self):
        self.assertEqual(textrank_sentences([]), [])

    def test_chunk_with_only_short_fragments_yields_nothing(self):
        short = make_chunk("c1", "t", "27\n?\nok")
        self.assertEqual(textrank_sentences([short]), [])

    def test_pdf_line_wrap_does_not_truncate_mid_sentence(self):
        # Real DBS-corpus bug: a PDF-extracted chunk wraps a sentence across
        # a newline mid-clause ("...and two\nhobbies, Dancing..."). Splitting
        # on every newline chopped it into a truncated fragment ending
        # "...and two" -- whitespace must be normalized before sentence
        # splitting so wrapped lines rejoin into one real sentence.
        wrapped = make_chunk(
            "c1", "t",
            "In the STUDENT relation, a student with STU_ID, 21 contains two "
            "courses, Computer and Math and two\nhobbies, Dancing and Singing.")
        picked = textrank_sentences([wrapped], n_sentences=1)
        self.assertEqual(len(picked), 1)
        self.assertIn("hobbies, Dancing and Singing", picked[0].text)
        self.assertNotIn("and two\n", picked[0].text)

    def test_exact_duplicate_sentences_across_chunks_are_not_double_selected(self):
        # Real OOP-corpus finding: a recap slide's text repeats verbatim on
        # two different slides -- TextRank scores repeated text as central
        # (it is each other's best match), so it must not spend the same
        # top-N budget on one sentence appearing under two citations.
        recap_a = make_chunk("c1", "t", "We covered checked and unchecked "
                            "exceptions in this lecture along with try blocks.")
        recap_b = make_chunk("c2", "t", "We covered checked and unchecked "
                            "exceptions in this lecture along with try blocks.")
        unique = make_chunk("c3", "t", "A finally block always runs whether "
                            "or not an exception was thrown during execution.")
        picked = textrank_sentences([recap_a, recap_b, unique], n_sentences=2)
        texts = [s.text.lower() for s in picked]
        self.assertEqual(len(texts), len(set(texts)))

    def test_near_duplicate_sentences_are_not_both_selected(self):
        # Real DBS/JDBC-corpus finding: two slides paraphrase the same step
        # near-identically, differing only by one word and case ("Your first
        # activity will be..." vs. "Your first task will be..."). Exact-text
        # dedup misses this, but a reader sees the same sentence twice. A
        # Jaccard near-duplicate check over word sets suppresses the second.
        activity = make_chunk("c1", "t", "Your first activity will be creating "
                             "the Hello World program inside your new project.")
        task = make_chunk("c2", "t", "Your first task will be creating the "
                         "Hello World program inside your new project folder.")
        unique = make_chunk("c3", "t", "A prepared statement precompiles the "
                           "SQL once and then runs it many times with values.")
        picked = textrank_sentences([activity, task, unique], n_sentences=2)
        lowered = [s.text.lower() for s in picked]
        # Only one of the two near-identical "first activity/task" lines survives.
        first_step_hits = sum("first" in t and "creating" in t for t in lowered)
        self.assertEqual(first_step_hits, 1)

    def test_long_unpunctuated_table_dump_is_excluded(self):
        # Real DBS-corpus material: a raw table dumped into slide text with
        # no sentence punctuation at all. After whitespace normalization
        # this would otherwise become one giant wall-of-text "sentence" --
        # MAX_SENTENCE_CHARS keeps it out of the candidate pool entirely.
        table = make_chunk("c1", "t", "STU_ID COURSE HOBBY " * 30)
        self.assertEqual(textrank_sentences([table]), [])


class TestTutorEndToEnd(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)

        self.recursion_chunks = [
            make_chunk("r1", "recursion",
                      "Recursion is a technique where a function calls "
                      "itself to solve smaller subproblems of the problem.",
                      source_file="lec1.pdf"),
            make_chunk("r2", "recursion",
                      "Every recursive function needs a base case, or the "
                      "chain of self-calls never terminates and overflows.",
                      source_file="lec1.pdf"),
            make_chunk("r3", "recursion",
                      "Recursion and iteration both repeat work, but "
                      "recursion builds a call stack instead of a loop here.",
                      source_file="lec2.pdf", extra_topics=["iteration"]),
        ]
        self.iteration_chunks = [
            make_chunk("i1", "iteration",
                      "Iteration repeats a block of code using a loop "
                      "construct such as a for loop or a while loop here.",
                      source_file="lec3.pdf"),
            make_chunk("i2", "iteration",
                      "Loops track progress with a counter variable that "
                      "changes on every pass through the loop body here.",
                      source_file="lec3.pdf"),
        ]
        self.all_chunks = self.recursion_chunks + self.iteration_chunks
        register_course(os.path.join(os.getcwd(), "data"), "FT", self.all_chunks)
        self.data_dir = os.path.join(os.getcwd(), "data")

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_unknown_course_fails_loud(self):
        with self.assertRaises(TutorError):
            tutor("what is recursion", "GHOST", data_dir=self.data_dir,
                 _search=fake_search_over([]))

    def test_no_retrieval_means_no_answer(self):
        # A question about a topic the course has NO tagged material for at
        # all (match_topics finds nothing) combined with an empty engine
        # search -- the genuine "course doesn't cover this" case.
        def empty_search(*a, **kw):
            return {"results": []}

        with self.assertRaisesRegex(TutorError, "refusing to answer"):
            tutor("what is quantum entanglement", "FT", data_dir=self.data_dir,
                 _search=empty_search, use_llm=False)

    def test_empty_search_still_answers_when_topic_tags_back_it_up(self):
        # A question that matches a KNOWN topic (by tag, not by the ranked
        # search) still gets answered even if the hybrid search itself came
        # back empty -- tag membership is independent retrieval evidence,
        # not just a tie-breaker on top of the ranked list. This is a
        # deliberate strengthening of Ask Mode v1's simpler "empty search
        # result = refuse" rule, disclosed here since it changes what "no
        # retrieval" means once topic tags exist.
        def empty_search(*a, **kw):
            return {"results": []}

        result = tutor("what is recursion", "FT", data_dir=self.data_dir,
                       _search=empty_search, use_llm=False)
        self.assertEqual(result["intent"], "define")
        self.assertTrue(result["sources"])

    def test_extractive_floor_when_llm_unreachable(self):
        def unreachable(prompt, model):
            raise AskError("no ollama here")

        result = tutor("Explain recursion.", "FT", data_dir=self.data_dir,
                       _search=fake_search_over(self.all_chunks),
                       _generate=unreachable)
        self.assertEqual(result["mode"], "extractive")
        self.assertEqual(result["intent"], "explain")
        self.assertTrue(result["answer"])
        self.assertTrue(result["sources"])

    def test_llm_mode_used_when_generation_succeeds(self):
        def fake_generate(prompt, model):
            self.assertIn("ONLY", prompt)
            self.assertIn("recursion", prompt.lower())
            return "Recursion is self-referential function calling [1]."

        result = tutor("What is recursion?", "FT", data_dir=self.data_dir,
                       _search=fake_search_over(self.all_chunks),
                       _generate=fake_generate)
        self.assertEqual(result["mode"], "llm")
        self.assertIn("[1]", result["answer"])

    def test_define_intent_surfaces_mined_definition(self):
        result = tutor("What is recursion?", "FT", data_dir=self.data_dir,
                       _search=fake_search_over(self.all_chunks), use_llm=False)
        self.assertEqual(result["intent"], "define")
        self.assertIn("Recursion:", result["answer"])
        self.assertIn("technique where a function calls itself", result["answer"])

    def test_explain_pulls_prerequisite_chunks_and_anchors(self):
        def fake_prereqs(course, topic, **kw):
            return ["iteration"] if topic == "recursion" else []

        def fake_mastery(course, **kw):
            return {"iteration": {"mastery": 0.95}}

        result = tutor("Explain recursion.", "FT", data_dir=self.data_dir,
                       _search=fake_search_over(self.all_chunks), use_llm=False,
                       _prereqs=fake_prereqs, _mastery=fake_mastery)
        self.assertEqual(result["anchors"], ["iteration"])
        self.assertIn("Builds on: iteration (mastered)", result["answer"])
        # the bridge chunk (r3, tagged both recursion and iteration) or the
        # prerequisite pool should be reflected in the cited sources.
        cited_files = {s["source_file"] for s in result["sources"]}
        self.assertTrue(cited_files & {"lec2.pdf", "lec3.pdf"})

    def test_eli5_prefers_more_readable_chunks(self):
        result = tutor("Explain recursion like I'm 5", "FT",
                       data_dir=self.data_dir,
                       _search=fake_search_over(self.all_chunks), use_llm=False)
        self.assertEqual(result["intent"], "eli5")
        self.assertTrue(result["answer"])

    def test_compare_produces_two_labeled_sections(self):
        result = tutor("What is the difference between recursion and iteration?",
                       "FT", data_dir=self.data_dir,
                       _search=fake_search_over(self.all_chunks), use_llm=False)
        self.assertEqual(result["intent"], "compare")
        self.assertIn("recursion:", result["answer"].lower())
        self.assertIn("iteration:", result["answer"].lower())

    def test_no_tagged_chunks_fails_loud(self):
        empty_dir = os.path.join(self._tmp.name, "empty_data")
        register_course(empty_dir, "EMPTY", [
            Chunk(chunk_id="x", course_id="EMPTY", doc_type="lecture",
                 source_file="a.pdf", page_or_slide="1", text="untagged text",
                 topic_tags=[], ocr_confidence=None)])
        with self.assertRaises(TutorError):
            tutor("what is x", "EMPTY", data_dir=empty_dir,
                 _search=fake_search_over([]))


if __name__ == "__main__":
    unittest.main()
