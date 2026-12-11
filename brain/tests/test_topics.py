import json
import os
import random
import subprocess
import tempfile
import time
import types
import unittest

import numpy as np

from brain import cleaning, cloze, galaxy, intake, legacy_office, quizroom, topics


class TestCleaning(unittest.TestCase):
    def test_legal_notice_goes_content_stays(self):
        t = ("A graph is a set of vertices. Copyright 2020 Cengage Learning. All Rights Reserved. "
             "Editorial review has deemed that any suppressed content does not matter.")
        out = cleaning.strip_legal(t)
        self.assertIn("A graph is a set of vertices.", out)
        self.assertNotIn("suppressed", out)

    def test_ligatures(self):
        self.assertEqual(cleaning.strip_legal("ﬁnite eﬃcient"), "finite efficient")

    def test_running_header_removed_but_not_body(self):
        body = ["recursion", "graphs", "heaps", "tries", "hashing", "sorting", "stacks", "queues"]
        pages = [f"Dept of CS\nLecture about {w}\nMore on {w} today\nand an end\n{i}"
                 for i, w in enumerate(body, 1)]
        out = cleaning.strip_running_lines(pages)
        for text, w in zip(out, body):
            self.assertNotIn("Dept of CS", text)
            self.assertIn(f"Lecture about {w}", text)
            self.assertFalse(text.split("\n")[-1].isdigit())


class TestTopics(unittest.TestCase):
    def test_phrases_distinguish_groups(self):
        a = ["A binary search tree keeps every key in sorted order."] * 6
        b = ["A hash table stores a key in a bucket chosen by hashing."] * 6
        got = topics.key_phrases(a + b, [0] * 6 + [1] * 6)
        self.assertIn("binary search tree", got[0])
        self.assertTrue(any("hash table" in p for p in got[1]))

    def test_title_must_come_from_the_passages(self):
        class Model:
            def __init__(self, say):
                self.say = say

            def stream(self, *_):
                yield self.say
        text = ["A binary search tree keeps keys sorted."]
        args = ("Data Structures", ["binary search tree"], text, set())
        self.assertEqual(topics.title(Model("binary search tree"), *args), "Binary Search Tree")
        self.assertIsNone(topics.title(Model("Quantum Physics"), *args))

    def test_page_furniture_is_not_prose(self):
        self.assertFalse(topics.is_prose("Page 12 3 4 5 . . . . 88 1.2 x y z 4 5 6 7 8 9 10 11 12"))
        self.assertTrue(topics.is_prose("A tree is a connected graph that contains no cycle and "
                                        "every pair of vertices has one path."))


class TestCloze(unittest.TestCase):
    GOOD = ("A binary search tree is a data structure that keeps every key in sorted order so a "
            "lookup only follows one path.")

    def chunk(self, text):
        return types.SimpleNamespace(text=text, chunk_id="c", source_file="a/b.pdf",
                                     page_or_slide="p1", ocr_confidence=None)

    def test_only_standalone_teaching_sentences(self):
        self.assertEqual(cloze.sentences(self.GOOD), [self.GOOD])
        for bad in ("This is shown in the figure above and it is the one we used in the lab today.",
                    "Write a program that reads two numbers and prints the larger of the two numbers.",
                    "the tree is a thing that keeps all of the keys in a sorted order for lookup."):
            self.assertEqual(cloze.sentences(bad), [])

    def test_question_hides_its_answer(self):
        c = self.chunk(self.GOOD)
        rows = cloze.candidates([(self.GOOD, c)], ["binary search tree"], 5)
        self.assertEqual(rows[0][1], "binary search tree")
        q = cloze.make(*rows[0][:2], ["hash table", "linked list", "priority queue"], c)
        self.assertEqual(q["options"][q["answer"]], "binary search tree")
        self.assertNotIn("binary search tree", q["question"])
        self.assertIn(cloze.BLANK, q["question"])
        self.assertEqual(q, cloze.make(*rows[0][:2], ["hash table", "linked list", "priority queue"], c))

    def test_wrong_options_never_share_words_with_the_answer(self):
        rng = np.random.RandomState(0)
        vocab = ["binary tree", "red-black tree", "hash table", "linked list", "priority queue"]
        vec = {v: (lambda x: x / np.linalg.norm(x))(rng.randn(50)) for v in vocab}
        out = cloze.wrong_options("A binary tree is x.", "binary tree", vocab, vec)
        self.assertEqual(len(out), 3)
        self.assertNotIn("red-black tree", out)

    def test_model_that_guesses_wrong_rejects_the_question(self):
        q = {"question": "x\n\ny", "options": list("pqrs"), "answer": 1}
        slm = types.SimpleNamespace(odds=lambda *_: {"A": .7, "B": .3, "C": 0, "D": 0})
        self.assertEqual(cloze.solvable(q, slm, "c"), 0.0)


class FakeStudio:
    """Two topics of one course, and a model that approves everything."""

    def __init__(self, data_dir):
        self.desk = types.SimpleNamespace(data={"flagged": []})
        self.data_dir = data_dir
        say = ("A {0} is a structure that stores every item in order so a program can find it "
               "without looking at all of them.")
        words = ["binary tree", "hash table", "linked list", "priority queue", "circular buffer",
                 "adjacency matrix", "skip list", "bloom filter"]
        self.chunks = {"DS": []}
        for i, w in enumerate(words):
            for j in range(5):
                self.chunks["DS"].append(types.SimpleNamespace(
                    text=say.format(w) + f" Every {w} is used in case {j}.", chunk_id=f"{i}-{j}",
                    source_file="n.pdf", page_or_slide=f"p{i}", ocr_confidence=None))
        self.star_c = np.array([0 if i < 20 else 1 for i in range(40)])
        self.index = {("DS", c.chunk_id): i for i, c in enumerate(self.chunks["DS"])}
        self.meta = {"courses": [{"id": "DS", "offset": 0, "count": 40}], "constellations": [
            {"id": k, "course": "DS", "name": f"T{k}", "key": f"DS/T{k}", "size": 20} for k in (0, 1)]}
        self.slm = types.SimpleNamespace(ready=lambda: True, available=lambda: False, p_yes=lambda *_: 1.0, odds=self._odds)
        self.reviews = []

    def _odds(self, _sys, user, letters):
        return {x: float(x == self.right) for x in letters}

    def embed_many(self, texts):
        out = []
        for t in texts:
            v = np.random.RandomState(abs(hash(t)) % 2 ** 31).randn(64)
            out.append(v / np.linalg.norm(v))
        return np.array(out)

    def embed(self, t):
        return self.embed_many([t])[0]

    def course_name(self, c):
        return c

    def memory(self, _demo):
        return [{"id": k, "s": 0.0, "age": 0.0, "d": 5.0, "reps": 0} for k in (0, 1)]

    def review(self, k, grade, _demo):
        self.reviews.append((k, grade))
        return {"id": k}


class TestQuizRoom(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = FakeStudio(self.tmp.name)
        self.room = quizroom.QuizRoom(self.s)
        # The stand-in examiner always finds the right option.
        solvable = cloze.solvable
        cloze.solvable = lambda q, slm, course: 1.0
        self.addCleanup(setattr, cloze, "solvable", solvable)

    def test_quiz_stays_inside_the_chosen_topic(self):
        qs = self.room.choose("DS", 3, [1], patience=5)
        self.assertTrue(qs)
        self.assertEqual({q["topic"] for q in qs}, {1})

    def test_questions_survive_a_restart(self):
        self.room.choose("DS", 3, [0], patience=5)
        again = quizroom.QuizRoom(self.s)
        self.assertTrue(again.ready(0))

    def test_no_two_questions_share_an_answer(self):
        qs = self.room.choose("DS", 8, [0, 1], patience=5)
        self.assertTrue(qs)
        self.assertEqual(len({q["question"] for q in qs}), len(qs))

    def test_wrong_answer_is_logged_and_comes_back(self):
        q = self.room.choose("DS", 1, [0], patience=5)[0]
        full = self.room.open[q["id"]]
        bad = next(o for i, o in enumerate(full["options"]) if i != full["answer"])
        self.assertFalse(self.room.answer(q["id"], bad)["correct"])
        self.assertEqual(self.s.reviews, [(0, 1)])
        p = self.room.progress("DS")
        self.assertEqual((p["asked"], p["right"], p["mistakes"], p["streak"]), (1, 0, 1, 1))
        back = self.room.choose("DS", 5, only_mistakes=True)
        self.assertEqual([b["id"] for b in back], [q["id"]])
        self.room.answer(q["id"], full["options"][full["answer"]])
        self.assertEqual(self.room.choose("DS", 5, only_mistakes=True), [])

    def test_a_double_click_counts_once(self):
        q = self.room.choose("DS", 1, [0], patience=5)[0]
        for _ in range(3):
            self.room.answer(q["id"], "x")
        self.assertEqual(len(self.room.log()), 1)

    def test_a_cut_short_log_line_is_skipped(self):
        os.makedirs(os.path.dirname(self.room._log_path))
        with open(self.room._log_path, "w") as f:
            f.write('{"id": "a", "ok"')
        self.assertEqual(self.room.log(), [])

    def test_no_model_still_gives_computed_questions_or_nothing(self):
        self.s.slm.ready = lambda: False
        t = time.time()
        qs = self.room.choose("DS", 5, [0])
        self.assertLess(time.time() - t, 5)
        # Anything the model did not check says so.
        self.assertTrue(all(q["unchecked"] or q["kind"] != "cloze" for q in qs))


class TestFairness(unittest.TestCase):
    def test_complaint_worthy_questions_are_refused(self):
        def q(text, *options):
            return {"question": text, "options": list(options), "answer": 0}
        self.assertFalse(cloze.fair(q("A cycle visits all the ______.", "vertices", "nodes")))
        self.assertFalse(cloze.fair(q("New exercises have been added to the ______.", "book", "map")))
        self.assertFalse(cloze.fair(q("______ 14 14.1 Functions of", "derivatives", "limits")))
        self.assertTrue(cloze.fair(q("The ______ of a plane is constant.", "centroid", "circle")))


class TestLegacyOffice(unittest.TestCase):
    def test_damaged_files_raise_one_error_type(self):
        head = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        rng = random.Random(0)
        with tempfile.TemporaryDirectory() as d:
            from brain import parsers
            for i in range(60):
                blob = head + bytes(rng.randrange(256) for _ in range(rng.randrange(0, 4000)))
                if i % 2 and len(blob) > 34:
                    blob = blob[:30] + b"\x09\x00\x06\x00" + blob[34:]
                for ext in (".ppt", ".doc"):
                    p = os.path.join(d, f"x{ext}")
                    with open(p, "wb") as f:
                        f.write(blob)
                    with self.assertRaises(parsers.ParseFailure):
                        parsers.parse_file(p)


@unittest.skipUnless(".7z" in intake.REPACKED, "no Windows tar")
class TestSevenZip(unittest.TestCase):
    def test_a_7z_is_opened_like_a_zip(self):
        tar = os.path.join(os.environ["SystemRoot"], "System32", "tar.exe")
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src")
            os.makedirs(src)
            with open(os.path.join(d, "notes.txt"), "w") as f:
                f.write("A heap is a tree. " * 30)
            subprocess.run([tar, "--format", "7zip", "-cf", os.path.join(src, "a.7z"), "notes.txt"],
                           cwd=d, check=True)
            class E:
                model_name = "fake"

                def embed(self, texts):
                    return np.ones((len(texts), 8), np.float32) / 8 ** .5
            out = intake.scan([src], os.path.join(d, "work"), E())
            named = json.dumps(out)
            self.assertIn("notes.txt", named)
            self.assertNotIn("not supported", named)


class TestGalaxyKeys(unittest.TestCase):
    def test_hidden_courses_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "hidden_courses.json"), "w") as f:
                json.dump(["X"], f)
            self.assertIn("X", galaxy.skipped(d))


if __name__ == "__main__":
    unittest.main()
