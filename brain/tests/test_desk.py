import os
import tempfile
import time
import types
import unittest
from collections import Counter

import numpy as np

from brain import desk, path
from brain.desk import Desk

CONS = [{"id": i, "course": "A" if i < 2 else "B", "name": f"topic{i}", "key": f"k{i}", "size": 50,
         "terms": []} for i in range(4)]
BLANK = {i: {"id": i, "s": 0.0, "age": 0.0, "d": 5.0, "reps": 0} for i in range(4)}
STALE = {"s": 5.0, "age": 40.0, "d": 5.0, "reps": 2}


def pick(mem=None, minutes=40, exams=None, done=(), wrong=0):
    return desk.pick_today(CONS, {**BLANK, **(mem or {})}, minutes, exams or {}, set(done),
                           wrong, Counter())


class TestToday(unittest.TestCase):
    def test_list_always_fits_the_minutes(self):
        for m in (5, 10, 25, 40, 120):
            self.assertLessEqual(sum(t["minutes"] for t in pick({0: STALE}, m, wrong=3)), m)

    def test_fading_comes_first_and_done_is_left_out(self):
        self.assertEqual(pick({3: STALE})[0]["topic"], 3)
        self.assertNotIn(3, [t["topic"] for t in pick({3: STALE}, done=[3])])

    def test_a_near_exam_lifts_its_course(self):
        self.assertEqual(pick(exams={"B": 3})[0]["topic"], 2)
        both = pick({0: STALE, 3: STALE}, exams={"B": 2})
        self.assertEqual(both[0]["topic"], 3)
        self.assertIn("exam", both[0]["why"])

    def test_new_topics_take_courses_in_turn(self):
        self.assertEqual([CONS[t["topic"]]["course"] for t in pick(minutes=50)], ["A", "B"])

    def test_short_time_still_gives_something(self):
        self.assertEqual(len(pick(minutes=10)), 1)

    def test_nothing_left(self):
        self.assertEqual(pick(done=range(4)), [])


class TestReading(unittest.TestCase):
    def _rows(self, n, words=100, file="a.pptx"):
        text = " ".join(["understanding"] * words)
        return [types.SimpleNamespace(text=text, source_file=file) for _ in range(n)]

    def test_reading_stays_short(self):
        rows = self._rows(60, 400)
        V = np.random.default_rng(0).normal(size=(60, 8)).astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        best = desk.essential(rows, V, Counter({"a.pptx": 60}))
        self.assertLessEqual(len(best) * 400, desk.WORDS_A_MINUTE * desk.READ_MINUTES)
        self.assertTrue(best)

    def test_near_copies_are_read_once(self):
        V = np.ones((5, 4), np.float32) / 2
        self.assertEqual(len(desk.essential(self._rows(5), V, Counter({"a.pptx": 5}))), 1)

    def test_own_homework_comes_after_the_lecture(self):
        rows = self._rows(1, 2000, "Assignment 1.docx") + self._rows(1, 2000, "Lecture 1.pptx")
        V = np.array([[1, 0], [.8, .6]], np.float32)
        self.assertEqual(desk.essential(rows, V, Counter({r.source_file: 1 for r in rows})), [1])

    def test_empty_topic(self):
        self.assertEqual(desk.essential([], np.zeros((0, 4)), {}), [])

    def test_broken_lines_are_joined(self):
        self.assertEqual(desk.reflow("A graph is a set of\nvertices and edges."),
                         "A graph is a set of vertices and edges.")
        self.assertEqual(desk.reflow("A short title\nThen a line."), "A short title\nThen a line.")


class _Studio:
    """Two passages in one course; a sentence's vector is its first letter."""
    now_courses = staticmethod(set)

    def __init__(self, d):
        self.data_dir = d
        self.meta = {"courses": [{"id": "A", "name": "A", "offset": 0, "count": 2}],
                     "constellations": [CONS[0]]}
        self.chunks = {"A": [types.SimpleNamespace(chunk_id=c, source_file="x.pdf", course_id="A",
                                                   page_or_slide="page 1", text=t)
                             for c, t in (("c0", "Alpha beta gamma delta epsilon."),
                                          ("c1", "Zeta eta theta iota kappa."))]}
        self.index = {("A", "c0"): 0, ("A", "c1"): 1}
        self.star_c = np.array([0, 0])
        self.cards = {}
        self.slides = types.SimpleNamespace(can=lambda path: False)
        self.quiz = types.SimpleNamespace(
            _about=lambda c: {"mine": {0: []}},
            progress=lambda: {"topics": [], "mistakes": 0})

    def course_name(self, c):
        return c

    def source_path(self, star):
        return None

    def memory(self, demo):
        return [BLANK[0]]

    def add_own_cards(self, cards):
        pass

    def embed_many(self, texts):
        V = np.zeros((len(texts), 26), np.float32)
        for i, t in enumerate(texts):
            V[i, ord(t.strip().lower()[0]) - 97] = 1
        return V


class TestDesk(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = _Studio(self.tmp.name)
        self.desk = Desk(self.s)

    def tearDown(self):
        self.tmp.cleanup()

    def test_what_you_write_survives_a_restart(self):
        self.desk.note(0, "my notes")
        self.desk.mark(0, "beta gamma")
        self.desk.card(1, "front", "back")
        self.desk.mark_read(0)
        again = Desk(self.s)
        self.assertEqual(again.data["notes"], {"k0": "my notes"})
        self.assertEqual(again.page(0)["marks"], ["beta gamma"])
        self.assertTrue(again.page(0)["read"])
        self.assertEqual(again.own_cards()[0]["star"], 1)
        self.desk.mark(0, "beta gamma", remove=True)
        self.assertEqual(Desk(self.s).page(0)["marks"], [])

    def test_a_damaged_file_is_kept_aside(self):
        self.desk.note(0, "x")
        with open(self.desk.path, "w") as f:
            f.write('{"notes": ')
        self.assertEqual(Desk(self.s).data["notes"], {})
        self.assertTrue(any("damaged" in n for n in os.listdir(os.path.dirname(self.desk.path))))

    def test_only_a_finished_session_is_done(self):
        self.desk.finish(0, 3, 0, 0, 0, 0, complete=False)
        self.assertEqual(self.desk.today()["done"], [])
        self.desk.finish(0, 20, 4, 8, 3, 5)
        t = self.desk.today()
        self.assertEqual((t["done"], t["spent"], t["tasks"]), (["topic0"], 23, []))

    def test_recall_backs_what_the_pages_say(self):
        self.desk._plans[0] = ([0, 1], [0, 1])
        said = self.desk.recall(0, "Apples are in here. Quite unrelated words.")["said"]
        self.assertEqual([x["backed"] for x in said], [True, False])
        self.assertEqual(self.desk.recall(0, "")["said"], [])

    def test_bad_input_is_refused(self):
        with self.assertRaises(KeyError):
            self.desk.settings(exam={"course": "A", "date": "soon"})
        with self.assertRaises(KeyError):
            self.desk.page(99)
        with self.assertRaises(KeyError):
            self.desk.note(7, "x")
        with self.assertRaises(KeyError):
            self.desk.card(0, " ", "x")

    def test_exam_dates_count_down(self):
        day = time.strftime("%Y-%m-%d", time.localtime(time.time() + 5 * 86400))
        self.assertEqual(self.desk.settings(exam={"course": "A", "date": day})["exams"][0]["days"], 5)
        self.assertIsNone(self.desk.settings(exam={"course": "A", "date": ""})["exams"][0]["days"])

    def test_a_path_remembers_what_is_done_and_skipped(self):
        stop = {"title": "t", "course": "A", "pages": [0], "own": 1, "book": 0, "topic": 0,
                "topics": [0], "practice": []}
        self.desk._made[("A", ())] = ([{**stop, "id": x, "ref": x} for x in "abc"], "Lecture 9")
        self.assertEqual(self.desk.follow("A", [])["next"]["id"], "a")
        self.assertEqual(self.desk.finish(0, 10, 0, 0, 0, 0, complete=False, stop="a")["next"]["id"], "a")
        self.assertEqual(self.desk.finish(0, 10, 0, 0, 0, 0, stop="a")["next"]["id"], "b")
        self.assertEqual(self.desk.skip("b", "A", [])["next"]["id"], "c")
        self.assertEqual([s["id"] for s in self.desk.earlier("c", "A")["stops"]], ["a", "c", "b"])
        task = self.desk.today()["tasks"][0]
        self.assertEqual((task["kind"], task["stop"]), ("path", "c"))
        again = Desk(self.s)
        again._made = self.desk._made
        self.assertEqual(again.journey("A")["next"]["id"], "c")
        self.assertEqual(again.recall("c", "Apples are here.")["said"][0]["backed"], True)

    def test_a_removed_course_does_not_break_today(self):
        self.desk.data["path"] = {"course": "gone", "topics": []}
        self.assertTrue(self.desk.today()["tasks"])
        with self.assertRaises(KeyError):
            self.desk.open("nosuchstop")


class TestPath(unittest.TestCase):
    def test_what_each_file_is(self):
        for name, n, want in [
                ("Lectures/Lecture 3.pdf", 40, "lecture"), ("Book/Walpole.pdf", 1500, "book"),
                ("x/Lab_03_Arrays.docx", 4, "practice"), ("x/Assign# 2(2025).docx", 1, "practice"),
                ("x/Conceptual to Relational schema Mapping.pdf", 23, "lecture"),
                ("x/Cloud Computing.pptx", 20, "lecture"), ("x/shot.png", 1, "skip"),
                ("Lab 1/Submissions/Me/Lab 01.docx", 2, "skip"),
                ("x/MATH 222 Course Outline.pdf", 6, "skip"), ("x/Solid of Revolution.pptx", 2, "lecture")]:
            self.assertEqual(path.kind(name, n), want, name)

    def test_dates_lead_and_undated_files_join_their_number(self):
        files = ["6 October - 12 October/Lecture 5/b.pptx", "8 September - 14 September/Lecture 1.pptx",
                 "29 September - 5 October/Lecture 3.pptx", "Lecture 4.pptx"]
        self.assertEqual([path.name_of(f) for f in path.order(files)],
                         ["Lecture 1.pptx", "Lecture 3.pptx", "Lecture 4.pptx", "b.pptx"])

    def test_numbers_sort_as_numbers(self):
        files = [f"DM Lecture {n}(CS15).pptx" for n in ("10-1", "2-2", "2-1", "9-3")]
        self.assertEqual([path.number(f)[1][:2] for f in path.order(files)],
                         [(2, 1), (2, 2), (9, 3), (10, 1)])

    def test_winter_comes_after_autumn(self):
        files = ["5 January - 11 January/z.pdf", "15 September - 21 September/a.pdf",
                 "1 December - 7 December/m.pdf"]
        self.assertEqual([path.name_of(f) for f in path.order(files)], ["a.pdf", "m.pdf", "z.pdf"])

    def test_gaps(self):
        self.assertEqual(path.gaps([f"Lecture {n}.pdf" for n in (1, 2, 3, 5)]), "Lecture 4")
        self.assertEqual(path.gaps([f"Lecture {n}.pdf" for n in ("1", "2", "3 and 4", "5")]), None)
        self.assertEqual(path.gaps([f"Lecture {n}.pdf" for n in (1, 2, 2, 4, 5)]), None)

    def test_a_course_becomes_stops(self):
        chunk = lambda f, w="word " * 50: types.SimpleNamespace(source_file=f, text=w)
        names = ["w/Lecture 1.pdf"] * 60 + ["w/Lecture 2.pdf"] * 5 + ["w/Lecture 2.pptx"] * 5 \
            + ["w/Lecture 3.pdf"] * 5 + ["w/Lab 2.docx"] * 2 + ["w/Big Book.pdf"] * 300
        X = np.zeros((len(names), 4), np.float32)
        for i, f in enumerate(names):
            X[i, 1 if "Lecture 1" in f or i >= 377 else 2 if "2" in f else 3] = 1
        got = path.build("C", [chunk(f) for f in names], X, np.zeros(len(names), int))["stops"]
        self.assertEqual([s["title"] for s in got],
                         ["Lecture 1 (1 of 2)", "Lecture 1 (2 of 2)", "Lecture 2", "Lecture 3"])
        self.assertEqual([p["title"] for p in got[2]["practice"]], ["Lab 2"])
        self.assertTrue(got[3]["book"])
        self.assertLessEqual(len(got[3]["book"]), path.BOOK_PAGES)
        self.assertEqual(len({s["id"] for s in got}), 4)


if __name__ == "__main__":
    unittest.main()
