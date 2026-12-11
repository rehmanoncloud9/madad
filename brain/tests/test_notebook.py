"""Cards, papers, the notebook, real slides, picture slides."""

import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
import zipfile
from unittest import mock

from brain import deck, fsrs, memory, papers, parsers, slides
from brain.deck import Deck
from brain.desk import Desk
from brain.notebook import Notebook
from brain.papers import Papers, questions
from brain.tests.test_desk import _Studio

DAY = 86400


class _Full(_Studio):
    def __init__(self, d):
        super().__init__(d)
        self.desk, self.deck = Desk(self), Deck(self)
        self.notebook, self.papers = Notebook(self), Papers(self)
        self.cards = {0: [{"id": "0", "course": "A", "front": f"term {i}", "back": "b", "star": 0,
                           "file": "x.pdf", "where": "page 1"} for i in range(30)]}
        self.reloaded = 0

    def memory(self, demo):
        return [{**super().memory(demo)[0], "id": 0}]

    def review(self, topic, grade, demo):
        fsrs.record_review(memory.STORE, memory.key_of(self.meta["constellations"][topic]), grade, self.data_dir)
        return {"id": topic}

    def search(self, text, course=None):
        return {"results": [{"star": 1, "file": "notes.pdf", "where": "page 1", "topic": 0, "course": "A",
                             "cosine": 0.8, "text": "Zeta eta"}]}

    def reload(self):
        self.reloaded += 1
        self.desk = Desk(self)


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = _Full(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class TestDeck(_Case):
    def test_each_card_has_its_own_memory(self):
        q = self.s.deck.queue("A")
        self.assertEqual(len(q["cards"]), deck.NEW_A_DAY)
        self.assertEqual(q["all"], 30)
        key = q["cards"][0]["key"]
        self.s.deck.grade(key, 3)
        left = self.s.deck.queue("A")
        self.assertNotIn(key, [c["key"] for c in left["cards"]])
        self.assertEqual(len(left["cards"]), deck.NEW_A_DAY - 1)      # one new card met today
        later = self.s.deck.queue("A", now=time.time() + 60 * DAY)
        self.assertEqual(later["cards"][0]["key"], key)               # and it comes back first
        self.assertEqual(later["due"], 1)

    def test_undo_puts_both_memories_back(self):
        key = self.s.deck.queue("A")["cards"][0]["key"]
        self.s.deck.grade(key, 1)
        self.s.deck.undo()
        self.assertEqual(fsrs.load_states(deck.STORE, self.tmp.name), {})
        self.assertEqual(fsrs.load_states(memory.STORE, self.tmp.name), {})
        with self.assertRaises(KeyError):
            self.s.deck.undo()

    def test_edits_and_removals_survive(self):
        key = self.s.deck.cards("A")[0]["key"]
        self.s.deck.edit(key, "new front", "new back")
        self.s.deck.grade(key, 3)
        other = self.s.deck.cards("A")[1]["key"]
        self.s.deck.remove(other)
        again = {c["key"]: c for c in Deck(self.s).cards("A")}
        self.assertEqual(again[key]["front"], "new front")
        self.assertNotIn(other, again)
        self.s.deck.restore(other)
        self.assertEqual(len(self.s.deck.cards("A")), 30)
        with self.assertRaises(KeyError):
            self.s.deck.edit(key, " ", "x")


class TestPapers(_Case):
    def test_finds_numbered_questions(self):
        q = questions("Midterm\n1. Define a stack. (5 marks)\n2) Compare a stack\nand a queue.\n3. Draw a heap now.")
        self.assertEqual([x["marks"] for x in q], [5, 1, 1])
        self.assertIn("and a queue", q[1]["text"])

    def test_a_list_inside_a_question_is_not_new_questions(self):
        q = questions("Question 1: Do these three things\n1. push\n2. pop\nQuestion 2: Explain what a heap is")
        self.assertEqual(len(q), 2)
        self.assertIn("2. pop", q[0]["text"])

    def test_plain_sentences(self):
        self.assertEqual(len(questions("Hello there. What is a binary tree? Explain how a heap works.")), 2)
        self.assertEqual(questions("Nothing is asked."), [])

    def test_sit_mark_and_finish(self):
        p = self.s.papers.start(text="1. Define a stack. (4 marks)\n2. Define a queue. (6 marks)", course="A")
        self.assertEqual(p["questions"][0]["hits"][0]["where"], "page 1")
        self.s.papers.save(p["id"], 0, answer="LIFO", mark=1)
        self.s.papers.save(p["id"], 1, mark=0.5)
        r = self.s.papers.finish(p["id"])
        self.assertEqual((r["got"], r["of"], r["marked"]), (7, 10, 2))
        self.assertEqual([w["topic"] for w in r["weak"]], [0])
        self.assertEqual(Desk(self.s).data["papers"][0]["questions"][0]["answer"], "LIFO")
        with self.assertRaises(KeyError):
            self.s.papers.save(p["id"], 0, mark=9)
        with self.assertRaises(KeyError):
            self.s.papers.start(text="nothing")


class TestNotebook(_Case):
    def test_everything_written_can_be_found_and_removed(self):
        self.s.desk.note(0, "mine")
        self.s.desk.mark(0, "beta gamma")
        self.s.notebook.keep_answer("why?", [{"text": "because", "star": 1}])
        e = self.s.notebook.everything()
        self.assertEqual([e["notes"][0]["text"], e["marks"][0]["quote"], e["answers"][0]["claims"][0]["file"]],
                         ["mine", "beta gamma", "x.pdf"])
        self.assertIn("because", self.s.notebook.markdown())
        self.assertTrue(self.s.notebook.word().startswith(b"PK"))
        m = e["marks"][0]
        self.s.notebook.unmark(m["course"], m["chunk"], m["quote"])
        self.s.notebook.drop_answer(e["answers"][0]["id"])
        self.s.notebook.write("k0", "")
        self.assertEqual(self.s.notebook.everything(), {"notes": [], "marks": [], "answers": []})

    def test_a_note_on_a_topic_that_is_gone_is_still_shown(self):
        self.s.notebook.write("old topic", "keep me")
        self.assertEqual(self.s.notebook.everything()["notes"][0]["text"], "keep me")

    def test_deadlines(self):
        day = time.strftime("%Y-%m-%d", time.localtime(time.time() + 2 * DAY))
        row = self.s.notebook.add_deadline("Lab 3", day, "A")[0]
        self.assertEqual(row["days"], 2)
        self.assertIn("SUMMARY:A Lab 3", self.s.notebook.calendar())
        self.s.notebook.change_deadline(row["id"], done=True)
        self.assertNotIn("Lab 3", self.s.notebook.calendar())
        self.assertEqual(self.s.notebook.change_deadline(row["id"], remove=True), [])
        for title, date in (("x", "soon"), (" ", day)):
            with self.assertRaises(KeyError):
                self.s.notebook.add_deadline(title, date)

    def test_backup_goes_round(self):
        self.s.desk.note(0, "before")
        blob = self.s.notebook.backup()
        self.s.desk.note(0, "after")
        self.s.notebook.restore(blob)
        self.assertEqual(self.s.desk.data["notes"], {"k0": "before"})
        self.assertEqual(self.s.reloaded, 1)
        kept = [n for n in os.listdir(self.tmp.name) if n.startswith("personal-before")]
        with open(os.path.join(self.tmp.name, kept[0], "desk.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["notes"], {"k0": "after"})

    def test_a_bad_backup_changes_nothing(self):
        self.s.desk.note(0, "safe")
        for name, data in (("../evil.json", "{}"), ("personal/../x.json", "{}"), ("personal/desk.json", "[]"),
                           ("personal/a.exe", "x"), ("personal/desk.json", "{")):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr(name, data)
            with self.assertRaises(KeyError):
                self.s.notebook.restore(buf.getvalue())
        with self.assertRaises(KeyError):
            self.s.notebook.restore(b"hello")
        self.assertEqual(Desk(self.s).data["notes"], {"k0": "safe"})



class TestSlides(unittest.TestCase):
    def test_a_file_is_made_once_and_a_failure_is_remembered(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.pptx")
            open(src, "w").close()
            s, calls = slides.Slides(d), []

            def fake(path, out):
                calls.append(path)
                os.makedirs(s.dir, exist_ok=True)
                open(out, "w").close()
            s._convert = fake
            self.assertEqual(s.get(src)[0], "working")
            for _ in range(100):
                if s.get(src)[0] == "ready":
                    break
                time.sleep(0.02)
            self.assertEqual((s.get(src)[0], calls), ("ready", [src]))
            bad = os.path.join(d, "b.pptx")
            open(bad, "w").close()
            s._convert = mock.Mock(side_effect=RuntimeError("no"))
            s.get(bad)
            for _ in range(100):
                if s.get(bad)[0] == "failed":
                    break
                time.sleep(0.02)
            self.assertEqual(s.get(bad)[0], "failed")

    def test_only_office_files(self):
        s = slides.Slides(".")
        with mock.patch.object(slides, "installed", return_value=True):
            self.assertTrue(s.can("a.PPTX"))
            self.assertFalse(s.can("a.pdf"))
            self.assertFalse(s.can(None))


class TestPictureSlides(unittest.TestCase):
    def test_a_picture_of_a_page_is_read(self):
        try:
            from PIL import Image
            from pptx import Presentation
        except ImportError as e:
            self.skipTest(str(e))
        with tempfile.TemporaryDirectory() as d:
            png, deck_ = os.path.join(d, "p.png"), os.path.join(d, "p.pptx")
            Image.new("RGB", (800, 600), "white").save(png)
            prs = Presentation()
            for _ in range(2):
                prs.slides.add_slide(prs.slide_layouts[6]).shapes.add_picture(png, 0, 0)
            prs.save(deck_)
            with mock.patch.object(parsers, "ocr_backend", return_value="winocr"), \
                    mock.patch.object(parsers, "winocr_images", return_value=["The chain rule", ""]):
                units = parsers.parse_pptx(deck_)
        self.assertEqual([u.text for u in units], ["The chain rule", ""])


if __name__ == "__main__":
    unittest.main()
