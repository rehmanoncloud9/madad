"""Many semesters, and folders full of other things."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from brain import galaxy, intake, shelf, study_or_not, terms
from brain.tests.test_intake import TestEmbedder, doc_text


class TestTerms(unittest.TestCase):
    def test_the_ways_students_write_it(self):
        for name in ("Semester 3", "Sem-3", "SEM_III", "3rd Semester", "Third sem", "S3", "Semester 3 (Fall 2024)",
                     "Sem3_Fall24", "سمسٹر ۳", "3rd term", "Semester-3 BSCS"):
            self.assertEqual(terms.label(terms.read(name)), "Semester 3", name)
            self.assertTrue(terms.is_term(name), name)
        self.assertEqual(terms.label(terms.read("FA24")), "Fall 2024")
        self.assertEqual(terms.label(terms.read("2nd Year")), "Year 2")

    def test_what_is_not_a_semester(self):
        for name in ("Operating Systems", "S 3D Modelling", "Semester Project", "Spring Framework 5", "Mid Term 1",
                     "semester 1-4", "Week 3", "Final", "Calculus 2"):
            self.assertEqual(terms.read(name), {}, name)

    def test_folders_in_folders(self):
        self.assertEqual(terms.of_folders(["Uni", "Year 2", "Sem 1", "OS"]), "Semester 3")
        self.assertEqual(terms.of_folders(["Semester 3", "OS", "Past papers", "Fall 2021"]), "Semester 3")

    def test_order_and_typing(self):
        names = ["Semester 10", "", "Semester 2", "Fall 2024", "Spring 2024"]
        self.assertEqual(sorted(names, key=terms.key),
                         ["", "Spring 2024", "Fall 2024", "Semester 2", "Semester 10"])
        self.assertEqual(terms.tidy("  sem 4"), "Semester 4")
        self.assertEqual(terms.tidy("8"), "Semester 8")
        self.assertEqual(terms.tidy("Summer school"), "Summer school")

    def test_a_few_old_papers_do_not_decide(self):
        self.assertEqual(terms.common(["", "", "", "Fall 2021"]), "")
        self.assertEqual(terms.common(["Semester 4"] * 3 + [""]), "Semester 4")


class TestScan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="madad_terms_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = os.path.join(self.tmp, "Degree")

    def put(self, rel, topic, seed=0):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(doc_text(topic, seed))

    def scan(self):
        return intake.scan([self.root], os.path.join(self.tmp, "work"), TestEmbedder())

    def test_one_course_taken_in_two_semesters_stays_two(self):
        for i in range(4):
            self.put(f"Semester 1/OOP/a{i}.txt", "oop", i)
            self.put(f"Semester 5/OOP/b{i}.txt", "oop", 50 + i)
        r = self.scan()
        self.assertEqual(sorted((c["name"], c["term"]) for c in r["courses"]),
                         [("OOP", "Semester 1"), ("OOP (Semester 5)", "Semester 5")])

    def test_semesters_that_read_alike_are_not_one_course(self):
        for i in range(4):
            for sem in (1, 2):
                self.put(f"Sem {sem}/Course {'AB'[sem - 1]}x/f{i}.txt", "oop", 10 * sem + i)
        r = self.scan()
        self.assertEqual(len(r["courses"]), 2)

    def test_old_papers_by_year_stay_in_their_course(self):
        for i in range(4):
            self.put(f"Semester 3/DBS/Past Papers/Fall 202{i}/p.txt", "dbs", i)
            self.put(f"Semester 3/DBS/n{i}.txt", "dbs", 20 + i)
        r = self.scan()
        self.assertEqual([(c["name"], c["term"], len(c["files"])) for c in r["courses"]], [("DBS", "Semester 3", 8)])

    def test_a_loose_file_joins_a_course_of_its_own_semester(self):
        for i in range(4):
            self.put(f"Semester 1/OOP/a{i}.txt", "oop", i)
            self.put(f"Semester 2/DBS/b{i}.txt", "dbs", i)
        self.put("Semester 2/loose.txt", "oop", 99)          # reads like OOP, lies in semester 2
        r = self.scan()
        oop = next(c for c in r["courses"] if c["name"] == "OOP")
        self.assertEqual(len(oop["files"]), 4)

    def test_a_program_is_not_notes(self):
        for i in range(4):
            self.put(f"Semester 1/OOP/a{i}.txt", "oop", i)
        for n in ("a.dll", "b.dll", "c.dll", "readme.txt"):
            self.put(f"Game/{n}", "dbs")
        self.put("Semester 1/OOP/site/package.json", "dbs")
        self.put("Semester 1/OOP/site/README.md", "dbs", 5)
        r = self.scan()
        self.assertEqual([c["name"] for c in r["courses"]], ["OOP"])
        self.assertTrue(any(x["reason"] == "part of a program's files" for x in r["unsupported"]))
        self.assertEqual(sum(r["summary"]["buckets"].values()), r["summary"]["files"])

    def test_several_files_at_a_time_reads_the_same(self):
        for i in range(14):
            self.put(f"Semester 1/OOP/a{i}.txt", "oop", i)
        work = os.path.join(self.tmp, "w2")
        os.makedirs(work)
        jobs = [(os.path.join(self.root, "Semester 1", "OOP", f"a{i}.txt"), ".txt", f"{i:064x}") for i in range(14)]
        got = intake.parse_all(jobs, work)
        self.assertEqual({e["status"] for e in got.values()}, {"ok"})
        self.assertEqual(len(got), 14)


class TestStudyOrNot(unittest.TestCase):
    def test_vectors_that_say_nothing_are_not_trusted(self):
        class Noise:
            model_name = "noise"

            def embed(self, texts):
                return np.random.RandomState(0).normal(size=(len(texts), 64))
        self.assertIsNone(study_or_not.weights(Noise()))

    def test_teaching_words_and_places(self):
        a = study_or_not.read(None, None, "Quiz 2. Total marks 10. Answer all questions.", "quiz2.pdf", ())
        b = study_or_not.read(None, None, "hello there friend", "x.txt", ("Wedding",))
        self.assertGreater(a, 0)
        self.assertLess(b, 0)


class TestSky(unittest.TestCase):
    def test_a_new_semester_moves_none_of_the_old(self):
        of = {f"c{i}": f"Semester {1 + i // 6}" for i in range(36)}
        size = {c: 12.0 for c in of}
        was = galaxy.term_places(of, size)
        of |= {f"n{i}": "Semester 7" for i in range(6)}
        now = galaxy.term_places(of, size | {f"n{i}": 12.0 for i in range(6)})
        for c in was:
            np.testing.assert_allclose(was[c], now[c])

    def test_courses_do_not_overlap_and_semesters_stay_together(self):
        of = {f"c{i:02}": f"Semester {1 + i // 6}" for i in range(48)}
        at = galaxy.term_places(of, {c: 12.0 for c in of})
        ids = sorted(of)
        for i, a in enumerate(ids):
            near = min((b for b in ids if b != a), key=lambda b: np.linalg.norm(at[a] - at[b]))
            self.assertEqual(of[a], of[near])
            self.assertGreater(np.linalg.norm(at[a] - at[near]), 18)


class TestNaming(unittest.TestCase):
    def test_the_semester_is_not_part_of_a_course_name(self):
        for name, want in (("Sem3 - Calculus", "Calculus"), ("OOP (Fall 2024)", "OOP"), ("OOP_Sem3", "OOP"),
                           ("Semester Project", "Semester Project"), ("Calculus 2", "Calculus 2")):
            self.assertEqual(intake.pretty_name(name), want)

    def test_years_with_seasons(self):
        self.assertEqual(terms.of_folders(["2nd Year", "Spring", "OOP"]), "Semester 4")
        self.assertEqual(terms.of_folders(["8year", "1st Year", "Fall"]), "Semester 1")


class TestAway(unittest.TestCase):
    def test_a_drive_that_is_not_plugged_in_is_not_a_lost_file(self):
        with tempfile.TemporaryDirectory() as d:
            gone = next(c for c in "QRSTUVWXYZ" if not os.path.exists(c + ":/"))
            shelf.save(d, os.path.join("intake_manifest", "A.json"), {
                "id": "A", "name": "A", "files": [{"rel": "a.pdf", "sha256": "0" * 64, "path": gone + ":\\notes\\a.pdf"}]})
            from unittest import mock
            with mock.patch.object(shelf, "registry", return_value={"A": {}}):
                r = shelf.check(d)
            self.assertEqual(r["missing"], [])
            self.assertEqual(r["away"] if os.name == "nt" else [], [gone + ":"] if os.name == "nt" else [])


class TestReadingAhead(unittest.TestCase):
    def test_files_are_read_before_they_are_needed(self):
        with tempfile.TemporaryDirectory() as d:
            jobs = []
            for i in range(6):
                p = os.path.join(d, f"n{i}.txt")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(doc_text("oop", i))
                jobs.append((p, intake._sha256(p), os.path.join(d, "c")))
            jobs.append((os.path.join(d, "gone.txt"), "f" * 64, os.path.join(d, "c")))
            a = intake._Ahead(jobs)
            try:
                for _, sha, _ in jobs:
                    a.wait(sha)
            finally:
                a.close()
            for _, sha, c in jobs[:6]:
                self.assertTrue(intake.cached_units(c, sha))


class TestNotesFirst(unittest.TestCase):
    def test_quiz_making_waits_while_notes_are_read(self):
        import threading
        import types
        from brain import library
        from brain.quizroom import QuizRoom
        job = library.Job()
        room = types.SimpleNamespace(closed=False, last_used=0, s=types.SimpleNamespace(
            _ask_lock=threading.Lock(), last_used=0, job=job))
        self.assertFalse(QuizRoom._busy(room))
        job.state["status"] = "running"
        self.assertTrue(QuizRoom._busy(room))


class TestNow(unittest.TestCase):
    def test_the_latest_semester_unless_the_student_says(self):
        with tempfile.TemporaryDirectory() as d:
            of = {"A": "Semester 2", "B": "Semester 8", "C": ""}
            self.assertEqual(shelf.now_term(d, of), "Semester 8")
            shelf.save(d, shelf.NOW, {"term": "Semester 2"})
            self.assertEqual(shelf.now_term(d, of), "Semester 2")
            shelf.save(d, shelf.NOW, {"term": "Semester 4"})          # no such courses any more
            self.assertEqual(shelf.now_term(d, of), "Semester 8")
            with open(os.path.join(d, "hidden_courses.json"), "w", encoding="utf-8") as f:
                json.dump(["B"], f)
            self.assertEqual(shelf.now_term(d, of), "Semester 2")


if __name__ == "__main__":
    unittest.main()
