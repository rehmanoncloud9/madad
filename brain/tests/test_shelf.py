"""Notes that change: new, edited, moved, renamed and removed files, and courses
joined, split and deleted. The student's work must follow."""

import json
import os
import shutil
import time
import unittest

import numpy as np

from brain import carry, fsrs, galaxy, intake, memory, shelf
from brain.interface_files import read_chunk_file, read_registry
from brain.tests.test_intake import IntakeBase, doc_text, put

EMPTY = {"minutes": 40, "exams": {}, "notes": {}, "marks": [], "cards": [], "read": {}, "sessions": [],
         "path": None, "skipped": [], "order": {}, "answers": [], "deadlines": [], "papers": [],
         "hidden_cards": [], "edited_cards": {}, "flagged": []}


class _Case(IntakeBase):
    def setUp(self):
        super().setUp()
        self.data = os.path.join(self.tmp, "data")
        os.makedirs(os.path.join(self.data, "personal"))
        for t in ("oop", "dbs"):
            for i in range(5):
                put(self.src, f"Study/{t.upper()}/f{i}.txt", doc_text(t, i, 200))
        self.desk = json.loads(json.dumps(EMPTY))
        self.add()

    def found(self, paths=None):
        r = intake.scan(paths or [os.path.join(self.src, "Study")], self.work, self.emb)
        return shelf.plan(self.data, r, self.emb)

    def add(self, paths=None, into=None):
        r = self.found(paths)
        jobs = shelf.into_one(self.data, r, into)[0] if into else shelf.choose(
            self.data, r, [{"key": c["key"], "name": c["name"], "into": c["into"]} for c in r["courses"]], [])
        return self.run_jobs(jobs)

    def run_jobs(self, jobs, cards=()):
        before = carry.begin(self.data, self.desk, list(cards))
        report = intake.build(jobs, self.data, self.emb)
        self.made = carry.end(self.data, before, self.desk)
        carry.done(self.data)
        self.assertEqual(report["failed"], [])
        return report

    def chunks(self, cid):
        e = read_registry(os.path.join(self.data, "registry.json"))[cid]
        return read_chunk_file(os.path.join(self.data, e["index_paths"]["chunks"]))

    def ids(self, cid):
        return {c.chunk_id for c in self.chunks(cid)}

    def at(self, cid, name):
        return [c for c in self.chunks(cid) if c.source_file.endswith(name)]

    def file(self, rel):
        return os.path.join(self.src, "Study", *rel.split("/"))

    def mark(self, cid, name):
        c = self.at(cid, name)[0]
        self.desk["marks"].append({"course": cid, "chunk": c.chunk_id, "quote": " ".join(c.text.split()[:4]), "t": 1})
        self.desk["read"].setdefault(cid, []).append(c.chunk_id)
        return self.desk["marks"][-1]


class TestFilesChange(_Case):
    def test_an_edited_file_replaces_its_old_version(self):
        self.mark("OOP", "f1.txt")
        with open(self.file("OOP/f1.txt"), "a", encoding="utf-8") as f:
            f.write(" A wholly new closing sentence about garbage collection.")
        r = self.add()
        self.assertEqual([c.rsplit("/", 1)[-1] for c in r["built"][0]["changed"]], ["f1.txt"])
        self.assertEqual(len(shelf.manifest(self.data, "OOP")["files"]), 5)
        self.assertTrue(any("garbage collection" in c.text for c in self.at("OOP", "f1.txt")))
        self.assertIn(self.desk["marks"][0]["chunk"], self.ids("OOP"))       # the highlight followed
        put(self.src, "Study/OOP/f9.txt", doc_text("oop", 9, 200))           # and the course still grows
        self.assertEqual(self.add()["built"][0]["added"], ["OOP/f9.txt"])

    def test_a_renamed_file_keeps_every_passage_id(self):
        was = self.ids("OOP")
        os.rename(self.file("OOP/f1.txt"), self.file("OOP/Lecture 1 Classes.txt"))
        self.add()
        self.assertEqual(self.ids("OOP"), was)
        self.assertTrue(all(os.path.isfile(f["path"]) for f in shelf.manifest(self.data, "OOP")["files"]))

    def test_a_moved_folder_is_followed(self):
        os.rename(os.path.join(self.src, "Study"), os.path.join(self.src, "Moved"))
        self.assertEqual(shelf.overview(self.data, {"courses": [], "constellations": []})["courses"][0]["missing"], 5)
        self.assertEqual(shelf.relocate(self.data, os.path.join(self.src, "Moved")), 10)
        self.assertEqual(shelf.check(self.data)["missing"], [])
        self.add([os.path.join(self.src, "Moved")])
        self.assertEqual(len(read_registry(os.path.join(self.data, "registry.json"))), 2)

    def test_a_renamed_course_folder_is_the_same_course(self):
        os.rename(self.file("OOP"), self.file("Object Oriented Programming"))
        self.add()
        self.assertEqual(sorted(read_registry(os.path.join(self.data, "registry.json"))), ["DBS", "OOP"])

    def test_different_courses_in_folders_of_one_name_stay_apart(self):
        other = os.path.join(self.src, "Semester 5", "OOP")
        for i in range(5):
            put(self.src, f"Semester 5/OOP/g{i}.txt", doc_text("calc", i, 200))
        r = self.found([other])
        self.assertEqual(r["courses"][0]["into"], "")
        self.assertIn("Semester 5", r["courses"][0]["name"])
        self.add([other])
        self.assertEqual(len(read_registry(os.path.join(self.data, "registry.json"))), 3)
        self.assertEqual(len(shelf.manifest(self.data, "OOP")["files"]), 5)

    def test_one_file_goes_where_the_student_says(self):
        p = put(self.src, "Downloads/extra.txt", doc_text("net", 1, 200))
        r = self.add([p], into="DBS")
        self.assertEqual([r["built"][0]["id"], len(r["built"][0]["added"])], ["DBS", 1])
        self.assertTrue(self.at("DBS", "extra.txt"))

    def test_an_unsorted_file_can_be_given_a_course(self):
        p = put(self.src, "Downloads/extra.txt", doc_text("net", 1, 200))
        r = self.found([p])
        self.assertEqual(len(r["unsorted"]), 1)
        self.run_jobs(shelf.choose(self.data, r, [], [{"i": 0, "into": "OOP"}]))
        self.assertTrue(self.at("OOP", "extra.txt"))
        r = self.found([put(self.src, "Downloads/more.txt", doc_text("net", 2, 200))])
        self.run_jobs(shelf.choose(self.data, r, [], [{"i": 0, "into": "new:Networks"}]))
        self.assertIn("Networks", shelf.load(self.data, "course_names.json", {}).values())

    def test_a_stray_file_in_a_known_folder_is_recognised(self):
        p = put(self.src, "Study/OOP/Week 6/late.txt", doc_text("oop", 61, 200))
        r = self.found([p])
        self.assertEqual(r["unsorted"][0]["home"], "OOP")

    def test_adding_to_a_course_embeds_only_what_is_new(self):
        p = put(self.src, "Downloads/extra.txt", doc_text("oop", 88, 200))
        r = self.found([p])
        calls = type(self.emb).calls
        self.run_jobs(shelf.into_one(self.data, r, "OOP")[0])
        self.assertLessEqual(type(self.emb).calls - calls, len(self.at("OOP", "extra.txt")))

    def test_an_unreadable_file_is_named(self):
        r = self.found([put(self.src, "Downloads/extra.txt", doc_text("oop", 5, 200) + "x")])
        for f in r["unsorted"]:
            f["sha256"], f["path"] = "0" * 64, "gone.txt"
        rep = self.run_jobs(shelf.into_one(self.data, r, "OOP")[0])
        self.assertEqual(rep["files_failed"][0]["name"], "extra.txt")
        self.assertEqual(rep["built"][0]["added"], [])

    def test_check_tells_new_changed_and_missing_apart(self):
        shelf.seen(self.data, self.found())
        self.assertEqual({k: len(v) for k, v in shelf.check(self.data).items()},
                         {"away": 0, "new": 0, "changed": 0, "moved": 0, "missing": 0, "folders": 0})
        put(self.src, "Study/OOP/new.pdf", "x")
        put(self.src, "Study/OOP/~$new.docx", "x")
        with open(self.file("OOP/f0.txt"), "a", encoding="utf-8") as f:
            f.write(" more")
        os.remove(self.file("DBS/f0.txt"))
        os.rename(self.file("DBS/f1.txt"), self.file("DBS/renamed.txt"))
        r = shelf.check(self.data)
        self.assertEqual([x["name"] for x in r["new"]], ["new.pdf"])
        self.assertEqual([x["name"] for x in r["changed"]], ["f0.txt"])
        self.assertEqual([x["name"] for x in r["missing"]], ["f0.txt"])
        self.assertTrue(r["moved"][0]["to"].endswith("renamed.txt"))
        shelf.settle_moved(self.data, r["moved"])
        self.assertEqual(shelf.check(self.data)["moved"], [])


    def test_an_older_library_does_not_call_its_left_out_files_new(self):
        seen = os.path.join(self.data, shelf.SEEN)
        if os.path.exists(seen):
            os.remove(seen)
        put(self.src, "Study/OOP/old planner.txt", doc_text("oop", 8, 220))
        for c in ("OOP", "DBS"):                       # indexed after the planner was there
            m = os.path.join(self.data, "intake_manifest", c + ".json")
            if os.path.exists(m):
                os.utime(m, (time.time() + 60,) * 2)
        shelf.remember(self.data)
        os.utime(os.path.join(self.data, "intake_manifest", "OOP.json"), (1, 1))
        self.assertEqual(shelf.check(self.data)["new"], [])

    def test_one_new_file_leaves_the_sky_where_it_was(self):
        galaxy.build(self.data, on_progress=lambda m: None)
        def sky():
            with open(os.path.join(self.data, "galaxy", "meta.json"), encoding="utf-8") as f:
                m = json.load(f)
            st = np.fromfile(os.path.join(self.data, "galaxy", "stars.bin"), dtype=galaxy.STAR_DTYPE)
            return m, st
        was, stars = sky()
        put(self.src, "Study/OOP/f9.txt", doc_text("oop", 9, 200))
        self.add()
        galaxy.build(self.data, on_progress=lambda m: None)
        now, after = sky()
        self.assertEqual([k["key"] for k in now["constellations"]], [k["key"] for k in was["constellations"]])
        self.assertEqual([c["pos"] for c in now["courses"]], [c["pos"] for c in was["courses"]])
        self.assertGreater(now["stars"], was["stars"])
        put_ = {tuple(np.round(p, 2)) for p in after["p"].tolist()}
        kept = sum(tuple(np.round(p, 2)) in put_ for p in stars["p"].tolist())
        self.assertGreaterEqual(kept, len(stars) * .9)


class TestArranging(_Case):
    def test_a_removed_file_stays_removed(self):
        rel = self.at("OOP", "f2.txt")[0].source_file
        self.run_jobs(shelf.without(self.data, "OOP", [rel]))
        self.assertEqual(self.at("OOP", "f2.txt"), [])
        self.assertTrue(os.path.isfile(self.file("OOP/f2.txt")))            # the student's file is untouched
        self.add()
        self.assertEqual(self.at("OOP", "f2.txt"), [])
        self.add([self.file("OOP/f2.txt")], into="OOP")                     # unless it is chosen by hand
        self.assertTrue(self.at("OOP", "f2.txt"))

    def test_moving_a_file_takes_the_students_work_with_it(self):
        m = self.mark("OOP", "f3.txt")
        c = self.at("OOP", "f3.txt")[0]
        old, new = carry.card_key("OOP", "Class"), carry.card_key("DBS", "Class")
        fsrs.save_states("cards", {old: {"stability": 3, "last_ts": 5}}, self.data)
        self.desk["hidden_cards"] = [old]
        self.run_jobs(shelf.move(self.data, "OOP", [c.source_file], "DBS"), [["OOP", "Class", c.chunk_id]])
        self.assertEqual(self.at("OOP", "f3.txt"), [])
        self.assertEqual((m["course"], m["chunk"] in self.ids("DBS")), ("DBS", True))
        self.assertTrue(set(self.desk["read"]["DBS"]) <= self.ids("DBS"))
        self.assertEqual((list(fsrs.load_states("cards", self.data)), self.desk["hidden_cards"]), ([new], [new]))

    def test_joining_two_courses_keeps_notes_scores_and_dates(self):
        with open(os.path.join(self.data, "galaxy", "meta.json"), encoding="utf-8") as f:
            key = next(memory.key_of(k) for k in json.load(f)["constellations"] if k["course"] == "DBS")
        self.desk["notes"][key] = "mine"
        self.desk["exams"]["DBS"] = "2027-01-10"
        fsrs.save_states(memory.STORE, {key: {"stability": 3, "last_ts": 5}}, self.data)
        with open(os.path.join(self.data, "personal", "quiz_log.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "q", "ok": True, "course": "DBS", "topic": key}) + "\nbroken\n")
        m = self.mark("DBS", "f0.txt")
        self.run_jobs(shelf.join(self.data, "DBS", "OOP"))
        self.assertEqual(list(read_registry(os.path.join(self.data, "registry.json"))), ["OOP"])
        self.assertEqual(len(shelf.manifest(self.data, "OOP")["files"]), 10)
        self.assertEqual(m["course"], "OOP")
        self.assertEqual(self.desk["exams"], {"OOP": "2027-01-10"})
        with open(os.path.join(self.data, "galaxy", "meta.json"), encoding="utf-8") as f:
            live = {memory.key_of(k) for k in json.load(f)["constellations"]}
        self.assertTrue(set(self.desk["notes"]) <= live)
        self.assertTrue(set(fsrs.load_states(memory.STORE, self.data)) <= live)
        with open(os.path.join(self.data, "personal", "quiz_log.jsonl"), encoding="utf-8") as f:
            row = json.loads(f.readline())
        self.assertEqual((row["course"], row["topic"] in live), ("OOP", True))

    def test_splitting_a_course(self):
        rels = [self.at("OOP", f"f{i}.txt")[0].source_file for i in (0, 1)]
        self.run_jobs(shelf.move(self.data, "OOP", rels, name="Java Lab"))
        new = next(c for c, n in shelf.load(self.data, "course_names.json", {}).items() if n == "Java Lab")
        self.assertEqual([len(shelf.manifest(self.data, c)["files"]) for c in (new, "OOP")], [2, 3])

    def test_deleting_a_course_leaves_the_files(self):
        self.run_jobs([{"id": "DBS", "exact": True, "files": []}])
        self.assertEqual(list(read_registry(os.path.join(self.data, "registry.json"))), ["OOP"])
        self.assertFalse(os.path.exists(os.path.join(self.data, "courses", "DBS")))
        self.assertTrue(os.path.isfile(self.file("DBS/f0.txt")))
        self.run_jobs([{"id": "OOP", "exact": True, "files": []}])
        self.assertEqual(read_registry(os.path.join(self.data, "registry.json")), {})

    def test_a_move_that_fails_loses_nothing(self):
        rel = self.at("OOP", "f0.txt")[0].source_file
        jobs = shelf.move(self.data, "OOP", [rel], "DBS")
        jobs[0]["files"] = [None]                                            # the first step breaks
        report = intake.build(jobs, self.data, self.emb)
        self.assertEqual(len(report["failed"]), 2)
        self.assertEqual(len(shelf.manifest(self.data, "OOP")["files"]), 5)

    def test_a_course_madad_cannot_list_is_never_replaced(self):
        os.remove(os.path.join(self.data, "intake_manifest", "OOP.json"))
        p = put(self.src, "Downloads/extra.txt", doc_text("oop", 88, 200))
        was = self.ids("OOP")
        report = intake.build(shelf.into_one(self.data, self.found([p]), "OOP")[0], self.data, self.emb)
        self.assertTrue(report["failed"])
        self.assertEqual(self.ids("OOP"), was)

    def test_hiding_keeps_topic_keys_and_titles(self):
        p = os.path.join(self.data, "galaxy", "meta.json")
        with open(p, encoding="utf-8") as f:
            meta = json.load(f)
        mine = [k for k in meta["constellations"] if k["course"] == "DBS"]
        mine[0].update(name="Keys and tables", titled=True)
        galaxy.save_meta(self.data, meta)
        shelf.save(self.data, "hidden_courses.json", ["DBS"])
        galaxy.build(self.data, on_progress=lambda m: None)
        shelf.save(self.data, "hidden_courses.json", [])
        again = [k for k in galaxy.build(self.data, on_progress=lambda m: None)["constellations"]
                 if k["course"] == "DBS"]
        self.assertEqual({k["key"] for k in again}, {k["key"] for k in mine})
        self.assertIn("Keys and tables", [k["name"] for k in again])

    def test_topics_go_round_in_a_backup(self):
        doc = json.loads(json.dumps(galaxy.export_topics(self.data)))
        keys = {k for _, k, _ in doc["topics"]}
        doc["titles"] = {sorted(keys)[0]: "My own title"}
        shutil.rmtree(os.path.join(self.data, "galaxy"))
        galaxy.import_topics(self.data, galaxy.checked_topics(doc))
        with open(os.path.join(self.data, "galaxy", "meta.json"), encoding="utf-8") as f:
            cons = json.load(f)["constellations"]
        self.assertEqual({k["key"] for k in cons}, keys)
        self.assertIn("My own title", [k["name"] for k in cons])
        for bad in (None, [], {"topics": [["a", "b", ["x"]]], "titles": {}}, {"topics": [], "titles": {}},
                    {"topics": [["a", "b", [1]], ["a", "c", [1, 2]]], "titles": {}}):
            self.assertIsNone(galaxy.checked_topics(bad))

    def test_semesters_come_from_the_folders(self):
        self.assertEqual(shelf.term_of([r"D:\Uni\Semester 3\OOP\a.pdf", r"D:\Uni\Sem-3\x\b.pdf"]), "Semester 3")
        self.assertEqual(shelf.term_of([r"D:\Uni\5th semester\a.pdf"]), "Semester 5")
        self.assertEqual(shelf.term_of([r"D:\Uni\OOP\a.pdf"]), "")
        c = shelf.course(self.data, "OOP", {"courses": [], "constellations": []}, {}, {})
        self.assertEqual((len(c["rows"]), c["term"]), (5, ""))

    def test_a_crash_in_the_middle_is_picked_up_again(self):
        carry.begin(self.data, self.desk, [])
        self.assertTrue(carry.pending(self.data)["chunks"])
        carry.done(self.data)
        self.assertIsNone(carry.pending(self.data))


if __name__ == "__main__":
    unittest.main()
