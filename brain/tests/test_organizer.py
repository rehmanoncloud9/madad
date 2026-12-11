import json
import os
import tempfile
import unittest

from brain import organizer


class FakeClassifier:
    courses = ["Alpha", "Beta"]
    threshold = 0.7

    def classify(self, name, texts):
        t = " ".join(texts).lower()
        if "alphaword" in t:
            p = 0.95
        elif "betaword" in t:
            p = 0.05
        else:
            p = 0.55  # genuinely unsure
        return {"probs": {"Alpha": p, "Beta": 1 - p}, "evidence": ["alphaword"]}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class OrganizerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r = self.tmp.name
        self.src = os.path.join(r, "messy")
        self.dest = os.path.join(r, "sorted")
        self.data = os.path.join(r, "data")
        os.makedirs(self.dest)
        write(os.path.join(self.src, "a.txt"), "alphaword " * 30 + "lecture slides on stuff")
        write(os.path.join(self.src, "sub", "b.txt"), "betaword " * 30 + "more text here ok")
        write(os.path.join(self.src, "c.txt"), "completely vague words with no signal at all " * 5)
        write(os.path.join(self.src, ".git", "hidden.txt"), "alphaword " * 30)
        with open(os.path.join(self.src, "broken.pdf"), "wb") as f:
            f.write(b"this is not a pdf")
        self.fake = FakeClassifier()

    def tearDown(self):
        self.tmp.cleanup()

    def mkplan(self):
        return organizer.plan(self.src, self.dest, self.data, classifier=self.fake)

    def by_name(self, p):
        return {i["name"]: i for i in p["items"]}

    def test_plan_basics_and_abstain(self):
        p = self.mkplan()
        json.dumps(p)
        items = self.by_name(p)
        self.assertNotIn("hidden.txt", items)  # .git skipped
        self.assertEqual(items["a.txt"]["action"], "file")
        self.assertEqual(items["a.txt"]["course"], "Alpha")
        self.assertEqual(items["b.txt"]["course"], "Beta")
        self.assertEqual(items["c.txt"]["action"], "review")  # abstained
        self.assertIsNone(items["c.txt"]["course"])
        self.assertIsNone(items["c.txt"]["dest"])
        self.assertTrue(items["c.txt"]["alternatives"])
        self.assertEqual(p["summary"]["total"], 4)
        self.assertEqual(p["summary"]["filed"], 2)
        self.assertEqual(p["summary"]["review"], 2)

    def test_unreadable_file_goes_to_review_with_reason(self):
        items = self.by_name(self.mkplan())
        self.assertEqual(items["broken.pdf"]["action"], "review")
        self.assertIn("reason", items["broken.pdf"])
        self.assertIsNone(items["broken.pdf"]["course"])

    def test_apply_copy_and_collision(self):
        p = self.mkplan()
        existing = os.path.join(self.dest, "Alpha", "a.txt")
        write(existing, "precious existing file")
        res = organizer.apply(p["plan_id"], data_dir=self.data)
        self.assertEqual(len(res["done"]), 2)
        self.assertEqual(res["failed"], [])
        with open(existing, encoding="utf-8") as f:
            self.assertEqual(f.read(), "precious existing file")
        self.assertTrue(os.path.exists(os.path.join(self.dest, "Alpha", "a (2).txt")))
        self.assertTrue(os.path.exists(os.path.join(self.src, "a.txt")))  # copy keeps original

    def test_undo_removes_copies_only(self):
        p = self.mkplan()
        organizer.apply(p["plan_id"], data_dir=self.data)
        res = organizer.undo(p["plan_id"], data_dir=self.data)
        self.assertEqual(res["failed"], [])
        self.assertEqual(len(res["restored"]), 2)
        self.assertFalse(os.path.exists(os.path.join(self.dest, "Alpha", "a.txt")))
        self.assertTrue(os.path.exists(os.path.join(self.src, "a.txt")))

    def test_undo_refuses_modified_copy(self):
        p = self.mkplan()
        organizer.apply(p["plan_id"], data_dir=self.data)
        target = os.path.join(self.dest, "Alpha", "a.txt")
        with open(target, "a", encoding="utf-8") as f:
            f.write("user edited this")
        res = organizer.undo(p["plan_id"], data_dir=self.data)
        self.assertEqual(len(res["failed"]), 1)
        self.assertTrue(os.path.exists(target))  # untouched
        self.assertFalse(os.path.exists(os.path.join(self.dest, "Beta", "b.txt")))

    def test_move_and_undo_restores_original(self):
        p = self.mkplan()
        orig = os.path.join(self.src, "a.txt")
        with open(orig, "rb") as f:
            before = f.read()
        res = organizer.apply(p["plan_id"], mode="move", data_dir=self.data)
        self.assertEqual(res["failed"], [])
        self.assertFalse(os.path.exists(orig))
        res = organizer.undo(p["plan_id"], data_dir=self.data)
        self.assertEqual(res["failed"], [])
        with open(orig, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_journal_written_before_execution(self):
        p = self.mkplan()
        organizer.apply(p["plan_id"], data_dir=self.data)
        jpath = os.path.join(self.data, "personal", "organizer", p["plan_id"] + ".json")
        with open(jpath, encoding="utf-8") as f:
            j = json.load(f)
        self.assertEqual({o["status"] for o in j["ops"]}, {"done"})
        self.assertTrue(all(o["sha256"] for o in j["ops"]))

    def test_traversal_rejected(self):
        for bad in ("../evil", "pln_../../x", "", "pln_ZZZZ", None):
            with self.assertRaises(organizer.OrganizerError):
                organizer.apply(bad, data_dir=self.data)
            with self.assertRaises(organizer.OrganizerError):
                organizer.undo(bad, data_dir=self.data)
        p = self.mkplan()
        # tampered plan: file name escaping dest_root
        ppath = os.path.join(self.data, "personal", "organizer", p["plan_id"] + ".plan.json")
        with open(ppath, encoding="utf-8") as f:
            doc = json.load(f)
        for it in doc["items"]:
            if it["name"] == "a.txt":
                it["name"] = "..\\..\\escaped.txt"
        with open(ppath, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        res = organizer.apply(p["plan_id"], data_dir=self.data)
        self.assertEqual(len(res["failed"]), 1)
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.dest), "escaped.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.dest, "escaped.txt")))

    def test_override_course_cannot_traverse(self):
        p = self.mkplan()
        rid = self.by_name(p)["c.txt"]["id"]
        res = organizer.apply(p["plan_id"], only=[rid], data_dir=self.data,
                              overrides={rid: "..\\outside"})
        self.assertEqual(len(res["failed"]), 1)
        self.assertEqual(res["done"], [])

    def test_review_item_not_applied_without_override(self):
        p = self.mkplan()
        rid = self.by_name(p)["c.txt"]["id"]
        res = organizer.apply(p["plan_id"], only=[rid], data_dir=self.data)
        self.assertEqual(res["done"], [])
        self.assertEqual(len(res["failed"]), 1)

    def test_doc_type_rules(self):
        self.assertEqual(organizer.classify_doc_type("Quiz 3.pdf"), "quiz")
        self.assertEqual(organizer.classify_doc_type("Assignment_2.docx"), "assignment")
        self.assertEqual(organizer.classify_doc_type("DB Lab 05.docx"), "lab")
        self.assertEqual(organizer.classify_doc_type("Midterm 2023.pdf"), "past-paper")
        self.assertEqual(organizer.classify_doc_type("Lecture 4.pdf"), "lecture")
        self.assertEqual(organizer.classify_doc_type("x.pdf", n_units=400), "book")
        self.assertEqual(organizer.classify_doc_type("misc.txt"), "other")

    def test_out_of_course_guard_sends_to_review(self):
        class Guarded(FakeClassifier):
            def looks_out_of_course(self, texts, course):
                return organizer.guard_decision(organizer.word_count(texts),
                                                1.0 if "alphaword" in " ".join(texts) else 0.0, 5, 0.5)
        write(os.path.join(self.src, "grocery list.txt"), "milk eggs bread betaword " * 3)
        p = organizer.plan(self.src, self.dest, self.data, classifier=Guarded())
        it = self.by_name(p)["grocery list.txt"]
        self.assertEqual(it["action"], "review")
        self.assertIsNone(it["course"])
        self.assertEqual(it["reason"], "doesn't look like any of your courses")
        self.assertEqual(self.by_name(p)["a.txt"]["action"], "file")

    def test_guard_decision_and_density(self):
        self.assertIsNotNone(organizer.guard_decision(3, 5.0, 10, 0.5))   # too short
        self.assertIsNotNone(organizer.guard_decision(100, 0.1, 10, 0.5))  # unlike course
        self.assertIsNone(organizer.guard_decision(100, 0.9, 10, 0.5))
        terms = {"join", "select", "schema"}
        self.assertGreater(organizer.guard_density(["select join schema tables rows"], terms),
                           organizer.guard_density(["milk eggs bread tea sugar rice"], terms))
        self.assertEqual(organizer.guard_density([""], terms), 0.0)

    def test_second_opinion_agreement_files(self):
        class Second(FakeClassifier):
            def classify(self, name, texts):
                return {"probs": {"Alpha": 0.55, "Beta": 0.45}, "evidence": [], "agreed": True}
        p = organizer.plan(self.src, self.dest, self.data, classifier=Second())
        it = self.by_name(p)["a.txt"]
        self.assertEqual(it["action"], "file")
        self.assertIn("second opinion", it["note"])

    def test_evidence_drops_emails_and_codes(self):
        terms = {"Alpha": {"database": 3.0, "cs220": 3.0, "shahkhalid": 3.0}}
        ev = organizer.top_evidence("contact shahkhalid@uni.edu about cs220 database", "Alpha", terms)
        self.assertEqual(ev, ["database"])

    def test_status_flat_keys_when_ready(self):
        st = organizer.status("data")
        if st.get("ready") is False:
            self.skipTest("no trained model in this checkout")
        self.assertEqual(set(st), {"files tested", "filed under the right course",
                                   "non-course files left alone",
                                   "seconds to learn your courses"})

    def test_status_without_model(self):
        here = os.getcwd()
        os.chdir(self.tmp.name)
        try:
            self.assertEqual(organizer.status(os.path.join(self.tmp.name, "x", "nodata")),
                             {"ready": False})
        finally:
            os.chdir(here)


if __name__ == "__main__":
    unittest.main()
