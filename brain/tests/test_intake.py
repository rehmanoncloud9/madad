"""Adversarial tests for brain.intake: generated files only, nothing real."""

import hashlib
import json
import os
import random
import shutil
import tempfile
import unittest
import zipfile
import zlib

import numpy as np

from brain import intake, parsers
from brain.interface_files import read_registry

VOCAB = {
    "oop": "class object inheritance polymorphism encapsulation constructor method interface "
           "abstract override virtual instance java inherit subclass superclass overload".split(),
    "dbs": "table sql query join relational schema primary foreign key normalization index "
           "transaction select insert tuple entity relationship database".split(),
    "calc": "derivative integral limit continuity theorem function series convergence "
            "differentiation tangent slope antiderivative calculus gradient".split(),
    "net": "packet router protocol tcp subnet latency bandwidth ethernet routing switch "
           "gateway dns socket network congestion checksum".split(),
    "ai": "agent heuristic search minimax neural learning probability inference bayesian "
          "planning knowledge reasoning utility rational heuristic".split(),
}


class TestEmbedder:
    """Deterministic sparse bag-of-words embedder (no model download)."""
    model_name = "test-bow-2048"
    calls = 0

    def embed(self, texts):
        TestEmbedder.calls += len(texts)
        out = np.zeros((len(texts), 2048), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % 2048] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


def doc_text(topic: str, seed: int, words: int = 150) -> str:
    rnd = random.Random(f"{topic}{seed}")
    v = VOCAB[topic]
    return " ".join(rnd.choice(v) for _ in range(words)) + f". Unique marker {topic} {seed}."


def _h(s):
    return zlib.crc32(s.encode())


def put(root, rel, text="", data=None):
    p = os.path.join(root, *rel.split("/"))
    os.makedirs(intake._lp(os.path.dirname(p)), exist_ok=True)
    with open(intake._lp(p), "wb") as f:
        f.write(data if data is not None else text.encode("utf-8"))
    return p


def names_of(proposal):
    return {c["name"]: sorted(os.path.basename(f["path"]) for f in c["files"])
            for c in proposal["courses"]}


class IntakeBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="madad_intake_")
        self.src = os.path.join(self.tmp, "src")
        self.work = os.path.join(self.tmp, "work")
        os.makedirs(self.src)
        self.emb = TestEmbedder()

    def tearDown(self):
        shutil.rmtree(intake._lp(self.tmp), ignore_errors=True)

    def scan(self, folders=None, **kw):
        return intake.scan(folders or [self.src], self.work, self.emb, **kw)

    def assertCounts(self, p):
        b = p["summary"]["buckets"]
        self.assertEqual(sum(b.values()), p["summary"]["files"])
        self.assertEqual(b["course"], sum(len(c["files"]) for c in p["courses"]))
        self.assertEqual(b["unsorted"], len(p["unsorted"]))
        self.assertEqual(b["duplicate"], len(p["duplicates"]))
        self.assertEqual(b["personal"], len(p["personal"]))
        self.assertEqual(b["unsupported"], len(p["unsupported"]))
        self.assertEqual(b["failed"], len(p["failed"]))
        json.dumps(p)  # JSON-safe


class TestLayouts(IntakeBase):
    def fill(self, base, topic, n=6, prefix="lec"):
        for i in range(n):
            put(self.src, f"{base}/{prefix}{i}.txt", doc_text(topic, i))

    def test_one_folder_per_course(self):
        self.fill("OOP", "oop")
        self.fill("Databases", "dbs")
        self.fill("Calculus", "calc")
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(sorted(c["name"] for c in p["courses"]), ["Calculus", "Databases", "OOP"])

    def test_semester_course_week_nesting(self):
        for sem, courses in (("Semester 1", ["oop", "dbs"]), ("Semester 2", ["calc", "net"])):
            for c in courses:
                for w in range(1, 4):
                    for i in range(2):
                        put(self.src, f"Uni/{sem}/{c.upper()}/Week {w}/n{i}.txt", doc_text(c, w * 10 + i))
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(sorted(c["name"] for c in p["courses"]), ["CALC", "DBS", "NET", "OOP"])
        self.assertTrue(all(len(c["files"]) == 6 for c in p["courses"]))

    def test_degree_semester_course(self):
        for sem, c in (("Semester 3", "ai"), ("Semester 4", "net")):
            for i in range(5):
                put(self.src, f"BSCS 2022/{sem}/{c.upper()}/s{i}.txt", doc_text(c, i))
        p = self.scan()
        self.assertEqual(sorted(c["name"] for c in p["courses"]), ["AI", "NET"])

    def test_root_is_a_course_with_generic_children(self):
        for k, sub in enumerate(("Lectures", "Labs", "Assignments", "Books", "12 October - 18 October")):
            for i in range(3):
                put(self.src, f"Networks/{sub}/f{i}.txt", doc_text("net", 10 * k + i))
        p = self.scan([os.path.join(self.src, "Networks")])
        self.assertEqual(len(p["courses"]), 1)
        self.assertEqual(p["courses"][0]["name"], "Networks")
        self.assertEqual(len(p["courses"][0]["files"]), 15)

    def test_topic_subfolders_stay_one_course(self):
        for k, topic_dir in enumerate(("Inheritance", "Polymorphism", "Interfaces")):
            for i in range(4):
                put(self.src, f"OOP/{topic_dir}/a{i}.txt", doc_text("oop", 10 * k + i))
        for i in range(5):
            put(self.src, f"Databases/x{i}.txt", doc_text("dbs", i))
        p = self.scan()
        self.assertEqual(sorted(c["name"] for c in p["courses"]), ["Databases", "OOP"])
        self.assertEqual(len(next(c for c in p["courses"] if c["name"] == "OOP")["files"]), 12)

    def test_loose_pile_is_clustered(self):
        for t in ("oop", "dbs", "calc"):
            for i in range(7):
                put(self.src, f"Downloads/{t}_{i}.txt", doc_text(t, i))
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(len(p["courses"]), 3)
        for c in p["courses"]:
            kinds = {os.path.basename(f["path"]).split("_")[0] for f in c["files"]}
            self.assertEqual(len(kinds), 1, kinds)
        self.assertFalse(p["unsorted"])

    def test_same_course_two_roots_merges(self):
        for i in range(5):
            put(self.src, f"RootA/OOP/a{i}.txt", doc_text("oop", i))
            put(self.src, f"RootB/OOP/b{i}.txt", doc_text("oop", 100 + i))
            put(self.src, f"RootB/Databases/d{i}.txt", doc_text("dbs", i))
        p = self.scan([os.path.join(self.src, "RootA"), os.path.join(self.src, "RootB")])
        self.assertEqual(sorted(c["name"] for c in p["courses"]), ["Databases", "OOP"])
        self.assertEqual(len(next(c for c in p["courses"] if c["name"] == "OOP")["files"]), 10)

    def test_loose_files_join_existing_course(self):
        for i in range(6):
            put(self.src, f"Semester 1/OOP/a{i}.txt", doc_text("oop", i))
            put(self.src, f"Semester 1/Databases/d{i}.txt", doc_text("dbs", i))
        for i in range(3):
            put(self.src, f"Downloads/loose_oop{i}.txt", doc_text("oop", 200 + i))
        p = self.scan()
        oop = next(c for c in p["courses"] if c["name"] == "OOP")
        self.assertEqual(len(oop["files"]), 9)

    def test_course_inside_zip_merges(self):
        for i in range(4):
            put(self.src, f"OOP/a{i}.txt", doc_text("oop", i))
        zp = os.path.join(self.src, "oop_more.zip")
        with zipfile.ZipFile(zp, "w") as z:
            for i in range(4):
                z.writestr(f"extra/b{i}.txt", doc_text("oop", 50 + i))
        for i in range(4):
            put(self.src, f"DBS/d{i}.txt", doc_text("dbs", i))
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(len(next(c for c in p["courses"] if c["name"].lower() == "oop")["files"]), 8)


class TestAdversarial(IntakeBase):
    def test_zip_bomb_refused_not_extracted(self):
        zp = os.path.join(self.src, "bomb.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("a.txt", b"\0" * (160 * 1024 * 1024))
        p = self.scan()
        self.assertCounts(p)
        self.assertTrue(any("zip bomb" in f["reason"] for f in p["failed"]), p["failed"])
        ex = os.path.join(self.work, "extracted")
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ex) for f in fs) \
            if os.path.isdir(ex) else 0
        self.assertLess(size, 1024 * 1024)

    def test_zip_slip_is_neutralised(self):
        zp = os.path.join(self.src, "slip.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("../../evil.txt", "owned " * 20)
            z.writestr("..\\..\\evil2.txt", "owned " * 20)
            z.writestr("ok/fine.txt", doc_text("oop", 1))
        p = self.scan()
        self.assertCounts(p)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "evil.txt")))
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.tmp), "evil.txt")))
        self.assertTrue(any("zip-slip" in u["reason"] or "unsafe" in u["reason"]
                            for u in p["unsupported"]), p["unsupported"])

    def test_nested_zip_depth_limit(self):
        inner = os.path.join(self.tmp, "l3.zip")
        with zipfile.ZipFile(inner, "w") as z:
            z.writestr("deep.txt", doc_text("oop", 9))
        cur = inner
        for lvl in (2, 1, 0):
            nxt = os.path.join(self.tmp, f"l{lvl}.zip")
            with zipfile.ZipFile(nxt, "w") as z:
                z.write(cur, f"l{lvl + 1}.zip")
                z.writestr(f"note{lvl}.txt", doc_text("dbs", lvl))
            cur = nxt
        shutil.copy(cur, os.path.join(self.src, "l0.zip"))
        p = self.scan()
        self.assertCounts(p)
        all_names = [os.path.basename(f["path"]) for c in p["courses"] for f in c["files"]] + \
                    [os.path.basename(f["path"]) for f in p["unsorted"]]
        self.assertIn("note2.txt", all_names)               # depth 2 reached
        self.assertNotIn("deep.txt", all_names)             # depth 4 refused
        self.assertTrue(any("nested too deeply" in u["reason"] for u in p["unsupported"]))

    def test_encrypted_zip_reported(self):
        zp = os.path.join(self.src, "secret.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("a.txt", b"x" * 100)
        raw = bytearray(open(zp, "rb").read())
        for sig, off in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):   # set the "encrypted" bit
            at = raw.find(sig)
            raw[at + off] |= 1
        open(zp, "wb").write(bytes(raw))
        p = self.scan()
        self.assertCounts(p)
        self.assertTrue(any("password" in f["reason"] for f in p["failed"]), p["failed"])

    def test_corrupt_files_never_abort(self):
        put(self.src, "C/bad.pdf", data=b"%PDF-1.4 this is not really a pdf")
        put(self.src, "C/bad.docx", data=b"not a zip")
        put(self.src, "C/bad.pptx", data=os.urandom(500))
        put(self.src, "C/corrupt.zip", data=b"PK\x03\x04garbage")
        put(self.src, "C/good.txt", doc_text("oop", 1))
        p = self.scan()
        self.assertCounts(p)
        failed = {os.path.basename(f["path"]) for f in p["failed"]}
        self.assertTrue({"bad.pdf", "bad.docx", "bad.pptx", "corrupt.zip"} <= failed, failed)

    def test_unicode_urdu_names(self):
        for i in range(5):
            put(self.src, f"ڈیٹا بیس/نوٹس_{i}.txt", doc_text("dbs", i))
            put(self.src, f"Ünïcode Café/café_notes_{i}.txt", doc_text("calc", i))
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(len(p["courses"]), 2)
        self.assertTrue(all(c["key"].isascii() for c in p["courses"]))
        self.assertTrue(any(c["name"] == "ڈیٹا بیس" for c in p["courses"]))

    def test_mojibake_zip_names_fixed(self):
        zp = os.path.join(self.src, "m.zip")
        raw = "Café notes.txt".encode("utf-8").decode("cp437")
        with zipfile.ZipFile(zp, "w") as z:
            zi = zipfile.ZipInfo("x")
            zi.filename = raw
            z.writestr(zi, doc_text("oop", 1))
        p = self.scan()
        names = [os.path.basename(f["path"]) for c in p["courses"] for f in c["files"]] + \
                [os.path.basename(f["path"]) for f in p["unsorted"]]
        self.assertIn("Café notes.txt", names)

    def test_duplicates_exact_and_near(self):
        t = doc_text("oop", 1, 220)
        put(self.src, "OOP/lecture1.txt", t)
        put(self.src, "OOP/lecture1 (1).txt", t)                      # exact
        put(self.src, "OOP/lecture1_exported.txt", t.replace("class", "klass", 1) + " footer")  # near
        for i in range(2, 6):
            put(self.src, f"OOP/lecture{i}.txt", doc_text("oop", i, 220))
        p = self.scan()
        self.assertCounts(p)
        kinds = sorted(d["kind"] for d in p["duplicates"])
        self.assertEqual(kinds, ["exact", "near"], p["duplicates"])
        self.assertEqual(sum(len(c["files"]) for c in p["courses"]), 5)

    def test_personal_files_excluded_and_listed(self):
        for i in range(4):
            put(self.src, f"OOP/a{i}.txt", doc_text("oop", i))
        put(self.src, "OOP/My CV.txt", "Curriculum Vitae of someone, experience " * 5)
        put(self.src, "OOP/fee challan sem3.txt", "Fee challan amount due 50000 " * 3)
        put(self.src, "OOP/scan007.txt", "bank statement account iban PK00 statement of account " * 3)
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(len(p["personal"]), 3, p["personal"])
        self.assertTrue(all(p["personal"][i]["reason"] for i in range(3)))

    def test_special_files_each_have_a_bucket(self):
        put(self.src, "X/~$lock.docx", "x")
        put(self.src, "X/empty.pdf", data=b"")
        put(self.src, "X/old.ppt", data=b"\xd0\xcf\x11\xe0" + b"0" * 100)
        put(self.src, "X/arch.rar", data=b"Rar!" + b"0" * 100)
        put(self.src, "X/node_modules/pkg/index.txt", "junk " * 30)
        put(self.src, "X/.git/config", "junk")
        put(self.src, "X/vid.mp4", data=b"0" * 100)
        put(self.src, "X/code.py", "print(1)")
        put(self.src, "X/real.txt", doc_text("oop", 1))
        os.makedirs(os.path.join(self.src, "EmptyDir"))
        p = self.scan()
        self.assertCounts(p)
        failed = {os.path.basename(f["path"]): f["reason"] for f in p["failed"]}
        self.assertIn("empty", failed["empty.pdf"])
        self.assertIn("old Office file", failed["old.ppt"])
        un = {os.path.basename(u["path"]): u["reason"] for u in p["unsupported"]}
        self.assertIn("damaged archive", failed["arch.rar"])
        self.assertIn("lock", un["~$lock.docx"])
        self.assertNotIn("index.txt", un)
        self.assertGreaterEqual(p["summary"]["skipped_dir_count"], 2)

    def test_long_path(self):
        deep = "/".join(["d" * 60] * 6)
        put(self.src, f"Long/{deep}/note.txt", doc_text("net", 1))
        put(self.src, "Long/other.txt", doc_text("net", 2))
        p = self.scan()
        self.assertCounts(p)
        self.assertEqual(sum(len(c["files"]) for c in p["courses"]) + len(p["unsorted"]), 2)

    def test_symlink_not_followed(self):
        put(self.src, "S/real.txt", doc_text("oop", 1))
        target = os.path.join(self.tmp, "outside")
        os.makedirs(target)
        put(target, "secret.txt", doc_text("dbs", 1))
        try:
            os.symlink(target, os.path.join(self.src, "S", "link"), target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        p = self.scan()
        names = [os.path.basename(f["path"]) for c in p["courses"] for f in c["files"]] + \
                [os.path.basename(f["path"]) for f in p["unsorted"]]
        self.assertNotIn("secret.txt", names)

    def test_xxe_never_resolved(self):
        secret = os.path.join(self.tmp, "secret.txt")
        with open(secret, "w") as f:
            f.write("TOPSECRETVALUE")
        zp = os.path.join(self.src, "x.xlsx")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("xl/worksheets/sheet1.xml",
                       f'<!DOCTYPE r [<!ENTITY e SYSTEM "file:///{secret.replace(os.sep, "/")}">]>'
                       '<worksheet><sheetData><row><c t="inlineStr"><is><t>&e;</t></is></c></row>'
                       '</sheetData></worksheet>')
        units = parsers.parse_file(zp)
        self.assertNotIn("TOPSECRETVALUE", " ".join(u.text for u in units))


class TestResume(IntakeBase):
    def make(self):
        for t in ("oop", "dbs"):
            for i in range(6):
                put(self.src, f"{t}/f{i}.txt", doc_text(t, i))

    def test_second_run_is_idempotent_and_free(self):
        self.make()
        p1 = self.scan()
        calls = {"parse": 0}
        real = parsers.parse_file
        parsers.parse_file = lambda path: (calls.__setitem__("parse", calls["parse"] + 1), real(path))[1]
        TestEmbedder.calls = 0
        try:
            p2 = self.scan()
        finally:
            parsers.parse_file = real
        self.assertEqual(calls["parse"], 0)
        self.assertEqual(TestEmbedder.calls, 0)
        self.assertEqual(names_of(p1), names_of(p2))
        self.assertEqual(p1["summary"]["buckets"], p2["summary"]["buckets"])

    def test_cancel_then_resume_only_does_new_work(self):
        self.make()
        seen = {"n": 0}

        def prog(p):
            if p["stage"] == "parsing":
                seen["n"] += 1

        with self.assertRaises(intake.IntakeCancelled):
            self.scan(on_progress=prog, cancel=lambda: seen["n"] >= 6)
        cached = sum(len(fs) for _, _, fs in os.walk(os.path.join(self.work, "cache")))
        self.assertGreater(cached, 0)
        calls = {"parse": 0}
        real = parsers.parse_file
        parsers.parse_file = lambda path: (calls.__setitem__("parse", calls["parse"] + 1), real(path))[1]
        try:
            p = self.scan()
        finally:
            parsers.parse_file = real
        self.assertCounts(p)
        self.assertLess(calls["parse"], 12)
        self.assertEqual(len(p["courses"]), 2)

    def test_progress_shape(self):
        self.make()
        got = []
        self.scan(on_progress=got.append)
        self.assertTrue(got)
        for p in got:
            self.assertEqual(set(p), {"stage", "done", "total", "detail"})


class TestBuild(IntakeBase):
    def test_build_merge_and_unchanged(self):
        data = os.path.join(self.tmp, "data")
        for t in ("oop", "dbs"):
            for i in range(5):
                put(self.src, f"{t.upper()}/f{i}.txt", doc_text(t, i, 200))
        p = self.scan()
        r1 = intake.build(p["courses"], data, self.emb)
        self.assertEqual(sorted(b["id"] for b in r1["built"]), ["DBS", "OOP"])
        reg = read_registry(os.path.join(data, "registry.json"))
        self.assertEqual(sorted(reg), ["DBS", "OOP"])
        self.assertEqual(intake.course_names(data)["OOP"], "OOP")
        self.assertTrue(os.path.exists(os.path.join(data, "galaxy", "meta.json")))
        r2 = intake.build(self.scan()["courses"], data, self.emb)
        self.assertEqual(r2["built"], [])
        self.assertEqual(sorted(r2["unchanged"]), ["DBS", "OOP"])
        # adding a file to an existing course merges (does not replace)
        put(self.src, "OOP/new.txt", doc_text("oop", 77, 200))
        p3 = self.scan()
        only = [c for c in p3["courses"] if c["name"] == "OOP"]
        before = reg["OOP"]["chunk_count"]
        intake.build(only, data, self.emb)
        after = read_registry(os.path.join(data, "registry.json"))["OOP"]["chunk_count"]
        self.assertGreater(after, before)

    def test_build_cancel_leaves_index_intact(self):
        data = os.path.join(self.tmp, "data")
        for i in range(5):
            put(self.src, f"OOP/f{i}.txt", doc_text("oop", i, 200))
        p = self.scan()
        intake.build(p["courses"], data, self.emb)
        before = read_registry(os.path.join(data, "registry.json"))["OOP"]["chunk_count"]
        put(self.src, "OOP/more.txt", doc_text("oop", 99, 200))
        p2 = self.scan()
        with self.assertRaises(intake.IntakeCancelled):
            intake.build(p2["courses"], data, self.emb, cancel=lambda: True)
        self.assertEqual(read_registry(os.path.join(data, "registry.json"))["OOP"]["chunk_count"], before)


class TestHelpers(unittest.TestCase):
    def test_classify_names(self):
        for n in ("Week 3", "Lectures", "12 October - 18 October", "Labs", "Assignments", "Books", "lec5"):
            self.assertEqual(intake.classify_name(n), "part", n)
        for n in ("Semester 1", "Downloads", "New folder (2)", "BSCS 2022", "Study Material"):
            self.assertEqual(intake.classify_name(n), "container", n)
        for n in ("OOP", "Data Structures", "Linear Algebra", "ڈیٹا بیس"):
            self.assertEqual(intake.classify_name(n), "plain", n)

    def test_same_name_and_codes(self):
        self.assertTrue(intake.same_name("OOP Lab", "OOP Theory"))
        self.assertTrue(intake.same_name("OOP", "Object Oriented Programming"))
        self.assertFalse(intake.same_name("OOP", "DBS"))
        self.assertEqual(intake.course_codes("CS-272 slides cs272 PDF 2020 MP4 1080"), ["CS-272", "CS-272"])

    def test_graph_helpers(self):
        C = np.array([[1, 0], [0.99, 0.1], [0, 1.0]])
        self.assertEqual(intake.agglomerate(C, [1, 1, 1], 0.9), [[0, 1], [2]])

    def test_minhash_near_duplicate(self):
        a = doc_text("oop", 1, 300)
        b = a.replace("class", "klass", 2)
        sa, sb = intake.minhash(a), intake.minhash(b)
        self.assertGreater(np.mean(np.array(sa) == np.array(sb)), 0.7)
        self.assertIsNone(intake.minhash("too short"))

    def test_tfidf_vocab_matches_sklearn(self):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            self.skipTest("sklearn not installed")
        from brain.features import build_tfidf_vocab
        texts = [doc_text(t, i) + " The quick brown fox, don't it's café" for t in VOCAB for i in range(3)]
        ref = TfidfVectorizer(lowercase=True, stop_words="english").fit(texts).vocabulary_
        self.assertEqual(build_tfidf_vocab(texts), {k: int(v) for k, v in ref.items()})

    def test_windows_ocr_fallback_for_image_pdf(self):
        import sys
        if sys.platform != "win32" or parsers._powershell() is None:
            self.skipTest("Windows OCR unavailable")
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 36)
        ims = []
        for txt in ("Hash tables use separate chaining", "Dijkstra shortest path"):
            im = Image.new("RGB", (1000, 200), "white")
            ImageDraw.Draw(im).text((20, 60), txt, font=font, fill="black")
            ims.append(im)
        d = tempfile.mkdtemp(prefix="madad_ocr_t_")
        try:
            p = os.path.join(d, "scan.pdf")
            ims[0].save(p, save_all=True, append_images=ims[1:])
            old = os.environ.get("MADAD_OCR_BACKEND")
            os.environ["MADAD_OCR_BACKEND"] = "winocr"
            try:
                units = parsers.parse_file(p)
            finally:
                if old is None:
                    del os.environ["MADAD_OCR_BACKEND"]
                else:
                    os.environ["MADAD_OCR_BACKEND"] = old
            self.assertIn("separate chaining", units[0].text)
            self.assertIn("Dijkstra", units[1].text)
            self.assertTrue(0 < units[0].ocr_confidence <= 90)   # an estimate, never 100
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_ocr_confidence_estimate(self):
        good = parsers.estimate_ocr_confidence("Binary search trees support fast lookup 2024")
        bad = parsers.estimate_ocr_confidence("lIl1 ##@ xzqkw  aaa bbbb|| ~~")
        self.assertGreater(good, 60)
        self.assertLess(bad, 40)


if __name__ == "__main__":
    unittest.main()
