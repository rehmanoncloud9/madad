import os
import tempfile
import unittest

from brain.interface_files import (
    Chunk,
    read_json_family,
    update_registry,
    write_chunk_file,
    write_json_family,
)
from brain.prerequisites import (
    CURRICULUM_RANK,
    CourseStats,
    PrerequisiteError,
    build_dataset,
    course_stats,
    cross_course_eval,
    labeled_pairs,
    pair_features,
    propose_prerequisites,
    train_predictor,
    write_prerequisites,
)


def make_chunk(chunk_id, course, topic, text, source_file, page="1"):
    return Chunk(chunk_id=chunk_id, course_id=course, doc_type="lecture",
                source_file=source_file, page_or_slide=page, text=text,
                topic_tags=[topic], ocr_confidence=None)


def make_chunk_multi(chunk_id, course, topics, text, source_file, page="1"):
    return Chunk(chunk_id=chunk_id, course_id=course, doc_type="lecture",
                source_file=source_file, page_or_slide=page, text=text,
                topic_tags=list(topics), ocr_confidence=None)


def register_course(data_dir, course, chunks):
    course_dir = os.path.join(data_dir, "courses", course)
    os.makedirs(course_dir, exist_ok=True)
    write_chunk_file(os.path.join(course_dir, "chunks.jsonl"), chunks)
    update_registry(os.path.join(data_dir, "registry.json"), course, {
        "semester": "test",
        "index_paths": {"chunks": f"courses/{course}/chunks.jsonl"},
        "chunk_count": len(chunks), "last_indexed": "2026-07-16T00:00:00Z",
        "format_version": 1})


class TestLabeledPairs(unittest.TestCase):
    def test_derives_all_ordered_pairs_from_rank(self):
        pairs = labeled_pairs(["DBS"])
        n = len(CURRICULUM_RANK["DBS"])
        self.assertEqual(len(pairs), n * (n - 1))
        self.assertEqual(sum(p["label"] for p in pairs), n * (n - 1) // 2)

        by_key = {(p["from"], p["to"]): p["label"] for p in pairs}
        self.assertEqual(by_key[("db-fundamentals", "access-control")], 1)
        self.assertEqual(by_key[("access-control", "db-fundamentals")], 0)

    def test_unknown_course_fails_loud(self):
        with self.assertRaises(PrerequisiteError):
            labeled_pairs(["GHOST101"])

    def test_default_covers_both_authored_courses(self):
        pairs = labeled_pairs()
        courses = {p["course"] for p in pairs}
        self.assertEqual(courses, set(CURRICULUM_RANK))


class TestFeatureSignals(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_temporal_feature_orders_by_parsed_date(self):
        chunks = (
            [make_chunk(f"a{i}", "T", "early",
                       "intro foundational overview basics " * 5,
                       "Week/19 January - 25 January/lec.pdf") for i in range(3)]
            + [make_chunk(f"b{i}", "T", "late",
                         "advanced specific detailed technique " * 5,
                         "Week/13 April - 19 April/lec.pdf") for i in range(3)])
        stats = CourseStats(chunks)
        temporal, _, _ = pair_features(stats, "early", "late")
        self.assertGreater(temporal, 0)
        temporal_rev, _, _ = pair_features(stats, "late", "early")
        self.assertLess(temporal_rev, 0)
        self.assertAlmostEqual(temporal, -temporal_rev, places=9)

    def test_temporal_feature_fallback_uses_file_order_and_page(self):
        # No dates anywhere: natural-sorted file order + page number.
        chunks = (
            [make_chunk(f"a{i}", "T", "intro", "basics text " * 5,
                       "01_intro.txt", page=str(i + 1)) for i in range(2)]
            + [make_chunk(f"b{i}", "T", "advanced", "detail text " * 5,
                         "02_advanced.txt", page=str(i + 1)) for i in range(2)])
        stats = CourseStats(chunks)
        temporal, _, _ = pair_features(stats, "intro", "advanced")
        self.assertGreater(temporal, 0)

    def test_asymmetric_mention_favors_the_cited_prerequisite(self):
        # "keystone" is A's own dominant term (5x/chunk). B's material makes
        # one passing reference to it (1x/chunk) while B has its own rich,
        # exclusive vocabulary (16 filler terms, 2x/chunk each) — a "database"
        # is mentioned once in a "transactions" chapter that is mostly about
        # its own material, exactly the design's cited example. c-TF-IDF must
        # then rank "keystone" as NOT distinctive for B (it's a minor,
        # elsewhere-dominant term there), so B's own filler vocabulary — none
        # of which appears in A at all — is what gets compared back against A.
        fillers = " ".join(f"filler{i} filler{i}" for i in range(16))
        a_text = "keystone keystone keystone keystone keystone foundational basics core"
        b_text = f"{fillers} keystone"
        chunks = ([make_chunk(f"a{i}", "T", "a", a_text, "f1.txt")
                  for i in range(4)]
                 + [make_chunk(f"b{i}", "T", "b", b_text, "f2.txt")
                    for i in range(4)])
        stats = CourseStats(chunks)
        self.assertNotIn("keystone", stats.distinctive_terms["b"])
        _, asymmetric, _ = pair_features(stats, "a", "b")
        self.assertGreater(asymmetric, 0)
        # And the reverse direction sees the same asymmetry mirrored.
        _, asymmetric_rev, _ = pair_features(stats, "b", "a")
        self.assertAlmostEqual(asymmetric, -asymmetric_rev, places=9)

    def test_generality_favors_broader_recurring_vocabulary(self):
        # "common" appears across MANY chunks/topics (broad, foundational);
        # "niche" appears only within topic b's own chunks (narrow, specific).
        filler = [make_chunk(f"x{i}", "T", f"other{i}",
                             "common common common shared widely used term",
                             "misc.txt") for i in range(5)]
        a_chunks = [make_chunk(f"a{i}", "T", "a",
                               "common common common shared widely used term",
                               "a.txt") for i in range(3)]
        b_chunks = [make_chunk(f"b{i}", "T", "b",
                               "niche niche niche specialized narrow jargon",
                               "b.txt") for i in range(3)]
        stats = CourseStats(filler + a_chunks + b_chunks)
        _, _, generality = pair_features(stats, "a", "b")
        self.assertGreater(generality, 0)

    def test_missing_topic_contributes_zero_not_a_crash(self):
        chunks = [make_chunk("a0", "T", "a", "some text here", "f.txt")]
        stats = CourseStats(chunks)
        temporal, asymmetric, generality = pair_features(stats, "a", "ghost")
        self.assertEqual(temporal, 0.0)
        self.assertEqual(asymmetric, 0.0)
        self.assertEqual(generality, 0.0)

    def test_empty_course_fails_loud(self):
        with self.assertRaises(PrerequisiteError):
            CourseStats([Chunk(chunk_id="a", course_id="T", doc_type="lecture",
                               source_file="f", page_or_slide="1", text="x",
                               topic_tags=[], ocr_confidence=None)])


class TestTrainingAndProposal(unittest.TestCase):
    """A synthetic 4-topic linear chain with strong, aligned signal in all
    three features — the classifier should recover the chain cleanly."""

    CHAIN = ["intro", "core", "advanced", "expert"]
    VOCAB = {
        "intro": "foundational basics overview general common widely used",
        "core": "building directly on foundational basics with more detail",
        "advanced": "extending core building concepts into specific technique",
        "expert": "highly specific narrow technique extending advanced work",
    }
    DATES = {
        "intro": "19 January - 25 January",
        "core": "16 February - 22 February",
        "advanced": "23 March - 29 March",
        "expert": "13 April - 19 April",
    }

    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        chunks = []
        for topic in self.CHAIN:
            for i in range(6):
                chunks.append(make_chunk(
                    f"{topic}{i}", "CHAIN", topic, self.VOCAB[topic] * 3,
                    f"Week/{self.DATES[topic]}/lec{i}.pdf"))
        # propose_prerequisites only scores topic pairs that co-occur on a
        # chunk (mirrors the Engine's undirected graph, built from shared
        # tags) — add one bridging chunk per unordered pair so every pair in
        # the chain is in scope, dated at the later topic's week.
        for i, a in enumerate(self.CHAIN):
            for b in self.CHAIN[i + 1:]:
                chunks.append(make_chunk_multi(
                    f"bridge_{a}_{b}", "CHAIN", [a, b],
                    "transition connecting these two ideas together",
                    f"Week/{self.DATES[b]}/bridge.pdf"))
        register_course("data", "CHAIN", chunks)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def _chain_pairs(self):
        pairs = []
        for i, a in enumerate(self.CHAIN):
            for j, b in enumerate(self.CHAIN):
                if a != b:
                    pairs.append({"course": "CHAIN", "from": a, "to": b,
                                 "label": 1 if i < j else 0})
        return pairs

    def test_build_dataset_shapes(self):
        import brain.prerequisites as prereq_module
        original = dict(prereq_module.CURRICULUM_RANK)
        prereq_module.CURRICULUM_RANK["CHAIN"] = self.CHAIN
        try:
            X, y, meta = build_dataset(["CHAIN"], data_dir="data")
            self.assertEqual(len(X), len(y))
            self.assertEqual(len(X), len(meta))
            self.assertEqual(len(X[0]), 3)
            n = len(self.CHAIN)
            self.assertEqual(len(X), n * (n - 1))
        finally:
            prereq_module.CURRICULUM_RANK.clear()
            prereq_module.CURRICULUM_RANK.update(original)

    def test_propose_prerequisites_recovers_the_chain(self):
        import brain.prerequisites as prereq_module
        original = dict(prereq_module.CURRICULUM_RANK)
        prereq_module.CURRICULUM_RANK["CHAIN"] = self.CHAIN
        try:
            model, report = train_predictor(["CHAIN"], data_dir="data")
            self.assertGreaterEqual(report["accuracy"], 0.7)

            proposals = propose_prerequisites("CHAIN", model, data_dir="data",
                                              threshold=0.5, margin=0.0)
            found = {(p["from"], p["to"]) for p in proposals}
            # Every adjacent (and non-adjacent) forward pair should appear,
            # and no proposal should point backward.
            for i, a in enumerate(self.CHAIN):
                for j, b in enumerate(self.CHAIN):
                    if i < j:
                        self.assertIn((a, b), found,
                                     f"missing forward edge {a}->{b}")
                    elif i > j:
                        self.assertNotIn((a, b), found,
                                        f"spurious backward edge {a}->{b}")
        finally:
            prereq_module.CURRICULUM_RANK.clear()
            prereq_module.CURRICULUM_RANK.update(original)

    def test_write_prerequisites_never_overwrites_manual(self):
        course_dir = os.path.join("data", "courses", "CHAIN")
        # A manual edge asserting the OPPOSITE of what inference would say.
        doc = {"nodes": [], "edges": [],
              "prerequisites": [{"from": "expert", "to": "intro",
                                 "confidence": 1.0, "provenance": "manual"}]}
        write_json_family(os.path.join(course_dir, "concept_graph.json"),
                          __import__("json").dumps(doc).encode("utf-8"),
                          "concept_graph")
        proposals = [{"from": "intro", "to": "expert", "confidence": 0.9},
                    {"from": "core", "to": "advanced", "confidence": 0.8}]
        summary = write_prerequisites("CHAIN", proposals, data_dir="data")
        self.assertEqual(summary["skipped_manual"], 1)
        self.assertEqual(summary["written"], 2)  # neither proposal collides

        _, payload = read_json_family(
            os.path.join(course_dir, "concept_graph.json"), "concept_graph")
        saved = __import__("json").loads(payload.decode("utf-8"))
        by_key = {(p["from"], p["to"]): p for p in saved["prerequisites"]}
        self.assertEqual(by_key[("expert", "intro")]["provenance"], "manual")
        self.assertEqual(by_key[("intro", "expert")]["provenance"], "inferred")

        # Re-running write with a proposal that collides with the manual key
        # (same from/to as the manual edge) must not overwrite it.
        colliding = [{"from": "expert", "to": "intro", "confidence": 0.99}]
        summary2 = write_prerequisites("CHAIN", colliding, data_dir="data")
        self.assertEqual(summary2["written"], 0)
        _, payload2 = read_json_family(
            os.path.join(course_dir, "concept_graph.json"), "concept_graph")
        saved2 = __import__("json").loads(payload2.decode("utf-8"))
        edge = [p for p in saved2["prerequisites"]
               if p["from"] == "expert" and p["to"] == "intro"][0]
        self.assertEqual(edge["confidence"], 1.0)  # untouched
        self.assertEqual(edge["provenance"], "manual")

    def test_write_prerequisites_unknown_course_fails_loud(self):
        with self.assertRaises(PrerequisiteError):
            write_prerequisites("GHOST", [], data_dir="data")


class TestCrossCourseEval(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        for course in ("DBS", "OOP"):
            chunks = []
            for i, topic in enumerate(CURRICULUM_RANK[course]):
                for k in range(3):
                    chunks.append(make_chunk(
                        f"{course}{topic}{k}", course, topic,
                        f"topic {topic} rank {i} filler text material here",
                        f"file{i}.txt", page=str(k)))
            register_course("data", course, chunks)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_runs_both_directions(self):
        results = cross_course_eval(data_dir="data")
        self.assertIn("DBS->OOP", results)
        self.assertIn("OOP->DBS", results)
        for stats in results.values():
            self.assertIn("accuracy", stats)


if __name__ == "__main__":
    unittest.main()
