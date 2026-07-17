import json
import os
import tempfile
import unittest

import numpy as np

from brain.discovery import (
    DiscoveryError,
    apply_proposal,
    c_tf_idf_labels,
    choose_k,
    discover,
    kmeans,
    pca_reduce,
    silhouette_score,
    validate_against_labels,
)
from brain.interface_files import (
    Chunk,
    read_chunk_file,
    read_json_family,
    update_registry,
    write_chunk_file,
    write_embedding_file,
)
from brain.metrics import adjusted_rand_index, normalized_mutual_info


def blobs(k, per_cluster, dim, spread=50.0, noise=1.0, seed=7):
    rng = np.random.RandomState(seed)
    centers = rng.randn(k, dim) * spread
    X = np.vstack([centers[i] + rng.randn(per_cluster, dim) * noise
                   for i in range(k)])
    truth = [i for i in range(k) for _ in range(per_cluster)]
    return X.astype(np.float32), truth


class TestClusteringMetrics(unittest.TestCase):
    def test_perfect_agreement_is_one_even_renamed(self):
        a = [0, 0, 1, 1, 2, 2]
        b = ["x", "x", "y", "y", "z", "z"]  # same partition, new names
        self.assertAlmostEqual(adjusted_rand_index(a, b), 1.0)
        self.assertAlmostEqual(normalized_mutual_info(a, b), 1.0)

    def test_constant_prediction_scores_zero(self):
        truth = [0, 0, 1, 1]
        pred = ["all", "all", "all", "all"]
        self.assertAlmostEqual(adjusted_rand_index(truth, pred), 0.0)
        self.assertAlmostEqual(normalized_mutual_info(truth, pred), 0.0)

    def test_symmetry_and_validation(self):
        a, b = [0, 0, 1, 1, 2], [1, 1, 0, 2, 2]
        self.assertAlmostEqual(adjusted_rand_index(a, b),
                               adjusted_rand_index(b, a))
        self.assertAlmostEqual(normalized_mutual_info(a, b),
                               normalized_mutual_info(b, a))
        with self.assertRaises(ValueError):
            adjusted_rand_index([], [])
        with self.assertRaises(ValueError):
            normalized_mutual_info([0], [0, 1])


class TestKmeans(unittest.TestCase):
    def test_recovers_separated_clusters(self):
        X, truth = blobs(k=3, per_cluster=40, dim=8)
        assign, centers, inertia = kmeans(X, 3, seed=0)
        self.assertAlmostEqual(
            adjusted_rand_index(truth, [int(a) for a in assign]), 1.0)
        self.assertEqual(centers.shape, (3, 8))
        self.assertGreater(inertia, 0.0)

    def test_k_is_honored_even_with_duplicates(self):
        X = np.zeros((10, 4), dtype=np.float32)  # all points identical
        assign, centers, _ = kmeans(X, 3, seed=0)
        self.assertEqual(centers.shape[0], 3)
        self.assertEqual(len(assign), 10)

    def test_bad_k_rejected(self):
        X, _ = blobs(k=2, per_cluster=5, dim=4)
        with self.assertRaises(DiscoveryError):
            kmeans(X, 0)
        with self.assertRaises(DiscoveryError):
            kmeans(X, 11)

    def test_silhouette_prefers_true_k(self):
        X, _ = blobs(k=5, per_cluster=30, dim=8)
        good, _, _ = kmeans(X, 5, seed=0)
        bad, _, _ = kmeans(X, 2, seed=0)
        self.assertGreater(silhouette_score(X, good), silhouette_score(X, bad))

    def test_choose_k_finds_true_k(self):
        X, truth = blobs(k=5, per_cluster=30, dim=8)
        k, assign, sil = choose_k(X, k_min=4, k_max=7)
        self.assertEqual(k, 5)
        self.assertAlmostEqual(
            adjusted_rand_index(truth, [int(a) for a in assign]), 1.0)
        self.assertGreater(sil, 0.5)


class TestPca(unittest.TestCase):
    def test_first_component_tracks_dominant_variance(self):
        rng = np.random.RandomState(0)
        X = rng.randn(200, 12).astype(np.float32) * 0.1
        X[:, 3] += rng.randn(200) * 10.0  # dominant axis
        reduced = pca_reduce(X, n_components=1)
        r = np.corrcoef(reduced[:, 0], X[:, 3])[0, 1]
        self.assertGreater(abs(r), 0.99)

    def test_separated_clusters_stay_separated(self):
        X, truth = blobs(k=3, per_cluster=40, dim=32)
        reduced = pca_reduce(X, n_components=4)
        self.assertEqual(reduced.shape, (120, 4))
        assign, _, _ = kmeans(reduced, 3, seed=0)
        self.assertAlmostEqual(
            adjusted_rand_index(truth, [int(a) for a in assign]), 1.0)


class TestCTfIdf(unittest.TestCase):
    def test_distinctive_terms_win_and_stopwords_lose(self):
        texts = ["normalization removes redundancy from the tables",
                 "normalization and functional dependency in tables",
                 "inheritance lets a class reuse the parent class",
                 "polymorphism and inheritance in a class hierarchy"]
        assign = np.array([0, 0, 1, 1])
        labels = c_tf_idf_labels(texts, assign)
        self.assertIn("normalization", labels[0])
        self.assertIn("inheritance", labels[1])
        for terms in labels.values():
            self.assertNotIn("the", terms)
            self.assertNotIn("and", terms)


class TestEndToEnd(unittest.TestCase):
    """Fixture course with two obvious vocabulary clusters, real interface
    files on disk, labels/ resolved from a temp CWD."""

    DB_TEXTS = [f"normalization keys schema tables redundancy anomaly v{i}"
                for i in range(12)]
    OOP_TEXTS = [f"inheritance polymorphism class object method override v{i}"
                 for i in range(12)]

    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self.data_dir = "data"
        course_dir = os.path.join(self.data_dir, "courses", "MIX")
        os.makedirs(course_dir)

        texts = self.DB_TEXTS + self.OOP_TEXTS
        chunks = [Chunk(chunk_id=f"c{i:02d}", course_id="MIX",
                        doc_type="lecture", source_file="mix.pdf",
                        page_or_slide=str(i), text=t, topic_tags=[],
                        ocr_confidence=None)
                  for i, t in enumerate(texts)]
        write_chunk_file(os.path.join(course_dir, "chunks.jsonl"), chunks)

        from brain.features import HashEmbedder
        write_embedding_file(os.path.join(course_dir, "embeddings.bin"),
                             HashEmbedder(dimension=32).embed(texts))
        update_registry(os.path.join(self.data_dir, "registry.json"), "MIX", {
            "semester": "test",
            "index_paths": {"chunks": "courses/MIX/chunks.jsonl",
                            "embeddings": "courses/MIX/embeddings.bin"},
            "chunk_count": len(chunks), "last_indexed": "2026-07-16T00:00:00Z",
            "format_version": 1})

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_discover_apply_and_manual_override(self):
        proposal = discover("MIX", data_dir=self.data_dir, k=2)
        self.assertEqual(proposal["k"], 2)
        sizes = sorted(t["size"] for t in proposal["topics"])
        self.assertEqual(sizes, [12, 12])
        names = {t["name"] for t in proposal["topics"]}
        self.assertEqual(len(names), 2)  # unique names
        # Each cluster's label terms must come from its own vocabulary —
        # within a cluster the core terms tie on c-TF-IDF, so assert
        # membership, not one specific word.
        db_vocab = set(" ".join(self.DB_TEXTS).split())
        oop_vocab = set(" ".join(self.OOP_TEXTS).split())
        for t in proposal["topics"]:
            terms = set(t["terms"])
            self.assertTrue(terms <= db_vocab or terms <= oop_vocab,
                            f"mixed-vocabulary label terms: {t['terms']}")

        # A manual label must override its chunk's cluster tag on apply.
        os.makedirs("labels")
        with open(os.path.join("labels", "MIX.jsonl"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"chunk_id": "c00", "topic": "hand-picked",
                                "text": self.DB_TEXTS[0]}) + "\n")

        summary = apply_proposal(proposal, data_dir=self.data_dir)
        self.assertEqual(summary["chunks"], 24)
        self.assertEqual(summary["manual"], 1)
        self.assertEqual(summary["topics"], 3)  # 2 auto + 1 manual topic

        course_dir = os.path.join(self.data_dir, "courses", "MIX")
        tagged = read_chunk_file(os.path.join(course_dir, "chunks.jsonl"))
        by_id = {c.chunk_id: c for c in tagged}
        self.assertEqual(by_id["c00"].topic_tags, ["hand-picked"])
        self.assertEqual(len(by_id["c01"].topic_tags), 1)

        _, payload = read_json_family(
            os.path.join(course_dir, "topics.json"), "topics")
        doc = json.loads(payload.decode("utf-8"))
        self.assertIn("hand-picked", doc["topics"])
        provenance = {e["chunk_id"]: e["provenance"] for e in doc["labels"]}
        self.assertEqual(provenance["c00"], "manual")
        self.assertEqual(provenance["c01"], "auto")
        self.assertEqual(len(doc["centroids"]), 3)

        # Validation against the hand label subset runs (1 label → None).
        self.assertIsNone(validate_against_labels(proposal, "MIX"))

    def test_apply_is_idempotent(self):
        proposal = discover("MIX", data_dir=self.data_dir, k=2)
        first = apply_proposal(proposal, data_dir=self.data_dir)
        proposal2 = discover("MIX", data_dir=self.data_dir, k=2)
        second = apply_proposal(proposal2, data_dir=self.data_dir)
        self.assertEqual(first["topics"], second["topics"])
        self.assertEqual(first["chunks"], second["chunks"])

    def test_unknown_course_fails_loud(self):
        with self.assertRaises(DiscoveryError) as ctx:
            discover("GHOST", data_dir=self.data_dir)
        self.assertIn("GHOST", str(ctx.exception))
        self.assertIn("MIX", str(ctx.exception))  # names the known courses


if __name__ == "__main__":
    unittest.main()
