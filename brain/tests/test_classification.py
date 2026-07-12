import json
import os
import tempfile
import unittest
from unittest import mock

from brain.features import HashEmbedder
from brain.interface_files import Chunk, read_json_family, write_chunk_file


TOPIC_VOCAB = {
    "normalization": "normalization redundancy anomaly functional dependency "
                     "normal form decomposition bcnf relation schema",
    "transactions": "transaction commit rollback acid isolation durability "
                    "locking serializability concurrency deadlock",
    "indexing": "index btree lookup range scan clustered selectivity "
                "search key page disk access",
}


def synth_labels(course, per_topic=20):
    """Separable synthetic labeled items with topic-specific vocabulary."""
    items = []
    for topic, vocab in TOPIC_VOCAB.items():
        words = vocab.split()
        for i in range(per_topic):
            rotated = words[i % len(words):] + words[:i % len(words)]
            text = " ".join(rotated * 3) + f" example {i}"
            items.append({"chunk_id": f"{topic}{i:03d}", "course_id": course,
                          "text": text, "topic": topic,
                          "labeled_at": "2026-07-11T00:00:00Z"})
    return items


class ChdirTestCase(unittest.TestCase):
    """Labeling and training use repo-relative paths; run them in a sandbox."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self._old_cwd)


class TestLabelingSession(ChdirTestCase):
    def test_scripted_session_appends_and_resumes(self):
        from brain.labeling import label_session, read_labels, read_topics

        chunks = [Chunk(chunk_id=f"c{i}", course_id="DBS", doc_type="lecture",
                        source_file="lec.pdf", page_or_slide=f"page {i}",
                        text=("normalization content " * 12) + str(i))
                  for i in range(4)]
        write_chunk_file(os.path.join("data", "courses", "DBS", "chunks.jsonl"),
                         chunks)

        answers = iter(["1", "s", "+sql-joins", "q"])
        count = label_session("DBS", topics=["normalization"],
                              input_fn=lambda _: next(answers),
                              print_fn=lambda *_: None)
        # "1" labeled one, "s" skipped, "+sql-joins" labeled with a new topic.
        self.assertEqual(count, 2)
        labels = read_labels("DBS")
        self.assertEqual(len(labels), 2)
        self.assertEqual(labels[1]["topic"], "sql-joins")
        self.assertIn("sql-joins", read_topics("DBS"))

        # Resuming skips already-labeled chunks.
        answers = iter(["q"])
        label_session("DBS", input_fn=lambda _: next(answers),
                      print_fn=lambda *_: None)
        self.assertEqual(len(read_labels("DBS")), 2)

    def test_no_topics_fails_loud(self):
        from brain.labeling import label_session

        write_chunk_file(os.path.join("data", "courses", "X", "chunks.jsonl"),
                         [Chunk(chunk_id="c", course_id="X", doc_type="notes",
                                source_file="a.txt", page_or_slide="file",
                                text="words " * 30)])
        with self.assertRaisesRegex(ValueError, "no topics"):
            label_session("X", print_fn=lambda *_: None)


class TestTrainingPipeline(ChdirTestCase):
    def test_train_all_end_to_end(self):
        os.makedirs("labels", exist_ok=True)
        with open(os.path.join("labels", "DBS.jsonl"), "w", encoding="utf-8") as f:
            for item in synth_labels("DBS"):
                f.write(json.dumps(item) + "\n")

        from brain import classification

        with mock.patch.object(classification, "MLP_EPOCHS", 12):
            comparison = classification.train_all(["DBS"],
                                                  embedder=HashEmbedder(48))

        self.assertEqual(len(comparison["models"]), 8)  # 3×2 + MLP + baseline
        self.assertEqual(comparison["train_size"] + comparison["test_size"], 60)
        # Separable vocab: the best model must be well above chance (1/3).
        best = comparison["models"][comparison["best_model"]]
        self.assertGreater(best["accuracy"], 0.75)
        # Baseline exists and confusion matrix dimensions match the topics.
        baseline = comparison["models"]["centroid_baseline"]
        self.assertEqual(len(baseline["confusion_matrix"]), 3)
        # MLP curves recorded per epoch.
        curves = comparison["models"]["mlp_tfidf"]["curves"]
        self.assertEqual(len(curves["loss"]), 12)
        self.assertEqual(len(curves["val_accuracy"]), 12)

        # Report artifacts and model artifacts exist (per-course model dir).
        self.assertTrue(os.path.exists("reports/classifier_comparison.md"))
        self.assertTrue(os.path.exists("data/models/DBS/production.json"))
        self.assertTrue(os.path.exists("data/models/DBS/mlp_tfidf.joblib"))

        # topics.json honors the contract encoding (header + checksum).
        header, payload = read_json_family("data/courses/DBS/topics.json",
                                           "topics")
        doc = json.loads(payload.decode("utf-8"))
        self.assertEqual(doc["topics"], ["indexing", "normalization",
                                         "transactions"])
        self.assertEqual(len(doc["centroids"]["indexing"]), 48)
        self.assertTrue(all(l["provenance"] == "manual" for l in doc["labels"]))

    def test_no_labels_fails_loud(self):
        from brain.classification import ClassificationError, train_all

        with self.assertRaisesRegex(ClassificationError, "no labels"):
            train_all(["Nowhere"], embedder=HashEmbedder(8))


class TestTagging(ChdirTestCase):
    def test_tag_course_with_manual_override_and_idempotency(self):
        from brain import classification
        from brain.interface_files import read_chunk_file
        from brain.tagging import TaggingError, tag_course

        # Train a tiny model on separable synthetic labels.
        os.makedirs("labels", exist_ok=True)
        with open(os.path.join("labels", "DBS.jsonl"), "w", encoding="utf-8") as f:
            for item in synth_labels("DBS"):
                f.write(json.dumps(item) + "\n")
        embedder = HashEmbedder(48)
        with mock.patch.object(classification, "MLP_EPOCHS", 8):
            classification.train_all(["DBS"], embedder=embedder,
                                     models_dir=os.path.join("data", "models", "DBS"))

        # A course with unlabeled chunks (clear vocab) + one hand-labeled chunk
        # whose label CONTRADICTS its text — the manual label must win.
        chunks = [
            Chunk(chunk_id="u1", course_id="DBS", doc_type="lecture",
                  source_file="a.pdf", page_or_slide="page 1",
                  text=TOPIC_VOCAB["transactions"] * 2),
            Chunk(chunk_id="u2", course_id="DBS", doc_type="lecture",
                  source_file="a.pdf", page_or_slide="page 2",
                  text=TOPIC_VOCAB["indexing"] * 2),
            Chunk(chunk_id="corrected", course_id="DBS", doc_type="lecture",
                  source_file="a.pdf", page_or_slide="page 3",
                  text=TOPIC_VOCAB["indexing"] * 2),
        ]
        write_chunk_file(os.path.join("data", "courses", "DBS", "chunks.jsonl"),
                         chunks)
        with open(os.path.join("labels", "DBS.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"chunk_id": "corrected", "course_id": "DBS",
                                "text": "x", "topic": "normalization",
                                "labeled_at": "2026-07-12T00:00:00Z"}) + "\n")

        summary = tag_course("DBS", embedder=embedder)
        self.assertEqual(summary["chunks"], 3)
        self.assertEqual(summary["manual"], 1)

        tagged = {c.chunk_id: c for c in read_chunk_file(
            os.path.join("data", "courses", "DBS", "chunks.jsonl"))}
        self.assertEqual(tagged["u1"].topic_tags[0], "transactions")
        self.assertEqual(tagged["u2"].topic_tags[0], "indexing")
        # Manual correction beats the model, and survives re-tagging.
        self.assertEqual(tagged["corrected"].topic_tags, ["normalization"])
        tag_course("DBS", embedder=embedder)
        retagged = {c.chunk_id: c for c in read_chunk_file(
            os.path.join("data", "courses", "DBS", "chunks.jsonl"))}
        self.assertEqual(retagged["corrected"].topic_tags, ["normalization"])
        self.assertEqual(retagged["u1"].topic_tags, tagged["u1"].topic_tags)

    def test_missing_model_fails_loud(self):
        from brain.tagging import TaggingError, tag_course

        with self.assertRaisesRegex(TaggingError, "no trained model"):
            tag_course("Ghost", embedder=HashEmbedder(8))


if __name__ == "__main__":
    unittest.main()
