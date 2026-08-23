import json
import os
import tempfile
import unittest
import zlib

from brain.compare import CompareError, _cosine, compare_courses


def write_topics(data_dir, course, centroids):
    path = os.path.join(data_dir, "courses", course, "topics.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = json.dumps({"topics": list(centroids),
                          "centroids": centroids,
                          "labels": []}).encode()
    header = {"format_version": 1,
              "checksum": zlib.crc32(payload) & 0xFFFFFFFF,
              "created_at": "2026-08-21T00:00:00Z"}
    with open(path, "wb") as f:
        f.write((json.dumps(header) + "\n").encode() + payload)


class TestCosine(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(_cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(_cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(_cosine([1, 0], [1, 0, 0]), 0.0)  # dim mismatch


class TestCompareCourses(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._cwd)
        write_topics("data", "DBS", {
            "normalization": [1.0, 0.0, 0.0],
            "keys": [0.9, 0.1, 0.0],
        })
        write_topics("data", "OOP", {
            "inheritance": [0.85, 0.15, 0.0],   # close to DBS/keys
            "polymorphism": [0.0, 0.0, 1.0],
        })

    def test_pairs_ranked_by_similarity(self):
        report = compare_courses("DBS", "OOP", data_dir="data")
        self.assertEqual(report["pairs"][0]["a"], "keys")
        self.assertEqual(report["pairs"][0]["b"], "inheritance")
        scores = [p["score"] for p in report["pairs"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # capped at top_n
        self.assertLessEqual(len(report["pairs"]), 10)

    def test_same_space_required(self):
        write_topics("data", "OLD", {"t": [1.0]})  # 1-dim vs 3-dim space
        with self.assertRaises(CompareError):
            compare_courses("DBS", "OLD", data_dir="data")

    def test_missing_course_fails_loud(self):
        with self.assertRaises(CompareError):
            compare_courses("DBS", "NOWHERE", data_dir="data")


if __name__ == "__main__":
    unittest.main()
