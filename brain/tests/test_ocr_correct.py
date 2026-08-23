import unittest

from brain.ocr_correct import BKTree, correct_text, levenshtein


class TestLevenshtein(unittest.TestCase):
    def test_basic_distances(self):
        self.assertEqual(levenshtein("", ""), 0)
        self.assertEqual(levenshtein("abc", "abc"), 0)
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("abc", "axc"), 1)

    def test_cap_early_exit(self):
        # Distance is 3 but capped at 1: must return cap+1, not compute all.
        self.assertEqual(levenshtein("kitten", "sitting", cap=1), 2)
        self.assertEqual(levenshtein("abc", "abc", cap=0), 0)


class TestBKTree(unittest.TestCase):
    def test_query_finds_neighbors_within_radius(self):
        tree = BKTree()
        for w in ["normalization", "normalisation", "transaction",
                  "relation", "irrelevant"]:
            tree.add(w)
        self.assertEqual(tree.size, 5)
        hits = dict(tree.query("normalization", 2))
        # 'normalisation' is one substitution away; the rest are far.
        self.assertIn("normalization", hits)
        self.assertIn("normalisation", hits)
        self.assertNotIn("transaction", hits)

    def test_correct_returns_unique_nearest(self):
        tree = BKTree()
        for w in ["database", "databases", "datebase"]:
            tree.add(w)
        self.assertIsNone(tree.correct("zzzzzzz", 2))
        small = BKTree()
        small.add("database")
        self.assertEqual(small.correct("database", 2), "database")
        self.assertEqual(small.correct("datanase", 1), "database")

    def test_duplicate_inserts_counted_once(self):
        tree = BKTree()
        tree.add("same")
        tree.add("same")
        self.assertEqual(tree.size, 1)


class TestCorrectText(unittest.TestCase):
    def _tree(self):
        tree = BKTree()
        for w in ["normalization", "redundancy", "dependency"]:
            tree.add(w)
        return tree

    def test_misspelled_word_corrected(self):
        text, n = correct_text("The normalizaton rule uses redundncy checks.",
                               self._tree())
        self.assertIn("normalization", text)
        self.assertIn("redundancy", text)
        self.assertEqual(n, 2)

    def test_guard_rails(self):
        tree = self._tree()
        # Short tokens never corrected.
        text, n = correct_text("ab cd normlization", tree)
        self.assertIn("ab cd", text)
        self.assertEqual(n, 1)  # only the long misspelling
        # Digits untouched.
        text, n = correct_text("page 1234 and 5678 normlization", tree)
        self.assertIn("1234", text)
        self.assertEqual(n, 1)

    def test_clean_text_untouched_and_idempotent(self):
        tree = self._tree()
        original = "normalization of dependency graphs"
        once, n1 = correct_text(original, tree)
        twice, n2 = correct_text(once, tree)
        self.assertEqual(n1, 0)
        self.assertEqual(n2, 0)
        self.assertEqual(twice, original)


if __name__ == "__main__":
    unittest.main()
