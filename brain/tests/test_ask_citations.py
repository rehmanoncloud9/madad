import unittest

from brain.ask import validate_citations


class TestCitationValidation(unittest.TestCase):
    def test_valid_citations_pass(self):
        result = validate_citations("Normalization removes redundancy [1] [3].", 3)
        self.assertTrue(result["valid"])
        self.assertEqual(result["cited"], [1, 3])

    def test_out_of_range_citation_flagged(self):
        result = validate_citations("Answer cites nothing real [4].", 3)
        self.assertFalse(result["valid"])
        self.assertEqual(result["cited"], [4])

    def test_no_citations_only_refusal_allowed(self):
        refusal = "The retrieved material does not answer this."
        self.assertTrue(validate_citations(refusal, 2)["valid"])
        self.assertFalse(
            validate_citations("A confident uncited answer.", 2)["valid"])

    def test_duplicates_deduped_and_sorted(self):
        result = validate_citations("[2] and [1] and [2] again", 3)
        self.assertEqual(result["cited"], [1, 2])
        self.assertTrue(result["valid"])

    def test_zero_sources_anything_cited_is_invalid(self):
        self.assertFalse(validate_citations("claims [1]", 0)["valid"])


if __name__ == "__main__":
    unittest.main()
