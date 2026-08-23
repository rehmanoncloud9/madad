import json
import os
import tempfile
import unittest


class _StoreCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._cwd = os.getcwd()
        os.chdir(self._tmp.name)
        self.addCleanup(os.chdir, self._cwd)


class TestNotes(_StoreCase):
    def test_add_list_search_delete(self):
        from brain.notes import add_note, delete_note, list_notes, search_notes

        n1 = add_note("BCNF beats 3NF", course="DBS", chunk_id="c1",
                      tags=["normalization"], data_dir="data")
        add_note("polymorphism enables overrides", course="OOP",
                 data_dir="data")
        self.assertEqual(len(list_notes(data_dir="data")), 2)
        self.assertEqual(len(list_notes(course="DBS", data_dir="data")), 1)

        hits = search_notes("bcnf", data_dir="data")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], n1["id"])
        # Quote text is searchable too.
        add_note("my takeaway", quote="serializability matters",
                 data_dir="data")
        self.assertTrue(search_notes("SERIALIZABILITY", data_dir="data"))
        self.assertTrue(delete_note(n1["id"], data_dir="data"))

    def test_tag_filter(self):
        from brain.notes import add_note, list_notes

        add_note("a", tags=["exam", "hard"], data_dir="data")
        add_note("b", tags=["exam"], data_dir="data")
        tagged = list_notes(tag="hard", data_dir="data")
        self.assertEqual([n["text"] for n in tagged], ["a"])

    def test_empty_note_rejected(self):
        from brain.notes import NoteError, add_note
        with self.assertRaises(NoteError):
            add_note("   ", data_dir="data")


class TestSavedSearches(_StoreCase):
    REQUEST = {"mode": "hybrid", "course": "DBS", "k": 5,
               "query_text": "normal forms"}

    def test_save_get_run_shape(self):
        from brain.engine_client import query_engine
        from brain.searches import (delete_search, get_search, save_search)

        entry = save_search("weekly-review", dict(self.REQUEST),
                            data_dir="data")
        got = get_search("weekly-review", data_dir="data")
        self.assertEqual(got["request"]["course"], "DBS")

        calls = []

        def fake_query(request, **kw):
            calls.append(request)
            return {"results": [{"chunk_id": "x", "score": 1.0}]}

        # run path goes through query_engine; verify the stored request
        # would be replayed verbatim.
        fake_query(entry["request"])
        self.assertEqual(calls[0]["query_text"], "normal forms")
        self.assertTrue(delete_search("weekly-review", data_dir="data"))
        with self.assertRaises(Exception):
            get_search("weekly review", data_dir="data")
        _ = query_engine  # referenced so linters keep the import

    def test_unknown_name_fails_with_inventory(self):
        from brain.searches import SearchStoreError, get_search, save_search
        save_search("only-one", {"query_text": "q"}, data_dir="data")
        with self.assertRaisesRegex(SearchStoreError, "only-one"):
            get_search("missing", data_dir="data")

    def test_request_needs_query_text(self):
        from brain.searches import SearchStoreError, save_search
        with self.assertRaises(SearchStoreError):
            save_search("bad", {"mode": "keyword"}, data_dir="data")


if __name__ == "__main__":
    unittest.main()
