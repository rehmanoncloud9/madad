import json
import os
import tempfile
import unittest

from brain.session import (SessionError, StudySession, clear_session,
                           load_session, save_session)


class TestStudySession(unittest.TestCase):
    def test_add_and_prompt_history_window(self):
        s = StudySession("DBS", max_context=2)
        for i in range(5):
            s.add(f"q{i}", f"a{i}", sources=[{"chunk_id": f"c{i}"}])
        self.assertEqual(len(s), 5)
        history = s.prompt_history()
        self.assertEqual([t["question"] for t in history], ["q3", "q4"])
        self.assertEqual(history[0]["source_ids"], ["c3"])

    def test_round_trip_through_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                s = StudySession("DBS")
                s.add("what is 3NF", "a normal form", [{"chunk_id": "x"}])
                path = save_session(s, data_dir="data", session_id="t1")
                self.assertTrue(os.path.exists(path))
                loaded = load_session("DBS", data_dir="data",
                                      session_id="t1")
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded.turns[0]["answer"], "a normal form")
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_missing_session_is_fresh_not_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                fresh = load_session("NOWHERE", data_dir="data")
                self.assertEqual(len(fresh), 0)
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_corrupt_session_fails_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                path = os.path.join("data", "personal", "sessions")
                os.makedirs(path, exist_ok=True)
                with open(os.path.join(path, "BAD_last.json"), "w") as f:
                    f.write("{not json")
                with self.assertRaises(SessionError):
                    load_session("BAD", data_dir="data")
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_clear_removes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                s = StudySession("OOP")
                save_session(s, data_dir="data")
                self.assertTrue(clear_session("OOP", data_dir="data"))
                self.assertFalse(clear_session("OOP", data_dir="data"))
            finally:
                os.chdir(os.path.dirname(tmp))


if __name__ == "__main__":
    unittest.main()
