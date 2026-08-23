import os
import tempfile
import unittest


class TestDoctor(unittest.TestCase):
    def test_broken_optional_import_stays_contained(self):
        """A torch/DLL-style OSError from the optional import must be
        reported, not propagated (real-world: WinError 1114 installs).
        The deep probe is the one that pays the import cost."""
        import builtins
        from unittest import mock

        import brain.doctor as doctor_mod

        real_import = builtins.__import__

        def poisoned(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise OSError("[WinError 1114] dll boom")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with mock.patch("builtins.__import__",
                                side_effect=poisoned):
                    report = doctor_mod.run_doctor(data_dir="data",
                                                   engine_path="missing",
                                                   deep=True)
                probe = [i for i in report.items
                         if i["name"] == "sentence-transformers"]
                self.assertEqual(len(probe), 1)
                self.assertFalse(probe[0]["ok"])
                self.assertFalse(probe[0]["required"])

                # The default (cheap) probe never executes the import, so
                # a poisoned module cannot break it either.
                report_fast = doctor_mod.run_doctor(
                    data_dir="data", engine_path="missing", deep=False)
                fast_probe = [i for i in report_fast.items
                              if i["name"] == "sentence-transformers"]
                self.assertEqual(len(fast_probe), 1)
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_missing_engine_reported_unhealthy(self):
        from brain.doctor import run_doctor

        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                report = run_doctor(data_dir="data",
                                    engine_path="nowhere/engine.exe")
                self.assertFalse(report.healthy)
                names = [i["name"] for i in report.items]
                self.assertIn("engine binary", names)
                self.assertIn("registry", names)  # missing registry too
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_healthy_minimal_install(self):
        import json
        import zlib
        from brain.doctor import run_doctor

        def wrap(payload: bytes) -> bytes:
            hdr = {"format_version": 1,
                   "checksum": zlib.crc32(payload) & 0xFFFFFFFF,
                   "created_at": "2026-08-21T00:00:00Z"}
            return (json.dumps(hdr) + "\n").encode() + payload

        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                # A fake engine binary + a valid one-course registry.
                os.makedirs("engine/build")
                open(os.path.join("engine", "build", "e.exe"), "wb").close()
                course_dir = os.path.join("data", "courses", "DBS")
                os.makedirs(course_dir)
                open(os.path.join(course_dir, "chunks.jsonl"), "wb").close()
                open(os.path.join(course_dir, "embeddings.bin"), "wb").close()
                registry = {"courses": {"DBS": {
                    "semester": "SP26",
                    "index_paths": {
                        "chunks": "courses/DBS/chunks.jsonl",
                        "embeddings": "courses/DBS/embeddings.bin"},
                    "chunk_count": 3,
                    "last_indexed": "2026-08-21T00:00:00Z",
                    "format_version": 1}}}
                with open(os.path.join("data", "registry.json"), "wb") as f:
                    f.write(wrap(json.dumps(registry).encode()))
                report = run_doctor(data_dir="data",
                                    engine_path="engine/build/e.exe")
                self.assertTrue(report.healthy, report.format())
                text = report.format()
                self.assertIn("[OK  ] engine binary", text)
                self.assertIn("[OK  ] course DBS", text)
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_optional_failures_keep_health(self):
        from brain.doctor import run_doctor

        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                report = run_doctor(data_dir="data", engine_path="missing")
                ollama = [i for i in report.items if i["name"].startswith("ollama")]
                self.assertTrue(ollama and not ollama[0]["ok"]
                                and not ollama[0]["required"])
                # Engine still missing -> unhealthy for the required part.
                self.assertFalse(report.healthy)
            finally:
                os.chdir(os.path.dirname(tmp))


if __name__ == "__main__":
    unittest.main()
