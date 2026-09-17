import json
import os
import tempfile
import unittest

from brain.config import ConfigError, apply_config, load_config


class TestLoadConfig(unittest.TestCase):
    def test_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                self.assertEqual(load_config(), {})
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_valid_config_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with open(".madad.json", "w") as f:
                    json.dump({"k": 10, "mode": "keyword"}, f)
                cfg = load_config()
                self.assertEqual(cfg["k"], 10)
                self.assertEqual(cfg["mode"], "keyword")
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_corrupt_json_fails_loud(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with open(".madad.json", "w") as f:
                    f.write("{oops")
                with self.assertRaises(ConfigError):
                    load_config()
            finally:
                os.chdir(os.path.dirname(tmp))

    def test_unknown_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with open(".madad.json", "w") as f:
                    json.dump({"theme": "dark"}, f)
                with self.assertRaisesRegex(ConfigError, "unknown key"):
                    load_config()
            finally:
                os.chdir(os.path.dirname(tmp))


class _Args:
    """Mimics an argparse namespace with None-defaulted flags."""

    def __init__(self, **explicit):
        for key in ("k", "mode", "ann", "engine", "data_dir", "model"):
            setattr(self, key, None)
        for k_, v in explicit.items():
            setattr(self, k_, v)


class TestApplyConfig(unittest.TestCase):
    def test_fills_unset_flags_only(self):
        args = _Args(mode="semantic")  # user passed --mode explicitly
        apply_config(args, {"mode": "keyword", "k": 7})
        self.assertEqual(args.mode, "semantic")  # CLI wins
        self.assertEqual(args.k, 7)              # config fills the rest

    def test_no_config_no_change(self):
        args = _Args()
        apply_config(args, {})
        self.assertIsNone(args.k)


if __name__ == "__main__":
    unittest.main()
