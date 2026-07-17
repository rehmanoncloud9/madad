import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from brain.sources import (
    SourceError,
    classify_source,
    fetch_source,
    is_git_url,
)


def _have_git() -> bool:
    try:
        subprocess.run(["git", "--version"], capture_output=True, timeout=15)
        return True
    except Exception:
        return False


class TestClassification(unittest.TestCase):
    def test_git_url_forms(self):
        self.assertTrue(is_git_url("https://github.com/user/repo.git"))
        self.assertTrue(is_git_url("https://github.com/user/repo"))
        self.assertTrue(is_git_url("git@github.com:user/repo.git"))
        self.assertTrue(is_git_url("ssh://git@host/repo.git"))
        self.assertFalse(is_git_url("C:/some/local/folder"))
        self.assertFalse(is_git_url("notes.zip"))

    def test_local_dir_ending_in_git_is_a_folder(self):
        with tempfile.TemporaryDirectory(suffix=".git") as d:
            self.assertFalse(is_git_url(d))
            self.assertEqual(classify_source(d), "folder")

    def test_unknown_source_fails_loud(self):
        with self.assertRaises(SourceError):
            classify_source("does-not-exist-anywhere")


class TestFetch(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_folder_passthrough_no_staging(self):
        src = os.path.join(self._tmp, "notes")
        os.makedirs(src)
        with open(os.path.join(src, "a.txt"), "w") as f:
            f.write("hi")
        resolved = fetch_source(src)
        self.assertEqual(resolved.kind, "folder")
        self.assertEqual(resolved.folder, src)
        self.assertIsNone(resolved.staging)
        resolved.cleanup()
        self.assertTrue(os.path.isdir(src))  # passthrough never deletes source

    def test_zip_is_extracted_to_staging(self):
        zip_path = os.path.join(self._tmp, "course.zip")
        with zipfile.ZipFile(zip_path, "w") as z:
            z.writestr("lec1.txt", "normalization and keys")
            z.writestr("sub/lec2.txt", "transactions and acid")
        resolved = fetch_source(zip_path)
        self.assertEqual(resolved.kind, "zip")
        self.assertTrue(os.path.exists(
            os.path.join(resolved.folder, "lec1.txt")))
        self.assertTrue(os.path.exists(
            os.path.join(resolved.folder, "sub", "lec2.txt")))
        staging = resolved.staging
        resolved.cleanup()
        self.assertFalse(os.path.isdir(staging))  # staging removed

    def test_zip_slip_is_rejected(self):
        zip_path = os.path.join(self._tmp, "evil.zip")
        # Craft an entry that would escape the extraction dir.
        with zipfile.ZipFile(zip_path, "w") as z:
            z.writestr("../escape.txt", "pwned")
        with self.assertRaises(SourceError) as ctx:
            fetch_source(zip_path)
        self.assertIn("traversal", str(ctx.exception).lower())

    @unittest.skipUnless(_have_git(), "git not available")
    def test_git_clone_from_local_repo(self):
        # A real clone, but from a local file:// repo so no network is needed.
        origin = os.path.join(self._tmp, "origin")
        os.makedirs(origin)
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                   GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
        subprocess.run(["git", "init", "-q"], cwd=origin, check=True, env=env)
        with open(os.path.join(origin, "lecture.txt"), "w") as f:
            f.write("database normalization")
        subprocess.run(["git", "add", "."], cwd=origin, check=True, env=env)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=origin,
                       check=True, env=env)

        url = "file://" + os.path.abspath(origin).replace("\\", "/")
        resolved = fetch_source(url)
        self.assertEqual(resolved.kind, "git")
        self.assertTrue(os.path.exists(
            os.path.join(resolved.folder, "lecture.txt")))
        staging = resolved.staging
        resolved.cleanup()
        self.assertFalse(os.path.isdir(staging))

    def test_git_clone_bad_url_fails_loud(self):
        if not _have_git():
            self.skipTest("git not available")
        with self.assertRaises(SourceError):
            fetch_source("https://invalid.invalid/nope/nope.git")


if __name__ == "__main__":
    unittest.main()
