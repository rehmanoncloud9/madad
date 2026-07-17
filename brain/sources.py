"""Universal import (DESIGN_V2 F17a): resolve where a student's files live —
a local folder, a USB drive (also a folder), a `.zip`, or a Git repository —
into a plain local folder, after which the existing idempotent ingestion runs
unchanged. Everything ends up offline after import.

The adapter is a single function, `fetch_source`, returning a `ResolvedSource`
the caller ingests and then releases (temporary staging is cleaned up). Cloud
adapters (Google Drive / OneDrive) are the one sanctioned online moment and
are a Phase-3 addition; they would slot in here as more branches, each
downloading to staging so everything downstream stays offline.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass


def _rmtree_robust(path: str) -> None:
    """rmtree that survives read-only files — git marks pack objects read-only
    on Windows, so a plain rmtree leaves the staging dir behind."""
    def on_error(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass
    shutil.rmtree(path, onerror=on_error)

# scp-style (git@host:path) and URL-scheme git remotes (incl. file:// for
# local repos), plus any path ending in .git.
_GIT_URL_RE = re.compile(
    r"^(https?|git|ssh|file)://.*|^git@[^:]+:.+|.*\.git/?$", re.IGNORECASE)


class SourceError(Exception):
    pass


@dataclass
class ResolvedSource:
    folder: str          # a real local directory to ingest
    kind: str            # folder | zip | git
    staging: str | None  # temp dir to remove when done (None = ingest in place)

    def cleanup(self) -> None:
        if self.staging and os.path.isdir(self.staging):
            _rmtree_robust(self.staging)


def is_git_url(source: str) -> bool:
    # A local directory that merely ends in ".git" is still a folder, not a
    # remote — check the filesystem first.
    if os.path.isdir(source):
        return False
    return bool(_GIT_URL_RE.match(source.strip()))


def classify_source(source: str) -> str:
    """folder | zip | git — how `source` will be fetched (no side effects)."""
    if os.path.isdir(source):
        return "folder"
    if is_git_url(source):
        return "git"
    if os.path.isfile(source) and zipfile.is_zipfile(source):
        return "zip"
    raise SourceError(
        f"don't know how to import {source!r} — expected a folder, a .zip "
        f"file, or a git URL")


def _fetch_zip(source: str, staging: str) -> str:
    with zipfile.ZipFile(source) as z:
        # Guard against path traversal (zip slip): every member must stay
        # inside the staging directory.
        root = os.path.realpath(staging)
        for name in z.namelist():
            dest = os.path.realpath(os.path.join(staging, name))
            if dest != root and not dest.startswith(root + os.sep):
                raise SourceError(
                    f"{source}: refusing unsafe zip entry {name!r} "
                    f"(path traversal)")
        z.extractall(staging)
    return staging


def _fetch_git(source: str, staging: str, timeout: float = 300.0) -> str:
    dest = os.path.join(staging, "repo")
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", source, dest],
            capture_output=True, timeout=timeout)
    except FileNotFoundError as e:
        raise SourceError("git is not installed or not on PATH — install Git "
                          "to import from a repository") from e
    except subprocess.TimeoutExpired as e:
        raise SourceError(f"git clone timed out after {timeout}s") from e
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise SourceError(f"git clone failed: {detail or 'unknown error'}")
    return dest


def fetch_source(source: str, staging_root: str | None = None) -> ResolvedSource:
    """Resolve `source` to a local folder ready for ingestion.

    A folder is ingested in place (no staging). A zip is extracted, and a git
    URL is shallow-cloned, into a fresh temp directory the caller must release
    via `.cleanup()`.
    """
    kind = classify_source(source)
    if kind == "folder":
        return ResolvedSource(folder=source, kind="folder", staging=None)

    staging = tempfile.mkdtemp(prefix="madad_import_", dir=staging_root)
    try:
        if kind == "zip":
            folder = _fetch_zip(source, staging)
        else:  # git
            folder = _fetch_git(source, staging)
    except Exception:
        _rmtree_robust(staging)
        raise
    return ResolvedSource(folder=folder, kind=kind, staging=staging)
