"""Client for the Engine's JSON query protocol (interface contract §7).

The only runtime coupling between the halves: the Brain (or GUI, or the
evaluation suite) invokes the Engine as a subprocess, one JSON request on
stdin, JSON results on stdout. The Brain embeds query text here because the
Engine never embeds; the Engine searches because the Brain never searches.
"""

from __future__ import annotations

import json
import os
import subprocess


class EngineClientError(Exception):
    """Engine missing, crashed, or returned a protocol-level error."""


DEFAULT_ENGINE = os.path.join("engine", "build", "madad_engine.exe")


def query_engine(request: dict, engine_path: str = DEFAULT_ENGINE,
                 data_dir: str = "data", timeout: float = 30.0) -> dict:
    """Send one request dict to the Engine; return the parsed response.

    Raises EngineClientError on transport problems or `ok: false` responses,
    with the Engine's machine-readable error code and message preserved.
    """
    # Absolute + normalized: Windows CreateProcess rejects forward-slash
    # relative paths that os.path.exists happily accepts.
    engine_path = os.path.abspath(engine_path)
    if not os.path.exists(engine_path):
        raise EngineClientError(
            f"Engine binary not found at {engine_path} — build it with "
            f"engine\\build.bat")
    try:
        proc = subprocess.run(
            [engine_path, "--data", data_dir, "--json"],
            input=json.dumps(request).encode("utf-8"),
            capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise EngineClientError(f"Engine timed out after {timeout}s") from e

    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    if not stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise EngineClientError(
            f"Engine produced no output (exit {proc.returncode}); stderr: {stderr}")
    try:
        response = json.loads(stdout)
    except ValueError as e:
        raise EngineClientError(
            f"Engine emitted non-JSON on stdout (protocol violation): "
            f"{stdout[:200]!r}") from e

    if not response.get("ok"):
        err = response.get("error", {})
        raise EngineClientError(
            f"{err.get('code', 'unknown')}: {err.get('message', 'no message')}")
    return response


def search(query_text: str, course: str, mode: str = "hybrid", k: int = 5,
           embedder=None, engine_path: str = DEFAULT_ENGINE,
           data_dir: str = "data", ann: str | None = None,
           fusion: dict | None = None, rerank: dict | None = None) -> dict:
    """High-level search: embed if the mode needs it, then drive the Engine.

    `rerank` (hybrid only, contract A.4) enables the Engine's feature-based
    re-ranker: {"weights": {...}, "query_topics": [...], "explain_features"}.
    """
    request = {"mode": mode, "course": course, "k": k, "query_text": query_text}
    if mode in ("semantic", "hybrid"):
        if embedder is None:
            raise EngineClientError(
                f"mode {mode!r} needs an embedder (the Engine never embeds)")
        vector = embedder.embed([query_text])[0]
        request["query_embedding"] = [float(x) for x in vector]
    if ann:
        request["ann"] = ann
    if fusion:
        request["fusion"] = fusion
    if rerank:
        if mode != "hybrid":
            raise EngineClientError("rerank is only valid with mode 'hybrid'")
        request["rerank"] = rerank
    return query_engine(request, engine_path=engine_path, data_dir=data_dir)
