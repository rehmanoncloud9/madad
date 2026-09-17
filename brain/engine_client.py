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
    responses = _run_engine([request], engine_path=engine_path,
                            data_dir=data_dir, timeout=timeout)
    response = responses[0]
    if not response.get("ok"):
        err = response.get("error", {})
        raise EngineClientError(
            f"{err.get('code', 'unknown')}: {err.get('message', 'no message')}")
    return response


def query_engine_batch(requests: list, engine_path: str = DEFAULT_ENGINE,
                       data_dir: str = "data",
                       timeout: float = 300.0) -> list:
    """Send many requests through ONE Engine process (NDJSON batch, contract
    §7 batch mode); return one parsed response dict per request, in order.

    The Engine caches the loaded course across requests, so an N-query
    evaluation pays the index load once instead of N times. Responses with
    `ok: false` are returned as-is (callers decide per request whether that
    is fatal); transport-level failures raise EngineClientError.
    """
    return _run_engine(requests, engine_path=engine_path, data_dir=data_dir,
                       timeout=timeout)


def _run_engine(requests: list, engine_path: str, data_dir: str,
                timeout: float) -> list:
    if not requests:
        return []
    # Absolute + normalized: Windows CreateProcess rejects forward-slash
    # relative paths that os.path.exists happily accepts.
    engine_path = os.path.abspath(engine_path)
    if not os.path.exists(engine_path):
        raise EngineClientError(
            f"Engine binary not found at {engine_path} — build it with "
            f"engine\\build.bat")
    payload = "".join(json.dumps(r) + "\n" for r in requests)
    try:
        proc = subprocess.run(
            [engine_path, "--data", data_dir, "--json"],
            input=payload.encode("utf-8"),
            capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise EngineClientError(f"Engine timed out after {timeout}s") from e

    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    if not stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise EngineClientError(
            f"Engine produced no output (exit {proc.returncode}); stderr: {stderr}")

    responses = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            responses.append(json.loads(line))
        except ValueError as e:
            raise EngineClientError(
                f"Engine emitted non-JSON on stdout (protocol violation): "
                f"{line[:200]!r}") from e
    if len(responses) != len(requests):
        raise EngineClientError(
            f"Engine returned {len(responses)} responses for "
            f"{len(requests)} requests (protocol violation)")
    return responses


def search(query_text: str, course: str, mode: str = "hybrid", k: int = 5,
           embedder=None, engine_path: str = DEFAULT_ENGINE,
           data_dir: str = "data", ann: str | None = None,
           fusion: dict | None = None, rerank: dict | None = None,
           ann_probes: int | None = None,
           query_vector_override=None, doc_type: str | None = None) -> dict:
    """High-level search: embed if the mode needs it, then drive the Engine.

    `rerank` (hybrid only, contract A.4) enables the Engine's feature-based
    re-ranker: {"weights": {...}, "query_topics": [...], "explain_features"}.
    `fusion` may carry {"method": "rrf", "rrf_k": 60} to fuse on ranks
    (Cormack et al., SIGIR 2009) instead of normalized-score weights.
    `ann_probes` sets the LSH multi-probe budget per table (Lv et al., VLDB
    2007); higher probes buy recall without more hash tables in memory.
    `query_vector_override` supplies a pre-computed query embedding
    (e.g. Rocchio-expanded, brain/prf.py), skipping local embedding.
    """
    request = {"mode": mode, "course": course, "k": k, "query_text": query_text}
    if mode in ("semantic", "hybrid"):
        if query_vector_override is not None:
            request["query_embedding"] = [
                float(x) for x in query_vector_override]
        else:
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
    if ann_probes:
        request["ann_probes"] = int(ann_probes)
    if doc_type:
        request["doc_type"] = doc_type
    return query_engine(request, engine_path=engine_path, data_dir=data_dir)
