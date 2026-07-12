"""Ask Mode (P1 bonus, strictly last): a demonstration layer over the
retrieval engine — never the contribution.

Hard rules (PRD R18):
- No retrieval means NO answer. If the Engine returns nothing relevant, Ask
  Mode refuses instead of letting the LLM improvise.
- Every answer carries source citations; the sources list is printed from the
  actual retrieved chunks regardless of what the LLM says.
- Ollama is optional: if it isn't running, Ask Mode explains and exits —
  nothing else in Madad depends on it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .engine_client import EngineClientError, search
from .interface_files import read_chunk_file

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"
MAX_CONTEXT_CHARS = 1400  # per chunk, keeps prompts small-model friendly


class AskError(Exception):
    pass


def _full_texts(course: str, data_dir: str, chunk_ids: list) -> dict:
    """Snippet → full text upgrade: the Brain may read its own chunk files."""
    path = os.path.join(data_dir, "courses", course, "chunks.jsonl")
    wanted = set(chunk_ids)
    return {c.chunk_id: c.text for c in read_chunk_file(path)
            if c.chunk_id in wanted}


def _ollama_generate(prompt: str, model: str, timeout: float = 300.0) -> str:
    body = json.dumps({"model": model, "prompt": prompt,
                       "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate", data=body,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8")).get("response", "")
    except urllib.error.URLError as e:
        raise AskError(
            f"Ollama is not reachable at {OLLAMA_URL} ({e.reason}). Ask Mode is "
            f"optional — start Ollama (`ollama serve`, `ollama pull {model}`) "
            f"or just use search.") from e
    except OSError as e:  # socket timeout while the model loads/generates
        raise AskError(
            f"Ollama did not answer within {timeout:.0f}s ({e}). Large models "
            f"load slowly on first use — try again, or use a smaller model "
            f"(--model).") from e


def ask(question: str, course: str, k: int = 5, model: str = DEFAULT_MODEL,
        data_dir: str = "data", engine_path: str = "engine/build/madad_engine.exe",
        embedder=None, _search=search, _generate=_ollama_generate) -> dict:
    """Returns {"answer": str, "sources": [result dicts]}. Raises AskError."""
    try:
        response = _search(question, course, mode="hybrid", k=k,
                           embedder=embedder, engine_path=engine_path,
                           data_dir=data_dir)
    except EngineClientError as e:
        raise AskError(f"retrieval failed: {e}") from e

    sources = response.get("results", [])
    if not sources:
        # The hard rule: no retrieved material, no answer — ever.
        raise AskError(
            "no relevant material found in this course — refusing to answer "
            "without sources (try rephrasing, or search directly)")

    texts = _full_texts(course, data_dir, [s["chunk_id"] for s in sources])
    numbered = []
    for i, s in enumerate(sources, start=1):
        body = texts.get(s["chunk_id"], s["snippet"])[:MAX_CONTEXT_CHARS]
        numbered.append(f"[{i}] {s['source_file']} ({s['page_or_slide']}):\n{body}")
    context = "\n\n".join(numbered)

    prompt = (
        "You are a study assistant. Answer the student's question using ONLY "
        "the numbered course excerpts below. Cite the excerpts you use as [1], "
        "[2], etc. If the excerpts do not contain the answer, say exactly: "
        "\"The retrieved material does not answer this.\" Keep it under 150 "
        f"words.\n\nEXCERPTS:\n{context}\n\nQUESTION: {question}\n\nANSWER:")

    answer = _generate(prompt, model).strip()
    if not answer:
        raise AskError("the model returned an empty answer")
    return {"answer": answer, "sources": sources}
