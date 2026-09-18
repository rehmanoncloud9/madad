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
    """Snippet → full text upgrade: the Brain may read its own chunk files.

    A missing chunk file degrades to snippet-only context (the sources are
    still real Engine hits — the hard rule only forbids answering with NO
    retrieval). A corrupt file (checksum/version mismatch) fails loud.
    """
    path = os.path.join(data_dir, "courses", course, "chunks.jsonl")
    if not os.path.exists(path):
        return {}
    wanted = set(chunk_ids)
    return {c.chunk_id: c.text for c in read_chunk_file(path)
            if c.chunk_id in wanted}


def ollama_generate(prompt: str, model: str, timeout: float = 300.0) -> str:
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


def check_ollama_status(timeout: float = 0.25) -> dict:
    """Fast pre-flight check for FR-009 / S21 (AI Unavailable) graceful degradation."""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            return {"available": True, "models": models, "message": "Ollama local model active"}
    except Exception:
        return {
            "available": False,
            "models": [],
            "message": "Ask Mode isn't available on this computer yet. Search still works normally.",
        }


_CITATION_RE = None  # compiled lazily to keep import time flat


def validate_citations(answer: str, n_sources: int) -> dict:
    """Check the answer's [n] citations actually reference retrieved sources.

    Returns {"cited": [...], "valid": bool}. An answer that cites ONLY
    out-of-range indexes (or mixes citations with none valid) is flagged
    invalid — callers can refuse or warn instead of shipping a hallucinated
    reference list. An answer with no citations at all is allowed only when
    it is the exact refusal string.
    """
    import re as _re

    global _CITATION_RE
    if _CITATION_RE is None:
        _CITATION_RE = _re.compile(r"\[(\d+)\]")

    cited = sorted({int(m.group(1))
                    for m in _CITATION_RE.finditer(answer)})
    valid = all(1 <= c <= n_sources for c in cited)
    if not cited:
        refusal = "The retrieved material does not answer this."
        valid = answer.strip() == refusal
    return {"cited": cited, "valid": bool(valid)}


def ask(question: str, course: str, k: int = 5, model: str = DEFAULT_MODEL,
        data_dir: str = "data", engine_path: str = "engine/build/madad_engine.exe",
        embedder=None, history=None, min_top_score: float = 0.0,
        _search=search, _generate=ollama_generate) -> dict:
    """Returns {"answer": str, "sources": [result dicts], "citations": {...}}.

    `history` (optional) is a list of prior {"question", "answer"} turns from
    brain/session.StudySession — up to 3 are replayed so follow-up questions
    ("and how is that different from BCNF?") resolve their referents.
    `min_top_score` (answerability gate): when the best retrieval score sits
    below it, refuse BEFORE calling the LLM — the material exists but clearly
    doesn't answer the question, and a forced answer would be noise.
    Raises AskError."""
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
    if min_top_score > 0.0 and float(sources[0].get("score", 0.0)) < min_top_score:
        raise AskError(
            f"closest match scores {sources[0].get('score', 0):.3f}, below "
            f"the {min_top_score:.2f} answerability threshold — this course "
            "probably doesn't cover it (try rephrasing, or search directly)")

    texts = _full_texts(course, data_dir, [s["chunk_id"] for s in sources])
    numbered = []
    for i, s in enumerate(sources, start=1):
        body = texts.get(s["chunk_id"], s["snippet"])[:MAX_CONTEXT_CHARS]
        numbered.append(f"[{i}] {s['source_file']} ({s['page_or_slide']}):\n{body}")
    context = "\n\n".join(numbered)

    history_block = ""
    if history:
        turns = []
        for h in history[-3:]:
            q = (h.get("question") or "")[:200]
            a = (h.get("answer") or "")[:400]
            turns.append(f"Q: {q}\nA: {a}")
        history_block = ("\n\nPREVIOUS TURNS (for resolving follow-ups; do "
                         "not cite these):\n" + "\n".join(turns))

    prompt = (
        "You are a study assistant. Answer the student's question using ONLY "
        "the numbered course excerpts below. Cite the excerpts you use as [1], "
        "[2], etc. If the excerpts do not contain the answer, say exactly: "
        "\"The retrieved material does not answer this.\" Keep it under 150 "
        f"words.{history_block}\n\nEXCERPTS:\n{context}\n\nQUESTION: "
        f"{question}\n\nANSWER:")

    answer = _generate(prompt, model).strip()
    if not answer:
        raise AskError("the model returned an empty answer")
    citations = validate_citations(answer, len(sources))
    return {"answer": answer, "sources": sources, "citations": citations}
