"""AI Tutor (DESIGN_V2 F8): the demonstration layer's second act, over the
same retrieval-first foundation as Ask Mode (brain/ask.py) — now
intent-aware, graph-augmented, and mastery-anchored, with a from-scratch
extractive floor so it works with zero LLM installed.

Three layers, per the design:

  1. Intent router      keyword rules for unambiguous phrasing (compare,
                         eli5, summarize, example) + a small LogReg on
                         TF-IDF question templates for the fuzzier
                         define/explain boundary (another from-scratch-
                         trained classifier, joblib-persisted like the topic
                         taggers); a plain keyword default when no model is
                         trained yet — classify_intent always returns
                         something, cold start included.
  2. Intent-shaped       compare(A,B) runs two retrievals and interleaves;
     retrieval           explain(X) pulls X's tagged chunks PLUS 1-hop
                         prerequisite chunks from the F5 graph (multi-hop
                         RAG); eli5 re-sorts the candidate pool by Flesch
                         readability (F9); define tries F9's definition-
                         mining regexes on the pool before falling back to
                         summarization.
  3. Generation, hard    local LLM (Ollama, reusing ask.py's HTTP client)
     floor               when reachable — but a from-scratch extractive
                         answer is ALWAYS computed first as the floor:
                         TextRank (sentence-similarity graph + the same
                         power-iteration PageRank pattern as the Engine's
                         F6 ConceptGraph::pagerank, reimplemented here since
                         this is an ephemeral per-query sentence graph, not
                         the persisted concept graph the Engine owns). No
                         LLM reachable -> the floor IS the answer. No
                         retrieval at all -> refuse, same hard rule as
                         Ask Mode v1 (PRD R18): no sources, no answer.

Anchored explanations (the flagship behavior): explaining X looks up X's
F5 prerequisites, keeps the ones with F6 mastery > MASTERY_ANCHOR_THRESHOLD
as "anchors", and both prompts the LLM to build on them by name AND (in the
extractive floor) prepends a "Builds on: ... (mastered)" line plus any chunk
tagged with BOTH X and an anchor topic as contrast material. Graph +
mastery + retrieval in one answer — three v2 systems, one visible behavior.

No interface-contract change: F8 is pure Brain-side orchestration over the
existing query protocol (hybrid search) and the existing graph `prereqs`
op (F5) — nothing new is asked of the Engine.

Deliberately deferred (disclosed, not silently dropped): DESIGN_V2's
"code-aware tutoring" subset needs code-block detection at chunking time
(a new chunk field, touching ingestion) and a curated per-algorithm
complexity knowledge file — real scope beyond this module, tracked in
docs/TASKS.md rather than half-built here. Voice/TTS is explicitly Phase 3
in the design itself.
"""

from __future__ import annotations

import math
import os
import re

import numpy as np

from .ask import AskError, DEFAULT_MODEL, MAX_CONTEXT_CHARS, ollama_generate
from .engine_client import DEFAULT_ENGINE, EngineClientError, query_engine, search
from .flashcards import extract_definitions, flesch_reading_ease
from .interface_files import read_chunk_file, read_registry
from .scheduler import compute_topic_state

INTENTS = ("define", "explain", "compare", "example", "eli5", "summarize")
MASTERY_ANCHOR_THRESHOLD = 0.7
TEXTRANK_DAMPING = 0.85
TEXTRANK_ITERATIONS = 40
MIN_SENTENCE_CHARS = 20
MAX_SENTENCE_POOL = 60
NEAR_DUPLICATE_JACCARD = 0.7
DEFAULT_POOL_K = 8
PREREQ_CHUNK_K = 2
MAX_PREREQS_RETRIEVED = 3


class TutorError(Exception):
    pass


def _load_course_chunks(course: str, data_dir: str) -> list:
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        known = ", ".join(sorted(registry)) or "none"
        raise TutorError(f"course '{course}' not in registry (known: {known})")
    path = os.path.join(data_dir, registry[course]["index_paths"]["chunks"])
    return read_chunk_file(path)


# ---------------------------------------------------------------------------
# 1. Intent router
# ---------------------------------------------------------------------------

_STRONG_RULES = (
    (re.compile(r"\bdifference between\b|\bvs\.?\b|\bversus\b|\bcompare\b", re.I), "compare"),
    (re.compile(r"\beli5\b|like i'?m 5|like i am 5|in simple terms|"
               r"simplify|in plain (english|terms)", re.I), "eli5"),
    (re.compile(r"\bsummar(y|ize|ise)\b|\btl;?dr\b|\boverview of\b", re.I), "summarize"),
    (re.compile(r"\bexample\b|\binstance\b|for instance|show me (an|a)\b", re.I), "example"),
)

_DEFINE_FALLBACK = re.compile(r"^\s*(what is|what are|what's|define|what does)\b", re.I)


def classify_intent(question: str, intent_model=None) -> str:
    """Rules catch unambiguous phrasing first (compare/eli5/summarize/example
    all have near-deterministic lexical markers a tiny synthetic training set
    can't beat). Everything else is the genuinely fuzzy define/explain
    boundary: a trained LogReg decides if a model is available, else a plain
    keyword default. Always returns something — cold start (no trained
    model) is a valid, permanent state, not an error."""
    for pattern, intent in _STRONG_RULES:
        if pattern.search(question):
            return intent
    if intent_model is not None:
        return intent_model.predict([question])[0]
    return "define" if _DEFINE_FALLBACK.match(question) else "explain"


_TEMPLATE_TOPICS = (
    "normalization", "inheritance", "recursion", "polymorphism", "indexing",
    "concurrency", "encapsulation", "sorting", "hashing", "transactions",
    "the ER model", "garbage collection", "binary search", "exceptions",
    "gradient descent", "SQL joins", "the heap", "linked lists",
)

_TEMPLATES = {
    "define": ["What is {t}?", "Define {t}.", "What does {t} mean?",
              "What's the definition of {t}?", "Give a definition of {t}."],
    "explain": ["Explain {t}.", "How does {t} work?", "Why does {t} happen?",
               "Walk me through {t}.", "Can you explain how {t} works?",
               "I don't understand {t}, help."],
    "compare": ["What is the difference between {t} and recursion?",
               "Compare {t} and hashing.", "{t} vs sorting",
               "How is {t} different from indexing?"],
    "example": ["Give an example of {t}.", "Show me an example of {t}.",
               "Can you give an instance of {t}?", "What's an example use of {t}?"],
    "eli5": ["Explain {t} like I'm 5.", "ELI5 {t}", "Simplify {t} for a beginner.",
            "Explain {t} in plain English."],
    "summarize": ["Summarize {t}.", "Give me a summary of {t}.",
                 "TL;DR on {t}?", "Overview of {t}?"],
}


def _authored_dataset() -> tuple:
    """Agent-authored question-template dataset for the intent router — same
    disclosure precedent as F5's CURRICULUM_RANK and the original topic
    labels: synthetic-but-realistic phrasing, not real student questions.
    Every template is paired with every topic so intent classes share the
    same topic vocabulary and the classifier has to learn phrasing, not
    which topic word implies which intent."""
    texts, y = [], []
    for intent, templates in _TEMPLATES.items():
        for template in templates:
            for topic in _TEMPLATE_TOPICS:
                texts.append(template.format(t=topic))
                y.append(intent)
    return texts, y


def train_intent_router(models_dir: str = os.path.join("data", "models")) -> dict:
    """TF-IDF + LogisticRegression pipeline over the authored template set;
    held-out metrics via the same stratified split + from-scratch metrics
    every other classifier in this project uses. Persisted with joblib, same
    convention as the topic taggers (brain/tagging.py)."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from . import metrics
    from .classification import train_test_split_indices

    texts, y = _authored_dataset()
    train_idx, test_idx = train_test_split_indices(len(y), y)
    X_train = [texts[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("logreg", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = list(pipeline.predict(X_test))

    report = {
        "accuracy": metrics.accuracy(y_test, y_pred),
        "macro_f1": metrics.macro_f1(y_test, y_pred, list(INTENTS)),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(models_dir, "intent_router.joblib"))
    return report


def load_intent_router(models_dir: str = os.path.join("data", "models")):
    """None if never trained — classify_intent degrades to rules + keyword
    default, never an error."""
    path = os.path.join(models_dir, "intent_router.joblib")
    if not os.path.exists(path):
        return None
    import joblib
    return joblib.load(path)


# ---------------------------------------------------------------------------
# 2. Lightweight lexical topic matching (not NER — a controlled vocabulary
#    of course topic slugs, matched by word-fragment overlap)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def _words(text: str) -> set:
    return set(_WORD_RE.findall(text.lower()))


def _topic_words(topic: str) -> set:
    return set(re.split(r"[-_]+", topic.lower()))


def match_topics(question: str, topics: list) -> list:
    """Topics ranked by the fraction of their slug's words present in the
    question (ties broken toward the more specific/longer slug). Course
    topic slugs are a small controlled vocabulary — word-fragment overlap
    finds "explain normalization" or "access control" without a full NER
    pass; it will not catch every paraphrase, and that is a named
    limitation, not a hidden one."""
    q_words = _words(question)
    scored = []
    for topic in topics:
        t_words = _topic_words(topic)
        if not t_words:
            continue
        hits = len(t_words & q_words)
        if hits:
            scored.append((hits / len(t_words), len(topic), topic))
    scored.sort(key=lambda row: (-row[0], -row[1]))
    return [topic for _, _, topic in scored]


# ---------------------------------------------------------------------------
# 3. F5 graph + F6 mastery lookups (small local copy of scheduler.py's
#    _graph_query pattern — same disclosed per-module-copy precedent as
#    flashcards.py/prerequisites.py's _load_course_chunks)
# ---------------------------------------------------------------------------

def _graph_query(course: str, op: str | None = None, from_topic: str | None = None,
                 engine_path: str = DEFAULT_ENGINE, data_dir: str = "data") -> dict:
    request = {"mode": "graph", "course": course, "k": 1, "query_text": ""}
    if op:
        request["op"] = op
    if from_topic:
        request["from"] = from_topic
    try:
        return query_engine(request, engine_path=engine_path, data_dir=data_dir)
    except EngineClientError as e:
        raise TutorError(f"engine graph query failed: {e}") from e


def prerequisites_of(course: str, topic: str, engine_path: str = DEFAULT_ENGINE,
                     data_dir: str = "data") -> list:
    response = _graph_query(course, op="prereqs", from_topic=topic,
                            engine_path=engine_path, data_dir=data_dir)
    return response.get("prerequisites", [])


def anchors_from_state(prereqs: list, state: dict) -> list:
    """Pure: prerequisite topics whose F6 mastery already clears the
    anchoring threshold. Separated from anchor_concepts() so the actual
    selection logic is hand-testable without an Engine or a review log —
    the same split scheduler.py uses between propagate_weakness (pure) and
    fetch_graph (Engine I/O)."""
    return [p for p in prereqs
           if state.get(p, {}).get("mastery", 0.0) > MASTERY_ANCHOR_THRESHOLD]


def anchor_concepts(course: str, topic: str, data_dir: str = "data",
                    engine_path: str = DEFAULT_ENGINE,
                    _prereqs=prerequisites_of, _mastery=compute_topic_state) -> list:
    """F5 prerequisites of `topic` whose F6 mastery already clears
    MASTERY_ANCHOR_THRESHOLD — concepts safe to build the explanation on. A
    topic with no review history yet simply yields no anchors (compute_
    topic_state returns {} for it) — no special-case branch needed, same
    cold-start-falls-out-of-the-formula philosophy F6 already established."""
    prereqs = _prereqs(course, topic, engine_path=engine_path, data_dir=data_dir)
    if not prereqs:
        return []
    state = _mastery(course, data_dir=data_dir)
    return anchors_from_state(prereqs, state)


# ---------------------------------------------------------------------------
# 4. Intent-shaped retrieval
# ---------------------------------------------------------------------------

_EXAMPLE_MARKER = re.compile(r"\bfor example\b|\be\.g\.|\bsuch as\b|\bfor instance\b", re.I)


def _topic_chunk_map(chunks: list) -> dict:
    by_topic: dict = {}
    for c in chunks:
        for t in c.topic_tags:
            by_topic.setdefault(t, []).append(c)
    return by_topic


def _retrieve_pool(query_text: str, course: str, topic: str | None, by_topic: dict,
                   by_id: dict, k: int, embedder, engine_path: str, data_dir: str,
                   _search) -> list:
    """Hybrid-search for `query_text`, then prefer chunks tagged with `topic`
    (relevance from the Engine's ranking, on-topic from the tag) — and
    backfill from raw tag membership if the ranked results don't have enough
    of them, so a real topic never comes back empty just because the
    phrasing didn't overlap the top-k lexically/semantically."""
    try:
        response = _search(query_text, course, mode="hybrid", k=max(k, 15),
                           embedder=embedder, engine_path=engine_path,
                           data_dir=data_dir)
        ranked_ids = [r["chunk_id"] for r in response.get("results", [])]
    except EngineClientError:
        ranked_ids = []

    if topic is None:
        return [by_id[cid] for cid in ranked_ids if cid in by_id][:k]

    tagged_ids = {c.chunk_id for c in by_topic.get(topic, [])}
    pool = [by_id[cid] for cid in ranked_ids if cid in tagged_ids][:k]
    if len(pool) < min(k, len(tagged_ids)):
        seen = {c.chunk_id for c in pool}
        for c in by_topic.get(topic, []):
            if c.chunk_id not in seen:
                pool.append(c)
                seen.add(c.chunk_id)
            if len(pool) >= k:
                break
    return pool


def _build_plan(question: str, intent: str, course: str, chunks: list, topics: list,
                embedder, k: int, engine_path: str, data_dir: str, _search,
                _prereqs=prerequisites_of, _mastery=compute_topic_state) -> dict:
    by_topic = _topic_chunk_map(chunks)
    by_id = {c.chunk_id: c for c in chunks}
    matches = match_topics(question, topics)
    topic = matches[0] if matches else None

    pool_k = {"summarize": 12, "eli5": 10}.get(intent, k)
    pool = _retrieve_pool(question, course, topic, by_topic, by_id, pool_k,
                          embedder, engine_path, data_dir, _search)

    anchors: list = []
    prereq_pool: list = []
    contrast_chunks: list = []
    if intent in ("explain", "summarize") and topic is not None:
        try:
            prereqs = _prereqs(course, topic, engine_path=engine_path, data_dir=data_dir)
        except TutorError:
            prereqs = []
        for p in prereqs[:MAX_PREREQS_RETRIEVED]:
            prereq_pool.extend(_retrieve_pool(p, course, p, by_topic, by_id,
                                              PREREQ_CHUNK_K, embedder,
                                              engine_path, data_dir, _search))
        if intent == "explain" and prereqs:
            state = _mastery(course, data_dir=data_dir)
            anchors = anchors_from_state(prereqs, state)
            for anchor in anchors:
                bridge = [c for c in by_topic.get(topic, []) if anchor in c.topic_tags]
                if bridge:
                    contrast_chunks.append(bridge[0])

    if intent == "eli5":
        pool = sorted(pool, key=lambda c: -flesch_reading_ease(c.text))

    if intent == "example":
        pool = sorted(pool, key=lambda c: 0 if _EXAMPLE_MARKER.search(c.text) else 1)

    return {"topic": topic, "pool": pool, "prereq_pool": prereq_pool,
           "anchors": anchors, "contrast_chunks": contrast_chunks}


_COMPARE_SPLIT = (
    re.compile(r"difference between\s+(.+?)\s+and\s+(.+?)[\?\.]?\s*$", re.I),
    re.compile(r"compare\s+(.+?)\s+(?:and|with|to)\s+(.+?)[\?\.]?\s*$", re.I),
    re.compile(r"^(.+?)\s+(?:vs\.?|versus)\s+(.+?)[\?\.]?\s*$", re.I),
)


def parse_compare(question: str) -> tuple:
    for pattern in _COMPARE_SPLIT:
        m = pattern.search(question)
        if m:
            return m.group(1).strip(), m.group(2).strip()
    return None, None


def _build_compare_plan(question: str, course: str, chunks: list, topics: list,
                        embedder, k: int, engine_path: str, data_dir: str,
                        _search) -> dict:
    by_topic = _topic_chunk_map(chunks)
    by_id = {c.chunk_id: c for c in chunks}
    phrase_a, phrase_b = parse_compare(question)
    if phrase_a is None:
        matches = match_topics(question, topics)
        phrase_a = matches[0] if len(matches) > 0 else None
        phrase_b = matches[1] if len(matches) > 1 else None

    topic_a = (match_topics(phrase_a, topics) or [None])[0] if phrase_a else None
    topic_b = (match_topics(phrase_b, topics) or [None])[0] if phrase_b else None

    pool_a = (_retrieve_pool(phrase_a, course, topic_a, by_topic, by_id, 6, embedder,
                             engine_path, data_dir, _search) if phrase_a else [])
    pool_b = (_retrieve_pool(phrase_b, course, topic_b, by_topic, by_id, 6, embedder,
                             engine_path, data_dir, _search) if phrase_b else [])

    return {"a": {"label": topic_a or phrase_a or "A", "pool": pool_a},
           "b": {"label": topic_b or phrase_b or "B", "pool": pool_b}}


# ---------------------------------------------------------------------------
# 5. Extractive floor: TextRank (sentence-similarity graph + power-iteration
#    PageRank) — the same algorithmic pattern as the Engine's F6
#    ConceptGraph::pagerank, reimplemented here because this graph is a
#    fresh per-query sentence graph, not the persisted concept graph the
#    Engine owns (nothing to gain by round-tripping ephemeral text through a
#    subprocess call). Classic/lexical TextRank (Mihalcea & Tarau 2004), not
#    embedding similarity: it is the algorithmic FLOOR, so it must not need
#    the embedder any more than retrieval already does.
# ---------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RUN = re.compile(r"\s+")
MAX_SENTENCE_CHARS = 400
_STOPWORDS = frozenset("""
    a an the this that these those is are was were be been being
    of in on at to for from with by as and or but if then so than
    it its their his her your our my we you they he she i
    not no nor do does did doing can could will would shall should
    may might must have has had having also into onto over under
    about above below between among each every both either neither
    """.split())


class Sentence:
    __slots__ = ("text", "words", "chunk_index", "order")

    def __init__(self, text, words, chunk_index, order):
        self.text = text
        self.words = words
        self.chunk_index = chunk_index
        self.order = order


def _split_sentences(text: str, chunk_index: int, order_offset: int) -> list:
    """Real PDF-extracted text wraps lines by layout, not grammar (found on
    real DBS material: "...contains two courses, Computer and Math and
    two\\nhobbies, Dancing..." -- a mid-clause line break, not a sentence
    boundary). Collapsing all whitespace runs to a single space before
    splitting joins wrapped lines back into whole sentences and splits only
    on real sentence-ending punctuation. A long unpunctuated run (a raw
    table dumped into slide text, also seen on real material) is dropped by
    MAX_SENTENCE_CHARS rather than surfacing as a wall-of-text "sentence"."""
    normalized = _WHITESPACE_RUN.sub(" ", text).strip()
    out = []
    for i, raw in enumerate(_SENT_SPLIT.split(normalized)):
        s = raw.strip()
        if len(s) < MIN_SENTENCE_CHARS or len(s) > MAX_SENTENCE_CHARS:
            continue
        words = {w for w in _WORD_RE.findall(s.lower()) if w not in _STOPWORDS}
        if words:
            out.append(Sentence(s, words, chunk_index, order_offset + i))
    return out


def pagerank_power_iteration(weights: np.ndarray, damping: float = TEXTRANK_DAMPING,
                             iterations: int = TEXTRANK_ITERATIONS) -> np.ndarray:
    """Same dangling-mass-redistribution power iteration as the Engine's
    ConceptGraph::pagerank (engine/src/graph/concept_graph.cpp) — hand-ported
    to numpy, not shared code (different language, different graph: this one
    is symmetric sentence-similarity, rebuilt fresh per question)."""
    n = weights.shape[0]
    if n == 0:
        return np.zeros(0)
    out_weight = weights.sum(axis=1)
    safe_out = np.where(out_weight > 0, out_weight, 1.0)
    rank = np.full(n, 1.0 / n)
    for _ in range(iterations):
        dangling_mass = rank[out_weight <= 0].sum()
        base = (1.0 - damping) / n + damping * dangling_mass / n
        share = np.where(out_weight > 0, rank / safe_out, 0.0)
        rank = base + damping * (weights.T @ share)
    return rank


def _jaccard(a: set, b: set) -> float:
    """Word-set overlap normalized by union size. Used only for near-duplicate
    suppression when selecting TextRank sentences (see textrank_sentences)."""
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def sentence_similarity(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap == 0:
        return 0.0
    denom = math.log(len(a) + 1) + math.log(len(b) + 1)
    return overlap / denom if denom > 0 else 0.0


def textrank_sentences(chunks: list, n_sentences: int = 4, reorder: bool = True) -> list:
    """Top `n_sentences` from `chunks`' text, ranked by TextRank and
    reordered back to source order for readability (rank to select,
    position to present — standard TextRank summarization practice)."""
    sentences: list = []
    for idx, chunk in enumerate(chunks):
        sentences.extend(_split_sentences(chunk.text, idx, len(sentences)))
        if len(sentences) >= MAX_SENTENCE_POOL:
            break
    sentences = sentences[:MAX_SENTENCE_POOL]
    if not sentences:
        return []
    if len(sentences) == 1:
        return [sentences[0]]

    n = len(sentences)
    weights = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            sim = sentence_similarity(sentences[i].words, sentences[j].words)
            weights[i, j] = sim
            weights[j, i] = sim

    scores = pagerank_power_iteration(weights)
    # Real-corpus findings, both about the same failure mode -- one physical
    # sentence eating two slots in the top-N budget:
    #   * OOP decks repeat a recap/agenda line verbatim across two slides, so
    #     it becomes two Sentence objects that are each other's best match and
    #     TextRank scores it as "central" for being similar to itself.
    #   * DBS/JDBC decks paraphrase near-identically ("Your first activity
    #     will be creating the 'Hello World'..." vs. "Your first task will
    #     be creating..."), which exact-text dedup misses but a reader sees
    #     as the same sentence twice.
    # A Jaccard near-duplicate check over word sets subsumes both: skip a
    # candidate whose word overlap with an already-selected sentence is high.
    selected_words: list = []
    ranked_idx = []
    for i in sorted(range(n), key=lambda i: -scores[i]):
        cand = sentences[i].words
        if any(_jaccard(cand, prev) >= NEAR_DUPLICATE_JACCARD
               for prev in selected_words):
            continue
        selected_words.append(cand)
        ranked_idx.append(i)
        if len(ranked_idx) >= n_sentences:
            break
    if reorder:
        ranked_idx.sort(key=lambda i: (sentences[i].chunk_index, sentences[i].order))
    return [sentences[i] for i in ranked_idx]


# ---------------------------------------------------------------------------
# 6. Answer assembly
# ---------------------------------------------------------------------------

def _source_record(chunk) -> dict:
    return {"chunk_id": chunk.chunk_id, "source_file": chunk.source_file,
           "page_or_slide": chunk.page_or_slide}


def _numbered_sources(chunks: list) -> tuple:
    numbers, sources = {}, []
    for c in chunks:
        if c.chunk_id in numbers:
            continue
        numbers[c.chunk_id] = len(sources) + 1
        sources.append(_source_record(c))
    return numbers, sources


def _cite(sentence: Sentence, chunk_at_index: dict, numbers: dict) -> str:
    chunk = chunk_at_index[sentence.chunk_index]
    n = numbers.get(chunk.chunk_id)
    return f"{sentence.text} [{n}]" if n else sentence.text


def _find_definition(pool: list, topic: str):
    """Scan pool chunks for an F9-mined definition whose term overlaps the
    topic's own slug words — reuses flashcards.extract_definitions rather
    than a fresh regex pass."""
    topic_words = _topic_words(topic)
    for chunk in pool:
        for term, definition in extract_definitions(chunk.text):
            if _words(term) & topic_words:
                return term, definition, chunk
    return None


def _assemble_single_extractive(intent: str, plan: dict) -> tuple:
    pool = plan["pool"]
    all_chunks = pool + plan.get("prereq_pool", []) + plan.get("contrast_chunks", [])
    numbers, sources = _numbered_sources(all_chunks)
    chunk_at_index = dict(enumerate(pool))

    lines = []
    if plan.get("anchors"):
        anchor_list = ", ".join(f"{a} (mastered)" for a in plan["anchors"])
        lines.append(f"Builds on: {anchor_list}")

    if intent == "define" and plan["topic"]:
        found = _find_definition(pool, plan["topic"])
        if found:
            term, definition, chunk = found
            n = numbers.get(chunk.chunk_id)
            # "Term: definition", not "Term is {definition}" -- F9's mining
            # regex strips the leading article from `definition` for its
            # own flashcard-answer use ("a"/"an"/"the" consumed but not
            # captured), so re-inserting "is" would misread as "X is
            # technique..." for roughly half the patterns and not the other
            # half. A colon sidesteps needing to guess a/an correctly.
            lines.append(f"{term}: {definition}." + (f" [{n}]" if n else ""))
            return "\n".join(lines), sources

    n_sentences = {"summarize": 6, "explain": 5}.get(intent, 4)
    picked = textrank_sentences(pool, n_sentences=n_sentences)
    body = " ".join(_cite(s, chunk_at_index, numbers) for s in picked)
    if not body:
        body = ("relevant material was retrieved, but no summarizable "
                "sentences were found — see sources below")
    lines.append(body)

    if intent == "explain" and plan.get("prereq_pool"):
        prereq_chunk_at_index = dict(enumerate(plan["prereq_pool"]))
        prereq_sentences = textrank_sentences(plan["prereq_pool"], n_sentences=2)
        if prereq_sentences:
            prereq_body = " ".join(_cite(s, prereq_chunk_at_index, numbers)
                                   for s in prereq_sentences)
            lines.append(f"Related prerequisite material: {prereq_body}")

    return "\n\n".join(lines), sources


def _assemble_compare_extractive(plan: dict) -> tuple:
    all_chunks = plan["a"]["pool"] + plan["b"]["pool"]
    numbers, sources = _numbered_sources(all_chunks)

    sections = []
    for side in ("a", "b"):
        pool = plan[side]["pool"]
        label = plan[side]["label"]
        chunk_at_index = dict(enumerate(pool))
        picked = textrank_sentences(pool, n_sentences=3)
        body = " ".join(_cite(s, chunk_at_index, numbers) for s in picked)
        if not body:
            body = "no summarizable material found for this concept"
        sections.append(f"{label}: {body}")

    return "\n\n".join(sections), sources


_INTENT_INSTRUCTION = {
    "define": "Give a precise, one-paragraph definition.",
    "explain": "Explain clearly and step by step.",
    "example": "Give a concrete worked example.",
    "eli5": "Explain as simply as possible, as if to a beginner, avoiding jargon.",
    "summarize": "Summarize the key points concisely.",
}


def _prompt_for_single(question: str, intent: str, plan: dict) -> str:
    numbered = []
    for i, chunk in enumerate(plan["pool"] + plan.get("prereq_pool", []), start=1):
        body = chunk.text[:MAX_CONTEXT_CHARS]
        numbered.append(f"[{i}] {chunk.source_file} ({chunk.page_or_slide}):\n{body}")
    context = "\n\n".join(numbered)

    instruction = _INTENT_INSTRUCTION.get(intent, "Answer clearly.")
    anchor_line = ""
    if plan.get("anchors"):
        anchor_list = ", ".join(plan["anchors"])
        anchor_line = (f"\nThe student has already mastered: {anchor_list}. Build "
                       f"the explanation on what they already know where relevant.")

    return (
        "You are a study tutor. Answer the student's question using ONLY the "
        "numbered course excerpts below. Cite excerpts as [1], [2], etc. If "
        "the excerpts do not contain the answer, say exactly: \"The retrieved "
        f"material does not answer this.\" {instruction}{anchor_line} Keep it "
        f"under 200 words.\n\nEXCERPTS:\n{context}\n\nQUESTION: {question}\n\n"
        "ANSWER:")


def _prompt_for_compare(question: str, plan: dict) -> str:
    numbered, i = [], 1
    for side in ("a", "b"):
        for chunk in plan[side]["pool"]:
            body = chunk.text[:MAX_CONTEXT_CHARS]
            numbered.append(f"[{i}] ({plan[side]['label']}) {chunk.source_file} "
                            f"({chunk.page_or_slide}):\n{body}")
            i += 1
    context = "\n\n".join(numbered)
    return (
        "You are a study tutor. Using ONLY the numbered course excerpts "
        "below, compare and contrast the two concepts the student asked "
        "about. Cite excerpts as [1], [2], etc. Structure the answer as two "
        "short sections, one per concept, then a one-line contrast. If the "
        "excerpts do not contain enough to compare them, say exactly: \"The "
        "retrieved material does not answer this.\" Keep it under 220 "
        f"words.\n\nEXCERPTS:\n{context}\n\nQUESTION: {question}\n\nANSWER:")


# ---------------------------------------------------------------------------
# 7. Orchestration
# ---------------------------------------------------------------------------

def tutor(question: str, course: str, data_dir: str = "data",
         engine_path: str = DEFAULT_ENGINE, embedder=None,
         model: str = DEFAULT_MODEL, k: int = DEFAULT_POOL_K, use_llm: bool = True,
         intent_model=None, _search=search, _generate=ollama_generate,
         _prereqs=prerequisites_of, _mastery=compute_topic_state) -> dict:
    """Returns {"intent", "mode" ("llm"|"extractive"), "answer", "sources",
    "anchors"}. Raises TutorError when the course has nothing tagged, or
    when NOTHING relevant was retrieved for the question at all — same hard
    "no retrieval, no answer" rule as Ask Mode v1. An unreachable LLM is
    never an error here: that's the designed floor, not a failure."""
    chunks = _load_course_chunks(course, data_dir)
    topics = sorted({t for c in chunks for t in c.topic_tags})
    if not topics:
        raise TutorError(
            "no tagged chunks for this course — run discover-topics or tag first")

    intent = classify_intent(question, intent_model=intent_model)

    if intent == "compare":
        plan = _build_compare_plan(question, course, chunks, topics, embedder, k,
                                   engine_path, data_dir, _search)
        if not plan["a"]["pool"] and not plan["b"]["pool"]:
            raise TutorError(
                "no relevant material found in this course for either concept — "
                "refusing to answer without sources")
        extractive, sources = _assemble_compare_extractive(plan)
        anchors: list = []
    else:
        plan = _build_plan(question, intent, course, chunks, topics, embedder, k,
                           engine_path, data_dir, _search, _prereqs=_prereqs,
                           _mastery=_mastery)
        if not plan["pool"] and not plan.get("prereq_pool"):
            raise TutorError(
                "no relevant material found in this course — refusing to answer "
                "without sources (try rephrasing, or search directly)")
        extractive, sources = _assemble_single_extractive(intent, plan)
        anchors = plan.get("anchors", [])

    mode, answer = "extractive", extractive
    if use_llm:
        prompt = (_prompt_for_compare(question, plan) if intent == "compare"
                 else _prompt_for_single(question, intent, plan))
        try:
            llm_answer = _generate(prompt, model).strip()
            if llm_answer:
                mode, answer = "llm", llm_answer
        except AskError:
            pass  # extractive floor already computed — this is the design

    return {"intent": intent, "mode": mode, "answer": answer,
           "sources": sources, "anchors": anchors}


def format_tutor_response(result: dict) -> str:
    lines = [f"[{result['intent']} · {result['mode']}]", result["answer"]]
    if result.get("anchors"):
        lines.append(f"\n(Anchored on: {', '.join(result['anchors'])})")
    lines.append("\nSources:")
    for i, s in enumerate(result["sources"], start=1):
        lines.append(f"  [{i}] {s['source_file']} ({s['page_or_slide']})")
    return "\n".join(lines)
