"""Flashcard and quiz generation (DESIGN_V2 F9): algorithmic floor first,
LLM polish optional and never required — every card type here works fully
offline with no model at all, closing the loop F6's scheduler depends on
(no practice signal without cards to answer).

Card types, cheapest first:
  cloze        blank a topic-central keyphrase in a chunk's own text.
                "Central" reuses the SAME c-TF-IDF distinctive-term machinery
                F2/F5 already built (brain.prerequisites.CourseStats) rather
                than a fresh embedding-centroid lookup — cheaper, and a
                keyphrase distinctive of its topic's vocabulary is a
                reasonable stand-in for "near the topic centroid."
  definition   regex-mined "X is/are/refers to/is defined as Y" sentences.
  MCQ          either card type above, plus 3 distractors: OTHER topics'
                distinctive terms in the SAME course, ranked by how close
                their corpus frequency is to the answer's (a deliberately
                simple, embedding-free proxy for "semantically close but
                wrong" — swap in an embedding k-NN pass later if the term-
                frequency heuristic proves too coarse; this is the
                documented starting choice, not a permanent one).

Difficulty is a from-scratch Flesch Reading Ease score plus three more
signals (answer rarity, distractor closeness, topic depth), combined by a
disclosed default formula immediately (no training data needed to start),
with a LogisticRegression upgrade path once real per-card outcomes exist —
there are none yet (flashcards are new), so `train_difficulty_model` is
exercised only by synthetic data in tests, not real logged data.
"""

from __future__ import annotations

import math
import os
import random
import re

from .interface_files import read_chunk_file, read_registry
from .prerequisites import CourseStats, PrerequisiteError

DEFAULT_DISTRACTOR_COUNT = 3
MAX_KEYPHRASE_WORDS = 4
MIN_CLOZE_CHUNK_CHARS = 40
MIN_CLOZE_LINE_CHARS = 15   # below this, a "line" is a bullet fragment, not a sentence


class FlashcardError(Exception):
    pass


def _load_course_chunks(course: str, data_dir: str) -> list:
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if course not in registry:
        known = ", ".join(sorted(registry)) or "none"
        raise FlashcardError(f"course '{course}' not in registry (known: {known})")
    path = os.path.join(data_dir, registry[course]["index_paths"]["chunks"])
    return read_chunk_file(path)


# ---------------------------------------------------------------------------
# Cloze cards
# ---------------------------------------------------------------------------

_LINE_SPLIT = re.compile(r"[.\n]+")
_BULLET_STRIP = " \t?*-•●▪"


def _candidate_lines(text: str) -> list:
    """Chunk text split into sentence/bullet lines, trimming bullet markers
    and dropping fragments too short to stand alone as a question — real
    slide-extracted chunks are bullet-heavy, and a whole chunk blanked at
    one word is an unusable multi-paragraph "card" (found on real DBS/OOP
    material, not hypothetical)."""
    lines = []
    for raw in _LINE_SPLIT.split(text):
        line = raw.strip(_BULLET_STRIP).strip()
        if len(line) >= MIN_CLOZE_LINE_CHARS:
            lines.append(line)
    return lines


def extract_keyphrase(chunk_text: str, distinctive_terms: list) -> tuple | None:
    """(line, term): the earliest usable line containing a topic-distinctive
    term, and the earliest such term within that line — one line of real
    context, not the whole chunk, and not a bullet-marker fragment."""
    if not distinctive_terms:
        return None
    for line in _candidate_lines(chunk_text):
        lower = line.lower()
        best_term, best_pos = None, None
        for term in distinctive_terms:
            pos = lower.find(term)
            if pos != -1 and (best_pos is None or pos < best_pos):
                best_term, best_pos = term, pos
        if best_term is not None:
            return (line, best_term)
    return None


def make_cloze_card(chunk, topic: str, distinctive_terms: list) -> dict | None:
    """None when the chunk is too short or has no line with a topic-central
    term to blank — a bad card is worse than no card."""
    if len(chunk.text) < MIN_CLOZE_CHUNK_CHARS:
        return None
    found = extract_keyphrase(chunk.text, distinctive_terms)
    if found is None:
        return None
    line, keyphrase = found
    pattern = re.compile(re.escape(keyphrase), re.IGNORECASE)
    question, count = pattern.subn("____", line, count=1)
    if not count:
        return None
    return {"type": "cloze", "topic": topic, "answer": keyphrase,
            "question": question.strip(), "chunk_id": chunk.chunk_id,
            "source_file": chunk.source_file}


def make_multi_blank_card(chunk, topic: str, distinctive_terms: list) -> dict | None:
    """Two blanks in one line when the material supports it (F-cards-multi):
    recall both terms or nothing. Falls back to a single-blank card when the
    line offers only one distinctive term."""
    base = make_cloze_card(chunk, topic, distinctive_terms)
    if len(chunk.text) < MIN_CLOZE_CHUNK_CHARS:
        return base
    seen = []
    for term in distinctive_terms:
        t = (term or "").strip()
        if t and t.lower() not in [s.lower() for s in seen]:
            seen.append(t)
        if len(seen) == 2:
            break
    if len(seen) < 2:
        return base

    for line in _candidate_lines(chunk.text):
        line_s = line.strip(_BULLET_STRIP)
        p0 = re.compile(re.escape(seen[0]), re.IGNORECASE)
        p1 = re.compile(re.escape(seen[1]), re.IGNORECASE)
        if p0.search(line_s) and p1.search(line_s) and \
                len(line_s) >= MIN_CLOZE_LINE_CHARS:
            q = p0.sub("____", line_s, count=1)
            q = p1.sub("____", q, count=1)
            return {"type": "cloze_multi", "topic": topic,
                    "answer": f"{seen[0]} / {seen[1]}",
                    "question": q.strip(), "chunk_id": chunk.chunk_id,
                    "source_file": chunk.source_file}
    return base


# ---------------------------------------------------------------------------
# Definition Q&A
# ---------------------------------------------------------------------------

_TERM = r"([A-Z][A-Za-z0-9_+-]*(?:\s+[A-Za-z0-9_+-]{2,}){0,%d})" % (
    MAX_KEYPHRASE_WORDS - 1)
MIN_TERM_CHARS = 3  # rejects bare single/double-letter matches like "P"
_DEFINITION_PATTERNS = [
    re.compile(_TERM + r"\s+is\s+(?:a|an|the)\s+([^.\n]{8,180})[.\n]"),
    re.compile(_TERM + r"\s+are\s+(?:the)?\s*([^.\n]{8,180})[.\n]"),
    re.compile(_TERM + r"\s+refers to\s+([^.\n]{8,180})[.\n]"),
    re.compile(_TERM + r"\s+is defined as\s+([^.\n]{8,180})[.\n]"),
]
# Common openers of instructions/questions, not definitions — "Retrieve
# products that...", "Who is...", "If there is..." all fit the "X is/are Y"
# shape but aren't genuine defining sentences. Found on real DBS/OOP lab and
# quiz text, not a hypothetical list.
_BAD_TERM_STARTS = ("This", "That", "These", "Those", "It", "There", "Who",
                    "What", "If", "Retrieve", "Find", "Write", "Display",
                    "Show", "List", "Calculate")


def extract_definitions(text: str) -> list:
    """[(term, definition), ...] mined from "X is/are/refers to/is defined
    as Y" sentences. Deliberately permissive (real slide text is messy) but
    rejects a few common false-positive openers."""
    found = []
    for pattern in _DEFINITION_PATTERNS:
        for m in pattern.finditer(text):
            term, definition = m.group(1).strip(), m.group(2).strip()
            if term.startswith(_BAD_TERM_STARTS):
                continue
            if len(term.split()) > MAX_KEYPHRASE_WORDS:
                continue
            if len(term) < MIN_TERM_CHARS:  # e.g. a bare "P" in "P is a ..."
                continue
            found.append((term, definition))
    return found


def make_definition_cards(chunk, topic: str) -> list:
    cards = []
    for term, definition in extract_definitions(chunk.text):
        cards.append({"type": "definition", "topic": topic, "answer": definition,
                      "question": f"What is {term}?", "term": term,
                      "chunk_id": chunk.chunk_id, "source_file": chunk.source_file})
    return cards


# ---------------------------------------------------------------------------
# MCQ distractors
# ---------------------------------------------------------------------------

def generate_distractors(answer: str, topic: str, stats: CourseStats,
                         k: int = DEFAULT_DISTRACTOR_COUNT,
                         seed: int = 0) -> list:
    """k terms from OTHER topics' distinctive vocabulary, ranked by how
    close their corpus frequency is to the answer's — "semantically close
    but wrong" approximated without an embedding call (see module
    docstring). Ties broken by a seeded shuffle so repeated calls on
    identical input are deterministic, but different answers don't all draw
    from the same fixed ordering.
    """
    answer_freq = stats.corpus_freq.get(answer.lower(), 1)
    candidates = []
    for other_topic, terms in stats.distinctive_terms.items():
        if other_topic == topic:
            continue
        for term in terms:
            if term == answer.lower():
                continue
            candidates.append(term)
    rng = random.Random(seed ^ hash(answer) & 0xFFFFFFFF)
    rng.shuffle(candidates)
    candidates.sort(key=lambda t: abs(stats.corpus_freq.get(t, 1) - answer_freq))
    out, seen = [], set()
    for term in candidates:
        if term in seen:
            continue
        seen.add(term)
        out.append(term)
        if len(out) == k:
            break
    return out


def make_mcq(card: dict, stats: CourseStats, k: int = DEFAULT_DISTRACTOR_COUNT,
            seed: int = 0) -> dict:
    """Attach distractors and a shuffled option list to a cloze/definition
    card. The correct answer's raw text is `card["answer"]`; MCQ card types
    ("cloze"/"definition") gain `options` and `correct_index`."""
    answer_key = card["answer"] if card["type"] == "cloze" else card.get("term", "")
    distractors = generate_distractors(answer_key or card["answer"], card["topic"],
                                       stats, k=k, seed=seed)
    options = list(distractors) + [card["answer"] if card["type"] == "cloze"
                                   else card["term"]]
    rng = random.Random(seed ^ hash(card["question"]) & 0xFFFFFFFF)
    rng.shuffle(options)
    mcq = dict(card)
    mcq["options"] = options
    mcq["correct_index"] = options.index(
        card["answer"] if card["type"] == "cloze" else card["term"])
    mcq["distractor_count"] = len(distractors)
    return mcq


# ---------------------------------------------------------------------------
# From-scratch readability (Flesch Reading Ease)
# ---------------------------------------------------------------------------

_VOWEL_GROUPS = re.compile(r"[aeiouy]+")
_WORD = re.compile(r"[A-Za-z]+")
_SENTENCE_END = re.compile(r"[.!?]+")


def count_syllables(word: str) -> int:
    """Vowel-group heuristic: count runs of vowels, drop a trailing silent
    'e', floor at 1. Not phonetically exact — the standard, widely-used
    approximation Flesch scoring is built on."""
    word = word.lower()
    groups = _VOWEL_GROUPS.findall(word)
    count = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(1, count)


def flesch_reading_ease(text: str) -> float:
    """206.835 - 1.015*(words/sentences) - 84.6*(syllables/words). Higher =
    easier. Degenerate input (no sentences/words) returns a neutral 50.0
    rather than dividing by zero."""
    words = _WORD.findall(text)
    sentence_count = len([s for s in _SENTENCE_END.split(text) if s.strip()])
    if not words or sentence_count == 0:
        return 50.0
    syllables = sum(count_syllables(w) for w in words)
    return (206.835 - 1.015 * (len(words) / sentence_count) -
           84.6 * (syllables / len(words)))


# ---------------------------------------------------------------------------
# Difficulty
# ---------------------------------------------------------------------------

def difficulty_features(card: dict, stats: CourseStats,
                        topo_position: dict | None = None,
                        topic_count: int = 1) -> tuple:
    """(rarity, distractor_closeness, depth, low_readability) each in
    [0, 1]-ish, higher = harder."""
    answer = card["answer"] if card["type"] == "cloze" else card.get("term", "")
    freq = stats.corpus_freq.get(answer.lower(), 1)
    rarity = 1.0 / math.log(2.0 + freq)  # rarer term -> higher score

    if card.get("options") and len(card["options"]) > 1:
        answer_freq = freq
        deltas = [abs(stats.corpus_freq.get(o.lower(), 1) - answer_freq)
                 for o in card["options"] if o != answer]
        avg_delta = sum(deltas) / len(deltas) if deltas else 0.0
        distractor_closeness = 1.0 / (1.0 + avg_delta)  # closer freq -> harder
    else:
        distractor_closeness = 0.0

    depth = 0.0
    if topo_position and card["topic"] in topo_position and topic_count > 1:
        depth = topo_position[card["topic"]] / (topic_count - 1)

    ease = flesch_reading_ease(card["question"])
    low_readability = max(0.0, min(1.0, (100.0 - ease) / 100.0))

    return (rarity, distractor_closeness, depth, low_readability)


DIFFICULTY_FEATURE_NAMES = ("rarity", "distractor_closeness", "depth",
                            "low_readability")
DEFAULT_DIFFICULTY_WEIGHTS = (0.3, 0.3, 0.25, 0.15)


def difficulty_score(features: tuple,
                     weights: tuple = DEFAULT_DIFFICULTY_WEIGHTS) -> float:
    """Weighted sum, clamped to [0, 1] — the immediate, no-training-data
    default. `train_difficulty_model` supersedes this once real per-card
    outcomes accumulate (see module docstring: none exist yet)."""
    return max(0.0, min(1.0, sum(f * w for f, w in zip(features, weights))))


def train_difficulty_model(observations: list):
    """observations: [{"features": (r,d,dep,read), "correct": bool}, ...].
    LogisticRegression predicting P(wrong) from the same 4 features —
    sklearn is the project's standard for trained classifiers (brain's
    from-scratch rule covers Engine structures and evaluation metrics, not
    this kind of model). Needs both outcomes represented; raises otherwise
    so a lopsided sample doesn't silently produce a useless model."""
    from sklearn.linear_model import LogisticRegression

    if len(observations) < 4:
        raise FlashcardError(
            "need at least 4 observed card outcomes to train a difficulty "
            "model — use difficulty_score's default formula until then")
    X = [list(o["features"]) for o in observations]
    y = [0 if o["correct"] else 1 for o in observations]  # predicting P(wrong)
    if len(set(y)) < 2:
        raise FlashcardError(
            "observations need both correct and incorrect outcomes to "
            "train a difficulty model")
    model = LogisticRegression()
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_cards(course: str, data_dir: str = "data", max_per_topic: int = 3,
                   mcq: bool = True, seed: int = 0) -> list:
    """Cloze + definition cards across a course's tagged topics, capped per
    topic, MCQ-ified by default. Chunks are visited in a seeded shuffle so
    repeated runs sample different material rather than always the first N
    chunks of each topic.
    """
    chunks = _load_course_chunks(course, data_dir)
    try:
        stats = CourseStats(chunks)
    except PrerequisiteError as e:
        raise FlashcardError(str(e)) from e

    rng = random.Random(seed)
    cards = []
    for topic, members in stats.chunks_by_topic.items():
        pool = list(members)
        rng.shuffle(pool)
        topic_cards = []
        for chunk in pool:
            if len(topic_cards) >= max_per_topic:
                break
            definitions = make_definition_cards(chunk, topic)
            if definitions:
                topic_cards.append(definitions[0])
                continue
            cloze = make_cloze_card(chunk, topic, stats.distinctive_terms.get(topic, []))
            if cloze:
                topic_cards.append(cloze)
        cards.extend(topic_cards)

    if mcq:
        cards = [make_mcq(c, stats, seed=seed) for c in cards]
    return cards


def format_cards(cards: list) -> str:
    if not cards:
        return "no cards generated — needs tagged chunks (discover-topics or tag)"
    lines = [f"{len(cards)} card(s):"]
    for i, c in enumerate(cards, start=1):
        lines.append(f"\n{i}. [{c['type']}] ({c['topic']}) {c['question']}")
        if "options" in c:
            for j, opt in enumerate(c["options"]):
                marker = "*" if j == c["correct_index"] else " "
                lines.append(f"   {marker} {opt}")
        else:
            lines.append(f"   answer: {c['answer']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Anki export (TSV — Anki's plain-text import format)
# ---------------------------------------------------------------------------

def export_anki_tsv(cards: list, path: str, deck_name: str = "Madad") -> str:
    """Write cards as a tab-separated file Anki imports directly:
    front<TAB>back<TAB>tags. HTML line breaks keep multi-line cloze text
    intact; tags carry the topic and card type so decks stay filterable."""
    import os

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    rows = []
    for c in cards:
        front = (c["question"] or "").replace("\t", " ").replace("\n", "<br>")
        back = (c.get("answer") or "").replace("\t", " ").replace("\n", "<br>")
        if "options" in c:
            options = "; ".join(c["options"])
            back = f"{back}<br><br>Options: {options}".replace("\t", " ")
        tags = f"{deck_name} {c.get('topic', 'untagged')} {c.get('type', 'card')}"
        rows.append(f"{front}\t{back}\t{tags.replace(' ', '_')}\t{tags}\n")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("#separator:tab\n")
        f.write(f"#html:true\n")
        f.write(f"#tags column:4\n")
        f.writelines(rows)
    return path


# ---------------------------------------------------------------------------
# Practice sessions: interactive self-testing over generated cards
# ---------------------------------------------------------------------------

def run_quiz_session(cards: list, seed: int = 0, order: list | None = None,
                     review_hook=None,
                     input_fn=input, print_fn=print) -> dict:
    """Present MCQ cards one by one, grade typed answers (1-4 or option
    text), return a per-topic scorecard. Deterministic order via seed, or an
    explicit `order` list (the Elo adaptive queue). `review_hook(card_key,
    correct)` fires after every graded answer so callers can drive FSRS/Elo.

    Non-MCQ cards are self-graded: the student types 'y'/'n' after seeing
    the answer. Nothing here touches personal data unless a hook does."""
    if not cards:
        return {"total": 0, "correct": 0, "quality": 0.0,
                "per_topic": {}, "skipped": 0}

    if order is not None:
        by_key = {}
        for c in cards:
            by_key.setdefault(_card_key(c), c)
        ordered = [by_key[k] for k in order if k in by_key]
        # any cards not named in the order list keep their relative tail
        seen = set(order)
        ordered += [c for c in cards if _card_key(c) not in seen]
    else:
        rng = random.Random(seed)
        ordered = list(cards)
        rng.shuffle(ordered)

    total = correct = skipped = 0
    per_topic: dict[str, list[int]] = {}
    for i, card in enumerate(ordered, start=1):
        topic = card.get("topic", "untagged")
        per_topic.setdefault(topic, [0, 0])
        print_fn(f"\n[{i}/{len(ordered)}] ({topic}) {card['question']}")
        if "options" in card and card["options"]:
            for j, opt in enumerate(card["options"], start=1):
                print_fn(f"   {j}. {opt}")
            raw = (input_fn("answer 1-4 (s to skip): ") or "").strip().lower()
            if raw in ("s", "skip"):
                skipped += 1
                continue
            try:
                choice = int(raw) - 1
                got = card["options"][choice] if 0 <= choice < len(card["options"]) else raw
            except (ValueError, IndexError):
                got = raw  # allow answering by option text
            is_right = got == card["options"][card.get("correct_index", -1)]
        else:
            input_fn("recall it, then press Enter to reveal... ")
            print_fn(f"   answer: {card['answer']}")
            raw = (input_fn("were you right? y/n (s to skip): ")
                   ).strip().lower()
            if raw in ("s", "skip"):
                skipped += 1
                continue
            is_right = raw.startswith("y")
        total += 1
        per_topic[topic][1] += 1
        if is_right:
            correct += 1
            per_topic[topic][0] += 1
        # ASCII verdicts only: Windows consoles are often cp1252 and
        # Unicode ticks crash the session mid-practice.
        print_fn("   [right]" if is_right else "   [wrong]")
        if review_hook is not None:
            try:
                review_hook(_card_key(card), is_right)
            except Exception as e:  # noqa: BLE001 - logging must not end a session
                print_fn(f"   (review log failed: {e})")

    return {"total": total, "correct": correct,
            "quality": correct / total if total else 0.0,
            "per_topic": {t: {"correct": c, "asked": n}
                          for t, (c, n) in per_topic.items()},
            "skipped": skipped}


def _card_key(card: dict) -> str:
    """Stable practice identity for FSRS/Elo stores: hash of question text."""
    import hashlib

    return hashlib.sha1(
        (card.get("question") or "").encode("utf-8")).hexdigest()[:12]


def card_keys(cards: list) -> list[str]:
    return [_card_key(c) for c in cards]


def format_session_result(result: dict) -> str:
    if not result["total"] and not result["skipped"]:
        return "no cards answered."
    pct = result["quality"] * 100
    lines = [f"\nSession: {result['correct']}/{result['total']} correct "
             f"({pct:.0f}%)" +
             (f", {result['skipped']} skipped" if result["skipped"] else "")]
    for topic, s in sorted(result["per_topic"].items()):
        share = s["correct"] / s["asked"] * 100 if s["asked"] else 0.0
        lines.append(f"   {topic:<24} {s['correct']}/{s['asked']} ({share:.0f}%)")
    return "\n".join(lines)
