"""Proof Gate training pipeline (data generation -> embeddings -> features ->
MLP -> calibration -> evaluation -> report).

Usage (stages are resumable, intermediate files live in --work):
    python -m brain.proof_train --stage all --work <dir>
Stages: gen, embed, feat, train, eval.

Everything is CPU-only and offline.  Metrics come from brain/metrics.py (the
from-scratch suite); sklearn is used only to fit the claim-only baselines.
Corpus text is data: it is only tokenised/embedded, never interpreted.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from brain import proof as P
from brain.interface_files import read_chunk_file, read_registry
from brain.metrics import accuracy, per_class_metrics

DATA_DIR = "data"
MODEL_DIR = os.path.join(DATA_DIR, "models", "proof")
REPORT_JSON = os.path.join("reports", "proof_gate.json")
REPORT_MD = os.path.join("reports", "proof_gate.md")
HARD_SET = os.path.join("evaluation", "proof_hard.jsonl")
SEED = 20260610
MAX_EV_SENTS = 8           # evidence sentences kept per passage
N_CONTEXTS = {"train": 2, "val": 1, "test": 1}  # evidence contexts per (claim, label)
SRC_WINDOW = 14            # source sentences are drawn from the first N sentences of a passage
SPLIT_TARGET = {"train": 0.8, "val": 0.1, "test": 0.1}
CHUNK_BUDGET = {"train": 5800, "val": 2600, "test": 2600}
SRC_PER_CHUNK = {"train": 5, "val": 4, "test": 4}
P_TARGET = 0.95


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# Clean-prose filter
# ---------------------------------------------------------------------------

_BAD_CHARS = set("{}[]<>=;|\\_^~#@$`*")
WORDFREQ: dict = {}
_IMPERATIVE = set("""show find compute sketch create determine prove verify evaluate use let suppose
consider write solve graph calculate explain describe give state define express compare test check
try note recall remember answer list identify draw plot simplify derive differentiate integrate
estimate discuss decide justify construct complete fill choose select observe assume if""".split())


def is_clean_prose(s: str) -> bool:
    if not (30 <= len(s) <= 320):
        return False
    words = s.split()
    if not (6 <= len(words) <= 42):
        return False
    if "�" in s or "�" in s or "...." in s or "  " in s:
        return False
    if any(ch in _BAD_CHARS for ch in s):
        return False
    if not s[0].isupper() or s[-1] not in ".!?":
        return False
    if any(ord(ch) > 127 for ch in s):
        return False
    if s[-1] != ".":
        return False
    first = words[0].lower()
    if first in _IMPERATIVE:
        return False
    singles = sum(1 for w in words if len(w.strip(".,;:()")) == 1 and w.strip(".,;:()").lower() not in ("a", "i"))
    if singles > 2:
        return False
    if WORDFREQ:
        alpha = [w.strip(".,;:()\"'-").lower() for w in words]
        alpha = [w for w in alpha if w.isalpha() and len(w) >= 3]
        if alpha and sum(1 for w in alpha if WORDFREQ.get(w, 0) < 3) / len(alpha) > 0.08:
            return False
    letters = sum(ch.isalpha() for ch in s)
    digits = sum(ch.isdigit() for ch in s)
    if letters / len(s) < 0.72 or digits / len(s) > 0.12:
        return False
    low = [w.strip(".,;:()\"'").lower() for w in words]
    if sum(1 for w in low if w in P.STOP) / len(words) < 0.25:
        return False
    if sum(1 for w in words if w[:1].isupper()) / len(words) > 0.5:
        return False
    if re.match(r"^(Fig|Figure|Table|Chapter|Section|Exercise|Example|Page|Slide)\b", s):
        return False
    if re.search(r"\b(?:[A-Za-z]\s){3,}", s):  # run of single letters
        return False
    if re.search(r"\(\s*\)|\w\(\w*\)\.|\b\w+\.\w+\(", s):  # code-ish
        return False
    if s.count("(") != s.count(")") or s.count('"') % 2:
        return False
    return True


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


# ---------------------------------------------------------------------------
# Corruptions and rewrites
# ---------------------------------------------------------------------------

_MARKERS = re.compile(
    r"^(However|Therefore|Thus|Hence|In addition|Additionally|Also|For example|"
    r"For instance|Specifically|In other words|As a result|Note that|Recall that|"
    r"Remember that|In fact|Moreover|Furthermore|Consequently),?\s+")

SYN = [("uses", "utilizes"), ("use", "utilize"), ("used", "utilized"),
       ("shows", "displays"), ("show", "display"), ("begins", "starts"),
       ("begin", "start"), ("needs", "requires"), ("need", "require"),
       ("get", "obtain"), ("gets", "obtains"), ("big", "large"),
       ("helps", "assists"), ("help", "assist"), ("build", "construct"),
       ("builds", "constructs"), ("because", "since"), ("enough", "sufficient"),
       ("often", "frequently"), ("usually", "typically"), ("mainly", "primarily"),
       ("keeps", "retains"), ("keep", "retain"), ("allows", "permits"),
       ("allow", "permit"), ("choose", "select"), ("chooses", "selects"),
       ("find", "locate"), ("finds", "locates"), ("main", "primary"),
       ("hard", "difficult"), ("easy", "straightforward"), ("goal", "aim"),
       ("therefore", "thus"), ("also", "additionally"), ("ends", "finishes"),
       ("helpful", "useful"), ("stores", "holds"), ("store", "hold"),
       ("provides", "supplies"), ("provide", "supply"), ("start", "begin"),
       ("create", "construct"), ("creates", "constructs"), ("shown", "displayed")]
_SYN_MAP = {}
for _a, _b in SYN:
    _SYN_MAP.setdefault(_a, _b)
    _SYN_MAP.setdefault(_b, _a)

CONTRACT = [("does not", "doesn't"), ("do not", "don't"), ("is not", "isn't"),
            ("are not", "aren't"), ("cannot", "can not"), ("did not", "didn't"),
            ("will not", "won't"), ("should not", "shouldn't")]

# generator flip list = the feature extractor's known antonyms + unseen extras
_EXTRA_FLIPS = [("faster", "slower"), ("earlier", "later"), ("shorter", "longer"),
                ("wider", "narrower"), ("easier", "harder"), ("start", "finish"),
                ("input", "output"), ("parent", "child"), ("superclass", "subclass"),
                ("rows", "columns"), ("horizontal", "vertical"), ("left", "right"),
                ("numerator", "denominator"), ("local", "global"), ("read", "write"),
                ("encode", "decode"), ("necessary", "sufficient"),
                ("independent", "dependent"), ("continuous", "discontinuous"),
                ("derivative", "integral"), ("union", "intersection"),
                ("minimize", "maximize"), ("smallest", "largest"),
                ("explicit", "implicit"), ("synchronous", "asynchronous"),
                ("entering", "leaving"), ("rising", "falling"), ("lose", "gain"),
                ("cheaper", "costlier"), ("sparse", "dense"), ("simple", "complex"),
                ("fewer", "more"), ("weaker", "stronger"), ("compile", "execute")]
_KNOWN_FLIP = {}
for _a, _b in P.ANTONYMS:
    _KNOWN_FLIP.setdefault(_a, []).append(_b)
    _KNOWN_FLIP.setdefault(_b, []).append(_a)
_EXTRA_FLIP = {}
for _a, _b in _EXTRA_FLIPS:
    _EXTRA_FLIP.setdefault(_a, []).append(_b)
    _EXTRA_FLIP.setdefault(_b, []).append(_a)
# 'and'/'or' and 'may'/'must' are too ambiguous in generic prose; keep the rest
for _w in ("and", "or", "can", "cannot", "even", "all", "max", "min"):
    _KNOWN_FLIP.pop(_w, None)

_VERBS = ["uses", "contains", "returns", "extends", "calls", "creates", "defines",
          "stores", "implements", "produces", "requires", "determines", "generates",
          "includes", "controls", "provides", "overrides", "invokes", "represents",
          "computes", "manages", "supports", "affects", "describes", "encloses",
          "executes", "inherits from", "depends on", "has", "holds", "takes", "gives",
          "causes", "forms", "equals", "follows", "precedes", "divides", "multiplies",
          "approaches", "accepts", "reads", "writes", "checks", "selects", "removes",
          "adds", "sends", "receives", "validates", "prevents", "allows"]
_PART = {"uses": "used", "contains": "contained", "returns": "returned",
         "extends": "extended", "calls": "called", "creates": "created",
         "defines": "defined", "stores": "stored", "implements": "implemented",
         "produces": "produced", "requires": "required", "determines": "determined",
         "generates": "generated", "includes": "included", "controls": "controlled",
         "provides": "provided", "overrides": "overridden", "invokes": "invoked",
         "represents": "represented", "computes": "computed", "manages": "managed",
         "supports": "supported", "affects": "affected", "describes": "described",
         "encloses": "enclosed", "executes": "executed"}
_SVO = re.compile(r"^(?P<l>[^,;:()]+?)\s+(?P<v>%s)\s+(?P<r>[^,;:()]+?)(?P<e>[.!?])$"
                  % "|".join(_VERBS))
_COP = re.compile(r"^(?P<l>[^,;:()]+?)\s+(?P<v>is|are)\s+(?P<r>(?:a|an|the)\s+[^,;:()]+?)(?P<e>[.!?])$")


def _case_like(src: str, rep: str) -> str:
    if len(src) > 1 and src.isupper():
        return rep.upper()
    if src[:1].isupper():
        return rep[:1].upper() + rep[1:]
    return rep


def _sub_word(s: str, mapping: dict, rng: random.Random, ban: set | None = None):
    spots = [m for m in re.finditer(r"[A-Za-z]+", s) if m.group().lower() in mapping]
    rng.shuffle(spots)
    for m in spots:
        opts = mapping[m.group().lower()]
        opts = [opts] if isinstance(opts, str) else list(opts)
        rng.shuffle(opts)
        for o in opts:
            if ban and o in ban:
                continue
            return s[:m.start()] + _case_like(m.group(), o) + s[m.end():]
    return None


_DETS = {"the", "a", "an", "this", "that", "these", "those", "each", "every", "any",
         "our", "its", "their", "all"}


def svo_ok(m) -> bool:
    """Only well-formed 'Det... verb Det...' clauses are used for passive
    rewrites and subject/object swaps (keeps the generator grammatical)."""
    if not m:
        return False
    lw = m.group("l").split()
    rw = m.group("r").split()
    if not (1 <= len(lw) <= 5 and 1 <= len(rw) <= 6):
        return False
    if lw[0].lower() not in _DETS or rw[0].lower() not in _DETS:
        return False
    if any(w.lower() in ("that", "which", "because", "when", "if", "and", "or", "is", "are", "to", "then")
           for w in lw[1:] + rw[1:]):
        return False
    return True


def _decap(phrase: str) -> str:
    first = phrase.split(" ", 1)[0]
    if first in ("The", "A", "An", "This", "That", "These", "Those", "Each", "Every"):
        return phrase[:1].lower() + phrase[1:]
    return phrase


def rewrite_positive(s: str, rng: random.Random):
    """Meaning-preserving rewrite -> (text, kind) or None."""
    cands = []
    m = re.search(r"\s*\(([^()]{3,80})\)", s)
    if m and not (set(P.tokens(m.group(1))) & (P.NEG_WORDS | set(P._QUANT_WORD2CAT))):
        t = (s[:m.start()] + s[m.end():]).strip()
        t = re.sub(r"\s+([.,;:])", r"\1", t)
        if len(t.split()) >= 6:
            cands.append((t, "rw_paren"))
    m = _MARKERS.match(s)
    if m:
        rest = s[m.end():]
        if len(rest.split()) >= 6:
            cands.append((rest[:1].upper() + rest[1:], "rw_marker"))
    t = _sub_word(s, _SYN_MAP, rng)
    if t and t != s:
        cands.append((t, "rw_syn"))
    for a, b in CONTRACT:
        if a in s:
            cands.append((s.replace(a, b, 1), "rw_contract"))
            break
        if b in s:
            cands.append((s.replace(b, a, 1), "rw_contract"))
            break
    m = _SVO.match(s)
    if svo_ok(m) and m.group("v") in _PART:
        r = m.group("r")
        r = r[:1].upper() + r[1:]
        be = "are" if (r.split()[-1].endswith("s") and not r.split()[-1].endswith(("ss", "us", "is"))) else "is"
        t = "%s %s %s by %s%s" % (r, be, _PART[m.group("v")], _decap(m.group("l")), m.group("e"))
        cands.append((t, "rw_passive"))
    m = re.search(r"\b(each|every)\b", s)
    if m:
        rep = "every" if m.group(1) == "each" else "each"
        cands.append((s[:m.start()] + rep + s[m.end():], "rw_quant_eq"))
    rev = {v: k for k, v in _NUMWORDS_SMALL.items()}
    m = re.search(r"(?<=\s)([2-9])(?=[\s,;]|\.(?:\s|$))", s)
    if m:
        cands.append((s[:m.start()] + rev[m.group(1)] + s[m.end():], "rw_numword"))
    cands = [(t, k) for t, k in cands if t != s and len(t.split()) >= 6]
    return rng.choice(cands) if cands else None


_NUMWORDS_SMALL = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                   "seven": "7", "eight": "8", "nine": "9"}
_NUMW_LIST = list(_NUMWORDS_SMALL) + ["ten", "eleven", "twelve"]


def corrupt_number(s, rng, ev_numbers):
    ms = list(re.finditer(r"(?<![A-Za-z_.\d])\d+(?:\.\d+)?(?![A-Za-z_\d])", s))
    wm = [m for m in re.finditer(r"\b(two|three|four|five|six|seven|eight|nine|ten)\b", s)]
    spots = ms + wm
    rng.shuffle(spots)
    for m in spots:
        tok = m.group()
        if tok.isalpha():
            opts = [w for w in _NUMW_LIST if w != tok]
            rng.shuffle(opts)
            for o in opts:
                if P._NUMWORDS.get(o) not in ev_numbers:
                    return s[:m.start()] + o + s[m.end():]
            continue
        if "." in tok:
            v = float(tok)
            opts = [v + rng.choice([0.5, 1, 2, 0.1, 3]), v * 2, max(0.0, v - rng.choice([0.5, 1, 0.1]))]
            fmt = lambda x: ("%.*f" % (len(tok.split(".")[1]), x))
        else:
            v = int(tok)
            opts = [v + 1, max(0, v - 1), v * 2, v + rng.randint(2, 9), v * 10, max(0, v // 2)]
            if v >= 1900:
                opts = [v + rng.choice([-10, -5, 5, 10, 20])]
            fmt = lambda x: str(int(x))
        rng.shuffle(opts)
        for o in opts:
            new = fmt(o)
            if new != tok and P._canon_number(new) not in ev_numbers:
                return s[:m.start()] + new + s[m.end():]
    return None


def corrupt_negation(s, rng):
    has_neg = re.search(r"\b(not|never|cannot)\b|n't\b", s)
    if has_neg:
        for pat, rep in ((r"\bcannot\b", "can"), (r"n't\b", ""), (r"\bnot\s+", ""),
                         (r"\bnever\s+", "")):
            t, n = re.subn(pat, rep, s, count=1)
            if n and t != s:
                if pat == r"n't\b":
                    t = re.sub(r"\b(does|do|did|is|are|was|were|has|have|should|could|would|ca|wo)\b(?=\s)", lambda m_: m_.group(1), t)
                    t = t.replace("wo ", "will ").replace("ca ", "can ")
                return t
        return None
    spots = [m for m in re.finditer(
        r"\b(is|are|was|were|does|do|did|can|will|must|should|could|would|has|have)\b", s)]
    spots = [m for m in spots if not re.search(r"\b(to|will|would|can|may)\s*$", s[:m.start()])]
    if not spots:
        return None
    m = rng.choice(spots)
    if m.group() == "can":
        return s[:m.start()] + "cannot" + s[m.end():]
    return s[:m.end()] + " not" + s[m.end():]


def corrupt_flip(s, rng, ev_words):
    """Quantifier / comparator / antonym flip.  Returns (text, 'flip_known'|'flip_extra')."""
    which = []
    if re.search(r"\b(%s)\b" % "|".join(map(re.escape, _KNOWN_FLIP)), s, re.I):
        which.append("flip_known")
    if re.search(r"\b(%s)\b" % "|".join(map(re.escape, _EXTRA_FLIP)), s, re.I):
        which.append("flip_extra")
    rng.shuffle(which)
    for w in which:
        t = _sub_word(s, _KNOWN_FLIP if w == "flip_known" else _EXTRA_FLIP, rng)
        if t and t != s:
            return t, w
    m = re.search(r"\b(at least|at most)\b", s)
    if m:
        rep = "at most" if m.group(1) == "at least" else "at least"
        return s[:m.start()] + rep + s[m.end():], "flip_known"
    return None


def corrupt_swap(s, rng):
    m = _SVO.match(s) or _COP.match(s)
    if not svo_ok(m):
        return None
    l, r = m.group("l"), m.group("r")
    if norm_key(l) == norm_key(r):
        return None
    l2 = r[:1].upper() + r[1:]
    r2 = _decap(l)
    return "%s %s %s%s" % (l2, m.group("v"), r2, m.group("e"))


def _suffix_class(w: str) -> str:
    for suf in ("tion", "sion", "ing", "ity", "ment", "ness", "able", "ive", "ous",
                "ed", "ly", "er", "or", "al", "ic"):
        if w.endswith(suf):
            return suf
    if w.endswith("s") and not w.endswith("ss"):
        return "s"
    return "base"


class TermBank:
    """Per-course key terms (chunk-level df between 3 and 5%), bucketed by suffix
    and a crude part-of-speech cue (follows a determiner = noun-ish, follows
    to/will/can/we/they = verb-ish) so swaps stay grammatical."""

    _DET = {"the", "a", "an", "this", "that", "each", "its", "their", "of", "our", "these"}
    _VB = {"to", "will", "can", "may", "must", "we", "they", "it", "should", "could"}

    def __init__(self, chunks_texts: list):
        df = Counter()
        det, vb, tot = Counter(), Counter(), Counter()
        for t in chunks_texts:
            low = t.lower()
            df.update(set(w for w in re.findall(r"[a-z]{5,18}", low) if w not in P.STOP))
            for m in re.finditer(r"\b([a-z]+)\s+([a-z]{5,18})\b", low):
                tot[m.group(2)] += 1
                if m.group(1) in self._DET:
                    det[m.group(2)] += 1
                elif m.group(1) in self._VB:
                    vb[m.group(2)] += 1
        n = max(1, len(chunks_texts))
        hi = max(40, int(0.05 * n))
        self.df = {w: c for w, c in df.items() if 3 <= c <= hi}
        self.cls = {}
        for w in self.df:
            tt = max(1, tot[w])
            pos = "N" if det[w] / tt >= 0.3 else ("V" if vb[w] / tt >= 0.3 else "X")
            self.cls[w] = (_suffix_class(w), pos)
        self.by_class = defaultdict(list)
        for w, k in self.cls.items():
            if k[1] != "X":
                self.by_class[k].append(w)

    def swap(self, s, rng, ev_stems):
        spots = [m for m in re.finditer(r"[A-Za-z]{5,18}", s)
                 if m.group().lower() in self.cls and self.cls[m.group().lower()][1] != "X"
                 and not m.group()[1:].isupper()]
        rng.shuffle(spots)
        for m in spots[:4]:
            w = m.group().lower()
            pool = self.by_class.get(self.cls[w], [])
            if len(pool) < 5:
                continue
            for _ in range(8):
                o = rng.choice(pool)
                ratio = self.df[o] / self.df[w]
                if o != w and 0.2 <= ratio <= 5 and P.stem(o) not in ev_stems \
                        and P.stem(o) != P.stem(w):
                    return s[:m.start()] + _case_like(m.group(), o) + s[m.end():]
        return None


# ---------------------------------------------------------------------------
# Stage 1: corpus -> pairs
# ---------------------------------------------------------------------------

def load_corpus():
    reg = read_registry(os.path.join(DATA_DIR, "registry.json"))
    corpus = {}
    for cid, ent in reg.items():
        if cid == "DEMO":
            continue
        chunks = read_chunk_file(os.path.join(DATA_DIR, ent["index_paths"]["chunks"]))
        corpus[cid] = chunks
    return corpus


def assign_splits(corpus, rng):
    """Split BY SOURCE FILE, per course, greedily towards 80/10/10 of chunks."""
    split_of = {}
    for cid, chunks in corpus.items():
        files = Counter(c.source_file for c in chunks)
        order = sorted(files, key=lambda f: (-files[f], rng.random()))
        total = sum(files.values())
        have = {k: 0 for k in SPLIT_TARGET}
        for f in order:
            sp = max(SPLIT_TARGET, key=lambda k: SPLIT_TARGET[k] * total - have[k])
            split_of[(cid, f)] = sp
            have[sp] += files[f]
    return split_of


def stage_gen(work: str):
    rng = random.Random(SEED)
    corpus = load_corpus()
    split_of = assign_splits(corpus, rng)
    wf = Counter()
    for chunks in corpus.values():
        for c in chunks:
            wf.update(re.findall(r"[a-z]{3,}", c.text.lower()))
    WORDFREQ.update(wf)
    log("vocab", len(WORDFREQ))
    # sentences per chunk, file-ordered chunk lists
    texts, tid_of = [], {}

    def tid(t):
        i = tid_of.get(t)
        if i is None:
            i = len(texts)
            tid_of[t] = i
            texts.append(t)
        return i

    chunk_info = {}                 # uid -> dict
    file_chunks = defaultdict(list)  # (course,file) -> [uid in order]
    split_files = defaultdict(set)
    train_keys = set()
    lex_df = Counter()
    lex_n = 0
    term_texts = {}
    for cid, chunks in corpus.items():
        term_texts[cid] = [c.text for c in chunks]
        for c in chunks:
            uid = c.chunk_id
            sp = split_of[(cid, c.source_file)]
            sents = P.split_sentences(c.text)
            clean = [i for i, s in enumerate(sents[:SRC_WINDOW]) if is_clean_prose(s)]
            chunk_info[uid] = {"uid": uid, "course": cid, "file": c.source_file,
                               "split": sp, "sents": sents, "clean": clean,
                               "doc_type": c.doc_type}
            file_chunks[(cid, c.source_file)].append(uid)
            split_files[sp].add((cid, c.source_file))
            if sp == "train":
                lex_n += len(sents)
                for s in sents:
                    lex_df.update(set(P.content_stems(P.tokens(s))))
                    train_keys.add(norm_key(s))
    log("chunks", len(chunk_info), "files per split",
        {k: len(v) for k, v in split_files.items()})
    per_split_course = defaultdict(lambda: defaultdict(list))
    for uid, ci in chunk_info.items():
        if ci["clean"] and ci["doc_type"] != "quiz":
            per_split_course[ci["split"]][ci["course"]].append(uid)
    # universe = round-robin sample across courses
    universe = {}
    for sp in SPLIT_TARGET:
        pools = {c: rng.sample(v, len(v)) for c, v in per_split_course[sp].items()}
        uni, i = [], 0
        while len(uni) < CHUNK_BUDGET[sp] and any(pools.values()):
            for c in list(pools):
                if pools[c]:
                    uni.append(pools[c].pop())
                    if len(uni) >= CHUNK_BUDGET[sp]:
                        break
        universe[sp] = uni
        log(sp, "universe chunks", len(uni), "courses",
            dict(Counter(chunk_info[u]["course"] for u in uni)))
    banks = {c: TermBank(t) for c, t in term_texts.items()}
    # evidence sentence ids per chunk (lazily assigned)

    uni_sets = {sp: set(u) for sp, u in universe.items()}
    by_course_uni = {sp: defaultdict(list) for sp in universe}
    for sp, u in universe.items():
        for uid in u:
            by_course_uni[sp][chunk_info[uid]["course"]].append(uid)
    pairs = []
    neg_counts = {sp: Counter() for sp in universe}
    skipped_dupe = 0
    for sp in ("train", "val", "test"):
        for uid in universe[sp]:
            ci = chunk_info[uid]
            cands = [i for i in ci["clean"]]
            if sp != "train":
                nk = [i for i in cands if norm_key(ci["sents"][i]) not in train_keys]
                skipped_dupe += len(cands) - len(nk)
                cands = nk
            if not cands:
                continue
            fc = file_chunks[(ci["course"], ci["file"])]
            pos_in_file = fc.index(uid)
            for si in rng.sample(cands, min(SRC_PER_CHUNK[sp], len(cands))):
                s = ci["sents"][si]
                def build_ctx():
                    ev_chunks = [uid]
                    for _ in range(rng.choices([0, 1, 2], [0.45, 0.35, 0.20])[0]):
                        if rng.random() < 0.5:
                            j = pos_in_file + rng.choice([-3, -2, -1, 1, 2, 3])
                            if 0 <= j < len(fc) and fc[j] != uid and fc[j] in uni_sets[sp]:
                                ev_chunks.append(fc[j])
                                continue
                        o = rng.choice(by_course_uni[sp][ci["course"]])
                        if o != uid:
                            ev_chunks.append(o)
                    ev_chunks = list(dict.fromkeys(ev_chunks))
                    rng.shuffle(ev_chunks)

                    def window(u):
                        ss = chunk_info[u]["sents"]
                        if u != uid:
                            return ss[:MAX_EV_SENTS]
                        w0 = max(0, min(si - MAX_EV_SENTS // 2, len(ss) - MAX_EV_SENTS))
                        return ss[w0:w0 + MAX_EV_SENTS]
                    groups = [window(u) for u in ev_chunks]
                    nums, stems_, keys = set(), set(), set()
                    for g in groups:
                        for t in g:
                            nums.update(P.numbers(t))
                            stems_.update(P.content_stems(P.tokens(t)))
                            keys.add(norm_key(t))
                    return groups, nums, stems_, keys

                groups, ev_nums, ev_stems, ev_keys = build_ctx()
                made = []
                positives = [(s, "pos_orig")]
                rw = rewrite_positive(s, rng)
                if rw:
                    positives.append(rw)
                for ptext, ptype in positives:
                    made.append((ptext, 1, ptype))
                # negatives: least-used applicable type first
                opts = {}
                t = corrupt_number(s, rng, ev_nums)
                if t:
                    opts["neg_number"] = (t, "neg_number")
                t = corrupt_negation(s, rng)
                if t:
                    opts["neg_negation"] = (t, "neg_negation")
                f = corrupt_flip(s, rng, ev_stems)
                if f:
                    opts[f[1]] = f
                t = banks[ci["course"]].swap(s, rng, ev_stems)
                if t:
                    opts["neg_term_swap"] = (t, "neg_term_swap")
                t = corrupt_swap(s, rng)
                if t:
                    opts["neg_so_swap"] = (t, "neg_so_swap")
                # hard negative from a neighbouring passage of the same file
                hard = None
                for dj in rng.sample([-3, -2, -1, 1, 2, 3], 6):
                    j = pos_in_file + dj
                    if 0 <= j < len(fc):
                        nb = chunk_info[fc[j]]
                        for k in rng.sample(nb["clean"], len(nb["clean"])):
                            h = nb["sents"][k]
                            if norm_key(h) in ev_keys:
                                continue
                            hs = set(P.content_stems(P.tokens(h)))
                            if hs and len(hs & ev_stems) / len(hs) >= 0.75:
                                continue
                            hard = h
                            break
                    if hard:
                        break
                if hard:
                    opts["neg_hard"] = (hard, "neg_hard")
                for _ in range(len(positives)):
                    if not opts:
                        break
                    kmin = min(neg_counts[sp][k] for k in opts)
                    ks = [k for k in opts if neg_counts[sp][k] == kmin]
                    k = rng.choice(ks)
                    text, typ = opts.pop(k)
                    if text == s or norm_key(text) in ev_keys and typ != "neg_hard":
                        continue
                    neg_counts[sp][k] += 1
                    made.append((text, 0, typ))
                for ctx in range(N_CONTEXTS[sp]):
                    if ctx:
                        groups, ev_nums, ev_stems, ev_keys = build_ctx()
                    for text, lab, typ in made:
                        if ctx and lab == 0:
                            if norm_key(text) in ev_keys:
                                continue
                            if typ == "neg_hard":
                                hs = set(P.content_stems(P.tokens(text)))
                                if hs and len(hs & ev_stems) / len(hs) >= 0.75:
                                    continue
                        pairs.append({"split": sp, "label": lab, "type": typ,
                                      "claim": text, "src": s, "ev": groups,
                                      "course": ci["course"]})
    log("dupe-filtered val/test source sentences:", skipped_dupe)
    # balance labels within each split
    final = []
    for sp in ("train", "val", "test"):
        pp = [p for p in pairs if p["split"] == sp]
        pos = [p for p in pp if p["label"] == 1]
        neg = [p for p in pp if p["label"] == 0]
        n = min(len(pos), len(neg))
        rng.shuffle(pos)
        rng.shuffle(neg)
        final.extend(pos[:n] + neg[:n])
        log(sp, "pos", len(pos), "neg", len(neg), "-> balanced", 2 * n)
    rng.shuffle(final)
    # intern texts
    out_pairs = []
    for p in final:
        out_pairs.append({"split": p["split"], "label": p["label"], "type": p["type"],
                          "claim": tid(p["claim"]), "src": tid(p["src"]),
                          "ev": [[tid(t) for t in g] for g in p["ev"]],
                          "course": p["course"]})
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "pairs.json"), "w", encoding="utf-8") as f:
        json.dump({"pairs": out_pairs, "texts": texts}, f)
    # lexicon (train sentences only)
    keep = {w: c for w, c in lex_df.items() if c >= 2}
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, P.IDF_FILE), "w", encoding="utf-8") as f:
        json.dump({"n_docs": lex_n, "df": keep}, f)
    summ = {sp: {"pairs": sum(1 for p in out_pairs if p["split"] == sp),
                 "files": len(split_files[sp])} for sp in SPLIT_TARGET}
    summ["unique_texts"] = len(texts)
    tc = Counter((p["split"] + "|" + p["type"]) for p in out_pairs)
    summ["type_counts"] = dict(tc)
    with open(os.path.join(work, "gen_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    log("pairs", len(out_pairs), "unique texts", len(texts))
    # leakage-by-file check: every file belongs to exactly one split
    fs = defaultdict(set)
    for ci in chunk_info.values():
        fs[ci["file"]].add(ci["split"])
    overlap = [f for f, v in fs.items() if len(v) > 1]
    log("files appearing in >1 split:", len(overlap))
    assert not overlap


# ---------------------------------------------------------------------------
# Stage 2: embeddings (float16 memmap, normalised)
# ---------------------------------------------------------------------------

def stage_embed(work: str, limit: int | None = None):
    import torch
    torch.set_num_threads(3)
    with open(os.path.join(work, "pairs.json"), encoding="utf-8") as f:
        texts = json.load(f)["texts"]
    n = len(texts)
    from brain.features import SentenceTransformerEmbedder
    emb = SentenceTransformerEmbedder(cache_dir=None)
    emb._model.max_seq_length = P.MAX_SEQ_LEN
    dim = emb.dimension
    path = os.path.join(work, "emb.f16")
    prog = os.path.join(work, "emb.progress")
    need = n * dim * 2
    if os.path.exists(path) and os.path.getsize(path) < need:
        with open(path, "ab") as f:
            f.write(b"\0" * (need - os.path.getsize(path)))
    mode = "r+" if os.path.exists(path) else "w+"
    mm = np.memmap(path, dtype=np.float16, mode=mode, shape=(n, dim))
    start = int(open(prog).read()) if os.path.exists(prog) else 0
    B = 2048
    t0 = time.time()
    for i in range(start, n, B):
        blk = texts[i:i + B]
        v = emb.embed(blk)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        mm[i:i + len(blk)] = v.astype(np.float16)
        mm.flush()
        with open(prog, "w") as f:
            f.write(str(i + len(blk)))
        rate = (i + len(blk) - start) / (time.time() - t0)
        log("embedded %d/%d  %.0f sent/s  eta %.1f min" % (
            i + len(blk), n, rate, (n - i - len(blk)) / max(rate, 1e-9) / 60))
    with open(os.path.join(work, "emb.meta.json"), "w") as f:
        json.dump({"n": n, "dim": dim, "model": emb.model_name}, f)


def load_emb(work):
    meta = json.load(open(os.path.join(work, "emb.meta.json")))
    return np.memmap(os.path.join(work, "emb.f16"), dtype=np.float16, mode="r",
                     shape=(meta["n"], meta["dim"])), meta


# ---------------------------------------------------------------------------
# Stage 2b: stacked-rewrite augmentation.  Added after the first (blind) hard-set
# run showed rewrites were too mild and always positive: here rewrites are
# stacked (1-3 edits, wider synonym list) and ALSO corrupted, so "was rewritten"
# is no longer predictive of the label, and exact copies are halved.
# ---------------------------------------------------------------------------

SYN2 = [("important", "significant"), ("quickly", "rapidly"), ("fast", "quick"),
        ("ensure", "guarantee"), ("ensures", "guarantees"), ("assume", "suppose"),
        ("contains", "includes"), ("contain", "include"), ("approach", "strategy"),
        ("improve", "enhance"), ("improves", "enhances"), ("reduces", "lowers"),
        ("reduce", "lower"), 
        ("primarily", "mainly"), ("additional", "extra"), ("specific", "particular"),
        ("perform", "carry out"), ("performs", "carries out"), ("called", "termed"),
        ("represent", "denote"), ("represents", "denotes"), ("indicates", "signals"),
        ("gives", "provides"), ("give", "provide"), ("produce", "generate"),
        ("produces", "generates"), ("calculate", "compute"), ("calculates", "computes"),
        ("calculated", "computed"), ("approximately", "roughly"), ("describes", "explains"),
        ("obtained", "acquired"), ("examples", "instances"),
        ("example", "instance"), ("purpose", "goal"), 
        ("part", "component"), ("parts", "components"), ("idea", "concept"),
        ("ideas", "concepts"), ("handle", "manage"), ("handles", "manages"),
        ("simplifies", "eases"), ("changes", "modifies"), ("change", "modify"),
        ("finish", "complete"), ("finishes", "completes"), ("considered", "regarded"),
        
        ("typically", "normally"), ("whole", "entire")]
PHRASES = [("in order to", "to"), ("instead of", "rather than"), ("rather than", "instead of"),
           ("is equal to", "equals"), ("is known as", "is called"), ("is called", "is known as"),
           ("due to", "because of"), ("because of", "due to"), ("as well as", "and"),
           ("carries out", "performs"), ("is able to", "can"), ("is used to", "serves to"),
           ("a variety of", "various"), ("in addition to", "besides")]
_SYN2_MAP = dict(_SYN_MAP)
for _a, _b in SYN2:
    _SYN2_MAP.setdefault(_a, _b)
    _SYN2_MAP.setdefault(_b, _a)
_TRAIL = re.compile(r",\s+(?:and|which|while|as|so that|because|since)\s+[^,]+$")


def _multi_syn(s, rng, k=3):
    out, n = s, 0
    for _ in range(k):
        t = _sub_word(out, _SYN2_MAP, rng)
        if not t or t == out:
            break
        out, n = t, n + 1
    for a, b in rng.sample(PHRASES, len(PHRASES)):
        m = re.search(r"\b%s\b" % re.escape(a), out, re.I)
        if m:
            out = out[:m.start()] + _case_like(m.group(), b) + out[m.end():]
            n += 1
            break
    return (out, n) if n else None


def rewrite_stacked(s, rng):
    text = s
    ops = 0
    for _ in range(rng.choice([1, 2, 2, 3])):
        choice = rng.choice(["syn", "syn", "syn", "other", "trail"])
        new = None
        if choice == "syn":
            r = _multi_syn(text, rng)
            new = r[0] if r else None
        elif choice == "trail":
            m = _TRAIL.search(text)
            if m and len(text[:m.start()].split()) >= 6:
                new = text[:m.start()] + text[-1]
        else:
            r = rewrite_positive(text, rng)
            new = r[0] if r else None
        if new and new != text and len(new.split()) >= 6:
            text, ops = new, ops + 1
    return (text, ops) if ops and text != s else None


AUG_CAP = {"train": 30000, "val": 3500, "test": 800}
AUG_TYPES = ("pos_rw2",)


def stage_augment(work: str):
    base = os.path.join(work, "pairs_base.json")
    path = os.path.join(work, "pairs.json")
    if not os.path.exists(base):
        d = json.load(open(path, encoding="utf-8"))
        d["pairs"] = [p for p in d["pairs"] if p["type"] not in ("pos_mined", "neg_related")]
        json.dump(d, open(base, "w", encoding="utf-8"))
    data = json.load(open(base, encoding="utf-8"))
    pairs, texts = data["pairs"], data["texts"]
    n_base = len(texts)
    tid_of = {t: i for i, t in enumerate(texts)}
    rng = random.Random(SEED + 2)
    corpus = load_corpus()
    banks = {c: TermBank([x.text for x in ch]) for c, ch in corpus.items()}
    del corpus
    log("banks ready")

    def tid(t):
        i = tid_of.get(t)
        if i is None:
            i = len(texts)
            tid_of[t] = i
            texts.append(t)
        return i
    new = []
    negc = Counter()
    for sp in SPLIT_TARGET:
        srcs = [i for i, p in enumerate(pairs) if p["split"] == sp and p["type"] == "pos_orig"]
        rng.shuffle(srcs)
        srcs = srcs + srcs  # up to two different stacked rewrites per source sentence
        made = 0
        for i in srcs:
            if made >= AUG_CAP[sp]:
                break
            p = pairs[i]
            s = texts[p["claim"]]
            rw = rewrite_stacked(s, rng)
            if not rw:
                continue
            r = rw[0]
            nums, stems_, keys = set(), set(), set()
            for g in p["ev"]:
                for t in g:
                    x = texts[t]
                    nums.update(P.numbers(x))
                    stems_.update(P.content_stems(P.tokens(x)))
                    keys.add(norm_key(x))
            opts = {}
            t = corrupt_number(r, rng, nums)
            if t:
                opts["neg_number@rw"] = t
            t = corrupt_negation(r, rng)
            if t:
                opts["neg_negation@rw"] = t
            f = corrupt_flip(r, rng, stems_)
            if f:
                opts[f[1] + "@rw"] = f[0]
            t = banks[p["course"]].swap(r, rng, stems_)
            if t:
                opts["neg_term_swap@rw"] = t
            t = corrupt_swap(r, rng)
            if t:
                opts["neg_so_swap@rw"] = t
            opts = {k: v for k, v in opts.items() if v != r and norm_key(v) not in keys}
            if not opts:
                continue
            kmin = min(negc[(sp, k)] for k in opts)
            k = rng.choice([k for k in opts if negc[(sp, k)] == kmin])
            negc[(sp, k)] += 1
            new.append({"split": sp, "label": 1, "type": "pos_rw2", "claim": tid(r),
                        "src": p["claim"], "ev": p["ev"], "course": p["course"]})
            new.append({"split": sp, "label": 0, "type": k, "claim": tid(opts[k]),
                        "src": p["claim"], "ev": p["ev"], "course": p["course"]})
            made += 1
        log(sp, "augmented", made)
    # halve exact copies (and an equal number of ORIGINAL negatives, to stay balanced)
    keep = []
    drop_neg = Counter()
    for sp in SPLIT_TARGET:
        po = [i for i, p in enumerate(pairs) if p["split"] == sp and p["type"] == "pos_orig"]
        ng = [i for i, p in enumerate(pairs) if p["split"] == sp and p["label"] == 0]
        rng.shuffle(po)
        rng.shuffle(ng)
        k = len(po) // 2
        drop = set(po[:k]) | set(ng[:k])
        keep.extend(i for i in range(len(pairs)) if pairs[i]["split"] == sp and i not in drop)
    final = [pairs[i] for i in sorted(keep)] + new
    for sp in SPLIT_TARGET:
        pos = sum(1 for p in final if p["split"] == sp and p["label"] == 1)
        neg = sum(1 for p in final if p["split"] == sp and p["label"] == 0)
        log(sp, "pos", pos, "neg", neg)
    data["pairs"], data["texts"] = final, texts
    json.dump(data, open(path, "w", encoding="utf-8"))
    log("new texts to embed:", len(texts) - n_base, "total pairs", len(final))
    # make the embedder resume from the old end
    with open(os.path.join(work, "emb.progress"), "w") as f:
        f.write(str(n_base))
    if os.path.exists(os.path.join(work, "emb.meta.json")):
        os.remove(os.path.join(work, "emb.meta.json"))


# ---------------------------------------------------------------------------
# Stage 3: per-pair features
# ---------------------------------------------------------------------------

def stage_feat(work: str):
    data = json.load(open(os.path.join(work, "pairs.json"), encoding="utf-8"))
    pairs, texts = data["pairs"], data["texts"]
    emb, meta = load_emb(work)
    lex = P.Lexicon.from_json(json.load(open(os.path.join(MODEL_DIR, P.IDF_FILE))))
    n = len(pairs)
    best = np.zeros(n, dtype=np.int32)
    scal = np.zeros((n, P.N_SCALARS), dtype=np.float32)
    t0 = time.time()
    for i, p in enumerate(pairs):
        tids = [t for g in p["ev"] for t in g]
        V = np.asarray(emb[tids], dtype=np.float32)
        u = np.asarray(emb[p["claim"]], dtype=np.float32)
        cs = V @ u
        order = np.argsort(-cs)
        b = int(order[0])
        c2 = float(cs[order[1]]) if len(order) > 1 else 0.0
        best[i] = tids[b]
        vec, _, _ = P.analyse(texts[p["claim"]], texts[tids[b]], [texts[t] for t in tids],
                              lex, float(cs[b]), c2)
        scal[i] = vec
        if i % 20000 == 0:
            log("features", i, n, "%.0fs" % (time.time() - t0))
    np.savez(os.path.join(work, "feat.npz"), best=best, scal=scal)


# ---------------------------------------------------------------------------
# Stage 4: train MLP
# ---------------------------------------------------------------------------

def roc_auc(y, s) -> float:
    """Rank-based AUC (from scratch)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    r = np.arange(1, len(s) + 1, dtype=np.float64)
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    ranks[order] = r
    npos = int((y == 1).sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def prf(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if pr == pr and rc == rc and pr + rc else 0.0
    return pr, rc, f1


def calibrate(y, s, target=P_TARGET, min_k=100):
    """Lowest threshold whose 'supported' precision on y,s is >= target."""
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    prec = tp / k
    ok = np.where((prec >= target) & (k >= min_k))[0]
    # only cut at score boundaries
    best = None
    for idx in ok[::-1]:
        if idx + 1 == len(ss) or ss[idx] != ss[idx + 1]:
            best = idx
            break
    if best is None:
        return None
    thr = float(ss[best])
    return thr


def best_acc_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    accs = [((s >= t).astype(int) == y).mean() for t in cands]
    return float(cands[int(np.argmax(accs))])


class Batches:
    def __init__(self, emb, pairs, feat, idx, cfg):
        self.emb, self.pairs, self.feat, self.idx, self.cfg = emb, pairs, feat, idx, cfg
        self.c = np.array([pairs[i]["claim"] for i in idx], dtype=np.int64)
        self.b = feat["best"][idx].astype(np.int64)
        self.s = feat["scal"][idx]
        self.y = np.array([pairs[i]["label"] for i in idx], dtype=np.float32)

    def get(self, sel):
        u = np.asarray(self.emb[self.c[sel]], dtype=np.float32)
        v = np.asarray(self.emb[self.b[sel]], dtype=np.float32)
        return P.make_inputs(u, v, self.s[sel], self.cfg), self.y[sel]


def stage_train(work: str):
    import torch
    import torch.nn as nn
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    data = json.load(open(os.path.join(work, "pairs.json"), encoding="utf-8"))
    pairs = data["pairs"]
    emb, meta = load_emb(work)
    feat = np.load(os.path.join(work, "feat.npz"))
    feat = {"best": feat["best"], "scal": feat["scal"]}
    idx = {sp: np.array([i for i, p in enumerate(pairs) if p["split"] == sp]) for sp in SPLIT_TARGET}
    tr = feat["scal"][idx["train"]]
    d = meta["dim"]
    cfg = {"emb_dim": d, "uv_scale": float(d), "ad_scale": float(math.sqrt(d)),
           "scalar_mean": tr.mean(0).tolist(),
           "scalar_std": np.maximum(tr.std(0), 1e-3).tolist(),
           "scalar_names": P.SCALAR_NAMES, "hidden": [512, 128],
           "in_dim": 2 * d + P.N_SCALARS, "embedding_model": meta["model"]}
    net = P.build_mlp(cfg["in_dim"], tuple(cfg["hidden"]), 0.25)
    nparams = sum(p.numel() for p in net.parameters())
    log("MLP params", nparams)
    assert nparams < 1_000_000
    sets = {sp: Batches(emb, pairs, feat, idx[sp], cfg) for sp in idx}
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.RandomState(SEED)

    def predict(bs, bsz=4096):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(bs.y), bsz):
                x, _ = bs.get(np.arange(i, min(i + bsz, len(bs.y))))
                out.append(torch.sigmoid(net(torch.from_numpy(x))[:, 0]).numpy())
        return np.concatenate(out)

    best_loss, best_state, bad, hist = 1e9, None, 0, []
    ntr = len(sets["train"].y)
    for ep in range(60):
        net.train()
        perm = rng.permutation(ntr)
        tl = 0.0
        for i in range(0, ntr, 256):
            sel = perm[i:i + 256]
            x, y = sets["train"].get(sel)
            opt.zero_grad()
            loss = loss_fn(net(torch.from_numpy(x))[:, 0], torch.from_numpy(y))
            loss.backward()
            opt.step()
            tl += float(loss) * len(sel)
        pv = predict(sets["val"])
        yv = sets["val"].y
        vl = float(-np.mean(yv * np.log(np.clip(pv, 1e-7, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-7, 1))))
        va = float(((pv >= 0.5) == (yv == 1)).mean())
        hist.append({"epoch": ep + 1, "train_loss": tl / ntr, "val_loss": vl, "val_acc": va})
        log("epoch %d train %.4f val_loss %.4f val_acc %.4f" % (ep + 1, tl / ntr, vl, va))
        if vl < best_loss - 1e-4:
            best_loss, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state)
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(best_state, os.path.join(MODEL_DIR, P.WEIGHTS_FILE))
    cfg["threshold"] = 0.5  # provisional; set in eval after calibration
    cfg["params"] = nparams
    cfg["history"] = hist
    cfg["best_val_loss"] = best_loss
    with open(os.path.join(MODEL_DIR, P.CONFIG_FILE), "w") as f:
        json.dump(cfg, f)
    for sp in idx:
        np.save(os.path.join(work, "prob_%s.npy" % sp), predict(sets[sp]))


# ---------------------------------------------------------------------------
# Stage 5: calibration + evaluation + report
# ---------------------------------------------------------------------------

def method_summary(y_val, s_val, y_te, s_te, types_te, name):
    out = {"name": name, "auc_test": roc_auc(y_te, s_te)}
    t_acc = best_acc_threshold(y_val, s_val)
    pred = (s_te >= t_acc).astype(int)
    pr, rc, f1 = prf(y_te, pred)
    out.update({"acc_best_thr": float((pred == y_te).mean()), "thr_best_acc": t_acc,
                "precision_best_thr": pr, "recall_best_thr": rc, "f1_best_thr": f1})
    t95 = calibrate(y_val, s_val)
    out["p95_reachable_on_val"] = t95 is not None
    if t95 is not None:
        pv = (s_val >= t95).astype(int)
        pred95 = (s_te >= t95).astype(int)
        prv, rcv, _ = prf(y_val, pv)
        pr, rc, f1 = prf(y_te, pred95)
        out.update({"thr_p95": t95, "val_precision": prv, "val_recall": rcv,
                    "test_precision_p95": pr, "test_recall_p95": rc,
                    "test_acc_p95": float((pred95 == y_te).mean())})
        per = {}
        for t in sorted(set(types_te)):
            m = np.array([x == t for x in types_te])
            correct = (pred95[m] == y_te[m]).mean()
            per[t] = {"n": int(m.sum()), "correct": float(correct)}
        out["per_type_correct"] = per
    return out


def stage_eval(work: str):
    import torch
    torch.set_num_threads(3)
    data = json.load(open(os.path.join(work, "pairs.json"), encoding="utf-8"))
    pairs, texts = data["pairs"], data["texts"]
    emb, meta = load_emb(work)
    feat = np.load(os.path.join(work, "feat.npz"))
    scal = feat["scal"]
    names = {n: i for i, n in enumerate(P.SCALAR_NAMES)}
    idx = {sp: np.array([i for i, p in enumerate(pairs) if p["split"] == sp]) for sp in SPLIT_TARGET}
    prob = {sp: np.load(os.path.join(work, "prob_%s.npy" % sp)) for sp in idx}
    Y = {sp: np.array([pairs[i]["label"] for i in idx[sp]]) for sp in idx}
    T = {sp: [pairs[i]["type"] for i in idx[sp]] for sp in idx}
    miss = {sp: scal[idx[sp], names["num_missing_all"]] for sp in idx}
    system = {sp: np.where(miss[sp] > 0, np.minimum(prob[sp], 0.05), prob[sp]) for sp in idx}
    cosine = {sp: scal[idx[sp], names["cos_best"]] for sp in idx}
    contain = {sp: scal[idx[sp], names["contain_all"]] for sp in idx}

    # claim-only baselines (fit on train claims only)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    cl_text = {sp: [texts[pairs[i]["claim"]] for i in idx[sp]] for sp in idx}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True)
    Xtr = vec.fit_transform(cl_text["train"])
    lr = LogisticRegression(C=2.0, max_iter=300)
    lr.fit(Xtr, Y["train"])
    claim_tfidf = {sp: lr.predict_proba(vec.transform(cl_text[sp]))[:, 1] for sp in idx}

    def cl_emb(sp):
        ids = [pairs[i]["claim"] for i in idx[sp]]
        e = np.asarray(emb[ids], dtype=np.float32)
        ln = np.array([[math.log1p(len(texts[t].split()))] for t in ids], dtype=np.float32)
        return np.hstack([e, ln])
    lr2 = LogisticRegression(C=1.0, max_iter=400)
    lr2.fit(cl_emb("train"), Y["train"])
    claim_emb = {sp: lr2.predict_proba(cl_emb(sp))[:, 1] for sp in idx}

    methods = {"model_system": system, "model_only": prob, "cosine_threshold": cosine,
               "word_containment": contain, "claim_only_tfidf": claim_tfidf,
               "claim_only_minilm": claim_emb}
    summaries = {}
    for name, sc in methods.items():
        summaries[name] = method_summary(Y["val"], sc["val"], Y["test"], sc["test"], T["test"], name)
        log(name, {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in summaries[name].items() if k != "per_type_correct"})

    # shipped threshold: calibrated on val for the full system
    thr = summaries["model_system"].get("thr_p95")
    cfg = json.load(open(os.path.join(MODEL_DIR, P.CONFIG_FILE)))
    if thr is None:
        thr = best_acc_threshold(Y["val"], system["val"])
        log("WARNING: precision 0.95 unreachable on val; using best-accuracy threshold")
    cfg["threshold"] = float(thr)
    cfg["threshold_target"] = {"precision_supported": P_TARGET,
                               "reached_on_val": bool(summaries["model_system"]["p95_reachable_on_val"])}
    with open(os.path.join(MODEL_DIR, P.CONFIG_FILE), "w") as f:
        json.dump(cfg, f)

    # train/serve skew check: real runtime path vs offline probs on test pairs
    from brain.features import SentenceTransformerEmbedder
    embedder = SentenceTransformerEmbedder(cache_dir=None)
    embedder._model.max_seq_length = P.MAX_SEQ_LEN
    gate = P.ProofGate(embedder=embedder, model_dir=MODEL_DIR)
    rng = random.Random(SEED)
    samp = rng.sample(range(len(idx["test"])), 300)
    agree, mx = 0, 0.0
    for k in samp:
        p = pairs[idx["test"][k]]
        passages = ["\n".join(texts[t] for t in g) for g in p["ev"]]
        r = gate.verify_many([texts[p["claim"]]], passages)[0]
        off = system["test"][k]
        agree += int((r["verdict"] == "supported") == (off >= thr))
        mx = max(mx, abs(r["score"] - off))
    skew = {"n": len(samp), "verdict_agreement": agree / len(samp), "max_abs_score_diff": mx}
    log("skew check", skew)

    # hard set (never tuned on)
    hard = [json.loads(l) for l in open(HARD_SET, encoding="utf-8") if l.strip()]
    hres = eval_hard(hard, gate, embedder, summaries, vec, lr, lr2, cfg, emb, work)

    # latency
    lat = measure_latency(gate, pairs, idx["test"], texts)

    # leakage: label vs claim-only
    leak = {
        "claim_only_tfidf_test_acc": summaries["claim_only_tfidf"]["acc_best_thr"],
        "claim_only_tfidf_test_auc": summaries["claim_only_tfidf"]["auc_test"],
        "claim_only_minilm_test_acc": summaries["claim_only_minilm"]["acc_best_thr"],
        "claim_only_minilm_test_auc": summaries["claim_only_minilm"]["auc_test"],
    }
    gen = json.load(open(os.path.join(work, "gen_summary.json")))
    split_counts = {sp: {"pairs": int(len(idx[sp])), "positive": int(Y[sp].sum()),
                         "negative": int(len(idx[sp]) - Y[sp].sum())} for sp in idx}
    type_counts = {sp: dict(Counter(T[sp])) for sp in idx}
    uniq = {sp: {"unique_claim_texts": len({pairs[i]["claim"] for i in idx[sp]}),
                 "unique_source_sentences": len({pairs[i]["src"] for i in idx[sp]}),
                 "courses": dict(Counter(pairs[i]["course"] for i in idx[sp]))} for sp in idx}
    card = {
        "model": "proof_mlp", "format_version": 1,
        "embedding_model": meta["model"], "params": cfg["params"],
        "threshold": cfg["threshold"], "threshold_target": cfg["threshold_target"],
        "feature_names": P.SCALAR_NAMES, "epochs_run": len(cfg["history"]),
        "best_val_loss": cfg["best_val_loss"],
        "data": {"split": "by source file (no file in more than one split)",
                 "pairs_total": int(sum(len(v) for v in idx.values())),
                 "per_split": split_counts, "uniqueness": uniq, "type_counts": type_counts,
                 "unique_texts_embedded": gen["unique_texts"],
                 "generator_summary": gen},
        "synthetic_test": summaries, "leakage_check": leak, "skew_check": skew,
        "hard_set": hres, "latency": lat,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "limitations": LIMITATIONS,
    }
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1, default=lambda o: None if o != o else float(o))
    write_md(card)
    log("wrote report")


LIMITATIONS = [
    "Trained on synthetic corruptions of corpus sentences; the hand-written hard set is the honest estimate and is reported separately.",
    "Cannot do multi-sentence reasoning: evidence is matched sentence by sentence (best-matching sentence plus union-level lexical features).",
    "A claim supported only by combining two sentences may be flagged unsupported (false withholding is the safe failure).",
    "Subtle semantic errors (wrong causal direction, necessary vs sufficient, swapped definitions) are only weakly detected.",
    "Numbers rule is purely lexical: a number that appears elsewhere in a passage counts as present.",
    "English prose only; tables, code and formulas are out of distribution.",
]


def eval_hard(hard, gate, embedder, summaries, vec, lr, lr2, cfg, emb, work):
    y = np.array([h["label"] for h in hard])
    claims = [h["claim"] for h in hard]
    scores, verdicts, rows = [], [], []
    lex = gate.lex
    cos_s, con_s, rule_s = [], [], []
    for h in hard:
        r = gate.verify_many([h["claim"]], [h["passage"]])[0]
        scores.append(r["score"])
        verdicts.append(int(r["verdict"] == "supported"))
        sents = P.split_sentences(h["passage"])
        E = embedder.embed([h["claim"]] + sents)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        cs = E[1:] @ E[0]
        cos_s.append(float(cs.max()))
        cst = set(P.content_stems(P.tokens(h["claim"])))
        est = set()
        for s in sents:
            est.update(P.content_stems(P.tokens(s)))
        con_s.append(len(cst & est) / len(cst) if cst else 1.0)
        rows.append({"id": h.get("id"), "topic": h.get("topic"), "label": h["label"],
                     "verdict": r["verdict"], "score": r["score"], "reasons": r["reasons"]})
    scores = np.array(scores)
    verdicts = np.array(verdicts)
    out = {"n": len(hard), "positives": int(y.sum()), "negatives": int(len(y) - y.sum()),
           "note": "hand-authored, never tuned on; threshold taken from synthetic val"}
    pr, rc, f1 = prf(y, verdicts)
    out["model_system"] = {"accuracy": float((verdicts == y).mean()), "precision_supported": pr,
                           "recall_supported": rc, "f1": f1, "auc": roc_auc(y, scores),
                           "withheld_wrongly": int(((y == 1) & (verdicts == 0)).sum()),
                           "let_through_wrongly": int(((y == 0) & (verdicts == 1)).sum())}
    # per topic
    per_topic = {}
    for t in sorted(set(h["topic"] for h in hard)):
        m = np.array([h["topic"] == t for h in hard])
        per_topic[t] = {"n": int(m.sum()), "accuracy": float((verdicts[m] == y[m]).mean())}
    out["per_topic_accuracy"] = per_topic
    for name, sc in (("cosine_threshold", np.array(cos_s)), ("word_containment", np.array(con_s))):
        s = summaries[name]
        entry = {"auc": roc_auc(y, sc)}
        for tag, key in (("at_synthetic_p95_thr", "thr_p95"), ("at_synthetic_best_acc_thr", "thr_best_acc")):
            if key in s:
                pred = (sc >= s[key]).astype(int)
                p_, r_, f_ = prf(y, pred)
                entry[tag] = {"threshold": s[key], "accuracy": float((pred == y).mean()),
                              "precision_supported": p_, "recall_supported": r_}
        out[name] = entry
    ct = vec.transform(claims)
    for name, sc in (("claim_only_tfidf", lr.predict_proba(ct)[:, 1]),):
        s = summaries[name]
        pred = (sc >= s["thr_best_acc"]).astype(int)
        p_, r_, _ = prf(y, pred)
        out[name] = {"auc": roc_auc(y, sc), "accuracy": float((pred == y).mean()),
                     "precision_supported": p_, "recall_supported": r_}
    ce = embedder.embed(claims)
    ce = ce / np.maximum(np.linalg.norm(ce, axis=1, keepdims=True), 1e-9)
    ln = np.array([[math.log1p(len(c.split()))] for c in claims], dtype=np.float32)
    sc = lr2.predict_proba(np.hstack([ce, ln]))[:, 1]
    s = summaries["claim_only_minilm"]
    pred = (sc >= s["thr_best_acc"]).astype(int)
    p_, r_, _ = prf(y, pred)
    out["claim_only_minilm"] = {"auc": roc_auc(y, sc), "accuracy": float((pred == y).mean()),
                                "precision_supported": p_, "recall_supported": r_}
    # rules-only mode on the hard set
    rg = P.ProofGate(model_dir=os.path.join(work, "_nomodel"))
    rg.lex = gate.lex
    rv = np.array([int(rg.verify_many([h["claim"]], [h["passage"]])[0]["verdict"] == "supported") for h in hard])
    p_, r_, f_ = prf(y, rv)
    out["rules_only"] = {"accuracy": float((rv == y).mean()), "precision_supported": p_,
                         "recall_supported": r_}
    out["items"] = rows
    return out


def measure_latency(gate, pairs, test_idx, texts):
    rng = random.Random(7)
    times = []
    cl_times = []
    for trial in range(12):
        chosen = rng.sample(list(test_idx), 8)
        passages = []
        claims = []
        for i in chosen:
            p = pairs[i]
            passages.append("\n".join(texts[t] for t in p["ev"][0]))
            claims.append(texts[p["claim"]] if pairs[i]["label"] == 1 else texts[p["src"]])
        answer = " ".join(c if c.endswith((".", "?", "!")) else c + "." for c in claims)
        t0 = time.perf_counter()
        gate.verify_many(split_claims_safe(answer), passages)
        dt = (time.perf_counter() - t0) * 1000
        (cl_times if trial == 0 else times).append(dt)
    # warm = embedding cache for the same passages is NOT reused across trials (new passages)
    return {"first_call_ms_cold_embed_cache": cl_times[0],
            "median_ms_8claims_8passages": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "n_trials": len(times),
            "note": "new random passages every trial (no passage-embedding cache hits); threads=3; CPU shared with other jobs"}


def split_claims_safe(a):
    return P.split_claims(a)


def write_md(card):
    hs = card["hard_set"]
    syn = card["synthetic_test"]
    L = []
    L.append("# Proof Gate model card\n")
    L.append("Decides, per sentence of a tutor answer, whether it is supported by the retrieved passages; unsupported sentences are withheld.\n")
    L.append("## Hard set (hand-written, 60 items) - the honest number\n")
    m = hs["model_system"]
    L.append(f"Never tuned on. Threshold {card['threshold']:.3f} calibrated on synthetic val for P(supported)>=0.95.\n")
    L.append("| System | Accuracy | Precision (supported) | Recall (supported) | AUC |")
    L.append("|---|---|---|---|---|")
    L.append(f"| **Proof Gate (model + number rule)** | {m['accuracy']:.3f} | {m['precision_supported']:.3f} | {m['recall_supported']:.3f} | {m['auc']:.3f} |")
    for n in ("cosine_threshold", "word_containment"):
        e = hs[n]
        a = e.get("at_synthetic_p95_thr")
        if a:
            L.append(f"| {n} (P95 thr from synthetic val) | {a['accuracy']:.3f} | {a['precision_supported']:.3f} | {a['recall_supported']:.3f} | {e['auc']:.3f} |")
    for n in ("claim_only_tfidf", "claim_only_minilm"):
        e = hs[n]
        L.append(f"| {n} | {e['accuracy']:.3f} | {e['precision_supported']:.3f} | {e['recall_supported']:.3f} | {e['auc']:.3f} |")
    e = hs["rules_only"]
    L.append(f"| rules only (no model) | {e['accuracy']:.3f} | {e['precision_supported']:.3f} | {e['recall_supported']:.3f} | - |")
    L.append(f"\nLet through wrongly: {m['let_through_wrongly']} of {hs['negatives']} unsupported items; withheld wrongly: {m['withheld_wrongly']} of {hs['positives']} supported items.\n")
    L.append("Per topic accuracy: " + ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in hs["per_topic_accuracy"].items()) + "\n")
    L.append("## Synthetic held-out test (split by source file)\n")
    d = card["data"]
    L.append("Pairs: " + ", ".join(f"{k} {v['pairs']}" for k, v in d["per_split"].items()) + f" (total {d['pairs_total']}); labels balanced; unique texts embedded: {d['unique_texts_embedded']}.\n")
    L.append("| Method | Test acc @ best-acc thr | AUC | Precision @ P95-thr | Recall @ P95-thr |")
    L.append("|---|---|---|---|---|")
    for n, s in syn.items():
        if s["p95_reachable_on_val"]:
            L.append(f"| {n} | {s['acc_best_thr']:.3f} | {s['auc_test']:.3f} | {s['test_precision_p95']:.3f} | {s['test_recall_p95']:.3f} |")
        else:
            L.append(f"| {n} | {s['acc_best_thr']:.3f} | {s['auc_test']:.3f} | unreachable | unreachable |")
    L.append("\n### Per corruption type (fraction judged correctly at each method's P95 threshold)\n")
    types = sorted(syn["model_system"].get("per_type_correct", {}))
    ms = [n for n in syn if syn[n]["p95_reachable_on_val"]]
    L.append("| Type | n | " + " | ".join(ms) + " |")
    L.append("|---|---|" + "---|" * len(ms))
    for t in types:
        n = syn["model_system"]["per_type_correct"][t]["n"]
        L.append(f"| {t} | {n} | " + " | ".join(f"{syn[x]['per_type_correct'][t]['correct']:.3f}" for x in ms) + " |")
    lk = card["leakage_check"]
    L.append("\n## Leakage check (claim only, no evidence)\n")
    L.append(f"TF-IDF logistic regression on the claim alone: test acc {lk['claim_only_tfidf_test_acc']:.3f}, AUC {lk['claim_only_tfidf_test_auc']:.3f}. MiniLM-embedding logistic regression on the claim alone: acc {lk['claim_only_minilm_test_acc']:.3f}, AUC {lk['claim_only_minilm_test_auc']:.3f}. Chance is 0.5.\n")
    L.append(f"Train/serve skew check (runtime path vs offline features, {card['skew_check']['n']} test pairs): verdict agreement {card['skew_check']['verdict_agreement']:.3f}, max score diff {card['skew_check']['max_abs_score_diff']:.4f}.\n")
    la = card["latency"]
    L.append(f"## Latency\n8-claim answer, 8 passages, one embedding batch: median {la['median_ms_8claims_8passages']:.0f} ms, p95 {la['p95_ms']:.0f} ms ({la['note']}).\n")
    L.append("## Limitations\n")
    for x in card["limitations"]:
        L.append("- " + x)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["gen", "embed", "augment", "feat", "train", "eval", "all"])
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    stages = ["gen", "embed", "augment", "feat", "train", "eval"] if a.stage == "all" else [a.stage]
    for s in stages:
        log("== stage", s)
        {"gen": stage_gen, "embed": stage_embed, "augment": stage_augment, "feat": stage_feat,
         "train": stage_train, "eval": stage_eval}[s](a.work)


if __name__ == "__main__":
    main()
