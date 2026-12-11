"""Proof Gate: decide, sentence by sentence, whether a tutor answer is actually
supported by the retrieved course passages, so unsupported claims are withheld.

Pipeline (all local, CPU-only, offline):
  1. split_claims(answer)         -> one claim per sentence, [n] marks stripped
  2. evidence = every sentence of every retrieved passage
  3. best-matching evidence sentence per claim (MiniLM cosine, or lexical
     containment when no model is available)
  4. evidence-vs-claim features (MiniLM u*v and |u-v|, cosine, content-word
     containment, numbers missing, negation / quantifier / antonym mismatch,
     rare-term misses, n-gram overlap, word-order inversion)
  5. a small torch MLP -> support probability; calibrated threshold from the
     model card.  A number in the claim that is absent from every passage is
     ALWAYS unsupported (deterministic rule, applied on top of the model).

If the model files are missing the module falls back to deterministic rules and
says so through the "mode" field.  Passage text is treated strictly as data.
The trained model is a plain state_dict loaded with weights_only=True (no
pickle).  Feature code here is shared with brain/proof_train.py so training and
serving can never drift apart.
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from functools import lru_cache

import numpy as np

MODEL_SUBDIR = os.path.join("models", "proof")
WEIGHTS_FILE = "proof_mlp.pt"
CONFIG_FILE = "proof_config.json"
IDF_FILE = "proof_idf.json"
REPORT_FILE = os.path.join("reports", "proof_gate.json")
MAX_SEQ_LEN = 128  # embedder truncation used in training and serving

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_CITE_RE = re.compile(r"\s*\[\s*\d+(?:\s*[,;\-–]\s*\d+)*\s*\]")
_BULLET_RE = re.compile(r"^\s*(?:[-*•●]|\d{1,2}[.)])\s+")
_ABBREV = {"e.g", "i.e", "fig", "figs", "vs", "etc", "dr", "mr", "mrs", "ms",
           "no", "eq", "eqs", "sec", "ch", "cf", "approx", "prof", "al", "st",
           "jr", "sr", "inc", "def", "thm", "ex", "p", "pp"}
_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list:
    """Sentence splitter tolerant of abbreviations, bullets and newlines."""
    out = []
    for block in re.split(r"\n+", text or ""):
        block = _BULLET_RE.sub("", block)
        block = re.sub(r"\s+", " ", block).strip()
        if not block:
            continue
        pieces = _SPLIT_RE.split(block)
        merged = []
        for p in pieces:
            if merged:
                prev = merged[-1]
                last = prev.rstrip(".!?\"')]").split(" ")[-1].lower()
                if (last in _ABBREV or (len(last) == 1 and last.isalpha())) \
                        and prev.endswith("."):
                    merged[-1] = prev + " " + p
                    continue
            merged.append(p)
        out.extend(m.strip() for m in merged if m.strip())
    return out


def split_claims(answer: str) -> list:
    """Split a tutor answer into claim sentences, citation marks removed."""
    cleaned = _CITE_RE.sub("", answer or "")
    claims = []
    for s in split_sentences(cleaned):
        s = re.sub(r"\s+([.,;:!?])", r"\1", s).strip()
        if len(re.findall(r"[A-Za-z0-9]+", s)) >= 2:
            claims.append(s)
    return claims


STOP = frozenset("""a an the of to in on at by for with from as is are was were be been being
this that these those it its and or but if then than so such can may might will would shall should
could do does did done has have had having not no nor also into over under about between among
which who whom whose what when where why how there their they them we our you your he she his her
i me my us up out off per via each every any all both either neither more most less least very
just only own same other another some many much few than too s t""".split())

_NUMWORDS = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
             "seven": "7", "eight": "8", "nine": "9", "ten": "10",
             "eleven": "11", "twelve": "12", "twenty": "20", "thirty": "30",
             "hundred": "100", "thousand": "1000"}  # 'zero'/'half'/'double' are too ambiguous
_NUM_RE = re.compile(r"(?<![A-Za-z_])\d+(?:[.,]\d+)*(?![A-Za-z_])")
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?")

NEG_WORDS = frozenset({"not", "no", "never", "cannot", "neither", "nor", "none",
                       "without", "unable", "nothing", "nobody", "isnt", "doesnt",
                       "dont", "cant", "wont", "arent", "wasnt", "werent",
                       "shouldnt", "cannot", "hasnt", "havent", "didnt",
                       "doesn't", "isn't", "don't", "can't", "won't", "aren't",
                       "wasn't", "weren't", "shouldn't", "hasn't", "haven't",
                       "didn't", "n't"})

QUANT_CATS = {
    "universal": {"all", "every", "each", "always", "entire", "everything",
                  "everyone", "any", "whenever", "both"},
    "none": {"none", "never", "neither", "nothing", "nobody"},
    "some": {"some", "sometimes", "several", "few", "certain", "occasionally",
             "somewhat", "partially", "partly"},
    "most": {"most", "many", "often", "usually", "generally", "typically",
             "frequently", "commonly", "mostly"},
    "only": {"only", "exclusively", "solely", "merely", "just"},
    "must": {"must", "required", "mandatory", "necessarily", "necessary"},
    "may": {"may", "might", "optional", "possibly", "perhaps", "could"},
}
_QUANT_WORD2CAT = {w: c for c, ws in QUANT_CATS.items() for w in ws}

# antonym pairs the FEATURE extractor knows about (the data generator knows a
# superset, see proof_train.py, so some corruptions are invisible to this list)
ANTONYMS = [
    ("always", "never"), ("more", "less"), ("more", "fewer"), ("before", "after"),
    ("increase", "decrease"), ("increases", "decreases"), ("increasing", "decreasing"),
    ("greater", "less"), ("larger", "smaller"), ("higher", "lower"),
    ("maximum", "minimum"), ("max", "min"), ("first", "last"), ("true", "false"),
    ("same", "different"), ("must", "may"), ("inside", "outside"),
    ("above", "below"), ("add", "remove"), ("positive", "negative"),
    ("even", "odd"), ("finite", "infinite"), ("upper", "lower"),
    ("public", "private"), ("static", "dynamic"), ("all", "none"),
    ("all", "some"), ("and", "or"), ("can", "cannot"), ("increased", "decreased"),
    ("most", "least"), ("greatest", "smallest"), ("top", "bottom"),
    ("allow", "prevent"), ("allows", "prevents"), ("open", "close"),
]
_ANT = {}
for _a, _b in ANTONYMS:
    _ANT.setdefault(_a, set()).add(_b)
    _ANT.setdefault(_b, set()).add(_a)


def stem(w: str) -> str:
    """Crude suffix stripper, enough to match uses/used/using."""
    if len(w) <= 3 or w.isdigit():
        return w
    for suf in ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)]
            if suf == "ies":
                base += "y"
            return base
    return w


@lru_cache(maxsize=400000)
def tokens(text: str) -> tuple:
    t = norm_text(text).lower().replace("’", "'")
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"'s\b", "", t)
    return tuple(_WORD_RE.findall(t))


def content_stems(toks) -> list:
    return [stem(w) for w in toks if w not in STOP and (len(w) > 2 or w.isdigit())]


def _canon_number(s: str) -> str:
    s = s.replace(",", "")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) and abs(f) < 1e15 else ("%g" % f)


@lru_cache(maxsize=400000)
def numbers(text: str) -> tuple:
    """Canonical numbers in text (digits and small number words)."""
    t = norm_text(text)
    out = [_canon_number(m.group()) for m in _NUM_RE.finditer(t)]
    for w in re.findall(r"[A-Za-z]+", t.lower()):
        if w in _NUMWORDS:
            out.append(_NUMWORDS[w])
    return tuple(out)


def _ngrams(seq: list, n: int) -> set:
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


# ---------------------------------------------------------------------------
# Feature extraction (shared with training)
# ---------------------------------------------------------------------------

SCALAR_NAMES = [
    "cos_best", "cos_gap", "contain_best", "contain_all", "idf_contain_best",
    "idf_contain_all", "bigram_best", "trigram_best", "cbigram_all",
    "order_inv", "num_missing_all", "num_missing_best", "claim_num_cnt",
    "neg_claim_only", "neg_evid_only", "quant_claim_only", "quant_evid_only",
    "antonym_hits", "rare_missing_cnt", "rare_missing_frac", "claim_len",
    "len_ratio",
]
N_SCALARS = len(SCALAR_NAMES)
RARE_DF_FRAC = 0.0002  # stems in fewer than this fraction of corpus sentences are "rare"


class Lexicon:
    """Corpus statistics used for idf weighting and rare-term detection."""

    def __init__(self, df: dict | None = None, n_docs: int = 1):
        self.df = df or {}
        self.n_docs = max(1, n_docs)
        self._rare_cut = max(2, int(RARE_DF_FRAC * self.n_docs))

    def idf(self, stem_: str) -> float:
        d = self.df.get(stem_, 0)
        return math.log((self.n_docs + 1) / (d + 1)) + 1.0

    def is_rare(self, stem_: str) -> bool:
        return self.df.get(stem_, 0) <= self._rare_cut

    @staticmethod
    def from_json(obj: dict) -> "Lexicon":
        return Lexicon(obj.get("df", {}), int(obj.get("n_docs", 1)))

    def to_json(self) -> dict:
        return {"n_docs": self.n_docs, "df": self.df}


def _neg_count(toks: list) -> int:
    return sum(1 for t in toks if t in NEG_WORDS)


def _quant_cats(toks: list) -> set:
    return {_QUANT_WORD2CAT[t] for t in toks if t in _QUANT_WORD2CAT}


def _order_inversions(claim_toks: list, ev_toks: list) -> float:
    """Fraction of shared content-word pairs whose order differs claim vs best
    evidence sentence (catches subject/object swaps)."""
    pos = {}
    for i, w in enumerate(ev_toks):
        if w not in STOP and w not in pos:
            pos[w] = i
    seq = []
    seen = set()
    for w in claim_toks:
        if w in pos and w not in seen:
            seen.add(w)
            seq.append(pos[w])
    n = len(seq)
    if n < 2:
        return 0.0
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if seq[i] > seq[j]:
                inv += 1
    return inv / (n * (n - 1) / 2)


def lexical_score(claim: str, sentence: str, lex: Lexicon) -> float:
    """idf-weighted containment of the claim's content stems in a sentence."""
    c = set(content_stems(tokens(claim)))
    if not c:
        return 0.0
    e = set(content_stems(tokens(sentence)))
    tot = sum(lex.idf(w) for w in c)
    return sum(lex.idf(w) for w in c if w in e) / tot if tot else 0.0


def analyse(claim: str, best: str, evidence_all: list, lex: Lexicon,
            cos_best: float, cos_second: float) -> tuple:
    """Return (scalar feature vector, reasons list) for one claim.

    best: best-matching evidence sentence; evidence_all: every evidence
    sentence of every passage (used for union-level features)."""
    ct = tokens(claim)
    bt = tokens(best)
    all_toks = []
    for s in evidence_all:
        all_toks.extend(tokens(s))
    all_set = set(all_toks)
    all_stems = {stem(w) for w in all_set}
    cs = content_stems(ct)
    cs_set = set(cs)
    bs_set = set(content_stems(bt))
    reasons = []

    contain_best = (len([w for w in cs_set if w in bs_set]) / len(cs_set)) if cs_set else 1.0
    contain_all = (len([w for w in cs_set if w in all_stems]) / len(cs_set)) if cs_set else 1.0
    tot = sum(lex.idf(w) for w in cs_set)
    idf_best = (sum(lex.idf(w) for w in cs_set if w in bs_set) / tot) if tot else 1.0
    idf_all = (sum(lex.idf(w) for w in cs_set if w in all_stems) / tot) if tot else 1.0

    cb = _ngrams(ct, 2)
    ctri = _ngrams(ct, 3)
    bigram_best = len(cb & _ngrams(bt, 2)) / len(cb) if cb else 1.0
    trigram_best = len(ctri & _ngrams(bt, 3)) / len(ctri) if ctri else 1.0
    ccb = _ngrams([stem(w) for w in ct if w not in STOP], 2)
    ev_cb = set()
    for s in evidence_all:
        ev_cb |= _ngrams([stem(w) for w in tokens(s) if w not in STOP], 2)
    cbigram_all = len(ccb & ev_cb) / len(ccb) if ccb else 1.0
    order_inv = _order_inversions(ct, bt)

    cn = numbers(claim)
    ev_nums = set()
    for s in evidence_all:
        ev_nums.update(numbers(s))
    best_nums = set(numbers(best))
    miss_all = sorted({n for n in cn if n not in ev_nums})
    miss_best = [n for n in set(cn) if n not in best_nums]
    for n in miss_all:
        reasons.append(f"number {n} not in source")

    cneg, bneg = _neg_count(ct), _neg_count(bt)
    neg_claim_only = 1.0 if cneg > bneg else 0.0
    neg_evid_only = 1.0 if bneg > cneg else 0.0
    if neg_claim_only:
        reasons.append("claim negates something the source does not")
    if neg_evid_only:
        reasons.append("source negates something the claim states positively")

    cq, bq = _quant_cats(ct), _quant_cats(bt)
    quant_claim_only = float(len(cq - bq) > 0)
    quant_evid_only = float(len(bq - cq) > 0)
    if quant_claim_only:
        reasons.append("claim uses %s that the source does not"
                       % "/".join(sorted(w for w in set(ct) if _QUANT_WORD2CAT.get(w) in (cq - bq))))
    ant_hits = 0
    bset = set(bt)
    for w in set(ct):
        if w in _ANT and w not in bset:
            opp = _ANT[w] & bset
            if opp:
                ant_hits += 1
                reasons.append(f"claim says '{w}' but source says '{sorted(opp)[0]}'")

    rare = [w for w in cs_set if lex.is_rare(w)]
    rare_miss = [w for w in rare if w not in all_stems]
    if rare_miss:
        reasons.append("terms not in source: " + ", ".join(sorted(rare_miss)[:4]))
    elif cs_set and contain_all < 0.6:
        reasons.append("most key words of the claim are not in the source")
    if order_inv > 0.34 and len(cs_set) >= 3:
        reasons.append("same words but in a different order than the source")

    vec = [
        cos_best, cos_best - cos_second, contain_best, contain_all, idf_best,
        idf_all, bigram_best, trigram_best, cbigram_all, order_inv,
        float(len(miss_all)), float(len(miss_best)), math.log1p(len(cn)),
        neg_claim_only, neg_evid_only, quant_claim_only, quant_evid_only,
        float(ant_hits), float(len(rare_miss)),
        (len(rare_miss) / len(rare)) if rare else 0.0,
        math.log1p(len(ct)), math.log((len(ct) + 1) / (len(bt) + 1)),
    ]
    return np.asarray(vec, dtype=np.float32), reasons, miss_all


# ---------------------------------------------------------------------------
# Model (torch is imported lazily)
# ---------------------------------------------------------------------------

def build_mlp(in_dim: int, hidden=(512, 128), dropout: float = 0.2):
    import torch.nn as nn
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def make_inputs(u: np.ndarray, v: np.ndarray, scalars: np.ndarray,
                cfg: dict) -> np.ndarray:
    """MLP input: [u*v*s1, |u-v|*s2, standardised scalars]."""
    uv = u * v * cfg["uv_scale"]
    ad = np.abs(u - v) * cfg["ad_scale"]
    sc = (scalars - np.asarray(cfg["scalar_mean"], dtype=np.float32)) / \
        np.asarray(cfg["scalar_std"], dtype=np.float32)
    return np.concatenate([uv, ad, sc], axis=-1).astype(np.float32)


def _data_dir_default() -> str:
    return os.environ.get("MADAD_DATA_DIR", "data")


def _read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class ProofGate:
    """Verifier object; module-level functions delegate to a shared instance."""

    def __init__(self, data_dir: str | None = None, embedder=None,
                 model_dir: str | None = None):
        self.data_dir = data_dir or _data_dir_default()
        self.model_dir = model_dir or os.path.join(self.data_dir, MODEL_SUBDIR)
        self._embedder = embedder
        self._injected = embedder is not None
        self._loaded = False
        self._net = None
        self._cfg = None
        self.lex = Lexicon()
        self.mode = "rules"
        self.load_error = None
        self._cache = {}

    # -- loading ----------------------------------------------------------
    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        w = os.path.join(self.model_dir, WEIGHTS_FILE)
        c = os.path.join(self.model_dir, CONFIG_FILE)
        i = os.path.join(self.model_dir, IDF_FILE)
        if os.path.exists(i):
            try:
                self.lex = Lexicon.from_json(_read_json(i))
            except (OSError, ValueError):
                self.lex = Lexicon()
        if not (os.path.exists(w) and os.path.exists(c)):
            self.load_error = "model files not found in %s" % self.model_dir
            return
        try:
            import torch
            cfg = _read_json(c)
            net = build_mlp(cfg["in_dim"], tuple(cfg["hidden"]), 0.0)
            state = torch.load(w, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            self._cfg, self._net = cfg, net
            self.mode = "model"
        except Exception as e:  # fail loud via status, degrade to rules
            self.load_error = "could not load model: %s" % e
            self._net = None
            self.mode = "rules"

    @property
    def threshold(self) -> float:
        self._load()
        return float(self._cfg["threshold"]) if self._cfg else 0.6

    def _get_embedder(self):
        if self._embedder is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from brain.features import SentenceTransformerEmbedder
            self._embedder = SentenceTransformerEmbedder(cache_dir=None)
            try:
                self._embedder._model.max_seq_length = MAX_SEQ_LEN
            except Exception:
                pass
        return self._embedder

    def _embed(self, texts: list) -> np.ndarray:
        emb = self._get_embedder()
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = emb.embed(missing)
            for t, v in zip(missing, vecs):
                n = float(np.linalg.norm(v))
                self._cache[t] = (v / n if n > 0 else v).astype(np.float32)
            if len(self._cache) > 20000:
                self._cache.clear()
                for t, v in zip(missing, vecs):
                    n = float(np.linalg.norm(v))
                    self._cache[t] = (v / n if n > 0 else v).astype(np.float32)
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 1), np.float32)

    # -- core -------------------------------------------------------------
    def verify_many(self, claims: list, passages: list) -> list:
        self._load()
        ev_sents, ev_pidx = [], []
        for pi, p in enumerate(passages):
            for s in split_sentences(p):
                ev_sents.append(s)
                ev_pidx.append(pi)
        results = []
        use_model = bool(self._net is not None and ev_sents and claims)
        if use_model:
            try:
                texts = list(claims) + ev_sents
                E = self._embed(texts)
                if E.shape[1] != self._cfg["emb_dim"]:
                    raise ValueError("embedder dim %d != model dim %d"
                                     % (E.shape[1], self._cfg["emb_dim"]))
                C, V = E[: len(claims)], E[len(claims):]
            except Exception as e:
                self.load_error = "embedding failed, using rules: %s" % e
                use_model = False
        if use_model:
            cos = C @ V.T
        for ci, claim in enumerate(claims):
            if not ev_sents:
                results.append({"verdict": "unsupported", "score": 0.0,
                                "passage": None, "span": "",
                                "reasons": ["no source passages provided"]})
                continue
            if use_model:
                order = np.argsort(-cos[ci])
                bi = int(order[0])
                c1 = float(cos[ci, bi])
                c2 = float(cos[ci, order[1]]) if len(order) > 1 else 0.0
            else:
                sc = [lexical_score(claim, s, self.lex) for s in ev_sents]
                bi = int(np.argmax(sc))
                c1, c2 = sc[bi], 0.0
            best = ev_sents[bi]
            vec, reasons, miss_all = analyse(claim, best, ev_sents, self.lex, c1, c2)
            if use_model:
                x = make_inputs(C[ci], V[bi], vec, self._cfg)
                import torch
                with torch.no_grad():
                    score = float(torch.sigmoid(self._net(torch.from_numpy(x)[None]))[0, 0])
                ok = score >= self._cfg["threshold"]
            else:
                score = rule_score(vec)
                ok = score >= RULE_THRESHOLD
            if miss_all:  # deterministic override
                ok = False
                score = min(score, 0.05)
            if not ok and not reasons:
                reasons.append("no source sentence supports this claim well enough"
                               " (match %.2f)" % c1)
            results.append({"verdict": "supported" if ok else "unsupported",
                            "score": round(float(max(0.0, min(1.0, score))), 4),
                            "passage": ev_pidx[bi], "span": best,
                            "reasons": [] if ok else reasons})
        return results


RULE_THRESHOLD = 0.62


def rule_score(vec: np.ndarray) -> float:
    """Deterministic fallback: idf-weighted containment penalised by the
    explicit mismatch flags.  Not trained; documented as the no-model mode."""
    d = dict(zip(SCALAR_NAMES, vec.tolist()))
    s = 0.55 * d["idf_contain_best"] + 0.25 * d["idf_contain_all"] + 0.20 * d["bigram_best"]
    s -= 0.35 * d["neg_claim_only"] + 0.35 * d["neg_evid_only"]
    s -= 0.25 * d["quant_claim_only"] + 0.15 * d["quant_evid_only"]
    s -= 0.35 * min(1.0, d["antonym_hits"])
    s -= 0.35 * min(1.0, d["rare_missing_cnt"])
    s -= 0.30 * max(0.0, d["order_inv"] - 0.2)
    return max(0.0, min(1.0, s))


_GATE = None


def _gate(data_dir=None, embedder=None) -> ProofGate:
    global _GATE
    if embedder is not None or data_dir is not None:
        return ProofGate(data_dir=data_dir, embedder=embedder)
    if _GATE is None:
        _GATE = ProofGate()
    return _GATE


def verify(claim: str, passages: list, embedder=None, data_dir=None) -> dict:
    g = _gate(data_dir, embedder)
    r = g.verify_many([claim], passages)[0]
    r["mode"] = g.mode
    return r


def check_answer(answer: str, passages: list, embedder=None, data_dir=None) -> dict:
    g = _gate(data_dir, embedder)
    claims = split_claims(answer)
    res = g.verify_many(claims, passages)
    out = []
    for c, r in zip(claims, res):
        r = dict(r)
        r["text"] = c
        out.append(r)
    kept = " ".join(r["text"] for r in out if r["verdict"] == "supported")
    return {"claims": out,
            "supported": sum(1 for r in out if r["verdict"] == "supported"),
            "total": len(out), "kept": kept, "mode": g.mode}


def status(data_dir: str | None = None) -> dict:
    data_dir = data_dir or _data_dir_default()
    # reports/ lives next to data/ (project root)
    root = os.path.dirname(os.path.abspath(data_dir))
    for path in (os.path.join(root, REPORT_FILE), os.path.join(data_dir, REPORT_FILE)):
        if os.path.exists(path):
            try:
                card = _read_json(path)
            except (OSError, ValueError):
                continue
            weights = os.path.join(data_dir, MODEL_SUBDIR, WEIGHTS_FILE)
            card = dict(card)
            card["ready"] = os.path.exists(weights)
            return card
    return {"ready": False}
