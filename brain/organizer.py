"""Sorter runtime: files messy student files into the right course.

plan() -> apply() -> undo(). Content is the main signal (a small fine-tuned
MiniLM encoder, or whichever backend won the held-out comparison); the file
name is only a weak prior. Uncertain files go to "review" rather than being
misfiled. Document text is data only; nothing in it is ever executed.

Safety: apply() never overwrites, journals every operation BEFORE it runs,
verifies SHA-256 before removing an original, and keeps every destination
inside dest_root. undo() only removes a copy whose hash still matches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone

import numpy as np

from . import chunking, cleaning, parsers
from .discovery import STOPWORDS, tokenize

MAX_FILES = 500
SAMPLE_CHUNKS = 8
MAX_LEN = 128
MODEL_SUBDIR = os.path.join("models", "sorter")
PLAN_RE = re.compile(r"^pln_[0-9a-f]{16}$")
SKIP_DIRS = {"node_modules", ".git", "__pycache__"}

_NAME_SPLIT = re.compile(r"[^a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


class OrganizerError(Exception):
    pass


# ---------------------------------------------------------------------------
# Shared maths (also used by organizer_train)
# ---------------------------------------------------------------------------

def name_tokens(name: str) -> list:
    stem = os.path.splitext(os.path.basename(name))[0]
    stem = _CAMEL.sub(" ", stem).lower()
    return [t for t in _NAME_SPLIT.split(stem)
            if len(t) >= 3 and not t.isdigit() and t not in STOPWORDS]


def name_prior(name: str, nb: dict, courses: list) -> np.ndarray:
    """Centered mean log P(token|course) over known filename tokens (zeros if none)."""
    out = np.zeros(len(courses))
    vocab = nb.get("tokens", {})
    toks = [t for t in name_tokens(name) if t in vocab]
    if not toks:
        return out
    for t in toks:
        out += np.asarray(vocab[t], dtype=np.float64)
    out /= len(toks)
    return out - out.mean()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def file_probs(mean_logp: np.ndarray, prior: np.ndarray, temperature: float,
               w_name: float) -> np.ndarray:
    return softmax(mean_logp / max(temperature, 1e-6) + w_name * prior)


def sample_evenly(items: list, k: int = SAMPLE_CHUNKS) -> list:
    n = len(items)
    if n <= k:
        return list(items)
    idx = sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})
    return [items[i] for i in idx]


_EMAIL_URL = re.compile(r"\S+@\S+|https?://\S+|www\.\S+")


def top_evidence(text: str, course: str, terms: dict, n: int = 4) -> list:
    """Distinctive course words in the text; emails, URLs, codes and tokens with
    digits or symbols never appear (the term table is alphabetic-only and
    already purged of people's names)."""
    table = terms.get(course) or {}
    counts: dict = {}
    for t in tokenize(_EMAIL_URL.sub(" ", text)):
        if t in table and t.isalpha():
            counts[t] = counts.get(t, 0) + 1
    ranked = sorted(counts, key=lambda t: (-table[t] * math.log1p(counts[t]), t))
    return ranked[:n]


_WORD = re.compile(r"[A-Za-z]{2,}")


def word_count(texts) -> int:
    return len(_WORD.findall(" ".join(texts)))


def guard_density(texts, course_terms) -> float:
    """Distinct course-signature terms found in the text, per sqrt(distinct words).
    Generic prose (recipes, CVs, chats) scores low; course material scores high."""
    toks = set(tokenize(_EMAIL_URL.sub(" ", " ".join(texts))))
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t in course_terms)
    return hits / math.sqrt(len(toks))


def guard_decision(n_words: int, density: float, min_words: int, min_density: float):
    """-> reason string if the text should NOT be filed into any course, else None."""
    if n_words < min_words or density < min_density:
        return OUT_OF_COURSE
    return None


OUT_OF_COURSE = "doesn't look like any of your courses"


# ---------------------------------------------------------------------------
# doc_type rules (transparent keyword rules, name first, then head of text)
# ---------------------------------------------------------------------------

_DOC_RULES = [
    ("past-paper", re.compile(r"past\s*paper|mid\s*-?term|final\s*exam|sessional|\bmids?\b|\bfinals?\b|exam\s*paper|\bpaper\b")),
    ("quiz", re.compile(r"\bquiz|\bquizzes")),
    ("assignment", re.compile(r"assign|homework|\bhw\s*\d")),
    ("lab", re.compile(r"\blab\b|\blabs\b|\blab[-_ ]?\d|practical")),
    ("book", re.compile(r"\bbook\b|textbook|\bedition\b|\bedt\b|\b\d+(st|nd|rd|th)\s+ed")),
    ("lecture", re.compile(r"lecture|\blec\b|\blec[-_ ]?\d|slides|\bweek\b")),
    ("notes", re.compile(r"\bnotes?\b|summary|cheat\s*sheet|handout")),
]


def classify_doc_type(name: str, head_text: str = "", n_units: int = 0) -> str:
    low = re.sub(r"[_\-]+", " ", os.path.splitext(os.path.basename(name))[0].lower())
    for label, rx in _DOC_RULES:
        if rx.search(low):
            return label
    if n_units >= 150:
        return "book"
    head = (head_text or "")[:300].lower()
    for label, rx in _DOC_RULES:
        if label in ("past-paper", "book"):
            continue  # too noisy for body text
        if rx.search(head):
            return label
    if os.path.splitext(name)[1].lower() == ".pptx":
        return "lecture"
    return "other"


# ---------------------------------------------------------------------------
# Classifier (lazy, loaded once)
# ---------------------------------------------------------------------------

class SorterClassifier:
    """Loads data/models/sorter. Interface used by plan():
    .courses, .threshold, .classify(name, texts) -> {"probs": {course: p}, "evidence": [...]}
    """

    def __init__(self, model_dir: str):
        meta_path = os.path.join(model_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise OrganizerError(f"sorter model not found at {model_dir}")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.model_dir = model_dir
        self.courses = list(self.meta["courses"])
        self.backend = self.meta["backend"]
        calib = self.meta["calib"][self.backend]
        self.temperature = float(calib["temperature"])
        self.w_name = float(calib["w_name"])
        self.threshold = float(calib["threshold"])
        self.name_nb = self.meta.get("name_nb", {})
        self.terms = self.meta.get("terms", {})
        self._net = None
        self._tok = None
        self._tfidf = None
        self._guard_terms = {c: set(v) for c, v in self.meta.get("guard_terms", {}).items()}
        self._ft_ready = False
        g = self.meta.get("guard") or {}
        self.guard = g if g.get("enabled") else None

    # -- backends ----------------------------------------------------------
    def _load_finetuned(self):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        torch.set_num_threads(3)
        d = os.path.join(self.model_dir, "finetuned")
        cfg = AutoConfig.from_pretrained(d)
        enc = AutoModel.from_config(cfg)
        head = torch.nn.Linear(cfg.hidden_size, len(self.courses))
        net = torch.nn.ModuleDict({"enc": enc, "head": head})
        net.load_state_dict(load_file(os.path.join(d, "model.safetensors")))
        net.eval()
        self._net = net
        self._tok = AutoTokenizer.from_pretrained(d)

    def _load_tfidf(self):
        d = os.path.join(self.model_dir, "tfidf")
        with open(os.path.join(d, "vocab.json"), "r", encoding="utf-8") as f:
            vocab = json.load(f)
        arr = np.load(os.path.join(d, "weights.npz"), allow_pickle=False)
        self._tfidf = (vocab, arr["idf"], arr["coef"], arr["intercept"])


    def chunk_logprobs(self, texts: list, backend: str = None) -> np.ndarray:
        backend = backend or self.backend
        if backend == "finetuned":
            if self._net is None:
                self._load_finetuned()
            import torch
            with torch.no_grad():
                enc = self._tok(texts, padding=True, truncation=True,
                                max_length=MAX_LEN, return_tensors="pt")
                out = self._net["enc"](**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
                pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
                logits = self._net["head"](pooled)
                return torch.log_softmax(logits, dim=-1).numpy().astype(np.float64)
        if self._tfidf is None:
            self._load_tfidf()
        vocab, idf, coef, intercept = self._tfidf
        rows = []
        for t in texts:
            counts: dict = {}
            for tok in re.findall(r"(?u)\b\w\w+\b", t.lower()):
                j = vocab.get(tok)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            v = np.zeros(len(idf))
            for j, c in counts.items():
                v[j] = (1.0 + math.log(c)) * idf[j]
            n = np.linalg.norm(v)
            if n > 0:
                v /= n
            z = coef @ v + intercept
            z = z - z.max()
            rows.append(z - np.log(np.exp(z).sum()))
        return np.asarray(rows)

    def _file_probs(self, name, texts, backend):
        calib = self.meta["calib"][backend]
        lp = self.chunk_logprobs(texts, backend).mean(axis=0)
        prior = name_prior(name, self.name_nb, self.courses)
        return file_probs(lp, prior, float(calib["temperature"]), float(calib["w_name"]))

    def classify(self, name: str, texts: list) -> dict:
        p = self._file_probs(name, texts, self.backend)
        probs = {c: float(p[i]) for i, c in enumerate(self.courses)}
        best = max(probs, key=probs.get)
        out = {"probs": probs, "evidence": top_evidence(" ".join(texts), best, self.terms)}
        # Second opinion: only when the first model abstains, ask the fine-tuned
        # encoder; file only if both top-1 agree.
        if (self.meta.get("second_opinion") and self.backend == "tfidf"
                and probs[best] < self.threshold
                and os.path.exists(os.path.join(self.model_dir, "finetuned", "model.safetensors"))):
            q = self._file_probs(name, texts, "finetuned")
            if int(np.argmax(q)) == self.courses.index(best):
                out["agreed"] = True
        return out

    def looks_out_of_course(self, texts: list, course: str):
        """Cheap model-free guard: too little text, or too few of the predicted
        course's signature terms. -> reason string or None."""
        if not self.guard or course not in self._guard_terms:
            return None
        return guard_decision(word_count(texts), guard_density(texts, self._guard_terms[course]),
                              self.guard["min_words"], self.guard["min_density"])


_CLASSIFIER = None


def set_classifier(clf) -> None:
    """Install (or clear with None) a classifier; used by tests."""
    global _CLASSIFIER
    _CLASSIFIER = clf


def _get_classifier(data_dir: str):
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = SorterClassifier(os.path.join(data_dir, MODEL_SUBDIR))
    return _CLASSIFIER


def status(data_dir: str = "data") -> dict:
    """Held-out numbers of the live per-student sorter (brain/sorter.py)."""
    path = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "reports", "sorter.json")
    if not os.path.exists(path):
        path = os.path.join("reports", "sorter.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            h = json.load(f)["live"]
    except (OSError, ValueError, KeyError):
        return {"ready": False}
    return {"files tested": h["files_tested"], "filed under the right course": h["top1"],
            "non-course files left alone": h["non_course"],
            "seconds to learn your courses": h["train_seconds"]}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _orgdir(data_dir: str) -> str:
    return os.path.join(data_dir, "personal", "organizer")


def _check_plan_id(plan_id) -> str:
    if not isinstance(plan_id, str) or not PLAN_RE.match(plan_id):
        raise OrganizerError("invalid plan_id")
    return plan_id


def _atomic_write(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _inside(child: str, root: str) -> bool:
    c = os.path.normcase(os.path.realpath(child))
    r = os.path.normcase(os.path.realpath(root))
    return c == r or c.startswith(r.rstrip("\\/") + os.sep)


def _safe_component(name: str) -> bool:
    return bool(name) and name not in (".", "..") and not re.search(r'[\\/:*?"<>|\x00]', name)


def _walk(folder: str) -> tuple:
    found, skipped = [], 0
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs
                         if not d.startswith(".") and d.lower() not in SKIP_DIRS)
        for n in sorted(names):
            if n.startswith("."):
                continue
            full = os.path.join(root, n)
            if os.path.islink(full):
                skipped += 1
                continue
            if len(found) >= MAX_FILES:
                skipped += 1
                continue
            found.append(full)
    return found, skipped


def _read_text(path: str) -> tuple:
    """-> (list of chunk texts, head_text, n_units). Raises ParseFailure/OSError."""
    units = parsers.parse_file(path)
    for u in units:
        u.text = cleaning.clean_text(u.text)
    pieces = chunking.chunk_units(units)
    texts = [p.text for p in pieces if p.text.strip()]
    head = " ".join(u.text for u in units[:2])
    return texts, head, len(units)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def plan(folder: str, dest_root: str, data_dir: str = "data", on_progress=None,
         classifier=None) -> dict:
    t0 = time.time()
    if not os.path.isdir(folder):
        raise OrganizerError(f"folder not found: {folder}")
    clf = classifier or _get_classifier(data_dir)
    files, skipped = _walk(folder)
    plan_id = "pln_" + uuid.uuid4().hex[:16]
    items = []
    for i, path in enumerate(files):
        name = os.path.basename(path)
        item = {"id": f"f{i:04d}", "name": name, "src": os.path.abspath(path),
                "size": 0, "course": None, "doc_type": "other", "confidence": 0.0,
                "evidence": [], "action": "review", "dest": None, "alternatives": []}
        try:
            item["size"] = os.path.getsize(path)
        except OSError as e:
            item["reason"] = f"unreadable: {e}"
            items.append(item)
            continue
        if on_progress:
            on_progress(i + 1, len(files), name)
        try:
            if not parsers.supported(path):
                raise parsers.ParseFailure(f"unsupported file type {os.path.splitext(name)[1]!r}")
            texts, head, n_units = _read_text(path)
            if not texts:
                raise parsers.ParseFailure("no readable text")
        except Exception as e:  # unreadable file must never abort the plan
            item["reason"] = f"unreadable: {str(e)[:120]}"
            item["doc_type"] = classify_doc_type(name)
            items.append(item)
            continue
        item["doc_type"] = classify_doc_type(name, head, n_units)
        res = clf.classify(name, sample_evenly(texts))
        ranked = sorted(res["probs"].items(), key=lambda kv: -kv[1])
        best, conf = ranked[0]
        item["confidence"] = round(float(conf), 4)
        item["evidence"] = list(res.get("evidence", []))[:4]
        item["alternatives"] = [{"course": c, "confidence": round(float(p), 4)}
                                for c, p in ranked[1:4]]
        sampled = sample_evenly(texts)
        guard = getattr(clf, "looks_out_of_course", None)
        out_reason = guard(sampled, best) if guard else None
        agreed = bool(res.get("agreed"))
        if out_reason:
            item["reason"] = out_reason
            item["alternatives"] = [{"course": c, "confidence": round(float(p), 4)}
                                    for c, p in ranked[:3]]
        elif (conf >= clf.threshold or agreed) and _safe_component(best):
            item["course"] = best
            item["action"] = "file"
            item["dest"] = os.path.join(dest_root, best, name)
            if agreed and conf < clf.threshold:
                item["note"] = "filed on second opinion (both models agree)"
        else:
            item["reason"] = "uncertain: below confidence threshold"
            item["alternatives"] = [{"course": c, "confidence": round(float(p), 4)}
                                    for c, p in ranked[:3]]
        items.append(item)
    summary = {"total": len(items),
               "filed": sum(1 for x in items if x["action"] == "file"),
               "review": sum(1 for x in items if x["action"] == "review"),
               "skipped": skipped}
    out = {"plan_id": plan_id, "folder": os.path.abspath(folder),
           "dest_root": os.path.abspath(dest_root), "items": items,
           "summary": summary, "elapsed_ms": int((time.time() - t0) * 1000)}
    _atomic_write(os.path.join(_orgdir(data_dir), plan_id + ".plan.json"), out)
    return out


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

def _unique_open(dest: str):
    """Open dest for exclusive create; on collision use ' (2)', ' (3)'... Returns (path, fh)."""
    base, ext = os.path.splitext(dest)
    cand, n = dest, 1
    while True:
        try:
            return cand, open(cand, "xb")
        except FileExistsError:
            n += 1
            cand = f"{base} ({n}){ext}"


def _copy_to(src: str, dest: str) -> str:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    final, out = _unique_open(dest)
    with out, open(src, "rb") as inp:
        for blk in iter(lambda: inp.read(1 << 20), b""):
            out.write(blk)
    return final


def apply(plan_id: str, mode: str = "copy", only=None, data_dir: str = "data",
          overrides=None) -> dict:
    _check_plan_id(plan_id)
    if mode not in ("copy", "move"):
        raise OrganizerError("mode must be 'copy' or 'move'")
    ppath = os.path.join(_orgdir(data_dir), plan_id + ".plan.json")
    jpath = os.path.join(_orgdir(data_dir), plan_id + ".json")
    if not os.path.exists(ppath):
        raise OrganizerError("unknown plan_id")
    if os.path.exists(jpath):
        raise OrganizerError("plan already applied; undo it first")
    with open(ppath, "r", encoding="utf-8") as f:
        pl = json.load(f)
    dest_root, folder = pl["dest_root"], pl["folder"]
    wanted = set(only) if only is not None else None
    overrides = overrides or {}
    journal = {"plan_id": plan_id, "mode": mode, "dest_root": dest_root,
               "folder": folder,
               "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "ops": [], "created_dirs": [], "undone": False}
    done, failed = [], []
    for it in pl["items"]:
        if wanted is not None and it["id"] not in wanted:
            continue
        course = overrides.get(it["id"], it.get("course"))
        if it["action"] != "file" and it["id"] not in overrides:
            if wanted is not None:
                failed.append({"id": it["id"], "reason": "no destination (needs review)"})
            continue
        try:
            if not course or not _safe_component(course):
                raise OrganizerError("invalid course folder name")
            dest = os.path.join(dest_root, course, it["name"])
            if not _safe_component(it["name"]) or not _inside(dest, dest_root):
                raise OrganizerError("destination escapes dest_root")
            src = it["src"]
            if not _inside(src, folder) or not os.path.isfile(src) or os.path.islink(src):
                raise OrganizerError("source missing or outside plan folder")
            digest = sha256_file(src)
            op = {"id": it["id"], "src": src, "dest": dest, "mode": mode,
                  "sha256": digest, "status": "pending"}
            # journal BEFORE executing
            journal["ops"].append(op)
            ddir = os.path.dirname(dest)
            if not os.path.isdir(ddir):
                journal["created_dirs"].append(ddir)
            _atomic_write(jpath, journal)
            final = _copy_to(src, dest)
            if not _inside(final, dest_root):
                os.remove(final)
                raise OrganizerError("destination escapes dest_root")
            op["dest"] = final
            if sha256_file(final) != digest:
                os.remove(final)
                op["status"] = "failed"
                _atomic_write(jpath, journal)
                raise OrganizerError("hash mismatch after copy")
            op["status"] = "copied"
            _atomic_write(jpath, journal)
            if mode == "move":
                os.remove(src)
            op["status"] = "done"
            _atomic_write(jpath, journal)
            done.append({"id": it["id"], "dest": final})
        except Exception as e:
            failed.append({"id": it["id"], "reason": str(e)[:200]})
    if not journal["ops"]:
        _atomic_write(jpath, journal)
    return {"done": done, "failed": failed}


# ---------------------------------------------------------------------------
# undo
# ---------------------------------------------------------------------------

def undo(plan_id: str, data_dir: str = "data") -> dict:
    _check_plan_id(plan_id)
    jpath = os.path.join(_orgdir(data_dir), plan_id + ".json")
    if not os.path.exists(jpath):
        raise OrganizerError("no journal for plan_id")
    with open(jpath, "r", encoding="utf-8") as f:
        j = json.load(f)
    restored, failed = [], []
    for op in reversed(j["ops"]):
        if op.get("status") in ("undone", "failed"):
            continue
        src, dest, digest = op["src"], op["dest"], op["sha256"]
        try:
            if not _inside(dest, j["dest_root"]) or not _inside(src, j["folder"]):
                raise OrganizerError("journal paths outside allowed roots")
            if not os.path.isfile(dest):
                if os.path.exists(src):
                    op["status"] = "undone"
                    continue
                raise OrganizerError("both original and copy are missing")
            if sha256_file(dest) != digest:
                raise OrganizerError("copy was modified since filing; refusing to touch it")
            if os.path.exists(src):
                if sha256_file(src) != digest and j["mode"] == "move":
                    raise OrganizerError("a different file now exists at the original path")
                os.remove(dest)
            elif j["mode"] == "move":
                os.makedirs(os.path.dirname(src), exist_ok=True)
                _copy_to(dest, src)
                if sha256_file(src) != digest:
                    os.remove(src)
                    raise OrganizerError("restore hash mismatch")
                os.remove(dest)
            else:
                raise OrganizerError("original is gone; refusing to delete the only copy")
            op["status"] = "undone"
            restored.append({"id": op["id"], "path": src})
        except Exception as e:
            failed.append({"id": op["id"], "reason": str(e)[:200]})
    for d in reversed(j.get("created_dirs", [])):
        try:
            if _inside(d, j["dest_root"]):
                os.rmdir(d)
        except OSError:
            pass
    j["undone"] = not failed
    _atomic_write(jpath, j)
    return {"restored": restored, "failed": failed}
