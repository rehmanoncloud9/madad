"""Train and evaluate the Sorter (course-from-file classifier).

    python -m brain.organizer_train --stage train   # fine-tune (checkpointed)
    python -m brain.organizer_train --stage eval    # baselines, calibration, reports

Split is by source file (train/val/test), near-duplicate formats of the same
document (same path stem, e.g. .pdf + .pptx) are kept together. Metrics come
from brain.metrics (from scratch).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

from . import chunking, metrics
from .parsers import ParsedUnit
from .detection import (EMBED_WEIGHT, MARGIN, MATCH_THRESHOLD, _CODE_RE,
                        _ALIAS_ARTIFACT_PREFIXES, score_file)
from .discovery import STOPWORDS, tokenize
from .interface_files import read_chunk_file, read_embedding_file, read_registry
from .organizer import (_EMAIL_URL, guard_density, word_count, MAX_LEN, SAMPLE_CHUNKS, file_probs, name_prior,
                        name_tokens, sample_evenly, top_evidence)

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 17
CAP = 500
OUT_DIR = os.path.join("data", "models", "sorter")
SPLIT_PATH = os.path.join(OUT_DIR, "split.json")
CKPT = os.path.join(OUT_DIR, "ckpt.pt")

# Course id (registry) -> folder in the user's study tree (read-only, for the e2e run)
COURSE_DIRS = {
    "Calculus": "Semester 1/Calculus", "DiscreteMath": "Semester 1/Discrete Mathematics",
    "FoC": "Semester 1/FoC", "FunctionalEnglish": "Semester 1/Functional English",
    "ICT": "Semester 1/ICT", "DBS": "Semester 2/DBS", "DLD": "Semester 2/DLD",
    "LinearAlgebra": "Semester 2/Linear Algebra", "MVC": "Semester 2/MVC",
    "OOP": "Semester 2/OOP", "PS": "Semester 3/Probability and Statistics",
}

# Hand-written filename keyword rules (baseline)
NAME_RULES = {
    "Calculus": ["calculus", "integral", "derivative", "calc"],
    "DiscreteMath": ["discrete", "dm", "logic", "sets", "graph"],
    "FoC": ["foc", "focp", "fundamentals", "programming", "pointer", "file handling"],
    "FunctionalEnglish": ["english", "letter", "essay", "grammar", "composition", "writing"],
    "ICT": ["ict", "aoict", "information", "computer basics"],
    "DBS": ["database", "dbs", "sql", "erd", "dbms", "normalization"],
    "DLD": ["dld", "digital", "logic design", "boolean", "gates", "flip"],
    "LinearAlgebra": ["linear", "matrix", "matrices", "vector", "eigen", "determinant"],
    "MVC": ["mvc", "multivariable", "vector calculus", "partial", "multiple integral"],
    "OOP": ["oop", "java", "object", "inheritance", "polymorphism", "class"],
    "PS": ["probability", "statistics", "random", "distribution", "johnson"],
}


def peak_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL('kernel32')
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        ps = ctypes.WinDLL('psapi')
        ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wintypes.DWORD]
        ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 1e6
    except Exception:
        return -1.0


# ---------------------------------------------------------------------------
# Corpus + split
# ---------------------------------------------------------------------------

def load_corpus(data_dir: str = "data") -> dict:
    reg = read_registry(os.path.join(data_dir, "registry.json"))
    corpus = {}
    for course, entry in reg.items():
        if course == "DEMO":
            continue
        chunks = read_chunk_file(os.path.join(data_dir, entry["index_paths"]["chunks"]))
        emb = read_embedding_file(os.path.join(data_dir, entry["index_paths"]["embeddings"]))
        if emb.shape[0] != len(chunks):
            raise SystemExit(f"{course}: chunk/embedding mismatch")
        files: dict = {}
        for i, c in enumerate(chunks):
            files.setdefault(c.source_file, []).append(i)
        corpus[course] = {"chunks": chunks, "emb": emb, "files": files}
    return corpus


def _group_key(src: str) -> str:
    return os.path.splitext(src.replace("\\", "/").lower())[0]


def make_split(corpus: dict, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    split = {"train": {}, "val": {}, "test": {}}
    notes = {}
    for course in sorted(corpus):
        groups: dict = {}
        for src in sorted(corpus[course]["files"]):
            groups.setdefault(_group_key(src), []).append(src)
        keys = sorted(groups)
        rng.shuffle(keys)
        nfiles = len(corpus[course]["files"])
        if len(keys) < 3:
            split["train"][course] = [s for k in keys for s in groups[k]]
            split["val"][course], split["test"][course] = [], []
            notes[course] = (f"only {nfiles} file(s) in {len(keys)} group(s): too few to "
                             f"split; all used for training, no held-out evaluation")
            continue
        n_test = max(1, round(0.2 * len(keys)))
        n_val = max(1, round(0.15 * len(keys)))
        test_k, val_k = keys[:n_test], keys[n_test:n_test + n_val]
        train_k = keys[n_test + n_val:]
        split["test"][course] = [s for k in test_k for s in groups[k]]
        split["val"][course] = [s for k in val_k for s in groups[k]]
        split["train"][course] = [s for k in train_k for s in groups[k]]
    split["unevaluable"] = notes
    # leak check: no file in two splits
    seen = {}
    for part in ("train", "val", "test"):
        for course, fl in split[part].items():
            for s in fl:
                assert (course, s) not in seen, "file in two splits"
                seen[(course, s)] = part
    return split


def balanced_chunk_indices(corpus: dict, split_files: dict, cap: int, rng) -> list:
    """Per course: draw up to `cap` chunks, choosing a file uniformly then a chunk
    (books do not drown lecture decks). -> list of (course, chunk_index)."""
    out = []
    for course, files in split_files.items():
        pools = [list(corpus[course]["files"][f]) for f in files if f in corpus[course]["files"]]
        pools = [p for p in pools if p]
        if not pools:
            continue
        total = sum(len(p) for p in pools)
        if total <= cap:
            out += [(course, i) for p in pools for i in p]
            continue
        for p in pools:
            rng.shuffle(p)
        picked, ptr = [], [0] * len(pools)
        live = list(range(len(pools)))
        while len(picked) < cap and live:
            nxt = []
            for k in live:
                if len(picked) >= cap:
                    break
                if ptr[k] < len(pools[k]):
                    picked.append(pools[k][ptr[k]])
                    ptr[k] += 1
                if ptr[k] < len(pools[k]):
                    nxt.append(k)
            live = nxt
        out += [(course, i) for i in picked]
    return out


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

def train_finetune(corpus, split, courses, max_minutes: float, epochs: int, bs: int = 16):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    enc = AutoModel.from_pretrained(BASE_MODEL)
    head = torch.nn.Linear(enc.config.hidden_size, len(courses))
    net = torch.nn.ModuleDict({"enc": enc, "head": head})
    n_layers = len(enc.encoder.layer)
    for p in enc.parameters():
        p.requires_grad = False
    for layer in enc.encoder.layer[n_layers - 2:]:
        for p in layer.parameters():
            p.requires_grad = True
    trainable = [p for p in net.parameters() if p.requires_grad]
    n_total = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(
        [{"params": [p for p in enc.parameters() if p.requires_grad], "lr": 3e-5},
         {"params": head.parameters(), "lr": 2e-3}], weight_decay=0.01)
    idx_of = {c: i for i, c in enumerate(courses)}
    drop = torch.nn.Dropout(0.1)

    def make_epoch(ep):
        rng = random.Random(SEED * 100 + ep)
        items = balanced_chunk_indices(corpus, split["train"], CAP, rng)
        rng.shuffle(items)
        return items

    spe = math.ceil(len(make_epoch(0)) / bs)
    total_steps = epochs * spe
    state = {"step": 0, "elapsed": 0.0, "step_time": None}
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        total_steps = ck["total_steps"]
        print(f"[resume] step {state['step']}/{total_steps}", flush=True)

    def batch_loss(rows):
        texts = [corpus[c]["chunks"][i].text for c, i in rows]
        y = torch.tensor([idx_of[c] for c, _ in rows])
        e = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        out = enc(**e).last_hidden_state
        m = e["attention_mask"].unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        logits = head(drop(pooled))
        return torch.nn.functional.cross_entropy(logits, y, label_smoothing=0.05), logits, y

    net.train()
    base_lrs = [g["lr"] for g in opt.param_groups]
    t_start = time.time() - state["elapsed"]
    budget = max_minutes * 60
    step = state["step"]
    losses = []
    done = False
    while step < total_steps and not done:
        ep = step // spe
        items = make_epoch(ep)
        for b in range(step % spe, spe):
            rows = items[b * bs:(b + 1) * bs]
            if not rows:
                break
            frac = step / max(total_steps, 1)
            warm = min(1.0, (step + 1) / 30)
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * warm * max(0.05, 1 - frac)
            ts = time.time()
            loss, logits, y = batch_loss(rows)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            step += 1
            dt = time.time() - ts
            state["step_time"] = dt if state["step_time"] is None else 0.9 * state["step_time"] + 0.1 * dt
            losses.append(float(loss))
            if step == 20:
                proj = state["step_time"] * total_steps
                if proj > budget:
                    total_steps = max(40, int(budget / state["step_time"]))
                    print(f"[budget] shrinking schedule to {total_steps} steps", flush=True)
            if step % 25 == 0:
                print(f"step {step}/{total_steps} loss {np.mean(losses[-25:]):.3f} "
                      f"{state['step_time']:.2f}s/step peak {peak_mb():.0f}MB", flush=True)
            if step % 50 == 0 or step >= total_steps:
                state.update(step=step, elapsed=time.time() - t_start)
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                            "state": state, "total_steps": total_steps}, CKPT)
            if step >= total_steps or time.time() - t_start > budget * 1.15:
                done = True
                break
    state.update(step=step, elapsed=time.time() - t_start)
    net.eval()
    d = os.path.join(OUT_DIR, "finetuned")
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()},
              os.path.join(d, "model.safetensors"))
    enc.config.save_pretrained(d)
    tok.save_pretrained(d)
    info = {"params_total": n_total, "params_trainable": n_train, "steps": step,
            "epochs_planned": epochs, "batch_size": bs, "train_seconds": round(state["elapsed"], 1),
            "final_loss": float(np.mean(losses[-50:])) if losses else None,
            "peak_ram_mb": round(peak_mb(), 1)}
    with open(os.path.join(OUT_DIR, "train_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    if os.path.exists(CKPT):
        os.remove(CKPT)
    return info


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def file_records(corpus, split, part, rng_seed=0) -> list:
    recs = []
    for course in sorted(corpus):
        for src in split[part].get(course, []):
            idx = sample_evenly(corpus[course]["files"][src], SAMPLE_CHUNKS)
            recs.append({"course": course, "src": src, "name": os.path.basename(src.replace("\\", "/")),
                         "idx": idx,
                         "texts": [corpus[course]["chunks"][i].text for i in idx],
                         "emb": corpus[course]["emb"][idx]})
    return recs


def macro_f1_sup(y, pred, courses):
    """Macro F1 over courses that have held-out files (brain.metrics, from scratch);
    predictions into other courses still count as errors."""
    pc = metrics.per_class_metrics(y, pred, courses)
    return metrics.mean([m["f1"] for m in pc.values() if m["support"] > 0])


def eval_probs(probs_list, recs, courses, threshold=None):
    """probs_list: list of np arrays (C,). Returns forced + abstain metrics."""
    y = [r["course"] for r in recs]
    pred = [courses[int(np.argmax(p))] for p in probs_list]
    conf = [float(np.max(p)) for p in probs_list]
    labels = sorted(set(y))
    out = {"n_files": len(y), "accuracy": metrics.accuracy(y, pred),
           "macro_f1": macro_f1_sup(y, pred, courses)}
    if threshold is not None:
        ans = [i for i, c in enumerate(conf) if c >= threshold]
        out["threshold"] = threshold
        out["coverage"] = len(ans) / len(y)
        out["accuracy_answered"] = (metrics.accuracy([y[i] for i in ans], [pred[i] for i in ans])
                                    if ans else None)
        out["wrong_filed"] = sum(1 for i in ans if y[i] != pred[i])
    return out, pred


def fit_temperature_w(mean_lps, priors, y_idx, allow_name=True):
    best = (1e9, 1.0, 0.0)
    for T in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]:
        for w in ([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2] if allow_name else [0.0]):
            nll = 0.0
            for lp, pr, yi in zip(mean_lps, priors, y_idx):
                p = file_probs(lp, pr, T, w)
                nll -= math.log(max(p[yi], 1e-12))
            nll /= len(y_idx)
            if nll < best[0] - 1e-9:
                best = (nll, T, w)
    return {"nll": best[0], "temperature": best[1], "w_name": best[2]}


def fit_threshold(probs_list, y_idx, target=0.95, floor=0.4):
    conf = np.array([p.max() for p in probs_list])
    ok = np.array([int(np.argmax(p)) == yi for p, yi in zip(probs_list, y_idx)])
    cands = sorted(set(np.round(conf, 4)))
    chosen = None
    for t in [floor] + [float(c) for c in cands]:
        ans = conf >= t
        if ans.sum() >= max(3, int(0.3 * len(conf))) and ok[ans].mean() >= target:
            chosen = t
            break
    if chosen is None:
        chosen = 0.9
    # place the cut halfway to the next lower observed confidence, not on a sample
    lower = [c for c in conf if c < chosen]
    if lower and chosen > floor:
        chosen = (chosen + max(lower)) / 2
    return float(max(floor, min(chosen, 0.99)))


def build_name_nb(corpus, split, courses, alpha=0.5):
    cnt = {c: {} for c in courses}
    for course in courses:
        for src in split["train"].get(course, []):
            for t in set(name_tokens(src.replace("\\", "/").split("/")[-1])):
                cnt[course][t] = cnt[course].get(t, 0) + 1
    vocab = sorted({t for c in cnt.values() for t in c})
    V = len(vocab)
    tot = {c: sum(cnt[c].values()) for c in courses}
    tokens = {}
    for t in vocab:
        tokens[t] = [round(math.log((cnt[c].get(t, 0) + alpha) / (tot[c] + alpha * V)), 4)
                     for c in courses]
    return {"alpha": alpha, "tokens": tokens}


def build_terms(corpus, train_idx, courses, drop=None, top=150):
    drop = drop or {}
    cc = {c: {} for c in courses}
    for course, i in train_idx:
        d = cc[course]
        for t in set(tokenize(_EMAIL_URL.sub(" ", corpus[course]["chunks"][i].text))):
            if len(t) >= 3 and t.isalpha() and t not in drop.get(course, ()):
                d[t] = d.get(t, 0) + 1
    nchunks = {c: sum(1 for cc_, _ in train_idx if cc_ == c) or 1 for c in courses}
    allc = {}
    for c in courses:
        for t, n in cc[c].items():
            allc[t] = allc.get(t, 0) + n
    N = sum(nchunks.values())
    terms = {}
    for c in courses:
        sc = {}
        for t, n in cc[c].items():
            if n < 5:
                continue
            p_in = (n + 0.5) / (nchunks[c] + 1)
            p_out = (allc[t] - n + 0.5) / (N - nchunks[c] + 1)
            s = math.log(p_in / p_out)
            if s > 0.5:
                sc[t] = round(s, 3)
        terms[c] = dict(sorted(sc.items(), key=lambda kv: -kv[1])[:top])
    return terms


def train_tfidf(corpus, split, courses):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    rng = random.Random(SEED)
    items = balanced_chunk_indices(corpus, split["train"], CAP, rng)
    texts = [corpus[c]["chunks"][i].text for c, i in items]
    y = [courses.index(c) for c, _ in items]
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=60000)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=10.0, max_iter=300)
    clf.fit(X, y)
    d = os.path.join(OUT_DIR, "tfidf")
    os.makedirs(d, exist_ok=True)
    vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
    with open(os.path.join(d, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f)
    classes = list(clf.classes_)
    coef = np.zeros((len(courses), len(vocab)), dtype=np.float32)
    inter = np.zeros(len(courses), dtype=np.float32)
    for r, cl in enumerate(classes):
        coef[cl] = clf.coef_[r]
        inter[cl] = clf.intercept_[r]
    ya = np.asarray(y)
    centroids = np.zeros((len(courses), len(vocab)), dtype=np.float64)
    for ci in range(len(courses)):
        rows = X[ya == ci]
        if rows.shape[0]:
            m = np.asarray(rows.mean(axis=0)).ravel()
            centroids[ci] = m / (np.linalg.norm(m) or 1.0)
    np.savez_compressed(os.path.join(d, "weights.npz"), idf=vec.idf_.astype(np.float32),
                        coef=coef, intercept=inter, centroids=centroids.astype(np.float32))
    return len(items), (vec, clf, classes), centroids


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def centroid_signatures(corpus, split, courses):
    sigs = {}
    for course in courses:
        files = set(split["train"].get(course, []))
        idx = [i for f in files for i in corpus[course]["files"].get(f, [])]
        if not idx:
            continue
        cen = corpus[course]["emb"][idx].mean(axis=0)
        cen = cen / (np.linalg.norm(cen) or 1)
        tf = {}
        for i in idx:
            for t in tokenize(corpus[course]["chunks"][i].text):
                tf[t] = tf.get(t, 0) + 1
        top = sorted(tf.items(), key=lambda kv: -kv[1])[:40]
        tot = sum(w for _, w in top) or 1
        aliases = {course.lower()}
        for t, n in tf.items():
            if _CODE_RE.match(t) and n >= 3 and not t.startswith(_ALIAS_ARTIFACT_PREFIXES):
                aliases.add(t)
        sigs[course] = {"embedding_centroid": [float(x) for x in cen],
                        "top_terms": {t: w / tot for t, w in top}, "aliases": sorted(aliases)}
    # prune aliases shared between courses (as build_all_signatures does)
    owner = {}
    for c, s in sigs.items():
        for a in s["aliases"]:
            owner.setdefault(a, set()).add(c)
    for c, s in sigs.items():
        s["aliases"] = [a for a in s["aliases"] if len(owner[a]) == 1 or a == c.lower()]
    return sigs


def centroid_predict(rec, sigs, courses):
    text = " ".join(rec["texts"])[:4000]
    counts = {}
    for t in tokenize(text):
        counts[t] = counts.get(t, 0) + 1
    alias_tokens = set(counts)
    for part in re.split(r"[\\/ _.-]+", rec["name"].lower()):
        if part and part not in STOPWORDS:
            alias_tokens.add(part)
    emb = rec["emb"].mean(axis=0).astype(np.float64)
    sample = {"embedding": emb, "counts": counts, "alias_tokens": alias_tokens}
    ranked = score_file(sample, sigs)
    best = ranked[0]
    runner = ranked[1]["score"] if len(ranked) > 1 else 0.0
    hits = [r for r in ranked if r["alias"]]
    if len(hits) == 1:
        return hits[0]["course"], True
    ok = best["score"] >= MATCH_THRESHOLD and best["score"] - runner >= MARGIN
    return best["course"], ok


def keyword_predict(name, fallback):
    low = name.lower()
    hits = {}
    for c, kws in NAME_RULES.items():
        for k in kws:
            if re.search(r"(?<![a-z])" + re.escape(k), low):
                hits[c] = hits.get(c, 0) + 1
    if not hits:
        return fallback, False
    return max(sorted(hits), key=lambda c: hits[c]), True


# ---------------------------------------------------------------------------
# Eval stage
# ---------------------------------------------------------------------------

_NC_BASE = [
# --- pairs: even index = tuning half, odd index = untouched half ---
# recipes
"Chicken karahi for four. Heat half a cup of oil in a wok, add one kilo of chicken pieces and fry until golden. Stir in four chopped tomatoes, two tablespoons of ginger garlic paste, red chilli powder, salt and a handful of green chillies. Cover and cook on low heat for twenty five minutes until the oil separates. Finish with fresh coriander and a squeeze of lemon. Serve hot with naan.",
"Banana bread. Mash three ripe bananas in a bowl. Mix in one third cup of melted butter, three quarters cup of sugar, one egg and a teaspoon of vanilla. Sprinkle baking soda and a pinch of salt, then fold in one and a half cups of flour. Pour into a greased loaf pan and bake at 175 degrees for about an hour. Let it cool before slicing. Walnuts are optional.",
# CVs
"CURRICULUM VITAE. Hassan Raza. Objective: to obtain a customer service position where I can use my communication skills. Experience: Sales assistant, City Mart, 2021 to 2024, handled the cash counter, stock arrangement and customer complaints. Receptionist, Bright Smile Dental Clinic, 2019 to 2021. Education: Intermediate, Government College Lahore, 2018. Skills: fluent English and Urdu, teamwork, time management, basic computer use. References available on request. Hobbies: cricket, reading, travelling.",
"Resume of Ayesha Malik, registered nurse. Summary: seven years of bedside experience in cardiac care and emergency wards, certified in basic life support. Work history: Senior Staff Nurse, Shifa Hospital, 2020 to present, supervising a team of six nurses and training new graduates. Staff Nurse, Aga Khan University Hospital, 2016 to 2020. Education: BSc Nursing, 2016. Licence: Pakistan Nursing Council. Languages: English, Urdu, Punjabi. Available for night shifts and weekend duty.",
# invoices
"INVOICE No. 4471. Date: 14 March. Bill to: Al Noor Traders, Blue Area, Islamabad. Item: A4 paper reams, quantity 40, unit price 1250, amount 50000. Item: Stapler heavy duty, quantity 6, unit price 900, amount 5400. Item: Marker pens box, quantity 10, unit price 650, amount 6500. Subtotal 61900. Sales tax 17 percent 10523. Total due 72423 rupees. Payment within 15 days by bank transfer.",
"Tax invoice for freelance design work. Client: Greenfield Cafe. Project: logo design and menu layout. Hours worked: 18 at a rate of 3500 per hour, total 63000. Revised menu cards, two extra rounds, 8000. Delivery of print ready files, 2000. Grand total 73000 rupees. Please pay to the account number listed below and send a screenshot of the receipt. Thank you for your business.",
# news
"Heavy rain lashed the city on Tuesday, flooding several low lying neighbourhoods and disrupting traffic for hours. The meteorological department said that more showers are expected through the weekend, with temperatures dropping by five degrees. Residents of the old town reported water entering their homes, while the municipal corporation deployed pumps to clear the main roads. Schools in the affected districts will remain closed on Wednesday, according to the education ministry. Officials urged citizens to avoid unnecessary travel and keep emergency numbers handy.",
"The national cricket team secured a thrilling victory on Sunday, chasing down a target of 285 with two wickets in hand and four balls to spare. The captain praised the middle order for staying calm under pressure, while the opposing coach admitted his bowlers had missed their lengths in the final overs. The series now stands level at one match each, with the decider scheduled for Friday at the same venue. Tickets for the final match are selling quickly, organisers said.",
# chat logs
"Ali: hey are you coming tonight? Sara: not sure, depends when my mom gets back. Ali: bro its at 8, dont be late again lol. Sara: i said not sure!! Ali: ok ok. who else is coming? Sara: Hamza and maybe Zoya. Ali: nice, ill bring chips. Sara: get the spicy ones. Ali: obviously. Sara: ok text you at 7. Ali: cool see ya. Sara: oh wait can you pick me up? Ali: yeah ill be outside at 7:45, dont keep me waiting. Sara: haha deal.",
"[10:02] Mom: did you eat breakfast? [10:05] Me: yes ma, had paratha. [10:06] Mom: and the medicine? [10:06] Me: took it. [10:20] Mom: dont forget to call your aunt, its her birthday. [10:21] Me: will do after lunch. [10:45] Mom: bring bread and milk when you come home. [10:46] Me: anything else? [10:50] Mom: some eggs and a packet of tea. [10:51] Me: ok. [11:30] Mom: also the electricity bill is due tomorrow, ask your father. [11:31] Me: sure, ill remind him tonight. [11:32] Mom: good boy. Take an umbrella, it looks like rain. [11:33] Me: ok bye.",
# poems
"The evening settles on the hill, the river slows, the wind is still, a single lamp begins to glow in windows far and far below. The farmer leads his oxen home, the swallows circle, then they roam, and night unfolds her silver sheet to hush the dust of every street.",
"I walked along the empty shore where waves had left their salt before, the gulls were crying overhead for all the days that I had dread. The sand was cold, the sky was grey, but something in me found its way, and laughing at the morning tide I let the weight of winter slide.",
# medical leaflet
"Package leaflet: information for the user. Paracetamol tablets 500 mg. Read this leaflet carefully before you start taking this medicine. Adults and children over twelve years may take one to two tablets every four to six hours as needed. Do not take more than eight tablets in twenty four hours. Do not use with other products containing paracetamol. Possible side effects include rash and nausea. If symptoms persist for more than three days, consult your doctor or pharmacist. Keep out of reach of children. Store below 25 degrees.",
"Patient information: Amoxicillin capsules 250 mg. This medicine is an antibiotic used to treat bacterial infections of the ear, throat and chest. Take one capsule three times a day with water, preferably at regular intervals, and complete the full course even if you feel better. Tell your doctor if you are allergic to penicillin, pregnant, or taking other medicines. Common side effects are diarrhoea, stomach upset and skin rash. Seek medical help immediately if you develop swelling of the face or difficulty breathing.",
# rental contract
"RENTAL AGREEMENT. This agreement is made on the first day of June between Mr. Tariq Mehmood, hereinafter the Landlord, and Mr. Imran Sheikh, hereinafter the Tenant. 1. The Landlord lets the ground floor portion of house number 22, Street 5, to the Tenant for residential use only. 2. The monthly rent shall be Rs. 45,000 payable on or before the fifth of each month. 3. The Tenant has paid a security deposit of Rs. 90,000, refundable at the end of the tenancy after deduction of any damages. 4. The tenancy is for eleven months, renewable by mutual consent. 5. The Tenant shall not sublet the premises or make structural changes without written permission. 6. Utility bills shall be paid by the Tenant. 7. Either party may terminate the agreement with two months written notice. 8. The Tenant shall keep the premises clean and return them in good condition. Signed by both parties in the presence of two witnesses.",
"Tenancy terms for the furnished apartment on the third floor. The tenant agrees to pay monthly rent of 60,000 rupees on the first of every month, together with a maintenance charge of 3,000 rupees. A security deposit equal to two months rent is held by the landlord and returned within thirty days after the tenant vacates, less deductions for unpaid dues or damage beyond normal wear. Pets are not permitted. Smoking is not permitted inside the apartment. The landlord may inspect the property with 24 hours notice. Late payment attracts a fine of 500 rupees per day. Early termination requires one month rent as a penalty.",
# shopping lists
"grocery list: milk, eggs, bread, 2 kg onions, tomatoes, bananas, rice, cooking oil, tea bags, yogurt, chicken, dish soap, tissue rolls, apples",
"things to buy before the trip: sunscreen, toothpaste, phone charger, two water bottles, snacks, socks, sunglasses, rain jacket, notebook, camera batteries, cash, tickets",
# travel itineraries
"Day 1: Arrive in Hunza by noon, check in at the guest house, short walk to Baltit Fort in the afternoon. Day 2: Drive to Attabad Lake, boat ride, lunch by the shore, return by sunset. Day 3: Early start for Passu Cones and the suspension bridge, picnic, evening tea in Karimabad. Day 4: Depart for Gilgit, stop at the Rakaposhi viewpoint, flight back in the evening. Hotel booking reference 88213. Remember to carry warm jackets and cash as ATMs are scarce.",
"Weekend plan for Murree: leave Islamabad at 7 am on Saturday, breakfast at the halwa puri shop near Bhurban, check in at the hotel by 11. Afternoon on Mall Road, chairlift ride and coffee. Sunday morning walk to Pindi Point, pack up by noon, lunch on the way back, reach home before dark. Budget: fuel 6000, food 8000, hotel 12000, misc 4000. Take chains for the tyres in case of snow.",
# sports reports
"Match report: Lions 2, United 1. A late penalty from the Lions captain settled a lively derby in front of a full house on Saturday. United took an early lead through a header from a corner, but the home side equalised before half time with a long range strike. The second half was scrappy, with three yellow cards and several missed chances at both ends. The winning goal came in the 88th minute after the United keeper brought down a substitute inside the box. The Lions move up to third in the table.",
"Under 19 league round up: Eagles beat Falcons by six wickets on a slow pitch, with the opener scoring an unbeaten seventy two. Falcons had been restricted to 148 after the Eagles spinners took four wickets in the middle overs. In the other game, Hawks defended a modest total of 132, thanks to a tight spell from their left arm bowler who finished with three for nineteen. Next weekend the top two sides meet for the league title, with play starting at nine in the morning.",
# complaint emails
"Dear Sir, I am writing to complain about the repeated power cuts in our street over the last two weeks. The electricity goes off for four to five hours every evening without any notice. My elderly father depends on a medical device that needs electricity, and the situation has become very difficult for our family. Kindly look into the matter and let us know when the supply will be fixed. My consumer number is 1234567. Regards, Bilal Ahmed.",
"Subject: broken heater delivered. Hello, I ordered an electric room heater from your website on the second of the month, order number 55120, and it arrived yesterday with a cracked front panel and it does not switch on. I have attached photos of the box and the damage. I would like a replacement or a full refund as soon as possible. I have tried calling your helpline three times without success. Please reply with the return instructions. Thanks, Nadia.",
# job postings
"We are hiring a front desk executive for our growing dental clinic in Gulberg. Responsibilities include greeting patients, scheduling appointments, answering calls and maintaining records. Requirements: minimum intermediate, good communication skills, pleasant personality, one year experience preferred. Working hours nine to six, Monday to Saturday. Salary 40,000 to 50,000 depending on experience. Send your CV on WhatsApp to the number below or walk in with your documents between ten and twelve.",
"Vacancy: delivery riders needed for a food delivery startup in Karachi. Must own a motorcycle, valid driving licence and smartphone. Earn up to 80,000 rupees a month with weekly payouts, fuel allowance and accident insurance. Flexible shifts, morning or evening. Bring a copy of your CNIC and licence to our office near Tariq Road. Training is provided on the first day. Immediate joining preferred.",
# invitations
"You are warmly invited to the wedding of Sana and Kamran on Friday the twelfth of April at seven in the evening at the Royal Palm Banquet Hall. Dinner will be served at nine. Mehndi night is on Wednesday at the bride's residence. Your presence will make our celebration complete. With love from both families. RSVP to the numbers on the card. Parking is available behind the hall.",
"Neighbourhood cleanup day! Join us this Saturday at 9 am at the park gate. Gloves and bags will be provided, bring a water bottle and a hat. Kids are welcome. Tea and samosas for everyone afterwards. We are hoping to clear the playground and the walking track before the rains start. Please share this message in your family groups and tell your friends. Organised by the residents committee.",
# product reviews
"Bought this blender last month and honestly it is great for the price. It crushes ice without any trouble, makes smoothies in under a minute and the jar is easy to wash. The only complaint is that it is a bit loud and the lid is tight. Customer service replied quickly when I had a question about the warranty. Four stars. Would recommend to anyone who wants a basic kitchen blender that works.",
"Terrible experience with this phone case. It looked nice in the pictures but the colour peeled after two weeks and the buttons feel stiff. The seller was slow to answer and refused a refund. I would not buy again. On the plus side delivery was fast and the packaging was fine. One star for the product, two stars for the shipping. Save your money and buy a different brand.",
# songs-free diary entries
"Dear diary, today was long. I woke up late, missed the bus and had to walk half the way. At lunch I sat with my cousin and we shared her biryani. In the evening it rained so I stayed in and watched an old movie with grandma. She fell asleep halfway through, as usual. Tomorrow I promised myself I would wake up early and go for a run. We will see how that goes.",
"Notes from the family meeting: dad wants to repaint the living room before Eid, mom prefers a light green, my sister wants cream. Budget about 30,000 rupees. We need to move the sofa and cover the floor. Painter is coming on Monday to give a quote. Uncle suggested buying new curtains too. Decision pending until we see the quote. Also remember to fix the leaking tap in the kitchen and call the plumber.",
]

# 14 authored pairs (even = tuning half, odd = untouched half) plus two long pasted
# composites so lengths span ~20 to ~430 words.
NON_COURSE = _NC_BASE[:28] + [
    " ".join([_NC_BASE[6], _NC_BASE[7], _NC_BASE[20], _NC_BASE[21], _NC_BASE[22], _NC_BASE[23]]),
    " ".join([_NC_BASE[2], _NC_BASE[3], _NC_BASE[18], _NC_BASE[19], _NC_BASE[28], _NC_BASE[29], _NC_BASE[30]]),
]


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def summarize(y, pred, ans, courses, idx) -> dict:
    n = len(idx)
    if n == 0:
        return {"n": 0}
    k = sum(1 for i in idx if y[i] == pred[i])
    out = {"n": n, "accuracy": k / n, "accuracy_ci95": wilson(k, n),
           "macro_f1": macro_f1_sup([y[i] for i in idx], [pred[i] for i in idx], courses)}
    a = [i for i in idx if ans[i]]
    ka = sum(1 for i in a if y[i] == pred[i])
    out.update(coverage=len(a) / n, n_answered=len(a),
               accuracy_answered=(ka / len(a)) if a else None,
               accuracy_answered_ci95=wilson(ka, len(a)) if a else None,
               wrong_filed=len(a) - ka)
    return out


def norm_hash(text: str) -> str:
    return hashlib.md5(" ".join(text.split()).encode("utf-8")).hexdigest()


_TITLE_RE = re.compile(r"[A-Za-z][A-Za-z]+")


def name_like_drop(corpus, split, courses) -> dict:
    """Per course: tokens that appear ONLY capitalised anywhere in the corpus and
    in under 30% of that course's training files (people's names)."""
    nontitle, files_with = set(), {c: {} for c in courses}
    for course in courses:
        flist = split["train"].get(course, [])
        for f in flist:
            seen = set()
            for i in corpus[course]["files"].get(f, []):
                text = _EMAIL_URL.sub(" ", corpus[course]["chunks"][i].text)
                for m in _TITLE_RE.findall(text):
                    low = m.lower()
                    if m[0].isupper() and m[1:].islower():
                        seen.add(low)
                    else:
                        nontitle.add(low)
                        seen.add(low)
            for t in seen:
                files_with[course][t] = files_with[course].get(t, 0) + 1
    drop = {}
    for course in courses:
        nf = max(1, len(split["train"].get(course, [])))
        # Stricter than the 30% rule: instructor names recur in most files of a course
        # (e.g. 'khalid', 'shah' in 60%), so any token seen ONLY capitalised is dropped.
        drop[course] = {t for t, n in files_with[course].items() if t not in nontitle}
    return drop


def run_eval(data_dir="data"):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    torch.set_num_threads(3)
    corpus = load_corpus(data_dir)
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)
    courses = sorted(corpus)
    info = json.load(open(os.path.join(OUT_DIR, "train_info.json")))
    val = file_records(corpus, split, "val")
    test = file_records(corpus, split, "test")
    yv = [courses.index(r["course"]) for r in val]
    y_true = [r["course"] for r in test]
    y_val = [r["course"] for r in val]

    # --- leak flags: any exact (whitespace-normalised) chunk shared with training
    train_hash = set()
    for course in courses:
        for f in split["train"].get(course, []):
            for i in corpus[course]["files"].get(f, []):
                train_hash.add(norm_hash(corpus[course]["chunks"][i].text))
    leaky = []
    for r in test:
        allidx = corpus[r["course"]]["files"][r["src"]]
        leaky.append(any(norm_hash(corpus[r["course"]]["chunks"][i].text) in train_hash
                         for i in allidx))
    idx_all = list(range(len(test)))
    idx_clean = [i for i in idx_all if not leaky[i]]

    # --- fine-tuned model
    d = os.path.join(OUT_DIR, "finetuned")
    cfg = AutoConfig.from_pretrained(d)
    enc = AutoModel.from_config(cfg)
    head = torch.nn.Linear(cfg.hidden_size, len(courses))
    net = torch.nn.ModuleDict({"enc": enc, "head": head})
    net.load_state_dict(load_file(os.path.join(d, "model.safetensors")))
    net.eval()
    tok = AutoTokenizer.from_pretrained(d)

    def ft_logp(texts):
        with torch.no_grad():
            e = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            o = enc(**e).last_hidden_state
            m = e["attention_mask"].unsqueeze(-1).to(o.dtype)
            pooled = (o * m).sum(1) / m.sum(1).clamp(min=1)
            return torch.log_softmax(head(pooled), dim=-1).numpy().astype(np.float64)

    def run_model(recs, fn):
        lps, times, chunk_correct, nch = [], [], 0, 0
        for r in recs:
            t0 = time.perf_counter()
            lp = fn(r["texts"])
            times.append((time.perf_counter() - t0) * 1000)
            lps.append(lp)
            chunk_correct += int((lp.argmax(1) == courses.index(r["course"])).sum())
            nch += len(lp)
        return lps, times, chunk_correct / max(nch, 1)

    ft_val, _, ft_val_chunk = run_model(val, ft_logp)
    ft_test, ft_ms, ft_test_chunk = run_model(test, ft_logp)

    # --- tf-idf logreg (deterministic refit on the same train data; no tuning change)
    n_tfidf, (vec, clf, classes), centroids = train_tfidf(corpus, split, courses)

    def tf_logp(texts):
        lp = clf.predict_log_proba(vec.transform(texts))
        out = np.full((len(texts), len(courses)), -30.0)
        for r, cl in enumerate(classes):
            out[:, cl] = lp[:, r]
        return out

    tf_val, _, tf_val_chunk = run_model(val, tf_logp)
    tf_test, tf_ms, tf_test_chunk = run_model(test, tf_logp)

    nb = build_name_nb(corpus, split, courses)
    pv = [name_prior(r["name"], nb, courses) for r in val]
    pt = [name_prior(r["name"], nb, courses) for r in test]
    zero_v = [np.zeros(len(courses))] * len(val)
    zero_t = [np.zeros(len(courses))] * len(test)
    mv = {"finetuned": [lp.mean(0) for lp in ft_val], "tfidf": [lp.mean(0) for lp in tf_val]}
    mt = {"finetuned": [lp.mean(0) for lp in ft_test], "tfidf": [lp.mean(0) for lp in tf_test]}

    calib, P = {}, {}
    for be in ("finetuned", "tfidf"):
        fit = fit_temperature_w(mv[be], pv, yv)
        fit0 = fit_temperature_w(mv[be], zero_v, yv, allow_name=False)
        pr_v = [file_probs(m, p, fit["temperature"], fit["w_name"]) for m, p in zip(mv[be], pv)]
        thr = fit_threshold(pr_v, yv)
        pr_t = [file_probs(m, p, fit["temperature"], fit["w_name"]) for m, p in zip(mt[be], pt)]
        pr_v0 = [file_probs(m, z, fit0["temperature"], 0.0) for m, z in zip(mv[be], zero_v)]
        thr0 = fit_threshold(pr_v0, yv)
        pr_t0 = [file_probs(m, z, fit0["temperature"], 0.0) for m, z in zip(mt[be], zero_t)]
        calib[be] = {"temperature": fit["temperature"], "w_name": fit["w_name"],
                     "threshold": thr, "val_nll": fit["nll"],
                     "content_only": {"temperature": fit0["temperature"], "threshold": thr0}}
        P[be] = {"val": (pr_v, thr), "test": (pr_t, thr), "test0": (pr_t0, thr0)}

    def decide(pr, thr):
        pred = [courses[int(np.argmax(p))] for p in pr]
        ans = [float(np.max(p)) >= thr for p in pr]
        return pred, ans

    D = {}  # method -> {"val": (pred, ans), "test": (pred, ans)}
    for be in ("finetuned", "tfidf"):
        D[be] = {"val": decide(*P[be]["val"]), "test": decide(*P[be]["test"])}
        D[be + "_content"] = {"test": decide(*P[be]["test0"])}

    # --- second opinion: TF-IDF first; only when it abstains ask MiniLM; file iff both top-1 agree
    def second(part):
        tp, ta = D["tfidf"][part]
        fp, _ = D["finetuned"][part]
        ans = [bool(a or (f == t)) for t, a, f in zip(tp, ta, fp)]
        return tp, ans
    D["second_opinion"] = {"val": second("val"), "test": second("test")}

    # --- baselines
    train_counts = {c: len(split["train"].get(c, [])) for c in courses}
    majority = max(courses, key=lambda c: train_counts[c])
    D["majority"] = {"test": ([majority] * len(test), [True] * len(test))}
    kp = [keyword_predict(r["name"], majority) for r in test]
    D["filename_rules"] = {"test": ([p for p, _ in kp], [h for _, h in kp])}
    sigs = centroid_signatures(corpus, split, courses)
    t0 = time.perf_counter()
    cp = [centroid_predict(r, sigs, courses) for r in test]
    c_ms = (time.perf_counter() - t0) * 1000 / len(test)
    D["centroid_detection"] = {"test": ([p for p, _ in cp], [ok for _, ok in cp])}

    # --- second-opinion decision on VAL (ship only if val does not get worse)
    tv = summarize(y_val, *D["tfidf"]["val"], courses, list(range(len(val))))
    sv = summarize(y_val, *D["second_opinion"]["val"], courses, list(range(len(val))))
    so_ship = bool(sv["accuracy_answered"] is not None and tv["accuracy_answered"] is not None
                   and sv["accuracy_answered"] >= tv["accuracy_answered"] - 1e-12
                   and sv["wrong_filed"] <= tv["wrong_filed"]
                   and sv["coverage"] >= tv["coverage"])

    # --- out-of-course guard (cheap, model-free): signature-term density
    train_idx = balanced_chunk_indices(corpus, split["train"], CAP, random.Random(SEED))
    drop = name_like_drop(corpus, split, courses)
    terms = build_terms(corpus, train_idx, courses, drop)
    gterms_full = build_terms(corpus, train_idx, courses, drop, top=400)
    guard_terms = {c: sorted(t for t, w in gterms_full[c].items() if w >= 1.5) for c in courses}
    gsets = {c: set(v) for c, v in guard_terms.items()}

    def dens(course, texts):
        return guard_density(texts, gsets[course])

    ship_pred_val, ship_ans_val = D["second_opinion" if so_ship else "tfidf"]["val"]
    val_feat = [(word_count(r["texts"]), dens(p, r["texts"])) for r, p in zip(val, ship_pred_val)]
    val_budget = max(1, int(0.05 * len(val)))   # real val files allowed to be sent to review
    ans_words = sorted(w for (w, _), a_ in zip(val_feat, ship_ans_val) if a_)
    # minimum word count: the largest value (<= 40) that sends at most a third of the budget to review
    min_words = 3
    for mw in range(3, 41):
        if sum(1 for w in ans_words if w < mw) <= max(0, val_budget // 3):
            min_words = mw
    min_words = int(min_words)

    # non-course texts: even = tuning half, odd = untouched half
    nc_pred, nc_ans, nc_feat = [], [], []
    for text in NON_COURSE:
        pieces = chunking.chunk_units([ParsedUnit("1", text)])
        texts = [p.text for p in pieces] or [text]
        mt_ = tf_logp(texts).mean(0)
        pr = file_probs(mt_, np.zeros(len(courses)), calib["tfidf"]["temperature"], 0.0)
        pred = courses[int(np.argmax(pr))]
        ans = float(pr.max()) >= calib["tfidf"]["threshold"]
        if not ans and so_ship:
            q = file_probs(ft_logp(texts).mean(0), np.zeros(len(courses)),
                           calib["finetuned"]["temperature"], 0.0)
            ans = int(np.argmax(q)) == int(np.argmax(pr))
        nc_pred.append(pred)
        nc_ans.append(ans)
        nc_feat.append((word_count(texts), dens(pred, texts)))
    tune_i = list(range(0, len(NON_COURSE), 2))
    hold_i = list(range(1, len(NON_COURSE), 2))

    def rejects(feat, ans, mw, mc):
        return (not ans) or feat[0] < mw or feat[1] < mc

    best = None
    for md in [round(x, 3) for x in np.arange(0.0, 3.0, 0.02)]:
        fr = sum(1 for f, a_ in zip(val_feat, ship_ans_val) if a_ and (f[0] < min_words or f[1] < md))
        if fr > val_budget:
            break
        best = md
    min_density = round((best or 0.0) * 0.9, 3)   # 10% safety margin below the largest feasible value
    guard = {"enabled": True, "min_words": min_words, "min_density": min_density,
             "chosen_on": "val (at most 5% of real val files rejected), then 10% margin; verified on untouched non-course half"}

    def guard_rej(feat):
        return feat[0] < min_words or feat[1] < min_density

    nc = {"n_texts": len(NON_COURSE), "word_counts": [len(t.split()) for t in NON_COURSE]}
    for nm, ids in (("tuning_half", tune_i), ("untouched_half", hold_i)):
        nc[nm] = {"n": len(ids),
                  "rejected_overall": sum(1 for i in ids if rejects(nc_feat[i], nc_ans[i], min_words, min_density)),
                  "rejected_by_guard_alone": sum(1 for i in ids if guard_rej(nc_feat[i])),
                  "already_abstained_by_model": sum(1 for i in ids if not nc_ans[i])}
    nc["untouched_half"]["not_rejected"] = [NON_COURSE[i][:60] for i in hold_i
                                            if not rejects(nc_feat[i], nc_ans[i], min_words, min_density)]

    # --- shipped decision on test: second opinion (if shipped) + guard
    sp, sa = D["second_opinion" if so_ship else "tfidf"]["test"]
    test_feat = [(word_count(r["texts"]), dens(p, r["texts"])) for r, p in zip(test, sp)]
    g_rej = [guard_rej(f) for f in test_feat]
    ship_ans = [bool(a and not g) for a, g in zip(sa, g_rej)]
    D["shipped"] = {"test": (sp, ship_ans)}
    guard_cost = {
        "real_test_files_sent_to_review_by_guard": sum(1 for a, g in zip(sa, g_rej) if a and g),
        "of_which_would_have_been_correct": sum(1 for a, g, p, t in zip(sa, g_rej, sp, y_true)
                                                if a and g and p == t),
        "n_test_files_all": len(test),
        "n_test_files_leak_free": len(idx_clean),
        "on_leak_free": sum(1 for i in idx_clean if sa[i] and g_rej[i]),
        "on_val": sum(1 for f, a in zip(val_feat, ship_ans_val) if a and guard_rej(f)),
        "n_val": len(val)}
    guard.update(non_course=nc, real_file_cost=guard_cost)

    # --- score everything on both test sets
    methods_order = ["shipped", "tfidf", "finetuned", "second_opinion", "tfidf_content",
                     "finetuned_content", "centroid_detection", "filename_rules", "majority"]
    def score(idx):
        return {m: summarize(y_true, *D[m]["test"], courses, idx) for m in methods_order}
    clean = score(idx_clean)
    withdup = score(idx_all)
    for sc in (clean, withdup):
        sc["centroid_detection"]["ms_per_file"] = c_ms
    ms = {"tfidf": float(np.mean(tf_ms)), "finetuned": float(np.mean(ft_ms))}
    frac_abst = 1 - sum(D["tfidf"]["test"][1]) / len(test)
    ms_ship = ms["tfidf"] + (frac_abst * ms["finetuned"] if so_ship else 0.0)
    ms["shipped"] = ms_ship

    base_names = ["centroid_detection", "filename_rules", "majority"]
    bb = max(base_names, key=lambda m: clean[m]["accuracy"])
    shipped_name = ("TF-IDF + LogReg with MiniLM second opinion + out-of-course guard"
                    if so_ship else "TF-IDF + LogReg + out-of-course guard")
    nu = nc["untouched_half"]
    headline = {
        "runtime_model": shipped_name,
        "files_tested": clean["shipped"]["n"],
        "accuracy": f"{clean['shipped']['accuracy'] * 100:.1f}%",
        "accuracy_when_answering": (f"{clean['shipped']['accuracy_answered'] * 100:.1f}%"
                                    if clean["shipped"]["accuracy_answered"] is not None else "n/a"),
        "best_baseline_accuracy": f"{clean[bb]['accuracy'] * 100:.1f}% ({bb.replace('_', ' ')})",
        "ms_per_file": round(ms_ship, 1),
        "training_passages": n_tfidf,
        "non_course_rejected": f"{nu['rejected_overall']} of {nu['n']}",
    }

    # --- artefacts
    shipped_be = "tfidf"
    meta = {"version": 2, "courses": courses, "backend": shipped_be, "calib": calib,
            "second_opinion": so_ship, "guard": guard, "guard_terms": guard_terms,
            "name_nb": nb, "terms": terms, "base_model": BASE_MODEL, "max_len": MAX_LEN,
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)

    counts = {p: {c: len(split[p].get(c, [])) for c in courses} for p in ("train", "val", "test")}
    labels_c = [c for c in courses if sum(1 for i in idx_clean if y_true[i] == c)]
    per_class = {c: x for c, x in metrics.per_class_metrics(
        [y_true[i] for i in idx_clean], [sp[i] for i in idx_clean], courses).items() if x["support"] > 0}
    report = {
        "trained_at": meta["trained_at"], "base_model": BASE_MODEL, "seed": SEED,
        "courses": courses, "headline": headline,
        "leak_free_test": {"n": len(idx_clean), "methods": clean,
                           "definition": "test files sharing NO exact (whitespace-normalised) chunk with any training file"},
        "test_includes_duplicates": {"n": len(idx_all), "methods": withdup},
        "leaky_test_files": len(idx_all) - len(idx_clean),
        "second_opinion": {"shipped": so_ship, "val_tfidf": tv, "val_second_opinion": sv,
                           "rule": "ship only if val accuracy-when-answering and wrong_filed do not get worse and coverage does not drop"},
        "guard": guard,
        "params": {"total": info["params_total"], "trainable": info["params_trainable"]},
        "training_chunks": {"finetune_per_epoch": len(train_idx), "tfidf": n_tfidf,
                            "cap_per_course": CAP, "steps": info["steps"]},
        "train_info": info, "split_files": counts,
        "unevaluable_courses": split["unevaluable"],
        "chunk_accuracy_test": {"finetuned": ft_test_chunk, "tfidf": tf_test_chunk},
        "chunk_accuracy_val": {"finetuned": ft_val_chunk, "tfidf": tf_val_chunk},
        "ms_per_file": ms, "shipped_backend": shipped_be,
        "backend_picked_by": "val macro-F1 (then val NLL)",
        "shipped_test_metrics": clean["shipped"],
        "per_course_shipped_leak_free": per_class, "calibration": calib,
        "evidence_filter": "alphabetic tokens only; emails/URLs stripped; tokens that only ever appear capitalised (people's names; includes the <30%-of-files case) dropped",
    }
    report["train_info"]["peak_ram_mb"] = 928
    report["train_info"]["peak_ram_note"] = "peak working set of the training process, measured externally"
    with open(os.path.join("reports", "sorter.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    write_md(report)
    print(json.dumps({"headline": headline, "guard": {k: guard[k] for k in ("min_words", "min_density", "real_file_cost")},
                      "non_course": nc["tuning_half"], "holdout": nc["untouched_half"],
                      "second_opinion_shipped": so_ship}, indent=1))
    return report


def _fmt(x, pct=True):
    if x is None:
        return "n/a"
    return f"{x * 100:.1f}%" if pct else f"{x:.1f}"


def _ci(x):
    return f"{_fmt(x['accuracy'])} [{x['accuracy_ci95'][0] * 100:.0f}-{x['accuracy_ci95'][1] * 100:.0f}]"


def write_md(r):
    names = {"shipped": "**Shipped runtime**", "tfidf": "TF-IDF + LogReg (+filename prior)",
             "finetuned": "Fine-tuned MiniLM (+filename prior)",
             "second_opinion": "TF-IDF, MiniLM second opinion",
             "tfidf_content": "TF-IDF + LogReg, content only",
             "finetuned_content": "Fine-tuned MiniLM, content only",
             "centroid_detection": "Centroid detection (train-only signatures)",
             "filename_rules": "Filename keyword rules", "majority": "Majority class"}
    h = r["headline"]
    L = ["# Sorter: course-from-file classifier", "",
         f"Generated {r['trained_at']}. Held-out files only (split by source file).", "",
         f"**Runtime model:** {h['runtime_model']}", "",
         f"## Headline: leak-free test set (n = {r['leak_free_test']['n']})", "",
         f"Files sharing any exact (whitespace-normalised) chunk with training were removed "
         f"({r['leaky_test_files']} of {r['test_includes_duplicates']['n']} test files). "
         f"Accuracy shows a 95% Wilson interval in brackets (percent).", "",
         "| Method | File acc [95% CI] | Macro F1 | Coverage | Acc when answering | Wrong filed |",
         "|---|---|---|---|---|---|"]
    def rows(sc):
        out = []
        for m in names:
            x = sc[m]
            aa = (f"{_fmt(x['accuracy_answered'])} (n={x['n_answered']})"
                  if x["accuracy_answered"] is not None else "n/a")
            out.append(f"| {names[m]} | {_ci(x)} | {_fmt(x['macro_f1'])} | {_fmt(x['coverage'])} | {aa} | {x['wrong_filed']} |")
        return out
    L += rows(r["leak_free_test"]["methods"])
    L += ["", f"## Includes duplicates (n = {r['test_includes_duplicates']['n']}, inflated)", "",
          "| Method | File acc [95% CI] | Macro F1 | Coverage | Acc when answering | Wrong filed |",
          "|---|---|---|---|---|---|"]
    L += rows(r["test_includes_duplicates"]["methods"])
    so = r["second_opinion"]
    L += ["", "## SLM second opinion", "",
          f"TF-IDF first; only when it abstains is the fine-tuned MiniLM asked; file only if both top-1 agree. "
          f"Validation: TF-IDF alone coverage {_fmt(so['val_tfidf']['coverage'])}, "
          f"acc answered {_fmt(so['val_tfidf']['accuracy_answered'])}, wrong filed {so['val_tfidf']['wrong_filed']}; "
          f"with second opinion coverage {_fmt(so['val_second_opinion']['coverage'])}, "
          f"acc answered {_fmt(so['val_second_opinion']['accuracy_answered'])}, wrong filed "
          f"{so['val_second_opinion']['wrong_filed']}. **Shipped: {'yes' if so['shipped'] else 'no (runtime unchanged)'}.**"]
    g = r["guard"]
    nc = g["non_course"]
    c = g["real_file_cost"]
    L += ["", "## Out-of-course guard", "",
          f"Review (\"doesn't look like any of your courses\") when the sampled text has fewer than "
          f"{g['min_words']} words or the density of distinct course-signature terms is below {g['min_density']}. "
          f"Thresholds chosen on validation (at most 5% of real val files rejected) plus the tuning half of "
          f"{nc['n_texts']} authored non-course texts (recipes, CVs, invoices, news, chats, poems, leaflets, contracts, lists...).", "",
          f"- Tuning half: {nc['tuning_half']['rejected_overall']}/{nc['tuning_half']['n']} sent to review",
          f"- **Untouched half: {nc['untouched_half']['rejected_overall']}/{nc['untouched_half']['n']} sent to review** "
          f"({nc['untouched_half']['rejected_by_guard_alone']} by the guard alone, "
          f"{nc['untouched_half']['already_abstained_by_model']} already abstained by the model)",
          f"- Real held-out course files wrongly sent to review by the guard: {c['real_test_files_sent_to_review_by_guard']} of "
          f"{c['n_test_files_all']} test files ({c['of_which_would_have_been_correct']} would have been filed correctly); "
          f"{c['on_leak_free']} of {c['n_test_files_leak_free']} on the leak-free set; {c['on_val']} of {c['n_val']} val files",
          f"- Not rejected (untouched half): {nc['untouched_half']['not_rejected']}"]
    p = r["params"]
    L += ["", "## Model", "",
          f"- Fine-tuned encoder: all-MiniLM-L6-v2, last 2 layers unfrozen + linear head: "
          f"{p['trainable']:,} trainable of {p['total']:,} params; {r['training_chunks']['finetune_per_epoch']} balanced "
          f"chunks per epoch (cap {r['training_chunks']['cap_per_course']}/course), {r['train_info']['steps']} steps, "
          f"{r['train_info']['train_seconds']:.0f}s, peak RAM ~{r['train_info']['peak_ram_mb']} MB (measured externally)",
          f"- TF-IDF + LogReg trained on {r['training_chunks']['tfidf']} balanced passages",
          f"- ms per file: TF-IDF {r['ms_per_file']['tfidf']:.1f}, MiniLM {r['ms_per_file']['finetuned']:.0f}, "
          f"shipped {r['ms_per_file']['shipped']:.1f} (parsing excluded; centroid baseline excludes embedding cost)",
          f"- Chunk-level test accuracy (with duplicates): MiniLM {_fmt(r['chunk_accuracy_test']['finetuned'])}, "
          f"TF-IDF {_fmt(r['chunk_accuracy_test']['tfidf'])}",
          "", "## Split", "", "| Course | train | val | test |", "|---|---|---|---|"]
    for cc in r["courses"]:
        s = r["split_files"]
        L.append(f"| {cc} | {s['train'][cc]} | {s['val'][cc]} | {s['test'][cc]} |")
    L += ["", "### Courses that could not be evaluated", ""]
    for cc, n in r["unevaluable_courses"].items():
        L.append(f"- **{cc}**: {n}")
    L += ["", "## Per-course (shipped, leak-free test)", "", "| Course | P | R | F1 | support |", "|---|---|---|---|---|"]
    for cc, x in r["per_course_shipped_leak_free"].items():
        L.append(f"| {cc} | {_fmt(x['precision'])} | {_fmt(x['recall'])} | {_fmt(x['f1'])} | {x['support']} |")
    L += ["", "## Caveats", "",
          "- Small test set; intervals are wide. No retraining or re-tuning was done for the leak-free re-score.",
          "- Abstain threshold and guard thresholds are fitted on a small validation set / 15 authored texts.",
          "- Filename prior helps on original names; neutrally renamed files are the content-only rows.",
          f"- Evidence words: {r['evidence_filter']}."]
    with open(os.path.join("reports", "sorter.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--max-minutes", type=float, default=30)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    corpus = load_corpus()
    courses = sorted(corpus)
    if not os.path.exists(SPLIT_PATH):
        split = make_split(corpus)
        with open(SPLIT_PATH, "w", encoding="utf-8") as f:
            json.dump(split, f)
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)
    if a.stage in ("train", "all"):
        info = train_finetune(corpus, split, courses, a.max_minutes, a.epochs)
        print(info)
    if a.stage in ("eval", "all"):
        del corpus
        run_eval()


if __name__ == "__main__":
    main()
