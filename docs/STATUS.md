# Madad — Project Status Snapshot

_Last updated: 2026-07-18 · branch `main`_

A one-page "where we stand right now." For scope see [Madad_PRD_v2.md](../Madad_PRD_v2.md)
and [DESIGN_V2.md](DESIGN_V2.md); for the detailed per-feature build log with
measured numbers and every real bug found, see [TASKS.md](TASKS.md).

## What Madad is

An **offline, local-first semantic study-search engine** for university course
materials (PDF/PPTX/DOCX/images-via-OCR): keyword (BM25), semantic (KD-tree/LSH),
and hybrid search, plus topic classification, prerequisite graphs, adaptive
scheduling, flashcards/quizzes, an AI tutor, and feedback-driven learning. Single
user, single machine, no cloud. It is also **two graded deliverables**: the C++
**Engine** (Data Structures) and the Python **Brain** (AI). The from-scratch data
structures and trained classifiers are the graded artifacts.

## Health at a glance

| Signal | Status |
|---|---|
| Brain unit tests | **246 passing** (28 modules, 18 test files) |
| Engine self-tests | **11,088 checks passing** (`engine\build.bat test`) |
| Evaluation set | 23 questions; retrieval baseline **nDCG@10 ≈ 0.50** (hybrid), recall@5 ≈ 0.50 |
| Real corpus | 11 courses / ~39k chunks ingested; **DBS + OOP fully tagged** and used for all verification |
| Interface contract | frozen & versioned; all v2 additions are additive (format_version still 1) |
| Working tree | clean, all work pushed to `origin/main` |

## Feature status (against DESIGN_V2)

**v1 (P0 + P1) — COMPLETE**
- Ingestion, chunking, TF-IDF + embeddings, OCR (Tesseract 5.4, auto-discovered)
- Engine: from-scratch hash table, inverted index + BM25, trie autocomplete,
  AVL, KD-tree + LSH, concept graph (BFS/DFS/Dijkstra), binary serialization
  with CRC32 + version, JSON CLI protocol
- Trained topic classifiers (DBS 90.5%, OOP 80.6%), from-scratch eval suite
- Weakness scoring, revision packs, Streamlit GUI, Ask Mode (cited, retrieval-gated)

**v2 Phase 1 — COMPLETE:** F7 ranking v2 · F13a feedback logging · F2 topic
discovery · F1 course detection · F3 `.madad` packages · F17a universal import

**v2 Phase 2 — in progress:**

| Feature | Status |
|---|---|
| F5 knowledge graph v2 (prereqs, topo-sort, MST) | ✅ Complete (Engine + Brain predictor) |
| F6 adaptive learning (mastery, retention, priority) | ✅ Complete |
| F9 flashcards & MCQ quizzes | ✅ Complete |
| F8 AI tutor (intent router, anchored explanations, TextRank) | ✅ Complete |
| F13b online learning (quality prior + online LTR) | ✅ Complete |
| F14 learning analytics / BKT (Baum-Welch EM, Fenwick, BKT-vs-EWMA) | ✅ Complete |
| **F15 OCR post-correction** | ⏭️ **NEXT** |
| F4a dedup-on-import · F11a course router | ⏳ Planned |

## Most recent work (this session)

- **F8 AI tutor** finished and verified; fixed 4 real extraction bugs (line-wrap
  truncation, missing article, exact- and near-duplicate sentence selection).
- **F13b online learning:** quality prior folded into the ranker (contract +
  Engine + Brain) + online pairwise LTR with an **eval-set safety rail that
  rolls weights back on nDCG regression**. Verified end-to-end on real data.
- **F14 learning analytics (BKT):** Bayesian Knowledge Tracing from scratch —
  **Baum-Welch EM** (validated by a synthetic parameter-recovery test), logistic
  learning-curve fit, a **Fenwick tree** for range aggregates, and a from-scratch
  **BKT-vs-EWMA** next-answer metric. `brain stats` runs on the real corpus; a
  real-data run caught and fixed a degenerate-EM-on-tiny-data bug.

## How to run the important things

```bash
# Engine: build + run all self-tests
engine\build.bat test

# Brain: full unit suite (needs PYTHONIOENCODING=utf-8 on Windows consoles)
python -m unittest discover -s brain/tests

# Search (hybrid + fitted re-ranker + feedback prior)
python -m brain query "normalization" --course DBS --rerank --use-feedback

# AI tutor (LLM optional; extractive floor always works)
python -m brain tutor "explain JDBC" --course OOP           # add --no-llm to force extractive
python -m brain train-intent-router                         # one-time, builds intent_router.joblib

# Feedback → online learning
python -m brain feedback --course DBS --chunk <id> --signal up --query "normalization"
python -m brain learn-online --course DBS                   # safety-railed weight update

# Learning analytics (BKT knowledge state, strengths/weak areas, BKT vs EWMA)
python -m brain stats --course OOP

# Evaluation + ranking fit + GUI
python -m brain evaluate
python -m brain fit-ranking
streamlit run gui/app.py
```

Ask Mode / tutor LLM polish use Ollama at
`C:\Users\HP\AppData\Local\Programs\Ollama` (`qwen2.5:7b` pulled; pass
`--model` since `llama3.2` isn't installed). The tutor and Ask Mode never answer
without retrieved sources.

## Known limitations (disclosed, not hidden)

- **Evaluation set is 23 questions** (target 50) — retrieval numbers are honest
  but modest because later questions target large textbooks; grow the set before
  tuning fusion. This is user work.
- Tutor **topic matching is lexical** (word-fragment overlap), not NER; the
  intent router is trained on an **authored** template dataset (no real logged
  questions exist yet).
- Online learning: single-user feedback is **sparse**, so convergence is slow —
  hence the deliberately conservative prior (Beta α=β=3), light weight (0.15), and
  small η. Quality priors are **personal** and never travel in `.madad` packages.
- Real DBS corpus contains an unrelated student project ("Crime Management
  System") that occasionally surfaces as off-topic results — an ingestion-scope
  issue, not a retrieval bug.
- Cross-course prerequisite generalization is **below chance** (documented in the
  CS272 report §6) — diagnosed as genuinely weak temporal signal, not a code bug.

## Environment quirks (so the next run doesn't re-learn them the hard way)

- Compiler is **MinGW g++ 6.3, C++14**; no CMake — plain `engine\build.bat`
  (ASCII-only .bat). Engine avoids all STL containers (own `Vec<T>`).
- Windows consoles need `PYTHONIOENCODING=utf-8` for non-cp1252 output.
- `data/` is **gitignored** — course data, models, feedback, and fitted weights
  stay local and are never committed.

## What's next (per DESIGN_V2 §23 build order)

See [FUTURE_TASKS.md](FUTURE_TASKS.md) for the full checklist to project end.

1. **F15 — OCR post-correction:** BK-tree + weighted Levenshtein + from-scratch
   bigram LM; overlay-with-provenance; measure retrieval recall on scanned docs
   before/after.
2. **F4a dedup-on-import** (MinHash/LSH + Union-Find + Bloom) · **F11a course
   router + LRU shard cache**.
3. **Report + demo prep (user):** extend eval set toward 50, re-enter DBS marks,
   convert the two report drafts to the instructor format, feature-freeze,
   rehearse the standalone demos.
