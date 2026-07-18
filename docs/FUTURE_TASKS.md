# Madad — Future Tasks (from here to the end)

_Forward-looking checklist. Companion to [STATUS.md](STATUS.md) (where we stand)
and [TASKS.md](TASKS.md) (what's already done, with measured numbers)._

Ordering follows [DESIGN_V2.md](DESIGN_V2.md) §23. Rules that apply to **every**
task below (from CLAUDE.md):

- **Brain/Engine split is hard.** Search/data-structures → Engine; parsing/ML/
  evaluation → Brain; rendering → thin layer. No cross-half imports.
- **Contract-first.** Any interchange-format or protocol change edits
  [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md) *first*; additive fields keep
  `format_version` (bump only on a real format break).
- **From-scratch means from scratch** for the Engine's graded structures and the
  Brain's evaluation metrics. sklearn/numpy fine for Brain ML.
- **Verify on the real corpus** (`data/courses/`, DBS + OOP tagged) via CLI, not
  just unit tests. Record honest numbers + real bugs in TASKS.md per feature.
- **Fail loud, idempotent, disclose synthetic data.** Commit in one-line units,
  no Claude co-author trailer. `data/` is gitignored.

Done so far (v2): F7, F13a, F2, F1, F3, F17a (Phase 1); F5, F6, F9, F8, F13b
(Phase 2). **Next up: F14.**

---

## Phase 2 — remaining (make Madad smart)

### ▶ F14 — Learning Analytics & Knowledge Evolution (BKT)  — NEXT
_Brain-only. DESIGN_V2 §12. ~1.5–2 weeks. The AI centerpiece for this stretch._

- [ ] **Event log** already partly exists (quiz attempts, review logs, flashcard
      results): unify into one append-only `(timestamp, topic, item, correct,
      response_quality)` stream in `data/personal/` (reuse F6's merged history).
- [ ] **Bayesian Knowledge Tracing from scratch** (`brain/bkt.py`): hidden
      known/unknown state per (topic); params P(L₀), P(T), P(S), P(G); forward
      update after each observation; **EM fit** over the user's own history.
      Fall back to course-level pooled params below ~20 observations per topic.
- [ ] **From-scratch logistic learning-curve fit** `M(t)=1/(1+e^{−k(t−t₀)})` per
      topic (gradient descent) → personal learning-rate `k` insight feeds F6's
      time estimates.
- [ ] **Fenwick (binary-indexed) tree** over the event timeline for O(log n)
      range aggregates — the honest home for the tree structure; powers growth
      plots without rescanning. (Engine or Brain? Keep it Brain-side numpy: it's
      analytics over personal data, not a persisted index — but note the choice.)
- [ ] **From-scratch metrics:** next-answer prediction accuracy; **BKT vs. F6
      EWMA** baseline comparison table (the report deliverable). Add to
      `brain/metrics.py`; do NOT use a library metric.
- [ ] CLI: `python -m brain stats [--course X]` → strengths/weak-areas/growth
      (text sparkline is fine; GUI is a thin later layer).
- [ ] Verify on real DBS/OOP marks + review logs; seed the demo from existing
      usage data and **disclose** it. Record findings in TASKS.md, update memory.
- [ ] **Watch-outs:** classic BKT assumes no forgetting (note it; F6's retention
      curve is the complement); EM needs enough observations (pooled fallback).

### F15 — OCR Post-Correction ("AI Notes Improvement")
_Brain-heavy + one graded structure. DESIGN_V2 §13. ~1.5 weeks. Independent of
F14 — can slot earlier if scanned-doc pain justifies it._

- [ ] **BK-tree from scratch** keyed by **weighted Levenshtein** (OCR confusion
      costs: 0↔o, 1↔l/i, rn↔m, 5↔s cheap; others expensive). Triangle-inequality
      pruning — the DSA report artifact. Query radius ≤ 2 over course vocabulary
      (term stats from clean, non-OCR docs).
- [ ] **From-scratch bigram LM** (add-k smoothing) over the course corpus for
      context ranking: `P(cand) ∝ corpus_freq × context_fit` (noisy-channel /
      Norvig-Kernighan — citable).
- [ ] **Overlay + provenance, never in-place:** corrections above threshold set
      `ocr_corrected: true`, keep original text, index both versions of ambiguous
      tokens. Below threshold: leave flagged as v1 does. **Contract:** may need a
      chunk-record field for the overlay → edit contract first (additive).
- [ ] Optional whole-page LLM cleanup pass ("fix OCR, change nothing else"),
      diffed + threshold-gated. Polish, not dependency.
- [ ] **Self-evaluating:** synthetically corrupt clean text with an OCR-noise
      model → measure correction accuracy AND **retrieval recall on scanned docs
      before/after** on the standing eval set (the number that matters).
- [ ] Verify on the real 46 flagged OCR chunks in DBS; record findings.
- [ ] **Watch-outs:** course vocab misses proper nouns (general-English fallback
      at higher cost); correction can be confidently wrong → threshold+overlay.

### F4a — Dedup-on-Import (MinHash / Union-Find slice)
_Brain. DESIGN_V2 §5 (dedup half only; registry is Phase 3). ~few days._

- [ ] **MinHash + LSH banding** over chunk shingles to detect near-duplicates
      (Jaccard > 0.9); **Union-Find** (path compression + union by rank) merges
      clusters, keeping the higher-OCR-confidence copy. **Bloom filter** over
      chunk hashes pre-screens before the expensive pass. (Union-Find already
      exists in `engine/src/core/union_find.hpp` from F5 — reuse/port.)
- [ ] Wire into `brain ingest` / `package import`; idempotent.
- [ ] Verify on a real re-download of the same slides (students re-download
      constantly) — measure duplicates collapsed. Record findings.

### F11a — Course Router + LRU Shard Cache
_Engine + Brain. DESIGN_V2 §18 move 1. ~1.5 weeks. Cheap now, essential later._

- [ ] **Route, then search:** classify a query to top-m (m≈3) courses via F1
      signatures; search only those shards. Keep exhaustive cross-course mode as
      the benchmark comparison (routed vs. exhaustive: recall lost vs. speedup).
- [ ] **LRU cache** of hot course indexes with a byte budget (Engine-side).
- [ ] Fall back to exhaustive when router confidence is low.
- [ ] Benchmark routed vs. exhaustive on the multi-course corpus; report table.

---

## Phase 3 — long-term vision (matters once others use it)

### F4b — Community Registry (static Git index)
_DESIGN_V2 §5. Registry = a Git repo of manifests + URLs; clients clone/pull;
search is local. Trust = SHA-256 + optional ed25519 signature ("unsigned" shown
prominently). No server code, no accounts._
- [ ] Static-registry format + local search; namespaced label merging
      (`pkg_id/topic`, `manual` beats `auto`).

### F11b — Full Scale-Out (PQ, HNSW, compaction)
_DESIGN_V2 §18 moves 2–4. The flagship Phase-3 graded structures._
- [ ] Shards as LSM-ish segments; periodic **k-way merge via min-heap** compaction.
- [ ] Memory-mapped embeddings; **Bloom filter per shard** over terms; optional
      **product quantization** (reuse F2 k-means per subvector), PQ scan → exact
      re-rank top-200.
- [ ] **From-scratch HNSW** (layered skip-list-over-graph, greedy descent + beam
      search) — directly answers the KD-tree curse-of-dimensionality story.
      _(Benchmark: mmap behaves differently on Windows — measure, don't assume.)_

### F12 — Model Packs / Capability Tiers
_DESIGN_V2 §19. The discipline (embedding dim read from headers, model identity in
manifests) already started in Phase 1; formalize the tooling: tiered model packs,
capability negotiation on import._

### F16 — AI Reading Mode
_Brain API + GUI. DESIGN_V2 §14. Brain side ~3 days; the cost is GUI (not graded,
cut first — hence Phase 3 despite high demo value)._
- [ ] One Brain API: `annotate(chunk_ids[]) → {topics, exam_likelihood,
      prerequisites, related, weakness, ocr_flags}` — fans out to existing
      classifier + quiz-freq stats + F5 graph + F6 state. GUI renders JSON verbatim.
- [ ] Precompute per-chunk annotations at index time; **LRU cache** per document.

### F18 — Research Paper & Book Support
_Brain-heavy. DESIGN_V2 §16. ~2.5 weeks; PDF layout is the grind._
- [ ] Layout-aware parsing: two-column detection (reuse F2 k-means, k=2), reading
      order, section headers → `section` metadata. **Contract:** `doc_type` enum
      gains `paper|book|thesis` (edit contract first).
- [ ] Citation extraction + **citation graph**; from-scratch **PageRank** (4th
      reuse of power iteration) ranks papers within the local library; BFS for
      "cited by". F7 gains a citation-importance feature; section-aware ranking
      reuses the F8 intent router.
- [ ] Scope strictly to two-column IEEE/ACM; fail loud + list unparsed files.

### F19 — Local Agent (NL Command Router)
_Brain orchestration, deliberately thin. DESIGN_V2 §17. ~1.5 weeks. Composes
everything; last because it needs everything._
- [ ] Extend F8's intent router to command intents (ingest/search/plan/stats/
      flashcards/summarize/export…); keyword fallback.
- [ ] Slot extraction: courses via F1 alias trie, topics via classifier, docs via
      scoped search, dates via regex.
- [ ] **Dispatch only to existing CLI commands via the JSON protocol** (forcing
      function: the agent can only do what a CLI command already can). Multi-step
      plans are hardcoded named workflows; optional LLM selects/parameterizes but
      never invents actions (closed tool set).
- [ ] Unknown intents fail loud and list capabilities; ambiguous slots prompt.

### Later / optional
- [ ] **Voice tutor** (Piper TTS) — the deferred F8 Phase-3 piece.
- [ ] **F17b cloud import adapters** (Drive/Dropbox/URL) — extends F17a's
      folder/ZIP/Git passthrough.
- [ ] **Exam prediction** from past-paper topic frequency.

---

## Cross-cutting follow-ups (small, noted during earlier features)
- [ ] **F1:** `detect --ingest` that takes a detected file-list straight into ingest.
- [ ] **F3:** ONNX model export + package signing (currently pickled models are
      excluded from packages for ACE safety — ONNX closes that gap).
- [ ] **F8:** code-aware tutoring (run/explain code snippets) — deferred subset.

---

## User-side tasks (not code — needed for the graded submission)
- [ ] **Grow the evaluation set from 23 → 50 questions** (exact source-file paths
      verified). Retrieval numbers stay honest but modest until this is done; do
      not tune fusion against a small set.
- [ ] **Re-enter DBS quiz marks** (`brain add-quiz` / `register-assessment`) — the
      real marks were lost in an early re-ingest and are unrecoverable; F6/F14
      demos are richer with real data.
- [ ] **Convert both report drafts to the instructor format:**
      `reports/CS250_Engine_Report.md` (Data Structures) and
      `reports/CS272_Brain_Report.md` (AI). Both use measured numbers only; CS272
      discloses agent-assisted labeling.
- [ ] **Installer validation** on a fresh laptop (`install.bat` + `INSTALL.md`);
      recruit a couple of beta testers.
- [ ] **Feature freeze + demo rehearsal:** each half must demo standalone; keep
      linear-scan and RRF as the permanent comparison baselines.

---

## Definition of done (project-level)
- [ ] All P0 + P1 (done) + the v2 features the timeline allows, each verified on
      the real corpus with numbers recorded in TASKS.md.
- [ ] Both reports in instructor format with benchmark figures
      (`python scripts/make_plots.py`) and comparison studies (indexed vs. linear,
      AVL vs. trie vs. hash, KD-tree vs. LSH, hybrid vs. single-mode,
      routed vs. exhaustive, BKT vs. EWMA, OCR recall before/after).
- [ ] Evaluation set at 50 questions; performance budgets met (keyword <50 ms,
      semantic <100 ms @10k; autocomplete <10 ms; index load <1 s @20–50k).
- [ ] Clean standalone demos of Engine and Brain; installer validated.
