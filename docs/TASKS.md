# Madad — Implementation Tasks

Checklist derived from the PRD, ordered by phase. Each task is small, has a checkable outcome, and builds on what precedes it. Phases follow the PRD; the Brain's AI track (Phase 4) runs in parallel with Phase 3.

**Gates:** P1 work starts only after all P0 is demo-ready. End of Phase 3 = Engine P0 complete (hard gate). Phase 4 metric suite complete = Brain gate.

---

## Phase 0 — Approvals & Contract

- [ ] Get both instructors' approval for one system with two separated deliverables; record the fallback plan for each half if refused
- [ ] Confirm STL policy with the DSA instructor (assumption: structures from scratch, STL for strings/I-O only) and record the ruling in ENGINEERING_RULES.md
- [ ] Freeze the interface contract (review INTERFACE_CONTRACT.md against the PRD, resolve any ambiguity now)
- [x] Collect one course's real materials as the development corpus — exceeded: 11 real courses ingested from D:\Study Material (39,151 chunks; DSA folder had no documents)
- [ ] Write the labeling plan for the topic dataset (which 2 courses, target ≥300 items)

## Phase 1 — Brain Ingestion v1

- [x] Set up the repo skeleton per PROJECT_STRUCTURE.md (brain/, engine/, evaluation/, data/ gitignored)
- [x] Parse PDF and PPTX into raw text with source file + page/slide provenance
- [x] Implement text cleaning and chunking (pick an initial strategy; keep it swappable) — initial: page/slide boundaries, ~300-word sentence-packed splits, no overlap
- [x] Write chunk files (JSONL) with the universal header, all contract fields, and stable chunk IDs
- [x] Generate embeddings (chosen local sentence-transformer) and write the binary embedding file, row-aligned with chunks
- [x] Build the TF-IDF pipeline and persist the vocabulary file
- [x] Implement the registry file: ingestion registers/updates a course entry
- [x] Make ingestion idempotent: re-ingesting a course replaces its data cleanly
- [x] Produce the per-file ingestion status report (parsed / failed, by name)
- [ ] Decide the embedding model + dimension via a quick ingestion benchmark on the dev course; record the decision

## Phase 2 — Engine Skeleton & Loaders

- [x] Set up the C++ build for the Engine with a test runner (engine/build.bat, g++ -std=c++14)
- [x] Implement the universal header reader/writer: format version, CRC32 checksum; mismatches fail with clear errors
- [x] Load chunk files and embedding files; validate row alignment and counts
- [x] Read the registry and load a selected course
- [x] Build the CLI shell: interactive loop with course switching and stubbed query dispatch (JSON stdin/stdout mode included)
- [x] Add DOCX parsing to Brain ingestion
- [x] Add OCR ingestion (Tesseract) for images and image-only PDF pages, with confidence captured — exercised on real DBS images + a 53-page scanned report (pages whose embedded images can't be decoded stay visible as needing OCR)
- [x] Flag low-OCR-confidence chunks in metadata and exclude them from ranking by default; warn the user — verified end to end: conf<60 chunks excluded unless `include_flagged`, warning printed at ingest and course load

## Phase 3 — Engine Core (P0)

**Keyword search**
- [x] Implement from-scratch singly/doubly linked lists (unit-tested; doubly linked list backs query history)
- [x] Implement the hash table with separate chaining over the custom linked lists
- [x] Build the inverted index (tokenization, case folding, basic stopwords) on the hash table
- [x] Implement the linear-scan search baseline (kept permanently for benchmarks)
- [x] Implement BM25 scoring
- [x] Implement from-scratch max-heap and serve top-K results through it
- [x] Keyword search end to end: query → ranked results with source, page/slide, snippet, score; <50 ms at 10k chunks — measured 0.72 ms median at 10k, ~1130× over linear scan at 50k (`engine\build.bat bench`)
- [x] Implement at least two from-scratch sorting algorithms used in result ranking; benchmark them — quicksort vs. heapsort head-to-head in `build\bench_vocab.exe` (random/sorted/reverse at 200k)

**Vector & hybrid search**
- [x] Implement the from-scratch KD-tree over embeddings
- [x] Semantic search end to end (query embedding in via protocol → top-K); <100 ms at 10k chunks — measured 6 ms worst case at 10k×384 (`engine\build.bat` then `build\bench_vector.exe`)
- [x] Implement from-scratch LSH as the high-dimension alternative
- [x] Run the KD-tree vs. LSH comparison study; capture where each degrades/wins (report artifact) — write-up in reports/CS250_Engine_Report.md §4, figure via `python scripts/make_plots.py`
- [x] Implement hybrid score fusion with configurable weights through the top-K heap

**Vocabulary structures**
- [x] Implement the trie and autocomplete: 3+ char prefix → ≤5 suggestions in <10 ms — measured 1.5 ms at 20k terms
- [x] Implement the baseline BST (insert, delete, find), then upgrade to AVL with rebalancing
- [x] Run the AVL vs. trie vs. hash table comparison (lookup, memory); produce the table and plot — table + figures in reports/CS250_Engine_Report.md §3 (vocab_lookup.png, bst_vs_avl_height.png)
- [x] Zero-result queries suggest nearby vocabulary terms (edit-distance ≤2, "did you mean" in both CLI modes)

**Persistence, graph, quizzes**
- [x] Implement custom binary serialization for all index structures with version + checksum headers — per-course `engine_index.bin` (chunk table + inverted index + KD-tree + LSH), stale/corrupt caches fall back to rebuild
- [x] Achieve <1 s index load at full-semester scale (20k–50k chunks) — measured 220 ms at 20k, 539 ms at 50k, ~33× over cold rebuild (`build\bench_load.exe`)
- [x] Build the concept graph: adjacency structures, co-occurrence edges from chunk topic tags, manual prerequisite edges with provenance
- [x] Implement BFS and DFS over the concept graph (BFS frontier on the from-scratch queue)
- [x] Implement Dijkstra "learning path" between two topics (edge cost 1/weight, min-heap priority queue)
- [x] CLI graph view (text rendering of topics and paths) — `topics`, `graph [topic]`, `path <from> <to>`, plus JSON graph mode with from/to
- [x] Quiz ingestion with metadata (type, date, marks); quiz questions searchable and filterable by doc type — `python -m brain add-quiz` + Engine `quizzes`/`filter` commands and `doc_type` protocol field
- [x] Complete the CLI: mode switch, ingest trigger, and strict JSON stdin/stdout mode per the query protocol — `ingest <folder> <course>` shells to the Brain and reloads
- [x] Engine logs every query with latency and mode (usage counter included) — data/engine_query.log

**→ Hard gate: all Engine P0 demo-ready.**

## Phase 4 — AI Centerpiece (Brain, parallel track)

**Evaluation foundation**
- [ ] Create the standing evaluation dataset: 50 `question_NN.json` files with question text, expected chunks, document, topic — 23 authored from the real corpus across 10 courses; 27 to go (extend as you study)
- [x] Implement from-scratch recall@K and MRR; evaluation script drives the real Engine via the query protocol
- [x] One-command evaluation run with per-topic breakdown; wire it up as the weekly integration test — `python -m brain evaluate`
- [x] Hand-label the topic seed set (≥300 items across 2 courses; background task, start early) — 384 items labeled (DBS 207 / OOP 177), versioned in labels/

**Classifiers**
- [x] Build the labeled-dataset loader with a held-out split (stratified per class; `python -m brain label` helper writes labels/&lt;course&gt;.jsonl)
- [x] Train Logistic Regression, SVM, and Random Forest topic classifiers on TF-IDF/embedding features — per-course: DBS 90.5% (beats 85% stretch), OOP 80.6% (beats 75% target); SVM-on-embeddings beats the centroid baseline on OOP by 8 pts
- [x] Implement the embedding-cosine-to-centroid baseline
- [x] Implement from-scratch accuracy, precision, recall, F1, and confusion matrix; evaluate all models on the held-out split
- [x] Train the MLP (TF-IDF → topic); record loss/accuracy training curves per epoch — 90.5% on DBS; curves in reports/classifier_comparison.json
- [x] Produce the full model-comparison table; select the production tagger (target ≥75% accuracy) — reports/classifier_comparison_{DBS,OOP}.md; production tagger: SVM on embeddings
- [x] Wire the production tagger into ingestion for auto-tagging; write `topics.json` with provenance — `python -m brain tag` + automatic post-ingest tagging when a model exists; secondary tags feed graph co-occurrence
- [x] Support manual tag correction that survives re-tagging — labels/*.jsonl entries always override predictions; unit-tested with a contradicting label

**Measurement deliverables**
- [x] Run retrieval evaluation: recall@5 (target ≥0.8) and MRR on the standing set — hybrid 0.65/0.545 on the 10-question starter set; rerun as the set grows to 50 (no tuning against 10 questions)
- [x] Compare hybrid vs. keyword-only vs. vector-only on the evaluation set — CS272 report §6 + retrieval_baseline.png; hybrid best MRR
- [x] Build the synthetic-chunk generator for the 50k tier (disclosed in reports) — built into bench_keyword/bench_load, disclosed in every output header
- [x] Run Engine benchmarks at 1k/10k/50k: indexed vs. linear scan (target ≥50× at 50k); produce report plots with measured vs. theoretical complexity — 1171× at 50k; CS250 report §2, keyword_scaling.png

**→ Brain gate: full metric suite complete.**

## Phase 5 — P1 Features (only after both gates)

- [x] Weakness scoring: per-topic quiz-score averages in a hash map; weakest-K via from-scratch min-heap — `weakness` command + JSON mode
- [x] Priority queue over registered assessment dates — `python -m brain register-assessment` + Engine `upcoming` (binary-heap queue)
- [x] Revision pack: weakest topics + BFS-expanded related topics + linked slides + past questions, reusing existing retrieval only — `revision` command + JSON mode, verified on real DBS marks
- [x] GUI thin shell over JSON mode: search box with autocomplete, results list with jump info, course selector, graph view, revision pack view, quiz entry form (zero business logic; one-week budget) — `streamlit run gui/app.py`; renders Engine JSON and calls existing Brain functions only
- [ ] Installer: prebuilt Windows Engine binary; Brain bundled (PyInstaller or silent venv bootstrap); first-run download of embedding model + Tesseract with size stated; `install.bat` + 5-step README with screenshots
- [ ] Validate: fresh Windows laptop, zip to first successful search in under 10 minutes, no manual dependency steps; uninstall = delete one folder
- [ ] Onboard 5 classmate beta testers using the installer as its first real test

## Phase 6 — Polish & Reports

- [x] Ask Mode (bonus, only if everything else is done): retrieved chunks → Ollama → cited answer; no retrieval means no answer — `python -m brain ask "<question>" --course <id>`; refusal rules unit-tested, degrades gracefully when Ollama is absent
- [ ] Feature freeze
- [ ] CS250 report: component ownership table, benchmarks, comparison studies, complexity analysis — full draft in reports/CS250_Engine_Report.md; format to instructor template before submission
- [ ] CS272 report: pipeline grounding, model comparison with all metrics and confusion matrices, MLP training curves, retrieval evaluation — full draft in reports/CS272_Brain_Report.md; format to instructor template before submission
- [ ] Rehearse both demos (each half standalone-capable)

## Phase 7 — v2 Phase 1 (docs/DESIGN_V2.md)

**F7 Ranking v2 + F13a feedback logging (2026-07-16)**
- [x] Contract A.4: optional `rerank` object for hybrid mode (weights, query_topics, explain_features; feature definitions and defaults) — additive, `fusion` ignored when present
- [x] Engine feature-based re-ranker (`retrieval/rerank.{hpp,cpp}`): union candidate pool, pool-relative min-max bm25/semantic, topic_match, type_prior, ocr_conf, opt-in weakness; deterministic tie-break; engine 0.5.0 — 11,053 checks pass
- [x] Fixed latent `fuse()` duplicate: a chunk that was the minimum of both lists (normalized score 0) was emitted twice; membership now tracked explicitly, regression test added
- [x] From-scratch nDCG@K in brain/metrics.py; reported by `python -m brain evaluate` alongside recall/MRR; `rerank` added as an evaluation mode
- [x] brain/ranking.py: RRF baseline, one-fetch-per-question candidate caching via explain_features, coordinate ascent on nDCG@5, leave-one-out validation — `python -m brain fit-ranking` saves data/ranking_weights.json (Brain-private)
- [x] F13a feedback logging: `python -m brain feedback` appends to data/personal/feedback.jsonl (never exported); Beta-smoothed quality priors ready for F13b — 63 brain tests pass

**Measured (23-question set, k=5):** keyword 0.441/0.465/0.404, semantic 0.497/0.437/0.416, hybrid 0.475/0.521/0.436, rerank = hybrid exactly (recall/MRR/nDCG). Fit-set numbers on 50-deep pools: hybrid baseline nDCG 0.472, RRF 0.488, fitted 0.472 (LOO 0.437) — coordinate ascent kept the default weights.

**Honest findings to act on:**
- [ ] `topic_match` is inert until query topic prediction is wired into `fetch_candidates`/`brain query --rerank` (classifiers exist only for DBS/OOP; the eval set spans 10 courses → F2 topic discovery is the unlock)
- [ ] RRF beat weighted fusion on the fit pools (0.488 vs 0.472) — consider RRF as an Engine fusion option once confirmed at k=5
- [ ] 50-deep candidate pools score better than k=5 pools (0.472 vs 0.436 nDCG) — retrieve-deep-then-truncate is worth an Engine-side look
- [ ] F13b (quality prior into the re-ranker + pairwise updates) once feedback accumulates

**F2 Automatic topic discovery (2026-07-16)**
- [x] brain/discovery.py: from-scratch PCA (power iteration + deflation), k-means++ / Lloyd's, silhouette-based k selection, c-TF-IDF cluster labels, medoid examples — no sklearn clustering/decomposition
- [x] From-scratch ARI + NMI in brain/metrics.py (label-permutation-invariant, hand-verified degenerate cases)
- [x] `python -m brain discover-topics --course X [--apply]`: dry-run proposal with sizes/terms/examples; --apply writes topics.json (provenance auto) + tags chunks; manual labels/<course>.jsonl always override with manual provenance; idempotent — 77 brain tests pass
- [x] Validated against hand labels (auto-k, honest numbers): DBS k=16, silhouette 0.260, ARI 0.098 / NMI 0.406 vs 201 labels; OOP ARI 0.287 / NMI 0.529 vs 177 labels. Low ARI is the predicted granularity mismatch (16 auto clusters vs 7–10 manual topics); NMI ~0.4–0.5 = substantial shared structure. Clusters are qualitatively coherent (subqueries, triggers, ER mapping, EERD specialization split cleanly). Unlabeled Calculus (6,288 chunks) yields plausible topics (multiple-integrals/volumes, related-rates/velocity) in seconds
- [ ] F2 follow-ups: try k near the manual topic count for the ARI comparison table; agglomerative merge of over-split clusters; optional LLM naming pass; auto-train classifiers on applied auto-labels (self-training study)

**F1 AI course detection (2026-07-16)**
- [x] Contract §8 + A.7: optional registry `signature` (normalized embedding centroid + dimension, distinctive top_terms, mined course-code aliases) — additive, Brain-private, Engine ignores it
- [x] brain/detection.py three-stage cascade: (1) alias hit — course-code/id token in file text or path; (2) signature match — blended embedding-centroid cosine (α=0.6) + lexical distinctive-term cosine, with threshold 0.35 AND margin 0.08 gating; (3) new-course clustering reusing F2 k-means + c-TF-IDF naming. Plus semester inference (year/season from paths+text). Nothing assigned silently — every file is matched, proposed-new, or skipped-with-reason
- [x] Cross-course alias uniqueness pruning + glyph/artifact prefix filter — removes PDF font pseudo-tokens (uni2032, bold90) and shared codes (log10); keeps real unique codes (cs220, ee221, math273, cs301)
- [x] `python -m brain build-signatures` (persists to registry) and `python -m brain detect <folder>` (read-only proposal) — 90 brain tests pass (13 new detection tests)
- [x] Real-data verification: signed all 12 courses; mixed folder of 5 neutrally-renamed files (2 DBS labs + 2 OOP assignments + 1 DLD lab) → **5/5 placed correctly** (DBS/OOP via content alias hits, DLD via signature 0.381). Content-based, not filename-based (names stripped to file_a…file_e)
- [ ] F1 follow-ups: `detect --ingest` handoff needs ingest_folder to accept a file-list (ingestion is folder-based today); faculty inference; wire query-topic prediction from detection into F7 topic_match

**F3 `.madad` course packages (2026-07-16)**
- [x] Contract §9 + A.8: `.madad` = ZIP of course interface files + manifest.json (per-entry CRC32, embedding_model identity, package_format_version/min_reader_version window, license). Personal data (quizzes.json marks, engine_index.bin cache, data/personal/) never travels — privacy split by construction. Pickled classifier models excluded (ACE risk); topics.json centroids carry classification signal
- [x] brain/packaging.py: export_package (collect required chunks/embeddings + optional tfidf/topics/graph, CRC each, atomic .tmp write) and import_package (validate ZIP → manifest → version window → per-entry CRC → row-alignment + dimension §2 invariant → atomic temp-dir swap into data/courses + registry). Fail loud and whole — no partial course. CLI `python -m brain package export|import` — 99 brain tests pass (9 new)
- [x] Real round-trip verified: DBS → 1.26 MB .madad → imported into a **fresh empty data dir** as DBS_SHARED (809 chunks) → the **Engine loaded and correctly ranked** a keyword query (BCNF/normalization lectures). Optional entry inclusion confirmed (OOP package carries topics.json); corrupt-entry / too-new-version / dimension-mismatch / non-package all rejected loudly
- [ ] F3 follow-ups: ONNX classifier export for portable trained models; --with-sources (raw PDFs, gated on copyright); ed25519 signing + registry (F4 community layer)

**F17a Universal import adapters (2026-07-16)**
- [x] brain/sources.py: fetch_source resolves a folder/USB (passthrough), a .zip (extract to temp staging, with zip-slip path-traversal guard), or a git URL (git clone --depth 1; incl. file:// local repos) to a local folder; existing idempotent ingest runs unchanged; robust temp-staging cleanup (chmod read-only git pack files on Windows). Wired into `python -m brain ingest <folder|.zip|git-url>` with finally-cleanup — 107 brain tests pass (8 new; real local-repo clone tested without network)
- [x] Real proof: zipped two DBS lab .docx files and ingested straight from the .zip into a fresh data dir (staged → parsed → indexed → staging removed)
- [ ] F17b (Phase 3): Google Drive / OneDrive adapters (OAuth, the one sanctioned online moment — download then offline)

**→ v2 Phase 1 COMPLETE** (F7 ranking, F13a feedback, F2 discovery, F1 detection, F3 packages, F17a import). Next is Phase 2 (DESIGN_V2 §23): F5 knowledge graph v2 (prerequisites + course map) → F6 adaptive learning → F9 flashcards → F8 tutor → F13b online learning → F14 analytics/BKT → F15 OCR correction.

## Phase 8 — v2 Phase 2 (DESIGN_V2 §23)

**F5 knowledge graph v2 — Engine substrate (2026-07-16)**
- [x] Contract A.5 v2: optional additive `prerequisites` array of directed `from→to` edges with `confidence` + provenance (inferred|manual); v1 Engines ignore it (format_version stays 1). Directed graph kept separate from the undirected relatedness graph
- [x] From-scratch Union-Find (engine/src/core/union_find.hpp): union by rank + path halving — graded DSA structure, backs Kruskal (and future F4 dedup)
- [x] ConceptGraph gains directed prerequisite adjacency + parse from graph file (manual wins over inferred on repeated pair); `prerequisites_of` (edges into a topic); `topological_order` (Kahn's on the from-scratch queue, breaks cycles by dropping the lowest-confidence edge on the tangle, each drop reported); `mst_backbone` (Kruskal maximum spanning tree/forest = readable course-map skeleton)
- [x] JSON graph mode `op`: order | mst | prereqs; interactive `order` / `mst` / `prereqs <topic>` commands + help — engine 11,070 checks pass (17 new: DAG order, cycle-break to lowest-confidence edge, MST drops weakest edge, manual-override)
- [x] Real-data verify: MST backbone on tagged OOP → 9-edge skeleton (java-basics + algorithms as hubs; collections→algorithms strongest at 10). Topo order + prereqs exercised via authored prerequisites (algorithm unit-tested; mst JSON path proven on real data)
- [ ] Two-level course/topic MST map in GUI (deferred to whenever GUI work resumes — not graded, cut first per project rules)

**F5 part 2 — Brain prerequisite predictor (2026-07-17)**
- [x] brain/prerequisites.py: 3 from-scratch-computed signed features per directed pair — temporal precedence (date parsed from folder names when present, e.g. `"19 January - 25 January"`; falls back to natural-sorted file order + page number), asymmetric mention (topic B's material citing topic A's c-TF-IDF-distinctive terms vs. the reverse), generality gradient (corpus-frequency of each topic's own distinctive terms) — then sklearn LogisticRegression, reusing classification.py's existing stratified split + from-scratch metrics (no new eval-metric machinery needed)
- [x] Ground truth: `CURRICULUM_RANK`, an authored total order over the two hand-labeled courses' topic vocabularies (disclosed as agent-authored domain knowledge, same disclosure precedent as the original topic labels) — 180 derived ordered pairs after correcting for a coverage gap (see below)
- [x] `propose_prerequisites` scoped to co-occurring topic pairs only (mirrors how the Engine's undirected graph is built), threshold+margin gated like F1 detection; `write_prerequisites` merges into concept_graph.json, manual provenance never overwritten (mirrors the Engine's own merge rule) — idempotent
- [x] CLI `train-prerequisites [--cross]` and `predict-prerequisites --course X [--apply]` — 121 brain tests pass (14 new); two real bugs caught and fixed by the tests, not tuned around: the date regex assumed "Month Day" but the real corpus uses "Day Month" (dates were silently never parsing), and missing-topic pairs produced a spurious 1.0 via unguarded division instead of a clean zero
- [x] **Real-data finding — ground-truth/production coverage gap:** `labels/DBS.topics.json` hand-labeled 10 topics, but only 7 survived into the actual tagged corpus (`indexing`, `recovery`, `transactions` never made it into `data/courses/DBS/chunks.jsonl`); the missing 3 were silently zeroing out ~half of DBS's labeled pairs. Trimming `CURRICULUM_RANK["DBS"]` to the 7 real topics raised held-out accuracy 0.593 → 0.636
- [x] **Real-data finding — honest limitation, not tuned away:** in-domain held-out accuracy 0.636 (218→180 pairs after the fix, mixed-course stratified split), but cross-course generalization (train on one course entirely, test on the unseen other) lands *below chance* both directions (DBS→OOP 0.396, OOP→DBS 0.429). Diagnosed, not just observed: per-pair feature inspection on real data shows the temporal signal is genuinely unreliable in both courses, for different reasons — DBS has real dates but this offering's pacing legitimately disagrees with textbook order (SQL taught before formal ER modeling), while OOP has no dated folders at all and falls back to the weaker file-order proxy, which is close to noise for a mixed textbook+assignments+labs corpus. An ablation dropping the temporal feature entirely did *not* clearly fix cross-course transfer either (0.418/0.381) — asymmetric-mention's coefficient sign itself flips between the two single-course fits, meaning the deeper issue is that 2 small courses isn't enough data to learn a course-agnostic decision boundary, not a single bad feature. Write this up as the report's "KD-tree at high dimension" honesty moment; expect it to improve as F2/F1 grow the number of tagged courses feeding this predictor
- [x] Real proof, applied for real (not a throwaway demo — this is production output the rest of F5 consumes): `predict-prerequisites --apply` on both real courses → DBS gained 3 edges (`db-fundamentals→er-model`, `sql→normalization`, `sql→er-model`), OOP gained 10 (e.g. `java-basics→jdbc`, `classes-objects→gui`, `exceptions→jdbc`). All qualitatively sound to a human reviewer — including `sql→normalization`, which disagrees with the authored ground truth but correctly reads this course's real practical-first pacing, a nice example of the model finding real signal the hand labels got "wrong." Engine then loaded both and produced valid acyclic topological orders and correct `prereqs` lookups (`concurrency`'s prerequisites: `file-io, collections-generics, exceptions`, exactly as applied) — the full Brain-infers → Engine-consumes loop is proven on real data, concept_graph.json changes are live in data/courses/{DBS,OOP}/

**→ F5 (knowledge graph v2) COMPLETE**, both parts.

## Phase 9 — F6 Adaptive Learning Engine (2026-07-17)

**Engine additions (contract gap fixed + 2 new graph ops)**
- [x] **Retroactively documented a real contract gap:** the previous session shipped the `op` field (`order`/`mst`/`prereqs`) in the query protocol but never added it to INTERFACE_CONTRACT.md §7/A.4 — only the A.5 file-format change was recorded. Fixed by documenting all 5 `op` values (existing 3 + the 2 new ones below) in one place, with unknown `op` now explicitly `bad_request` (was silently falling through to summary/BFS before)
- [x] `ConceptGraph::pagerank()`: weighted PageRank, power iteration with dangling-node mass redistribution (standard correction, not the simplified/leaky version) — topic importance for F6. `op: "importance"` JSON exposure, sorted descending, scores sum to ~1.0
- [x] `op: "neighbors"`: full weighted adjacency of one topic (existing `neighbors()` was already used internally by the interactive `graph <topic>` command; BFS depth alone doesn't expose edge weights, which weakness propagation needs) — exposes it over JSON
- [x] Caught a real compile bug before it shipped: an unqualified `quick_sort(...)` call in the JSON-mode block (main.cpp isn't inside `namespace madad`, so this needed `madad::quick_sort` — correctly qualified in the interactive-mode copy but missed in the JSON one)
- [x] Engine tests: hub-and-spoke PageRank (hub dominates >2x, mass conserved to ~1.0), asymmetric-connectivity ranking, dangling-node (orphan topic) gets a nonzero share via redistribution, neighbors() weight round-trip — 11,082 checks pass (12 new). Verified on real OOP data: `java-basics` ranks highest (0.192), scores sum to 1.000002 (float precision), neighbors() returns real weighted adjacency

**Brain: brain/scheduler.py — the scoring/scheduling model**
- [x] Standalone review log (data/personal/reviews.jsonl, F13a-style append-only, never exported) for flashcard/companion-session outcomes not tied to a formal quiz — `python -m brain review --course X --topic Y --correct|--wrong [--quality Q]`
- [x] Chronological observation history merged from TWO sources: graded quiz assessments (via existing quizzes.json + chunk topic_tags — same source weakness.cpp's topic_scores() uses, but preserving the sequence, not just the mean) and the new review log; ISO-8601 string-sorts correctly across both
- [x] Mastery: sequential EWMA (λ=0.3, first observation seeds it directly). Retention: SM-2-family forgetting curve, stability grows `S←S·(1+0.6q)` on success and floors at `max(1.0, S·0.5)` on failure, `R=exp(-Δt/S)`
- [x] Weakness propagation: `W'ᵢ=max(Wᵢ, β·max_{j∈N(i)} simᵢⱼ·W'ⱼ)` (β=0.7) as a 2-round synchronous relaxation over Engine-fetched weighted adjacency — hand-verified on a hub-and-spoke fixture that weakness genuinely spreads 2 hops (to nodes with NO direct edge to the weak source, only reachable via the shared hub)
- [x] Importance = PageRank × chunk mass (both Engine-fetched); Urgency = `exp(-days_to_exam/7)`, clipped to 0 days minimum; Priority = `W'·(1-R)·Importance·(1+U)` — a topic with zero history needs no special-case branch: W'=1, R=0 falls out of the same formulas, correctly reducing Priority to `Importance·(1+U)` (the designed cold-start fallback)
- [x] Session packing: greedy priority-per-minute (documented fractional-knapsack heuristic, optimal is NP-hard), topological position breaks near-ties so prerequisites surface first; `--days N` repeats packing on the remaining pool (no repeats across a multi-day plan)
- [x] `python -m brain plan --course X [--exam-date D] [--minutes N] [--days N]` (exam mode) and `python -m brain companion --course X` (previously-reviewed topics whose retention has now dropped below 0.7) — 140 brain tests pass (19 new), all hand-computed against the exact formulas above, not just smoke-checked
- [x] **Real calibration bug found and fixed, not hidden:** the first `est_minutes` formula was linear in chunk mass (`0.4 × mass × weakness`); on real OOP data `java-basics` (1,120 tagged chunks) produced a 448-minute estimate, silently excluding it from ever fitting any real session budget. Switched to `8 × log1p(mass) × weakness` — sub-linear, since a "chunk" is often a small paragraph/slide fragment and reviewing 1,000 similar ones isn't 1,000× the work of reviewing one. Compressed the real range from 2–448 min to a believable 14–56 min
- [x] **Real behavior verified and explained, not just observed:** immediately after logging a review, Priority for that topic drops near 0 REGARDLESS of how badly it went (retention=1.0 same-day → `(1-R)=0` in the formula) — this is a deliberate, standard SRS property (Anki and similar tools don't re-surface a just-reviewed card same-session either), not a bug. Verified the self-correction: 2 days after logging one 0.9-quality "inheritance" review and two ~0.2–0.3-quality "exceptions" reviews on real OOP data, differential stability decay correctly flipped the ranking (`exceptions` priority 8.09 vs `inheritance` 0.18) — confirmed via `plan` actually selecting `exceptions` once given a large enough budget to fit its 31-minute estimate (a tighter budget test initially looked wrong and turned out to be correct greedy-knapsack behavior under a real time constraint, not a scheduling bug)
- [x] Demo review-log entries left in place in data/personal/reviews.jsonl (3 entries, OOP: inheritance/exceptions) — clearly session-authored test data per this note, not the user's real study history, gitignored regardless (data/ is never committed)

**→ F6 (adaptive learning engine) COMPLETE.**

## Phase 10 — F9 Flashcard and Quiz Generation (2026-07-17)

**brain/flashcards.py — algorithmic floor, no LLM required**
- [x] Cloze cards: topic-central keyphrase (reuses `prerequisites.CourseStats.distinctive_terms` — third reuse of that c-TF-IDF machinery this v2 build, after F5's predictor and its own F2 origins) blanked in the specific line/sentence containing it, not the whole chunk
- [x] Definition Q&A: 4 regex patterns ("X is/are/refers to/is defined as Y") → "What is X?" cards
- [x] MCQ distractors: other topics' distinctive terms in the same course, ranked by corpus-frequency closeness to the answer (a disclosed, embedding-free simplification of the design's literal "embedding k-NN" — swappable later; reuses CourseStats again, no new Engine round-trip needed for this step)
- [x] From-scratch Flesch Reading Ease + vowel-group syllable counter (hand-verified: "normalization"→5, "code"→1, "the"→1)
- [x] Difficulty: 4 features (answer rarity, distractor-to-answer closeness, topological depth, low readability) → disclosed default weighted formula (works immediately, no training data needed) + `train_difficulty_model` LogisticRegression upgrade path, exercised only by synthetic data in tests since no real per-card outcomes exist yet (flashcards are brand new)
- [x] `python -m brain flashcards --course X [--max-per-topic N] [--no-mcq]` — 168 brain tests pass (28 new)

**Real-data-driven fixes — three rounds, not tuned blind:**
- [x] **Round 1:** cloze cards were blanking one word inside the *entire chunk text* (real DBS/OOP chunks span many bullet lines) — produced multi-paragraph unusable "cards." Fixed to extract the specific line/sentence containing the keyphrase, skipping bullet-marker fragments (<15 chars) — verified via direct before/after CLI comparison on real DBS material
- [x] **Round 2:** a bare single capital letter ("P", from relational-algebra notation like "P is a determinant...") was matching as a valid definition term. First fix attempt (tightening the regex's character class) was too blunt — it also broke the legitimate "A trigger is defined as..." pattern (lowercase noun after a short article). Correct fix: keep the permissive regex, add a post-match `len(term) >= 3` filter — both cases now behave correctly, regression test added for the single-letter case specifically
- [x] **Round 3:** instruction/question fragments ("Retrieve products that...", "Who is...", "If there is...") fit the "X is/are Y" shape but aren't definitions — extended the existing bad-opener rejection list with openers actually observed in real DBS/OOP lab and quiz text
- [x] **Residual, disclosed limitation (not chased further):** "What is Patients?" still surfaces as a definition card (a real table name in a plausible sentence — grammatically defensible, just a marginal card) — no automated regex-only heuristic on messy real slide text will be perfect; the remaining noise floor is worth naming rather than claiming false precision. Course-corpus contamination from unrelated project files (seen earlier in F1/F2 testing — a "Crime Management System" student project mixed into the DBS folder) also surfaces as occasional off-topic cards; that's an ingestion-scope issue, not a flashcard bug

**→ F9 (flashcard/quiz generation) COMPLETE**, closing the practice-signal loop F6 depends on. Next per DESIGN_V2 §23: F8 AI tutor → F13b online learning → F14 analytics/BKT → F15 OCR correction.

## Phase 11 — F8 AI Tutor (2026-07-18)

**brain/tutor.py — three layers over retrieval, LLM strictly optional (DESIGN_V2 §9)**
- [x] **Layer 1 — intent router** {define, explain, compare, example, eli5, summarize}: `_STRONG_RULES` regex catches compare/eli5/summarize/example; a TF-IDF+LogReg classifier (`train-intent-router` → `intent_router.joblib`, mirrors tagging.py's joblib persistence) decides define vs. explain, with a `_DEFINE_FALLBACK` regex so it works cold with no trained model. Disclosed: trained on an **authored** template dataset (`_TEMPLATES` × `_TEMPLATE_TOPICS`), not real logged questions (none exist yet); 100% on synthetic held-out
- [x] **Layer 2 — intent-shaped retrieval**: compare interleaves two per-term pools (`parse_compare` + `_build_compare_plan`); explain does 1-hop F5-prerequisite expansion (multi-hop RAG via the Engine `prereqs` op); eli5 re-sorts the pool by from-scratch Flesch readability. Tag-membership backfill (`_retrieve_pool`) means an uncovered query still answers from tagged chunks when hybrid search returns empty — a deliberate strengthening over Ask Mode v1, disclosed
- [x] **Anchored explanations (flagship)**: explaining X selects its F5 prerequisites with F6 mastery > 0.7 as anchors, prepends "Builds on: … (mastered)" and instructs the LLM to build on them — graph + mastery + retrieval in one behavior. Verified on real OOP data: explain JDBC → "Builds on: java-basics (mastered)"
- [x] **From-scratch TextRank extractive floor** (`textrank_sentences`): sentence-similarity graph + power-iteration PageRank, same dangling-mass redistribution as the Engine's `ConceptGraph::pagerank`, hand-ported to numpy (ephemeral per-query graph, not the persisted concept graph). Always computed; LLM only polishes. Hard rule (R18) upheld: no retrieval → refuse; unreachable LLM is never an error
- [x] `python -m brain tutor "<q>" --course X [-k N] [--no-llm] [--model M]` + `train-intent-router` — 45 tutor tests (214 brain tests total) pass

**Real-data-driven fixes — found by running the real ~39k-chunk corpus, not unit tests alone:**
- [x] **Line-wrap truncation:** `_SENT_SPLIT` split on every newline, but real PDF text wraps lines mid-clause ("…and two\nhobbies, Dancing…") — produced sentences truncated at "…and two." Fixed to normalize whitespace before splitting and split only on real sentence punctuation; `MAX_SENTENCE_CHARS` drops raw table dumps that would otherwise be one wall-of-text "sentence"
- [x] **Missing article in definitions:** F9's definition regex consumes but doesn't capture the leading a/an/the, so extractive define rendered "Recursion is technique…". Fixed to render `"{term}: {definition}"` (colon form) instead of `"{term} is {definition}"`
- [x] **Exact-duplicate sentences:** OOP recap slides repeat a line verbatim across two slides; TextRank scores repeated text as central (it's its own best match) and spent two top-N slots on one sentence. Added dedup before selection
- [x] **Near-duplicate sentences:** DBS/JDBC decks paraphrase near-identically ("Your first **activity** will be creating the 'Hello World'…" vs. "Your first **task** will be…") — exact-text dedup missed it. Replaced with a Jaccard word-set near-duplicate filter (`NEAR_DUPLICATE_JACCARD = 0.7`) that subsumes both cases. Verified: the "Related prerequisite material" line no longer repeats on real explain-JDBC output

**Disclosed simplifications (named, not hidden):** lexical word-fragment topic matching (`match_topics`), not NER; synthetic intent-router training set; code-aware tutoring (running/explaining code snippets) deferred; voice/TTS deferred to Phase 3.

**→ F8 (AI tutor) COMPLETE.** Next per DESIGN_V2 §23: F13b online learning → F14 analytics/BKT → F15 OCR correction.

## Phase 12 — F13b Online Learning from Feedback (2026-07-18)

**Two learning levels over the F7 ranker, both cheap, no retraining (DESIGN_V2 §11).**

**Level 1 — Bayesian chunk quality prior (contract + Engine + Brain):**
- [x] **Contract (A.4, additive, format_version unchanged):** new `quality_prior` feature + `quality_priors` field — a `chunk_id → [0,1]` map passed *per query*, personal, never written to any interface file or `.madad` package; absent chunks score the neutral 0.5. Documented as opt-in and *not* fit against the eval set (which carries no feedback), like `weakness`
- [x] **Engine:** `quality_prior` added to `RerankWeights`/`RerankFeatures`; `rerank()` takes a parallel `quality_ids`/`quality_values` map (defaulted, so all existing call sites compile unchanged), consulted only when the weight is nonzero (opt-in, zero-cost otherwise); `main.cpp` parses the `quality_priors` object via `JsonValue::members()` and emits the feature under `explain_features`. Engine **11088 checks pass** (6 new)
- [x] **Brain:** `feedback.quality_priors()` (Beta(3,3)-smoothed, already shipped in F13a) feeds `ranking.rerank_with_quality()`, which folds the map + a light `DEFAULT_QUALITY_WEIGHT = 0.15` into the rerank object only when feedback exists; wired to `python -m brain query --rerank --use-feedback`
- [x] **Verified on real DBS corpus:** logging 👍/👎 on real chunk_ids makes the Engine emit the smoothed prior (0.43 down / 0.57 up / 0.50 neutral) and, with accumulated feedback, **reorders a close-scored pair** (5×down/5×up flipped ranks 4↔5). A *single* vote deliberately does **not** flip a wide score gap (0.90 vs 0.22) — the α=β=3 prior + light weight is the "one 👎 can't nuke a chunk" design, confirmed rather than tuned away

**Level 2 — online pairwise weight updates with the eval set as a safety rail (`brain/online.py`, pure Brain):**
- [x] **Preference pairs** from the append-only feedback log: within one (course, query), every 👍 forms an ordered pair with every 👎 (φ⁺ ≻ φ⁻); logged rank carried for debiasing
- [x] **Bounded pairwise SGD** (linear mini-RankNet): `w ← w + η·σ(−w·(φ⁺−φ⁻))·(φ⁺−φ⁻)`, numerically-stable sigmoid, per-weight clamp to `[0, 2]`. **Only `FITTED_FEATURES` move** — `weakness`/`quality_prior` are personal policy knobs, not relevance, so they stay pinned (unit-tested)
- [x] **Position-bias debiasing:** each pair down-weighted by inverse propensity `1/log2(1+rank)` on the feedback rank
- [x] **Safety rail (the report narrative):** `guarded_online_fit` re-runs the standing evaluation set after the updates and **rolls the weights back if nDCG@k regressed** — learning that hurts retrieval is auto-rejected. Feature vectors come from the Engine's `explain_features` (never recomputed in Python); everything is a pure replay over the log (idempotent)
- [x] `python -m brain learn-online [--course X] [-k 10] [--eta …]` — **verified end-to-end on the real 23-question eval set:** 1 real preference pair, baseline nDCG@10 0.5011 → updated 0.5011 → **ACCEPTED** (a single pair correctly makes a negligible, non-regressing nudge). Weights artifact restored afterward; demo feedback removed (data/personal is gitignored)
- [x] 230 brain tests (23 new across `test_online.py` + `test_ranking.py`)

**Disclosed limitations (named, not hidden):** single-user feedback is sparse (Beta prior handles small counts but convergence is slow — hence the deliberately conservative weight/η); quality priors are personal and never travel in `.madad` packages (by design — they'd leak study behavior); feedback conflates "bad retrieval" with "bad source material" (a known, documented ambiguity in the design).

**→ F13b (online learning) COMPLETE.** Next per DESIGN_V2 §23: F14 analytics/BKT → F15 OCR correction.

## Phase 13 — F14 Learning Analytics & Knowledge Evolution (2026-07-18)

**brain/bkt.py — Bayesian Knowledge Tracing from scratch (the AI centerpiece).**
- [x] **BKT two-state HMM per topic** (known/unknown) with the four classic params P(L0), P(T), P(S), P(G): Bayes forward update (`posterior_known`), no-forgetting learning transition (`apply_learning`), next-answer prediction (`predict_correct`), and the full P(known) trajectory (`forward_trajectory` — `pre` values for honest prequential prediction, `post` for the growth curve)
- [x] **Baum-Welch EM from scratch** (`baum_welch`): scaled forward/backward, γ/ξ accumulation, M-step re-estimation with the structural known→known=1 constraint; S,G clamped below 0.5 for identifiability (can't converge to the hidden-state-swapped mirror). **Validated by a synthetic parameter-recovery test** (generate 400 sequences from known params → EM recovers them within a loose band)
- [x] **From-scratch logistic learning-curve fit** `M(t)=1/(1+e^{−k(t−t0)})` by gradient descent — personal learning rate `k` per topic (feeds back into F6 time estimates)
- [x] **Fenwick (binary-indexed) tree from scratch** for O(log n) range aggregates over the event timeline — the honest home for the tree structure (windowed correct-counts / mastery mass without rescanning the log, per DESIGN_V2 §12)
- [x] **From-scratch next-answer-prediction metric + BKT-vs-EWMA baseline** (`next_answer_accuracy` vs `ewma_next_answer_accuracy`, same prequential protocol) — the report comparison table: does modeling learning over time beat F6's EWMA?
- [x] Per-topic params use own EM at ≥20 obs, else pooled course params, else defaults; reuses F6's merged quiz+review event stream (`scheduler.topic_observations`), binarized at quality ≥ 0.5
- [x] `python -m brain stats --course X` — strengths / weak areas (non-overlapping) / BKT-vs-EWMA. 246 brain tests (16 new)

**Real-data-driven fix (found by running `brain stats` on the real OOP review log, not unit tests):**
- [x] **Degenerate pooled EM on tiny data:** a single correct answer rendered `P(known)=1.00` — impossible under sane params (hand-check: one correct from L0=0.3 → ~0.69). Cause: `fit_course_params` ran Baum-Welch on just **4 total observations** and overfit to near-deterministic params. The design guards *per-topic* fits (min 20 obs) but not the *pooled* fit when the whole course is data-starved. Fixed: the pooled fit also requires ≥20 total observations, else sensible defaults (a confident-but-meaningless fit is worse than a prior). After the fix: java-basics 0.69 (1 correct), exceptions 0.12 (2 wrong) — correct
- [x] Also fixed strengths/weak-areas overlapping on tiny topic sets (n shrinks so a topic can't be both)

**Disclosed limitations (named, not hidden):** BKT-vs-EWMA on the *real* corpus is not yet meaningful — DBS quiz marks were lost (reports "no history"; user must re-enter), OOP has only 3 demo review entries, so params fall back to defaults and the comparison is cold-start noise at n=1–2. **The model is validated by the synthetic EM-recovery test**; real trajectories need weeks of usage (the design's own caveat). Classic BKT assumes no forgetting (F6's retention curve is the complement). Fenwick lives Brain-side (numpy-free pure Python) since it aggregates ephemeral personal analytics, not a persisted index — noted, not a graded Engine structure.

**→ F14 (learning analytics / BKT) COMPLETE.** Next per DESIGN_V2 §23: F15 OCR post-correction → F4a dedup-on-import → F11a course router.
