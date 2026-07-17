# Madad v2 — Design Proposal: From Personal Tool to Universal Offline Study Assistant

**Status:** P2 parking lot / design-for-don't-build (per PRD Section 9 and the Section 13 scope rule).
**Date:** 2026-07-16.
**Relationship to PRD:** this document does not change v1 scope. It is the written parking lot for v2, kept at implementation depth so any feature promoted out of it lands with a plan. Contract changes listed here are *proposed*; none are made until a feature is promoted and `INTERFACE_CONTRACT.md` is edited first, per project rule.

---

## 0. Grounding: what v1 already gives us

v2 builds on what exists rather than reinventing it. v1 already has: hybrid BM25+semantic search, an inverted index, trie autocomplete, KD-tree/LSH vector search, a concept graph with BFS/DFS/Dijkstra, a versioned interface contract with a course registry, `topics.json` with `auto|manual` label provenance (the contract *already anticipated* auto-labeling), OCR with confidence flagging, quiz-based weakness tracking, revision packs, and a from-scratch evaluation suite with a standing question set.

**The v2 thesis:** v1 is a search engine over one student's material; v2 makes the ingestion, labeling, and knowledge layers self-configuring so the same engine works for anyone's material — portable so courses move between machines, and *adaptive* so the system improves from use.

Invariants carried forward:

1. The Brain/Engine split stays. Universal ingestion, ML, and learning models are Brain-side; the Engine only gains structures and ranking features.
2. Every feature has a fully-offline floor. Online services (LLM APIs, cloud import) are quality boosts, never capabilities.
3. GUI and Ask Mode remain thin presentation layers with zero business logic.
4. From-scratch rule unchanged: graded structures and evaluation metrics are hand-built; parsing/embedding/training libraries stay allowed.
5. Personal data (quiz attempts, mastery, feedback, usage) lives in a separate `personal.db` and is never exported — privacy by construction, not by filtering.

---

## 1. Feature Index and Idea Disposition

Features F1–F12 form the original v2 skeleton; F13–F19 come from the second ideation round. Every idea from that round is accounted for below:

| Idea | Disposition |
|---|---|
| 1. Automatic learning from feedback | **New feature F13** |
| 2. Semantic course map | Merged into **F5** (course-level graph layer + MST backbone) |
| 3. AI study companion (proactive questioning) | Merged into **F6** (session mode) |
| 4. Learning analytics | **New feature F14** (with idea 16) |
| 5. Explain using previous knowledge | Merged into **F8** (anchored explanations) |
| 6. AI notes improvement (OCR correction) | **New feature F15** |
| 7. Duplicate topic merge | Merged into **F2/F4** (topic-merge suggestion flow) |
| 8. Smart search suggestions | Merged into **F7** (query assistance) |
| 9. AI reading mode | **New feature F16** |
| 10. Exam mode | Already designed as **F6**'s `plan` command |
| 11. Universal import | **New feature F17** |
| 12. Voice tutor | Phase-3 note under **F8** (offline TTS) |
| 13. Research paper support | **New feature F18** |
| 14. AI code tutor | Partially adopted under **F8/F9** (code-aware retrieval, dry-run cards); animations → parking lot (see §22) |
| 15. Local agent | **New feature F19** (the PRD's "JARVIS integration" P2 item) |
| 16. Knowledge evolution | Merged into **F14** (Bayesian Knowledge Tracing) |

---

## 2. F1 — Zero-Config Ingestion with AI Course Detection

**Problem.** `ingest --course DBS` requires the user to pre-declare the course and sort files into per-course folders. A new user with a semester dump of 40 mixed PDFs can't start.

**User experience.**

```
python -m brain ingest ~/Downloads/semester3/
→ Detected 3 course groups:
  [1] "Operating Systems"   (31 files, confidence 0.91)
  [2] "Computer Networks"   (18 files, confidence 0.87)
  [3] Unknown group          (4 files) — looks like "Linear Algebra"; confirm? [y/edit/skip]
```

One confirmation step, then ingestion proceeds as today. Confidence is always shown; the system never silently guesses (fail-loud rule).

**Technical design — three-stage cascade, cheapest first:**

1. **Heuristic stage (no ML):** tokenize file paths, PDF/PPTX metadata, and first-page headers; match against a **course-alias trie** ("DBS", "database systems", "CS220"). University slide templates almost always carry the course name on the title slide — this alone resolves most lecture decks.
2. **Content classification stage:** for unresolved files, embed the first N chunks and compare against **course signatures** — each known course's TF-IDF centroid + embedding centroid (computable from existing v1 artifacts). Score = α·cos(emb, centroid) + (1−α)·cos(tfidf, centroid). Accept only if top-1 exceeds a threshold *and* the margin over top-2 exceeds δ (margin gating prevents confident-but-wrong assignments between similar courses).
3. **New-course stage:** files matching no signature are clustered (agglomerative on embeddings, cosine linkage); each cluster becomes a proposed course, provisionally named from top c-TF-IDF terms (optionally polished by the LLM). User confirms or renames.

Semester inference: mode of dates extracted from metadata and content. Faculty: keyword taxonomy shipped as data files.

- **Data structures:** trie (alias matching), hash map (course → signature), max-heap (top-k candidates per file).
- **Algorithms:** cosine similarity, agglomerative clustering, margin-based rejection.
- **AI/ML:** centroid nearest-class classification (this *is* the v1 embedding-centroid baseline reused as a production component); optional LogReg course classifier once ≥3 courses exist, trained automatically.
- **Complexity:** medium, ~2 weeks, Brain-side only. Registry gains optional `signature` field (contract bump).
- **Advantages:** removes the biggest onboarding barrier; reuses v1 ML artifacts; the cascade is a report section (precision/recall per stage).
- **Limitations:** first-ever ingestion has no signatures (clustering-only); mixed files assigned wholesale; scanned docs depend on OCR quality for stage 1.

---

## 3. F2 — Automatic Topic Discovery

**Problem.** Topics are manually labeled; classifiers exist only for DBS and OOP. No new user will hand-label 3,000 chunks — the hardest blocker to universality.

**User experience.** `python -m brain topics discover --course OS` → proposed topic tree with 3 example chunks each; user renames/merges/splits (provenance `auto|manual` per existing contract). A classifier is then trained on the discovered labels automatically.

**Approach comparison** (itself an AI-course deliverable):

| Approach | How | Strengths | Weaknesses | Verdict |
|---|---|---|---|---|
| LDA | BoW, Gibbs/variational, k topics | Classic, interpretable | Weak on short chunks; ignores existing embeddings; fixed k | Report baseline only |
| **k-means on embeddings + c-TF-IDF labels** | Cluster chunk embeddings; label clusters by class-based TF-IDF | Simple, fast, reuses vectors; k by silhouette | Spherical assumption; k selection fiddly | **Primary method** |
| BERTopic-style (reduce → density cluster) | From-scratch PCA to ~10 dims → HDBSCAN-like density clustering | No k; noise excluded, not force-assigned | More moving parts | Phase-2 upgrade |
| LLM-assisted naming | Cluster top terms + 3 medoids → LLM names it | Best label quality | Optional dep; must work without | Polish layer, never load-bearing |

Pipeline: embed → (PCA) → cluster → c-TF-IDF labels (`tf(term, cluster) · log(1 + avg_cluster_size / cluster_freq(term))`) → medoid examples → optional LLM rename → `topics.json` with `provenance: auto` → train the standard v1 classifier stack on the discovered labels.

**Topic-merge suggestions (idea 7):** after discovery or package import, candidate duplicate pairs are flagged where centroid cosine > 0.9 **or** name similarity is high (token overlap / bounded edit distance): "Transactions / DB Transactions / ACID Transactions look like one topic. Merge?" Accepted merges applied via Union-Find, recorded with `manual` provenance so they survive re-discovery.

Evaluation: discovered topics vs. the two hand-labeled courses using **from-scratch ARI/NMI** (extends the evaluation suite, consistent with the no-metric-libraries rule).

- **Data structures:** hash maps (term→cluster stats), heap (top terms), Union-Find (merges).
- **Algorithms:** k-means (Lloyd's + k-means++, from scratch), PCA via power iteration, silhouette, agglomerative merge, bounded edit distance.
- **AI/ML:** unsupervised clustering, c-TF-IDF, self-training (auto-labels → supervised classifier), optional LLM labeling.
- **Complexity:** medium-high, ~3 weeks including evaluation.
- **Advantages:** converts the classifier work from a 2-course demo into a universal capability; measurable (ARI vs. hand labels); zero contract changes.
- **Limitations:** auto-labels are noisier than hand labels (classifier accuracy will lag — report it honestly); granularity is subjective; tiny courses (<200 chunks) cluster poorly.

---

## 4. F3 — The `.madad` Course Package Format

**Problem.** Courses can't move between machines; all the expensive work (parsing, OCR, embedding, labeling, training) is trapped on the creator's disk. The P2 parking lot already lists "index sharing between classmates."

**User experience.**

```
python -m brain package export DBS --no-sources   →  DBS.madad (84 MB)
python -m brain package import DBS.madad
→ DBS v1.2 by @rehman | 4,812 chunks | embedding model: bge-small-384 ✓ compatible
→ Imported. Searchable immediately.
```

**Package layout (ZIP container):**

```
manifest.json        format_version, min_reader_version, package semver,
                     course metadata, embedding_model {name, dim, sha256},
                     per-entry CRC32 table, license, author, created_at,
                     flags {includes_sources: bool}
chunks.jsonl         (contract format #1)
embeddings.bin       (contract format #2 — dim in header, never assumed)
indexes/             Engine binary blobs (contract-versioned)
topics.json          + trained classifier (ONNX, not pickle: no arbitrary-code
                     execution when importing untrusted files)
graph.json           concept graph (contract format #6)
quizzes/             quiz *templates* (questions) — never attempts
sources/             optional raw PDFs (see limitations)
```

**Versioning & compatibility:** manifest carries `format_version` and `min_reader_version` (forward-compat gate). Import validation order: ZIP integrity → per-entry CRC → format version window → embedding-model identity. On embedding mismatch, three explicit user-chosen paths: (a) re-embed locally from `chunks.jsonl` (slow, full fidelity), (b) import keyword-only (BM25 works regardless of model), (c) abort. Never silently mix embedding spaces.

**Privacy split (foundational for F4, F13, F14):** course data (packageable) vs. personal data (`personal.db`: quiz attempts, mastery, feedback, usage) that the exporter physically cannot reach.

- **Data structures:** hash-map manifest tables; CRC32 (already in contract).
- **Algorithms:** semver comparison, checksum validation, topological resolution if packages later declare dependencies.
- **AI/ML:** none directly — this is the distribution channel for ML artifacts.
- **Complexity:** medium, ~1.5–2 weeks. Requires the contract edit *first* (new interchange format #9).
- **Advantages:** makes every hour of v1 work transferable; enables F4; forces the personal/course split early.
- **Limitations:** **copyright is the hard one** — university slides are usually not redistributable; default export is `--no-sources` (chunks + indexes only, arguably still derivative — manifest carries a license field, docs must state sharing is the user's responsibility). Classifiers can't cross embedding models — hence ONNX + re-embed path.

---

## 5. F4 — Community Ecosystem (Offline-First Sharing)

**Problem.** Even with packages there's no discovery: file drops with no versioning, dedup, or trust.

**Design.**

- **Registry = static index:** a Git repository containing only manifests + download URLs. Clients clone/pull it; registry search is a local operation. No accounts, no server code.
- **Trust:** SHA-256 of package + optional ed25519 author signature in the manifest; "unsigned" shown prominently. ONNX-not-pickle (F3) is the other half of the safety story.
- **Cross-package dedup:** classmates' packages of the same course overlap heavily. On import, a **MinHash + LSH** pass over chunk shingles detects near-duplicates (Jaccard > 0.9); **Union-Find** merges duplicate clusters keeping the higher-OCR-confidence copy. A **Bloom filter** over chunk hashes pre-screens before the expensive pass.
- **Label merging:** conflicting topic labels are namespaced (`pkg_id/topic`); the user merges via F2's suggestion flow; `manual` provenance wins over `auto`.

- **Data structures:** Bloom filter, Union-Find (path compression + union by rank), hash maps.
- **Algorithms:** MinHash, LSH banding, Union-Find; semantic dedup via existing LSH catches paraphrases lexical MinHash misses.
- **Complexity:** high as an ecosystem; **low** in the static-registry form. Split: dedup-on-import Phase 2, registry Phase 3.
- **Advantages:** network effects with zero infrastructure; dedup machinery reusable inside one user's own library (students re-download the same slides constantly).
- **Limitations:** static registry has no moderation beyond Git PRs; signatures only help if checked; F3's copyright question compounds at scale.

---

## 6. F5 — Knowledge Graph v2: Concepts, Prerequisites, and the Course Map

**Problem.** v1's graph has topic nodes and undirected co-occurrence edges — "relatedness." It can't answer: *what should I learn before X? what does X unlock? how do my courses relate?*

**User experience.** `madad graph path "B+ trees"` → "Prerequisite path: Disk storage → Indexing basics → B-trees → B+ trees (2 topics on this path are weak)". The GUI renders a **two-level semantic map**: course layer (nodes = courses, edges = centroid similarity, MST backbone so the display is a readable skeleton, not a hairball) drilling down into each course's topic layer. Clicking a node runs a topic-filtered search.

**Prerequisite inference — from-scratch predictor** scoring each related pair (A,B):

1. **Temporal precedence:** lecture ordering is free, strong supervision — if A's chunks concentrate in weeks 1–4 and B's in weeks 8–10, A likely precedes B. Score = normalized rank difference of median lecture position.
2. **Asymmetric mention:** count(B's chunks mentioning A's key terms) vs. reverse — prerequisites are cited by dependents far more than vice versa (every transactions lecture says "database"; the intro lecture never says "ACID").
3. **Generality gradient:** A's term set broader/more frequent than B's.

Logistic regression over these features, trained on ~100 hand-labeled pairs from the existing 11 courses (an afternoon of labeling; then applies to any imported course). **DFS cycle detection** on the result; break cycles by dropping the lowest-confidence edge — prerequisite graphs must be DAGs. The same features at course granularity give cross-course hints (DSA → Algorithms).

**Consumers:** topological sort → whole-course study order; Dijkstra with weight `w = (1 − confidence) × difficulty` → cheapest learning path to a target; BFS depth-2 → related-concepts panel (also feeds F7's query suggestions); reverse-BFS from weak topics → root-cause detection ("you fail ACID questions; your actual gap is Transactions").

- **Data structures:** adjacency list (exists), from-scratch priority queue (exists), Union-Find (inside Kruskal for the MST backbone).
- **Algorithms:** DFS cycle detection, Kahn's topological sort (new, ~50 lines), Dijkstra (exists), BFS (exists), Kruskal MST (new, small).
- **AI/ML:** feature-engineered logistic regression; PMI relatedness backbone; optional LLM edge validation as an *evaluation comparator*, not a dependency.
- **Complexity:** medium, ~2 weeks. Engine gains topo sort + Kruskal; predictor is Brain-side. Graph file gains directed edge type + confidence (contract bump; provenance field already exists).
- **Advantages:** turns the graph from a visualization into the substrate for F6, F8, and study planning; temporal-precedence inference is a genuinely novel report section; the course map makes graph algorithms *visible* in the demo.
- **Limitations:** heuristic inference — expect ~75–85% edge precision, so surface confidence and allow manual edge edits; cross-course prerequisites only exist if both courses are installed.

---

## 7. F6 — Adaptive Learning Engine (Spaced Repetition, Exam Mode, Study Companion)

**Problem.** v1 detects weak topics and builds revision packs, but has no model of *time* — no forgetting, no scheduling, no prioritization under a deadline, and it never takes initiative.

**User experience.**

- **Exam mode (idea 10):** `madad plan --exam DBS:2026-08-02 --minutes 45` → a day-by-day queue: "Day 1: Transactions (weak + decayed, prerequisite of 2 other weak topics) — 15 min + 5 flashcards; Normalization — quiz. Day 2: SQL, Keys — flashcards…"
- **Study companion sessions (idea 3):** on launch, if yesterday's studied topics are near their forgetting-curve review point: "You studied Normalization yesterday. 3 review questions?" — questions drawn from F9. Every answer feeds the model. Proactive but dismissible; never modal.

**Scoring model.** Per (user, topic), four signals:

- **Mastery** (EWMA of quiz/flashcard accuracy): `A ← λ·score + (1−λ)·A`, λ≈0.3. Weakness `W = 1 − A`. (Upgraded to BKT by F14; EWMA is the permanent baseline.)
- **Retention** (forgetting curve): `R(Δt) = exp(−Δt / S)`; stability grows on success `S ← S·(1 + a·q)` (q = recall quality ∈ [0,1], a≈0.6) and shrinks on failure `S ← max(S₀, S·0.5)`. SM-2-family, from scratch (~30 lines; a library would waste the grade).
- **Weakness propagation** over the F5 graph — weak "Transactions" predicts weakness in untested "ACID": `W′ᵢ = max(Wᵢ, β · max_{j∈N(i)} simᵢⱼ · W′ⱼ)`, β≈0.7, 2 hops (bounded BFS).
- **Importance:** topic PageRank in the concept graph × chunk mass. **Urgency:** `U = exp(−days_to_exam / h)`, h≈7.

**Priority(topic) = W′ · (1 − R) · Importance · (1 + U)** — weak, forgotten, central, exam-soon topics float up. Daily queue = **max-heap** over priority; session packing (fit topics into the minutes budget, est. time ∝ chunk mass × W′) is greedy by priority-per-minute — note in the report this is fractional-knapsack-style and optimal ordering is NP-hard (exactly the honest analysis a DSA report wants). Topological order (F5) breaks ties: prerequisites first.

- **Data structures:** max-heap (scheduler), hash map (topic → state), F5 graph. All state in `personal.db`.
- **Algorithms:** bounded BFS propagation, PageRank (power iteration, from scratch), greedy packing, topological tie-breaking.
- **AI/ML:** the scoring model *is* the recommender; Phase-3 option: fit the constants (λ, a, β, h) to the user's own recall outcomes — a small, honest learned recommender.
- **Complexity:** medium, ~2 weeks given F5.
- **Advantages:** composes existing pieces exactly like the revision pack did (the project's stated model for good features); every formula is viva-explainable; measurable via recall-rate-over-time on the author's own usage.
- **Limitations:** cold start (no history → falls back to importance × coverage); forgetting constants are population averages until personalized; garbage-in from bad auto-topics (F2 quality matters upstream).

---

## 8. F7 — Ranking v2: Feature-Based Re-Ranking and Query Assistance

**Problem.** v1's hybrid fusion combines two signals (BM25, cosine). It ignores everything else Madad knows: topic classification, document type, OCR confidence, user weaknesses, recency — and now, user feedback (F13).

**Two-stage retrieval, from scratch:**

1. **Candidate generation (Engine, unchanged structures):** top-100 BM25 (inverted index) ∪ top-100 ANN (KD-tree/LSH) → ~150–200 candidates.
2. **Re-ranking (Engine):**

```
score(q,c) = w₁·BM25̂ + w₂·coŝ + w₃·TopicMatch + w₄·TypePrior
           + w₅·OCRConf + w₆·WeaknessBoost + w₇·Recency + w₈·QualityPrior
```

where ·̂ is min-max normalization *within the candidate pool* (raw BM25 and cosine live on incomparable scales); TopicMatch = P(topic|query) from the existing classifier × chunk topic match; TypePrior favors lecture > notes > handout for definitional queries; WeaknessBoost = W′ of the chunk's topic (opt-in `study_mode` flag); Recency = exam-proximity of the source document's syllabus week; QualityPrior comes from F13 feedback.

**Weight learning:** the standing evaluation set already has relevance judgments — fit **w** by coordinate ascent directly on nDCG@10 (8 weights, ~30 iterations, seconds of compute, no library). Report deliverable: per-feature ablation table — the highest-value experiment in this whole document because the harness already exists. Baseline the learned weights must beat: **RRF**, `score = Σᵣ 1/(60 + rankᵣ)` (tuning-free).

**Query assistance (idea 8).** Alongside results for "deadlock", show related terms: concept-graph 1-hop neighbors ∪ embedding kNN of the query term ∪ trie prefix completions, deduped, ranked by graph edge weight → "Race Condition, Mutex, Semaphore, Scheduling, Dining Philosophers". Budget: fits the existing <10 ms autocomplete budget by precomputing per-topic neighbor lists at index time (hash map topic → suggestions).

- **Data structures:** heap for top-k (exists); hash map for candidate score-joining; precomputed suggestion lists.
- **Algorithms:** coordinate ascent, RRF, min-max normalization, from-scratch nDCG (evaluation-suite extension).
- **AI/ML:** pointwise linear LTR; the query→topic classifier reused at query time.
- **Complexity:** low-medium, ~1 week. Query protocol gains optional fields (`weakness_profile?`, `study_mode?`) — contract bump. Re-ranking 200 candidates adds ~1 ms; budgets hold.
- **Advantages:** best effort-to-impact ratio in v2; measurable day one; deepens the existing hybrid story rather than replacing it.
- **Limitations:** 50 questions is small for weight fitting (mitigate: from-scratch leave-one-out cross-validation; grow the set toward 100); features must be missing-tolerant (unlabeled chunks get the feature zeroed, not dropped).

---

## 9. F8 — AI Tutor (Ask Mode v2, Fully Offline, Personalized)

**Problem.** Ask Mode requires an internet-fetched model via Ollama and does single-shot RAG Q&A — no explain/compare/simplify modes, no personalization, nothing when no LLM is present.

**Three layers:**

1. **Intent router:** classify the question into {define, explain, compare, example, ELI5, summarize} — a small LogReg on TF-IDF over question templates (another from-scratch classifier for the AI report; keyword-rule fallback). Each intent has its own retrieval plan and prompt template.
2. **Intent-shaped retrieval:** *compare(A,B)* runs two retrievals and interleaves; *explain(X)* pulls X's chunks **plus 1-hop prerequisite chunks from the F5 graph** (multi-hop RAG — the graph makes retrieval smarter, the project's retrieval-first thesis applied to the LLM layer); *ELI5* prefers high-readability chunks (F9 difficulty scores).
3. **Generation with a hard floor:** local GGUF model via llama.cpp (Phi-3-mini / Llama-3.2-3B, Q4, ~2 GB, CPU-viable), mandatory citations, existing no-retrieval-no-answer rule. **No LLM installed → extractive mode:** from-scratch **TextRank** (sentence similarity graph + PageRank — reuses F6's power iteration) selects the best sentences from retrieved chunks, template-assembled with citations. Every intent has a non-LLM answer; the LLM is polish, never a dependency — exactly the PRD's "demonstration layer" stance.

**Anchored explanations (idea 5) — the flagship personalization story.** When explaining X, pick **anchor concepts** = prerequisites of X in the F5 graph whose F6 mastery > 0.7. Prompt template: *"The student has mastered {BST, tree rotations}. Explain {AVL trees} building on what they know."* → "AVL Trees are an extension of Binary Search Trees you've already studied…". Extractive fallback: prepend a "Builds on: Binary Search Trees ✓ (mastered)" line and retrieve contrast chunks mentioning both concepts. This composes graph + mastery + RAG — three v2 systems in one visible behavior, and the single best demo moment in v2.

**Code-aware tutoring (idea 14, adopted subset):** code blocks detected at chunking time are kept intact and language-tagged; *explain(algorithm)* interleaves prose chunks with code chunks; complexity facts come from a small curated knowledge file for classic algorithms. (Animations: parking lot, §22.)

**Voice (idea 12, Phase 3):** offline TTS via Piper (~50 MB voice models) reading tutor answers aloud. Strictly a presentation-layer sink for existing text output; zero business logic.

- **Data structures:** sentence similarity graph; LRU cache on (intent, query-embedding-bucket) → answer.
- **Algorithms:** TextRank, template assembly, graph-guided retrieval.
- **AI/ML:** intent classification, quantized local LLM inference, extractive summarization.
- **Complexity:** medium, ~2–2.5 weeks (extractive mode is most of the interesting work; llama.cpp integration is glue).
- **Advantages:** removes the last online dependency; extractive fallback demos on any machine; graph-augmented, mastery-anchored retrieval is a strong report section.
- **Limitations:** 3B-class models make subtle errors — citations and "verify against sources" framing are mandatory; ~1–3 GB RAM while answering; compare-intent quality depends on both concepts being well covered.

---

## 10. F9 — Flashcard & Quiz Generation

**Problem.** Quizzes are hand-entered; the adaptive engine (F6) and study companion are starved for practice signal without cheap item generation.

**Layered like F8 — algorithmic floor, LLM polish:**

- **Cloze cards (no LLM):** keyphrase extraction per chunk (TF-IDF weight × position × POS pattern) → blank the keyphrase: "___ ensures a transaction's changes survive crashes." Quality gate: keyphrase must be topic-central (near topic centroid).
- **Definition Q&A (no LLM):** pattern mining ("X is a / refers to / is defined as Y") → "What is X?" cards. Course slides are definition-dense; yield is high.
- **MCQ distractors — the interesting part:** good distractors are *semantically close but wrong*. Take the answer term's k-nearest neighbors in embedding space **within the same course, different chunk context**, filtered to the same coarse type via topic labels. ("Durability" → "Atomicity", "Isolation", "Consistency" fall out of the neighborhood naturally.)
- **Dry-run cards for algorithms (idea 14 subset):** template-generated trace questions for classic algorithms ("array after pass 2 of merge sort on [5,2,8,1]?") — generator templates per algorithm family, answers computed by actually running the (from-scratch!) algorithm.
- **LLM mode (optional):** generate from retrieved chunks with the constraint that the answer is verifiable by substring or embedding match in the source chunk (guards hallucinated answer keys).
- **Difficulty estimator** (ML portfolio): features = answer-term corpus rarity, chunk readability (from-scratch Flesch), distractor-to-answer similarity, topic graph depth → LogReg on the user's own right/wrong outcomes. Feeds F6 time estimates and F8's ELI5 chunk selection.

- **Data structures:** existing vector index for neighbor lookup; heap for top-k distractors.
- **Algorithms:** keyphrase scoring, pattern extraction, k-NN filtering, algorithm-trace templating.
- **AI/ML:** extraction, embedding-space distractor mining, difficulty regression.
- **Complexity:** medium, ~2 weeks for algorithmic modes.
- **Advantages:** closes the F6 loop (generation → practice → weakness signal → scheduling); distractor mining is a novel, demo-friendly use of the vector index; fully offline.
- **Limitations:** extractive cards can be shallow (surface recall, not transfer); malformed extractions need a one-tap "bad card" flag (which becomes difficulty-model *and* F13 training data); MCQ quality depends on the embedding model separating close-but-distinct terms.

---

## 11. F13 — Online Learning from User Feedback

**Problem.** All models are static after training. The system has no way to get better from being used — the ⭐ gap in v1's design.

**User experience.** After a tutor answer or search session: `Did this help? 👍 / 👎` (one keystroke in CLI, one click in GUI). Flashcards already have "bad card." Nothing is required; feedback is always optional and never interrupts.

**Technical design — two levels, both cheap, no retraining:**

1. **Chunk quality prior (Bayesian, per chunk):** maintain (up, down) counts; smoothed helpfulness = `(α + up) / (α + β + up + down)` with a Beta(α, β) prior (α=β≈3 so a single 👎 can't nuke a chunk). Enters F7's re-ranker as the `QualityPrior` feature. Effect: chunks that repeatedly fail users sink; chunks that answer well rise — retrieval improves with use, per course, per user.
2. **Online weight updates (pairwise, bounded):** a 👎 on a shown result followed by a 👍 on a lower-ranked one yields a preference pair (φ⁺, φ⁻) of feature vectors. Single SGD step on pairwise logistic loss (a linear mini-RankNet): `w ← w + η·σ(−w·(φ⁺−φ⁻))·(φ⁺−φ⁻)`, small η, per-weight clamps. **Safety rail:** after every N updates, re-run the standing evaluation set; if nDCG@10 drops below the frozen baseline, roll weights back. The eval set becomes a *regression test for learning itself* — a genuinely strong report narrative.

**Bias handling:** log the rank at which feedback was given; either compare only items shown in the same session (position-matched pairs) or apply inverse-propensity weight `1/log₂(1+rank)`. Discussing position bias at all is beyond most course projects — cheap rigor.

**Storage:** append-only feedback log (JSONL) in `personal.db` territory — never exported, and replayable, so learning is idempotent (re-running the log reproduces the state; consistent with the project's idempotent-ingestion philosophy).

**Critical sequencing note: start logging in Phase 1** even though learning ships in Phase 2 — the data accrues from day one and costs ~50 lines.

- **Data structures:** hash map chunk → (up, down); append-only log.
- **Algorithms:** Beta-posterior smoothing, pairwise SGD, rollback-on-regression.
- **AI/ML:** Bayesian smoothing, online learning-to-rank, implicit-feedback debiasing.
- **Complexity:** low (logging + quality prior) then medium (online LTR). ~1 week total across phases.
- **Advantages:** the system visibly improves with use; zero retraining cost; the eval-set-as-safety-rail design is both good engineering and a good report section.
- **Limitations:** single-user feedback is sparse (the Beta prior handles small counts, but convergence is slow); feedback conflates "bad retrieval" with "bad source material"; quality priors are personal and don't travel in packages (deliberate — they'd leak study behavior).

---

## 12. F14 — Learning Analytics & Knowledge Evolution

**Problem.** v1 stores quiz scores; it doesn't *model learning over time*. There's no answer to "how is my understanding of Graphs changing?" — and no dashboard view of strengths/weaknesses (ideas 4 + 16).

**User experience.**

```
madad stats
  Strengths            Weak areas          Knowledge growth: Graphs
  ★★★★★ OOP            Trees                96% ┤          ╭──
  ★★★★  Database       Graphs (improving)       │      ╭───╯
  ★★    DSA            Recursion            30% ┤ ──╯
                                                 └ w1   w4   w8
```

**Technical design.**

- **Event log:** every quiz answer, flashcard result, and review session appends `(timestamp, topic, item, correct, response_quality)` — append-only, in `personal.db`.
- **The model — Bayesian Knowledge Tracing (from scratch, the AI centerpiece here):** hidden binary state known/unknown per (user, topic); parameters P(L₀) initial knowledge, P(T) transition (learning rate), P(S) slip, P(G) guess. Standard forward update after each observation; parameters fit by EM over the user's own history. Output: `P(known)` trajectory per topic — a principled "knowledge probability" curve rather than raw accuracy. **Baseline comparison (report table): BKT vs. F6's EWMA** on next-answer prediction accuracy — modeling learning over time, not just storing scores.
- **Learning-rate insight:** fit a logistic curve `M(t) = 1/(1+e^{−k(t−t₀)})` per topic; k is the personal learning rate — surfacing "you learn graph topics 2× slower than database topics; start them earlier" feeds directly back into F6's time estimates.
- **Time-series queries:** a **Fenwick tree** (or segment tree) over the event timeline gives O(log n) range aggregates — "average mastery, weeks 3–9", counts per window — powering the growth plots without rescanning the log. This is the honest home for the tree structure (it earns its place through the analytics query pattern, not decoration).
- **Views:** star ratings = quantized current `P(known)`; strengths/weaknesses = top/bottom of F6's W′; growth plot from the trajectory. Rendering is a thin layer; all computation is Brain-side and read-only over `personal.db`.

- **Data structures:** append-only log, Fenwick/segment tree, hash map topic → BKT state.
- **Algorithms:** BKT forward updates, EM fitting, logistic curve fitting (gradient descent, from scratch), range queries.
- **AI/ML:** Bayesian Knowledge Tracing, curve fitting, next-answer prediction evaluation.
- **Complexity:** medium, ~1.5–2 weeks given F6's event stream exists.
- **Advantages:** exceptional AI-report material (a real latent-variable model with EM, evaluated against a baseline, on real personal data); the "knowledge growth" plot is an emotionally compelling demo; improves F6's estimates.
- **Limitations:** BKT assumes no forgetting in its classic form (note it; F6's forgetting curve covers that side — or extend to BKT-F as stretch work); needs weeks of real usage before trajectories are interesting (seed the demo from the author's own v1 usage data); per-topic EM needs ~20+ observations to fit stably (fall back to course-level pooled parameters below that).

---

## 13. F15 — OCR Post-Correction ("AI Notes Improvement")

**Problem.** OCR yields `transacti0ns`, `norma1ization`. v1 correctly flags low-confidence spans and excludes them from ranking — which means scanned documents silently contribute less. Correction recovers that content (idea 6).

**Technical design — pipeline over spans already flagged low-confidence:**

1. **Candidate generation:** the course vocabulary (term statistics from clean, non-OCR docs) held in a **BK-tree** keyed by **weighted Levenshtein distance** — character confusion costs tuned for OCR (0↔o, 1↔l/i, rn↔m, 5↔s cheap; unrelated substitutions expensive). Query within distance ≤ 2 → candidate set. (BK-tree + weighted edit-distance DP is a first-class DSA artifact: triangle-inequality pruning analysis belongs in the report.)
2. **Context ranking:** `P(candidate) ∝ corpus_freq(candidate) × context_fit`, where context_fit comes from a **from-scratch bigram language model** over the course corpus (with add-k smoothing) — `transactions` beats `transaction0s` because "database ___ ensure" has seen it. Optional upgrade: embedding similarity of the corrected sentence to its neighboring chunks.
3. **Apply with provenance, fail-loud:** corrections above a confidence threshold are applied as an **overlay** — the chunk file keeps the original text, the correction carries `ocr_corrected: true` and both index versions of ambiguous tokens. Source text is never destroyed. Below threshold: leave flagged, as v1 does today.
4. **Optional LLM pass** for whole low-confidence pages ("fix OCR errors, change nothing else"), diffed and gated by the same threshold — polish, not dependency.

**Evaluation (fully automatic):** synthetically corrupt clean course text with an OCR-noise model → measure correction accuracy and, more importantly, **retrieval recall on scanned documents before/after** on the standing eval set. That second number is the one that matters.

- **Data structures:** BK-tree, hash map (term frequencies), bigram tables.
- **Algorithms:** weighted edit-distance DP, BK-tree search with triangle-inequality pruning, n-gram scoring.
- **AI/ML:** noisy-channel spelling correction (the classic Norvig/Kernighan formulation — citable), statistical LM, optional LLM cleanup.
- **Complexity:** medium, ~1.5 weeks.
- **Advantages:** directly raises search quality on the worst-served content class; self-evaluating; textbook DSA + classic NLP in one feature; benefits every downstream feature.
- **Limitations:** course vocabulary misses proper nouns and rare terms (fall back to a general English list at higher edit cost); correction can be confidently wrong — hence overlay + threshold + provenance, never in-place edits; handwriting remains out of scope (v1 non-goal, unchanged).

---

## 14. F16 — AI Reading Mode

**Problem.** Madad's intelligence is only reachable through search. While actually *reading* Chapter 5, none of it is present (idea 9 — "Copilot for studying").

**User experience.** Reading a document in the GUI, a sidebar tracks the visible page: **Topics on this page** · **Likely exam topic** (past-paper frequency) · **Prerequisites** (with mastery checkmarks) · **Related concepts** · **⚠ You're weak here** (F6) · inline low-OCR-confidence markers (F15).

**Technical design.** Strictly a *composition* feature — the CLAUDE.md rule (zero business logic in the GUI) is enforced by putting one new API in the Brain: `annotate(chunk_ids[]) → {topics, exam_likelihood, prerequisites, related, weakness, ocr_flags}`, which internally fans out to the existing classifier, quiz-metadata frequency stats, F5 graph queries, and F6 state. The GUI renders the JSON verbatim. Exam likelihood = frequency of the page's topics across past-paper-type chunks (`doc_type: past_paper` already exists in the contract) × recency weighting.

Precompute annotations per chunk at index time where possible; cache per document in an **LRU cache** so page-turning is instant.

- **Data structures:** LRU cache; precomputed annotation tables.
- **Algorithms:** none new — BFS, classifier inference, frequency stats, all existing.
- **AI/ML:** none new; this is the feature that makes the other ML visible.
- **Complexity:** low on the Brain side (~3 days); the cost is GUI work — and per project rules GUI time is not graded and is cut first. Hence Phase 3 despite high demo value.
- **Advantages:** the single most impressive *visual* demo of v2 — every model on screen at once; zero new model risk.
- **Limitations:** entirely dependent on upstream quality (bad topics → bad sidebar); needs a real document viewer in the GUI, which is the actual expense.

---

## 15. F17 — Universal Import

**Problem.** Only local folders can be ingested. Students' material lives in ZIPs, Git repos, USB drives, Google Drive, OneDrive (idea 11).

**Technical design.** A **source adapter** interface in the Brain: `adapter.fetch(uri) → local staging folder`, after which the existing (idempotent) ingestion pipeline runs unchanged. Adapters:

| Adapter | Effort | Notes |
|---|---|---|
| Folder / USB | exists | USB is just a folder |
| ZIP / RAR | trivial | extract to staging, recurse |
| Git repository | small | `git clone --depth 1` to staging; re-import = pull (idempotency for free) |
| Google Drive / OneDrive | larger | OAuth + API; **the one sanctioned online moment** — download-then-offline; everything after import is local |

Cloud adapters are Phase 3 and strictly optional at runtime (their absence removes an import path, never a capability). Dedup-on-import (F4) matters here: cloud folders are full of duplicate downloads.

- **Data structures / algorithms / AI:** none of note — deliberately. This is plumbing and should stay plumbing.
- **Complexity:** low for ZIP/Git/USB (~2 days); medium for cloud (OAuth ceremony).
- **Advantages:** meets students where their files actually are; adapter interface keeps each source ~100 lines.
- **Limitations:** cloud adapters need credentials and network — clearly marked as the optional exception to offline; no live sync (import is a pull, consistent with the no-file-watching non-goal).

---

## 16. F18 — Research Paper & Book Support

**Problem.** Ingestion assumes lecture-style documents. IEEE two-column papers, books, and theses parse badly, and their defining structure — citations — is ignored (idea 13).

**Technical design.**

- **Layout-aware parsing:** two-column detection (x-coordinate clustering of text spans — k-means with k=2 reused from F2), correct reading order, section header detection (font-size/weight heuristics) → chunks carry `section` metadata (abstract, methods, results…). `doc_type` enum gains `paper|book|thesis` (contract bump).
- **Citation extraction:** references section parsed by regex family; in-text markers `[12]`, `(Author, 2020)` linked to entries; entries matched across the local library by fuzzy title match (the F15 machinery reused).
- **Citation graph:** nodes = documents, directed edges = cites. From-scratch **PageRank** (third reuse of power iteration) ranks papers by importance *within the local library*; BFS gives "cited by" / "builds on" traversal; the graph joins the F5 course map as another layer.
- **Citation-aware retrieval:** F7 gains a feature — boost chunks from high-PageRank documents for survey-style queries; "which paper does this claim come from?" follows the citation edge from the retrieved chunk.
- **Section-aware ranking:** definitional queries prefer abstract/intro chunks; "how did they measure X" prefers methods/results (intent router from F8 reused).

- **Data structures:** adjacency list (citation graph), hash map (reference resolution).
- **Algorithms:** PageRank, BFS, fuzzy matching, layout clustering.
- **AI/ML:** section classification (small LogReg on layout + text features — portfolio entry), reuse of intent routing.
- **Complexity:** medium-high, ~2.5 weeks; PDF layout parsing is the grind.
- **Advantages:** extends Madad past coursework into FYP/thesis territory — the moment a user's needs outgrow lecture notes; citation PageRank over a personal library is a distinctive demo.
- **Limitations:** PDF layout parsing is a tarpit — scope strictly to two-column IEEE/ACM styles and fail loud on others (list unparsed files by name, per project rule); citation matching against papers *not* in the library yields dangling nodes (keep them as stubs).

---

## 17. F19 — Local Agent (Natural-Language Command Router)

**Problem.** Madad's capabilities live behind a dozen CLI subcommands. "Organize my semester / find duplicate notes / generate flashcards for Chapter 3 / create a revision plan" should be one conversational surface (idea 15; the PRD's "JARVIS integration" P2 item — JSON mode already exists for exactly this).

**Technical design.** An orchestration layer, deliberately thin:

1. **Intent classification:** extend F8's router to command intents (ingest, search, plan, stats, flashcards, summarize, export…) — same from-scratch LogReg approach, keyword fallback.
2. **Slot extraction:** course names via the F1 alias trie; topics via classifier; documents via a scoped search ("Chapter 3 of OS notes" → search restricted to doc titles); dates/durations via regex.
3. **Dispatch:** every action maps to an *existing* CLI command invoked through the existing JSON protocol. **Forcing function:** the agent may only do what a CLI command can already do. No capability lives only inside the agent — this keeps business logic out of the presentation layer by construction and keeps both halves standalone.
4. **Multi-step plans** ("organize my semester" → ingest → detect courses → discover topics → build indexes → report) are hardcoded named workflows, not free-form planning. An optional local-LLM mode can *select and parameterize* workflows but never invents new actions — tool-use with a closed tool set.

- **Data structures:** trie (slots), hash map (intent → command template).
- **Algorithms:** classification, template filling.
- **AI/ML:** intent classification; optional constrained LLM tool-use.
- **Complexity:** medium, ~1.5 weeks for the router; the closed-workflow design caps the risk.
- **Advantages:** unifies everything built above into one surface; the closed tool-set design is the *correct* safety story and a good architecture-report section.
- **Limitations:** free-form requests outside known intents must fail loud and list what it *can* do; slot extraction errors on ambiguous course/topic names need confirmation prompts ("did you mean OS or OOP?").

---

## 18. Scalability Architecture (F11)

Targets: 1,000 courses / 5M chunks / 500 GB. Four moves:

1. **Route, then search (the big one):** the registry becomes a **course router** — a query is classified to top-m courses (m≈3) via F1's course signatures; only those shards are searched. 5M-chunk search becomes a handful of 5–50k-chunk searches — *the per-shard problem is exactly the size v1 already meets budget on*. Exhaustive cross-course mode remains as the benchmark comparison (routed vs. exhaustive: recall lost vs. speedup — report-ready).
2. **Shards as LSM-ish segments:** each course = one self-contained index directory — which is, not coincidentally, a `.madad` package; F3 and scalability are the same abstraction. Ingestion appends small segments; periodic compaction k-way-merges sorted postings via **min-heap**. Idempotent and incremental.
3. **Memory hierarchy:** embeddings **memory-mapped**; hot shards in an **LRU cache** with a byte budget; a **Bloom filter per shard** over terms lets keyword search skip shards that can't match (10 bits/term ≈ 1% FP); optional **product quantization** (from-scratch k-means per subvector — F2's k-means reused) compresses vectors 8–16× (5M × 384-dim ≈ 2 GB quantized): PQ scan for candidates, exact re-rank of top-200 on mmap'd full vectors.
4. **ANN upgrade path:** per-shard at ≤50k chunks, existing LSH suffices. For flat "search everything" at scale, **from-scratch HNSW** (layered skip-list-over-graph, greedy descent + beam search) is the flagship Phase-3 graded structure — it directly answers the KD-tree curse-of-dimensionality story v1 already documents.

Complexity: high overall, but move 1 alone (~1.5 weeks) delivers most of the value at realistic scale (a real student has ~40 courses, not 1,000). Caveats: router misses hurt genuinely cross-course queries (fall back to exhaustive when router confidence is low); mmap behaves differently on Windows — benchmark, don't assume; PQ costs ~3–5% recall@10 (measure; it's a report table).

---

## 19. Offline-First Model Management (F12)

- **Model packs:** embedding models and GGUF LLMs distributed as versioned local archives with manifests (name, dim, sha256) — same discipline as `.madad` packages. The embedding model's identity is part of the index's identity (enforced by F3's compatibility check).
- **Capability tiers, feature-flagged at runtime:**

| Tier | Requires | What works |
|---|---|---|
| T0 | nothing | BM25, trie, graph, scheduler, analytics, packages — the whole DSA half |
| T1 | embedding model (~100 MB) | + semantic/hybrid search, topics, dedup, distractors, anchored retrieval |
| T2 | + local LLM (~2 GB) | + generative tutor, LLM topic naming, OCR page cleanup |
| T3 | + online LLM (optional) | quality boost only — never a capability |

  Every feature in this document was designed with a T0/T1 floor; this table is the enforcement mechanism, and `madad doctor` prints the current tier (the offline claim becomes auditable).
- **Embedding migration:** switching models = re-embed from `chunks.jsonl` (text is the source of truth; vectors are derived data). Batch command, resumable, idempotent.
- **No sync protocol.** "Sync" = export/import packages over any file channel the user already has. Deliberate non-goal; recorded here to fence scope creep.

T0 must be exercised in CI or it will silently rot.

---

## 20. Cross-Cutting Map: Graph Algorithms

| Algorithm | Where it earns its place |
|---|---|
| BFS | Related-concept expansion (F5, F7 suggestions); bounded weakness propagation (F6); citation traversal (F18); reverse-BFS root-cause of quiz failures |
| DFS | Cycle detection keeping the prerequisite graph a DAG (F5) |
| Topological sort (Kahn's) | Course study order; prerequisite-respecting revision queues (F5, F6); package dependency resolution (F3) |
| Dijkstra | Cheapest learning path to a target concept, weight = (1−confidence)×difficulty (F5) |
| MST (Kruskal) | Course-map backbone: the full similarity graph is unreadable; the MST is the cleanest spanning skeleton for display (F5) — honest fit, presentation-tier |
| Union-Find | Duplicate-chunk clusters on import (F4); topic-merge bookkeeping (F2); Kruskal's engine |
| PageRank (power iteration) | Topic importance (F6); TextRank sentences (F8); citation ranking (F18) — one implementation, three uses |

## 21. Cross-Cutting Map: Data Structures

| Structure | v1 status | v2 role |
|---|---|---|
| Inverted index | core | Per-shard postings; impact-ordered lists for early termination (F11) |
| Trie | autocomplete | + course-alias matching (F1), agent slot extraction (F19), acronym expansion at query time ("2PL" → "two-phase locking") |
| Heap | top-k | + review scheduler (F6), k-way segment merge (F11), distractor top-k (F9) |
| Hash map | core | + course signatures (F1), manifests (F3), score-joining (F7), feedback counts (F13) |
| KD-tree | semantic search | Retained on PCA-reduced (~10-dim) vectors where it *wins* — completes the dimensionality story rather than deleting it |
| LSH | semantic search | + MinHash-LSH lexical dedup (F4) — same banding machinery, second application |
| **BK-tree** | new | OCR correction candidate generation with triangle-inequality pruning (F15) |
| Bloom filter | new | Shard skipping (F11); import dedup pre-check (F4) |
| LRU cache | new | Shard cache with byte budget (F11); query/answer caches (F7, F8); annotation cache (F16) |
| Fenwick / segment tree | new | Range queries over the learning event timeline — "average mastery, weeks 3–9" (F14). Fenwick is the leaner choice; don't force the segment tree if Fenwick suffices |
| HNSW | new (Phase 3) | Flagship from-scratch ANN graph answering KD-tree's curse of dimensionality (F11) |

## 22. ML Model Portfolio

All deliberately shallow: interpretable, trainable on hundreds of examples, viva-defensible. No deep learning beyond the existing MLP — a feature of the design, not a gap.

| Model | Type | Features | Feature | Eval |
|---|---|---|---|---|
| Course classifier | centroid + LogReg | TF-IDF + embedding centroids | F1 | acc/F1, margin-rejection curve |
| Topic models (all courses) | existing stack, auto-trained | TF-IDF, embeddings | F2 | acc vs. auto-labels; ARI vs. hand labels |
| Prerequisite predictor | LogReg | temporal precedence, asymmetric mention, generality | F5 | precision@edge vs. hand pairs |
| Intent router | LogReg | TF-IDF of question/command | F8, F19 | accuracy on template set |
| Difficulty estimator | LogReg | rarity, readability, distractor sim | F9 | correlation with observed error rate |
| Duplicate detector | MinHash-LSH + threshold | shingles, embeddings | F4 | P/R on synthetic dups |
| Online ranker | pairwise linear LTR | F7 feature vector | F13 | nDCG guard on eval set |
| Knowledge tracer | **BKT (EM-fitted)** | answer sequence per topic | F14 | next-answer prediction vs. EWMA baseline |
| OCR corrector | noisy channel + bigram LM | edit distance, corpus freq, context | F15 | correction acc on synthetic noise; retrieval recall uplift |
| Section classifier | LogReg | layout + text features | F18 | accuracy on labeled papers |

**Parking lot (recorded, not designed):** algorithm animation engine (idea 14 — a visualization engine is a project of its own; dry-run cards and code-aware retrieval capture the pedagogical value at 5% of the cost); exam prediction beyond past-paper frequency stats (needs corpora only the F4 ecosystem provides); handwriting OCR, live file watching, mobile/web (v1 non-goals, unchanged).

---

## 23. Phasing

**Phase 1 — high priority (~6–8 weeks): remove the reasons other students *can't* use Madad.**

1. **F7 Ranking v2** — smallest effort, immediately measurable on the existing eval set; do first to establish the baseline everything else is judged against.
2. **F13a Feedback logging** — ~50 lines, ships with F7's re-ranker; data accrues from day one even though learning comes later.
3. **F2 Automatic topic discovery** — the true universality unlock; everything downstream needs labels.
4. **F1 Zero-config ingestion & course detection** — the onboarding unlock; uses signatures F2 sharpens.
5. **F3 `.madad` packages** (export/import, no registry) — forces the personal/course data split that F6, F13, F14 all need.
6. **F17a ZIP/Git/USB import adapters** — ~2 days of plumbing, disproportionate onboarding value.

**Phase 2 — important, more complex (~8–10 weeks): make Madad smart.**

7. **F5 Knowledge graph v2** (prerequisites + course map) — substrate for everything below.
8. **F6 Adaptive learning engine** (incl. exam mode, study companion sessions) — flagship user-facing intelligence.
9. **F9 Flashcard/quiz generation** — closes the practice-signal loop F6 depends on.
10. **F8 AI tutor** — extractive mode first, local LLM second, anchored explanations as the capstone demo.
11. **F13b Online learning** — quality prior into the ranker; pairwise updates with the eval-set safety rail.
12. **F14 Learning analytics & knowledge evolution** (BKT) — needs F6's event stream flowing first.
13. **F15 OCR post-correction** — independent of the above; slot it wherever scanned-document pain justifies it.
14. **F4a Dedup-on-import** (MinHash/Union-Find slice only).
15. **F11a Course router + LRU shard cache** — cheap now; real multi-package libraries will need it.

**Phase 3 — long-term vision: what matters once other students *do* use it.**

16. **F4b Community registry** (static Git index, signatures).
17. **F11b Full scale-out** (PQ, HNSW, segment compaction).
18. **F12 Model packs / capability tiers** formalized (the *discipline* starts in Phase 1; the tooling can wait).
19. **F16 AI reading mode** — highest visual payoff, but it's GUI spend, which project rules cut first.
20. **F18 Research paper support** — the FYP/thesis expansion.
21. **F19 Local agent** — the unifying surface; last because it composes everything else.
22. Voice tutor (Piper TTS); cloud import adapters (F17b); exam prediction.

**Ordering logic:** Phase 1 removes the reasons other students *can't* use Madad; Phase 2 adds the intelligence that makes them *want* to; Phase 3 is what matters once they *do*. Every phase keeps both halves standalone, keeps linear-scan and RRF as permanent comparison baselines, and touches the interface contract in exactly five proposed places — registry `signature` field (F1), query-protocol optional fields (F7), package format #9 (F3), directed graph edges (F5), `doc_type` enum extension (F18) — each requiring the contract edit *first*, per project rule.
