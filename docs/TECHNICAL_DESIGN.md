# Madad — Technical Design

Subsystem-level design. Each section states purpose, responsibilities, I/O, key considerations, and dependencies. Class- and function-level decisions are left to implementation, within the constraints of the [interface contract](INTERFACE_CONTRACT.md) and [engineering rules](ENGINEERING_RULES.md).

---

## Brain (Python)

### 1. Ingestion Pipeline

**Purpose:** Turn a folder of heterogeneous course files into clean, chunked, versioned interface files.

**Responsibilities:** Parse PDF/PPTX/DOCX (pypdf, python-pptx, python-docx); OCR standalone images and image-only PDF pages (Tesseract); clean and chunk text; assign chunk IDs, course ID, doc type, and page/slide provenance; write chunk files and update the registry.

**Inputs:** A folder path, a course ID, a doc type hint (or per-file inference). 
**Outputs:** Chunk file (JSONL), per-file status report (parsed / OCR-parsed with confidence / failed), registry update.

**Key considerations:**
- Ingestion is **idempotent**: re-ingesting a course replaces its data cleanly. This is what makes future file-watching (P2) possible without redesign.
- OCR confidence below a threshold flags the chunk in metadata; flagged chunks are excluded from ranking by default. Never silently index garbage.
- Every unreadable file is reported by name. Silence is a bug.
- Chunking strategy (fixed ~300 tokens vs. slide/heading boundaries) is an open question — resolve empirically against the evaluation set, and keep the chunker swappable enough that the comparison is cheap.
- Parsing per file type should be pluggable (a new format = a new parser, not a pipeline rewrite); handwriting OCR is explicitly out of scope.

**Dependencies:** Parsing/OCR libraries. Downstream: feature extraction, Engine index build.

### 2. Feature Extraction

**Purpose:** Produce the two representations everything else consumes: TF-IDF vectors and dense embeddings.

**Responsibilities:** Tokenize; build and persist the TF-IDF vocabulary (term→index, for classifier reproducibility); compute embeddings with a small local sentence-transformer; write the binary embedding file aligned row-for-row with the chunk file.

**Inputs:** Chunk file. 
**Outputs:** Embedding file (binary, float32, header carries count and dimension), TF-IDF vocabulary file (JSON), TF-IDF features for classifiers.

**Key considerations:**
- Embedding model and dimension are an open decision (week 2); the choice affects the KD-tree/LSH analysis, so record dimension in the file header and don't hard-code it anywhere.
- Row alignment between embedding file and chunk file is a contract invariant — treat any drift as corruption.

**Dependencies:** sentence-transformers (pretrained, local). Consumed by: Engine semantic search, topic classifiers.

### 3. Topic Classification (AI centerpiece)

**Purpose:** Automatically tag chunks and quiz questions to course topics. This is the trained-model deliverable satisfying CLO-2 and CLO-3.

**Responsibilities:** Maintain the hand-labeled seed set (≥300 items across 2 courses); train Logistic Regression, SVM, Random Forest, and an MLP (TF-IDF input → topic); maintain the embedding-cosine-to-centroid baseline; evaluate all models on a held-out split (accuracy, precision, recall, F1, confusion matrix); record MLP training curves; select the production tagger; write `topics.json` per course with label provenance (auto|manual).

**Inputs:** Labeled dataset, TF-IDF features, embeddings. 
**Outputs:** Trained model artifacts (versioned), `topics.json`, topic tags in chunk metadata, full metric tables and confusion matrices for the report.

**Key considerations:**
- The comparison against the embedding-similarity baseline is the story — pretrained-only pipelines don't satisfy the CLOs; trained models do.
- Manual correction of auto-tags is always available; provenance (auto vs. manual) is recorded so corrections aren't overwritten on re-tagging.
- Target ≥75% tagging accuracy (stretch 85%). If schedule slips, Random Forest is the model that gets dropped.

**Dependencies:** scikit-learn for classical models; MLP trained in Python (framework choice open). Feeds: ingestion auto-tagging, concept graph nodes, weakness tracking.

### 4. Evaluation Suite (from scratch)

**Purpose:** Make every retrieval and classifier change measurable with one command.

**Responsibilities:** Load the standing evaluation dataset (50 question files: question text, expected chunk IDs, expected document, expected topic); run queries through the Engine via the JSON protocol; compute recall@5, MRR, per-topic breakdown; compute all classifier metrics; emit one consolidated report.

**Inputs:** Evaluation dataset, a runnable Engine, trained models. 
**Outputs:** Metric report (IR + ML) in one run; comparison of hybrid vs. keyword-only vs. vector-only.

**Key considerations:**
- Metrics are implemented from scratch (graded artifact) — no metric libraries for recall@K/MRR/precision/recall/F1.
- The suite exercises the real Engine subprocess, which doubles as the weekly integration test against interface drift.

**Dependencies:** Engine (via query protocol), evaluation dataset.

### 5. Ask Mode (P1, bonus, last)

**Purpose:** Demonstration layer: retrieved chunks → local LLM (Ollama) → short answer with mandatory source citations.

**Key considerations:** No retrieval means no answer — never a hallucinated one. Ollama is optional and never blocks installation. Build order: strictly last; both reports describe it as a demo layer over the retrieval engine.

**Dependencies:** Engine retrieval, Ollama (external, optional).

---

## Engine (C++)

STL policy assumption (pending week-1 confirmation): **all index/graph/tree structures from scratch; STL permitted for strings and I/O only.**

### 6. Index Core: Hash Table + Inverted Index + BM25

**Purpose:** Keyword search — ranked multi-term retrieval in <50 ms at 10k chunks.

**Responsibilities:** From-scratch hash table with separate chaining over custom linked lists; inverted index (term → postings); tokenization, case folding, basic stopword handling; BM25 scoring; top-K via from-scratch max-heap; a deliberately naive linear-scan baseline kept alive for the benchmark story (target: ≥50× speedup at 50k chunks).

**Inputs:** Chunk file (index build); query text (query time). 
**Outputs:** Ranked results: chunk ID, source file, page/slide, snippet, score.

**Key considerations:** The linear-scan baseline is a permanent fixture, not scaffolding — benchmarks at 1k/10k/50k (synthetic permitted at 50k, disclosed) are graded artifacts. Sorting used in ranking includes at least two from-scratch sort algorithms, benchmarked.

**Dependencies:** Chunk file format; serialization module.

### 7. Vector Search: KD-tree + LSH

**Purpose:** Semantic search — top-K nearest embeddings in <100 ms at 10k chunks.

**Responsibilities:** From-scratch KD-tree over embeddings; from-scratch LSH as the high-dimension alternative; the KD-tree vs. LSH comparison study.

**Inputs:** Embedding file; query embedding (supplied by the Brain through the query protocol — the Engine never embeds). 
**Outputs:** Ranked nearest-neighbor results.

**Key considerations:** KD-tree degradation at high dimension is **the point of the study**, not a failure — both ship, and the report documents where each wins. Embedding dimension comes from the file header; nothing assumes a fixed dimension.

**Dependencies:** Embedding file format; heap module for top-K.

### 8. Hybrid Ranking

**Purpose:** The headline feature — score fusion of keyword and semantic result lists.

**Responsibilities:** Fuse the two ranked lists through the top-K heap with configurable fusion weights.

**Key considerations:** Fusion method is an implementation decision; the requirement is configurable weights and a measured comparison (hybrid vs. keyword-only vs. vector-only) on the evaluation set.

**Dependencies:** BM25 module, vector search module, heaps.

### 9. Autocomplete (Trie) and AVL Vocabulary Module

**Purpose:** Trie: ≤5 suggestions in <10 ms for a 3+ character prefix. AVL: vocabulary dictionary (insert/delete/find) built as a BST first, upgraded to AVL — exists primarily for the graded comparison study.

**Responsibilities:** Trie over course vocabulary; AVL vs. trie vs. hash table comparison (lookup time, memory) producing a table and plot for the DSA report. Zero-result queries use vocabulary structures to suggest nearby terms.

**Dependencies:** Vocabulary extracted during index build.

### 10. Concept Graph

**Purpose:** Topics as nodes; understanding what to learn first.

**Responsibilities:** From-scratch adjacency structures; edges from topic co-occurrence within chunks plus optional manual prerequisite edges (provenance recorded); BFS, DFS, Dijkstra shortest "learning path" between topics; text rendering via CLI; BFS expansion feeds revision packs.

**Inputs:** Concept graph file (topics + weighted edges, built by the Brain from topic tags) — or built Engine-side from chunk topic tags; the split is an implementation decision as long as the graph file format is honored. 
**Outputs:** Graph views, paths, related-topic expansions.

**Dependencies:** Topic tags, queue (BFS frontier), priority structures (Dijkstra).

### 11. Persistence & Serialization

**Purpose:** Sub-second load of a full-semester index (20k–50k chunks).

**Responsibilities:** Custom binary serialization for all Engine structures; every file header carries format version, count/dimension where applicable, and CRC32 checksum; registry awareness (course → index paths).

**Key considerations:** Checksum or version mismatch fails with a clear error, never a crash. Load-time budget (<1 s) shapes format choices — favor layouts that deserialize by contiguous reads over pointer-chasing rebuilds.

**Dependencies:** All index modules; interface contract file formats.

### 12. CLI + Query Protocol

**Purpose:** The primary graded interface, and the machine interface everything else builds on.

**Responsibilities:** Interactive loop: query, mode switch (keyword/semantic/hybrid/graph), course switch, ingest trigger, text graph view; JSON output mode reading `{mode, course, k, query_text, query_embedding?}` on stdin and writing JSON results on stdout; query logging (latency, mode, usage counter) for success metrics.

**Key considerations:** The JSON mode is the single integration point for the Brain, GUI, evaluation suite, and future JARVIS integration — keep it strict and boring. CLI history uses the stack/doubly-linked-list structures (syllabus coverage).

**Dependencies:** Every Engine module; interface contract §7.

### 13. Assessments & Weakness Tracking (Engine, P1)

**Purpose:** Per-topic performance from quiz marks; weakest-K topics; revision packs.

**Responsibilities:** Quiz metadata handling (assessment type, date, marks); per-topic score averages in a hash map; weakest-K via from-scratch min-heap; priority queue over assessment dates; revision pack assembly (weakest topics + BFS-expanded related topics + linked slides + past questions) reusing existing retrieval only.

**Key considerations:** Deliberately simple — averaging, not a recommendation algorithm. Revision packs introduce **no new retrieval machinery**.

**Dependencies:** Quiz metadata file, concept graph, keyword/semantic search.

---

## Thin Layers

### 14. GUI (P1)

Streamlit or equivalent over the Engine's JSON mode: search box with autocomplete, results list with source jump info, course selector, graph view, revision pack view, quiz entry form. **Zero business logic** — it renders Engine/Brain outputs; the CLI must remain fully functional without it. One-week budget; first thing cut.

### 15. Installer / Distribution (P1, not graded)

One-command Windows-first setup: prebuilt Engine binary, Brain packaged so students never touch pip (PyInstaller bundle or silent venv bootstrap), first-run download of embedding model + Tesseract (<500 MB stated up front), `install.bat`/`install.sh`, 5-step README. Zip-to-first-search in under 10 minutes; uninstall = delete one folder; no admin rights. Ollama optional, never blocking. If it slips, ship a manual setup guide instead — distribution never competes with graded work.
