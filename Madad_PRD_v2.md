# PRD: Madad, an Offline Semantic Study Search Engine

**Author:** Abdul Rehman
**Version:** 2.0
**Date:** July 10, 2026
**Status:** Draft for instructor review
**Positioning:** The headline is "Offline Semantic Study Search Engine," not "AI Study Assistant." The search and retrieval system is the innovation. The LLM Ask Mode is a demonstration layer over the retrieval engine, not the contribution.

**Course context:**
- **CS250 Data Structures and Algorithms (3-1):** deliverable is the **Madad Engine** (C++). Lab project weight: 30% of lab.
- **CS272 Artificial Intelligence (2-1):** deliverable is the **Madad Brain** (Python). Targets CLO-2 (implement and evaluate ML models), CLO-3 (implement and train DL models), CLO-4 (preprocessing, feature extraction, model evaluation), CLO-5 (project-based creation).

---

## Changelog from v1.0

1. Added **Concept Graph module** (BFS, DFS, shortest path) so the Engine covers the graphs portion of the CS250 syllabus (weeks 12, 16).
2. Added **AVL tree module** with AVL vs. trie vs. hash table comparison, covering CS250 week 7 and producing report material.
3. Promoted **topic classification** from a P1 side feature to the **centerpiece of the AI deliverable**: trained classical ML models (Logistic Regression, SVM, Random Forest) plus one trained neural network, compared against embedding similarity. This directly satisfies CLO-2 and CLO-3, which pretrained-only pipelines do not.
4. Expanded AI evaluation to include **precision, recall, F1, and confusion matrix** alongside recall@5 and MRR.
5. Demoted **Ask Mode** to a bonus presentation layer (P1, last in build order).
6. Added **component ownership table** stating exactly what is from scratch vs. library, to preempt the "which parts are YOUR implementation" question in both courses.
7. Added **file versioning and checksums** to every interface file for corruption detection.
8. Added a **standing evaluation dataset** (50 question files with expected chunks, documents, and topics) so every retrieval change is automatically measurable.
9. Added **docx and image (scanned/typed) ingestion** via OCR. Handwriting remains out of scope.
10. Added a **simple GUI** as a thin presentation layer (P1). CLI remains the primary graded interface.
11. Added explicit permission to use **synthetic chunks** for the 50k-chunk benchmark tier, since one semester of real material may not reach 50k chunks.
12. Defined the hash table **collision strategy: separate chaining with from-scratch linked lists** (which also demonstrates the CS250 linked list requirement).
13. **(v2.1)** Added **student-friendly installation** (R18): one-command Windows-first installer with prebuilt Engine binary and automatic dependency setup, so beta testers can install without a dev environment.

---

## 1. Problem Statement

University students accumulate hundreds of course files each semester (slides, PDFs, Word docs, notes, past papers, returned quizzes, photographed handouts) scattered across LMS downloads, WhatsApp groups, and personal folders. Before assessments, finding the exact slide explaining a concept, or every past question on a topic, takes hours of manual digging. Students also lack a structured record of which topics they performed poorly on, so revision effort is spread evenly instead of targeting weaknesses.

Cost of not solving it: wasted revision hours every assessment cycle, weak topics that resurface in finals, and the same cramming inefficiency repeated every semester by every student.

## 2. Product Summary

Madad is an offline, local-first study search engine. A student points it at course material folders once. It ingests PDF, PPTX, DOCX, and image files (via OCR), indexes everything, and answers queries in milliseconds: keyword search, meaning-based semantic search, and a hybrid of both. It stores returned quizzes with marks, learns each course's topic structure, tracks per-topic performance, and generates targeted revision packs before upcoming assessments. A trained topic classifier automatically tags content and quiz questions to course topics.

### Architecture

Two components with a frozen, versioned file interface.

**Madad Brain (Python, CS272 deliverable):** document parsing and OCR, text cleaning, chunking, feature extraction (TF-IDF and embeddings), trained topic classification models, retrieval evaluation suite, and the optional Ask Mode layer.

**Madad Engine (C++, CS250 deliverable):** all index structures from scratch (hash table with separate chaining, inverted index, trie, binary heap, KD-tree, AVL tree, concept graph), BM25 and hybrid ranking, serialization, and the CLI.

The Brain never searches. The Engine never parses, embeds, or trains. They communicate only through the interface contract (Section 10).

## 3. Component Ownership Table

This table goes verbatim into both reports to preempt the "what did YOU build" question.

| Component | Implementation |
|---|---|
| Hash table (separate chaining, custom linked lists) | From scratch (C++) |
| Inverted index | From scratch (C++) |
| BM25 scoring | From scratch (C++) |
| Trie (autocomplete) | From scratch (C++) |
| Binary max-heap and min-heap (top-K, weakness ranking) | From scratch (C++) |
| Priority queue (assessment dates) | From scratch (C++) |
| KD-tree (vector search) | From scratch (C++) |
| LSH (high-dimension comparison) | From scratch (C++) |
| AVL tree (vocabulary module, comparison study) | From scratch (C++) |
| Concept graph, BFS, DFS, Dijkstra shortest path | From scratch (C++) |
| Sorting for result ranking | From scratch (C++) |
| Binary serialization with version + checksum | From scratch (C++) |
| Topic classifiers: Logistic Regression, SVM, Random Forest | Implemented and trained via scikit-learn (Python) |
| Neural topic classifier (TF-IDF input, MLP) | Implemented and trained (Python) |
| Evaluation suite: recall@K, MRR, precision, recall, F1, confusion matrix | From scratch (Python) |
| Chunking and text cleaning pipeline | From scratch (Python) |
| PDF/PPTX/DOCX parsing | Libraries (pypdf, python-pptx, python-docx) |
| OCR for images and scanned pages | Library (Tesseract) |
| Embedding model | Pretrained (sentence-transformers, local) |
| LLM for Ask Mode | External (Ollama), presentation layer only |
| GUI shell | Thin layer (Streamlit or equivalent), not graded core |

## 4. Goals

1. **G1 (User):** Reduce time to locate a specific concept in course materials from minutes to under 5 seconds end to end.
2. **G2 (User):** Retrieve every past assessment question on a given topic in one query.
3. **G3 (User):** Surface the 3 weakest topics per course, backed by actual quiz scores, before each upcoming assessment.
4. **G4 (CS250):** Demonstrate from-scratch implementations covering the full syllabus map (Section 6.1), with benchmarks of indexed search vs. linear scan at 1k, 10k, and 50k chunks (synthetic chunks permitted at the 50k tier), plus AVL vs. trie vs. hash table and KD-tree vs. LSH comparison studies.
5. **G5 (CS272):** Train and evaluate at least 4 topic classification models (3 classical ML + 1 neural network) against an embedding-similarity baseline, reporting accuracy, precision, recall, F1, and confusion matrices; achieve recall@5 of at least 0.8 on the standing 50-question evaluation set.

## 5. Non-Goals (v1)

1. **No handwriting recognition.** OCR covers typed/printed text in images and scans only. Handwritten notes OCR is unreliable and a separate project.
2. **No mobile app.** The GUI is a thin local desktop/web shell. CLI remains the primary graded interface.
3. **No cloud, accounts, or multi-user sync.** Single user, single machine, fully offline. Privacy and zero infrastructure by design.
4. **No LLM fine-tuning.** The trained models are the topic classifiers. The LLM in Ask Mode is off-the-shelf and explicitly a demo layer.
5. **No background services or push notifications.** Reminders and revision packs are shown when the app runs. Assessment dates entered manually.
6. **No live file watching.** Re-indexing is an explicit command. Ingestion is idempotent so a watcher can be added in v2.
7. **No video or audio ingestion.** Text-bearing documents and images only.

## 6. Syllabus Alignment

### 6.1 CS250 coverage map

| Syllabus topic (week) | Madad Engine component |
|---|---|
| Arrays (2) | Embedding storage, contiguous vector layout, serialization buffers |
| Linked lists: singly, doubly, circular (2, 3) | Separate-chaining collision lists; LRU-style structures; doubly linked list in query history |
| Stacks (4) | Query parser and CLI history |
| Queues, priority queues (4) | Assessment date scheduling; BFS frontier |
| BST operations and traversal (5, 6) | Baseline BST preceding AVL module |
| AVL trees (7) | Vocabulary dictionary module: insert, delete, find; compared vs. trie and hash table |
| Binary heaps (8) | Top-K result ranking; weakness min-heap |
| Sorting (10, 11) | Result ranking; benchmark of at least two from-scratch sorts |
| Graphs (12), spanning trees and shortest paths (16) | Concept graph: topics as nodes, prerequisite/co-occurrence edges; BFS, DFS, Dijkstra "learning path" between topics |
| Search operations (13) | Keyword and vector retrieval |
| Hash tables (14) | Inverted index core |
| Recursion (15) | Tree and graph traversals, serialization |
| Complexity and function growth (17) | Benchmark suite with measured vs. theoretical complexity analysis |

### 6.2 CS272 CLO coverage map

| CLO | Madad Brain component |
|---|---|
| CLO-1: fundamentals of AI and ML | Report chapter grounding the pipeline in supervised learning, embeddings, and IR theory |
| CLO-2: implement and evaluate ML models | Trained Logistic Regression, SVM, Random Forest topic classifiers with full metric comparison |
| CLO-3: implement and train DL models | Trained MLP neural classifier (TF-IDF features to topic), training curves reported |
| CLO-4: preprocessing, feature extraction, model evaluation | Parsing, OCR, cleaning, chunking, tokenization, TF-IDF and embedding feature extraction, confusion matrices, precision/recall/F1 |
| CLO-5: create an AI solution via project | The complete Madad Brain plus its integration with the Engine |

## 7. Target Users

- **Primary:** the author, daily user from day one across all current courses.
- **Secondary:** 5 to 10 BSCS-15E classmates as beta testers before finals.
- **Tertiary (post-semester):** any university student with folders of course files.

## 8. User Stories

Ordered by priority.

**Search and retrieval**
1. As a student, I want to keyword-search all my course materials so that I find the exact slide or page in seconds.
2. As a student, I want meaning-based search so that content is found even when my wording differs from the slides.
3. As a student, I want results showing source file, page/slide, snippet, and score so that I can jump straight to the right place.
4. As a student, I want autocomplete on course terminology so that I query faster and discover related terms.
5. As a student, I want to scope search to one course or all courses so that results match my study context.

**Ingestion and organization**
6. As a student, I want to ingest a folder containing PDFs, slides, Word docs, and photos of handouts in one command so that setup covers everything I actually have.
7. As a student with multiple courses across semesters, I want per-course indexes so that old semesters don't pollute current results.
8. As a student, I want the index to load from disk in under a second so that the tool feels instant.
9. As a student, I want unparseable or unreadable files reported by name so that nothing silently disappears.

**Topics, assessments, weakness tracking**
10. As a student, I want stored quizzes with marks metadata so that past assessments become searchable study material.
11. As a student, I want quiz questions automatically tagged to topics so that I don't label everything manually (with manual correction available).
12. As a student, I want per-topic performance tracked from my marks so that I know objectively where I am weak.
13. As a student, I want a revision pack before a registered assessment (weakest topics, linked slides, related past questions) so that revision targets real gaps.
14. As a student, I want to see the concept graph of a course and the path between two topics so that I understand what to learn first.

**Interfaces**
15. As a student, I want a simple GUI (search box, results list, course selector, revision pack view) so that daily use doesn't require a terminal.
16. As a student, I want an optional Ask Mode that answers questions citing my own slides so that explanations are grounded in my course material.

**Edge cases**
17. As a student, I want zero-result queries to suggest nearby vocabulary terms so that a dead end still moves me forward.
18. As a student, I want a clear warning when OCR confidence is low for an image so that I don't trust garbage text.

## 9. Requirements

### P0: Must-Have

**R1. Multi-format ingestion pipeline (Brain)**
Parses PDF, PPTX, DOCX into text; runs OCR (Tesseract) on standalone images (jpg/png) and image-only PDF pages; cleans and chunks text; generates TF-IDF features and embeddings; writes versioned interface files.
- [ ] One command ingests a folder into a named course
- [ ] Per-file status report: parsed, OCR-parsed (with confidence), failed
- [ ] Low-confidence OCR chunks flagged in metadata
- [ ] Re-ingestion replaces a course's data cleanly (idempotent)

**R2. Keyword search with BM25 (Engine)**
Inverted index on a from-scratch hash table using separate chaining with custom linked lists.
- Given a 10k-chunk index, when a multi-term query runs, then ranked results return in under 50 ms.
- [ ] Top-K served by from-scratch max-heap
- [ ] Tokenization, case folding, basic stopword handling

**R3. Semantic search (Engine)**
From-scratch KD-tree over embeddings, with from-scratch LSH implemented as the high-dimension alternative. The report documents where KD-tree degrades (curse of dimensionality) and where LSH takes over. Both ship; the comparison is a graded artifact, not a fallback excuse.
- Given a query embedding, when semantic search runs, then top-K returns in under 100 ms at 10k chunks.

**R4. Hybrid ranking (Engine)**
Score fusion of keyword and semantic lists through the top-K heap. Headline feature.
- [ ] Fusion weights configurable
- [ ] Hybrid vs. keyword-only vs. vector-only comparison on the evaluation set

**R5. Autocomplete (Engine)**
Trie over course vocabulary.
- Given a 3+ character prefix, then up to 5 suggestions in under 10 ms.

**R6. AVL vocabulary module (Engine)**
From-scratch BST upgraded to AVL: insert, delete, find over course vocabulary. Benchmarked against the trie and hash table for lookup and memory.
- [ ] Comparison table and plot in the DSA report

**R7. Concept graph module (Engine)**
Topics as nodes; edges from co-occurrence within chunks plus optional manual prerequisite edges. From-scratch adjacency structures, BFS, DFS, and Dijkstra shortest path ("learning path from Keys to Normalization").
- [ ] CLI/GUI command renders the topic graph and paths for a course
- [ ] Feeds revision packs (related-topic expansion via BFS)

**R8. Persistence with versioned files (Engine)**
Custom binary serialization. Every file carries a header: format version, dimension/count where applicable, and checksum.
- Given a full-semester index (20k to 50k chunks), when the app starts, then load completes in under 1 second.
- [ ] Checksum mismatch or version mismatch fails with a clear error, never a crash

**R9. Multi-course support (both)**
- [ ] Registry maps course to semester to index files
- [ ] Every chunk carries course ID and doc type
- [ ] Search scoped per course or global

**R10. Quiz storage with metadata (both)**
Assessment type, date, marks obtained, total marks; questions searchable and filterable by doc type.

**R11. Trained topic classification (Brain). Centerpiece of the AI deliverable.**
Pipeline: labeled dataset of chunks/questions to topics (hand-labeled seed set of at least 300 items across 2 courses); features via TF-IDF and embeddings; models: Logistic Regression, SVM, Random Forest, and a trained MLP (TF-IDF input to topic output); baseline: embedding cosine similarity to topic centroids.
- [ ] All models evaluated with accuracy, precision, recall, F1, confusion matrix on a held-out split
- [ ] Best model powers auto-tagging in ingestion; manual correction always available
- [ ] Target: at least 75% tagging accuracy (stretch 85%)
- [ ] MLP training curves (loss/accuracy per epoch) reported for CLO-3

**R12. Standing evaluation dataset (Brain)**
`evaluation/question_NN.json`, 50 files, each with: question text, expected chunk IDs, expected document, expected topic. Evaluation script computes recall@5, MRR, and per-topic breakdown on every run.
- [ ] Retrieval changes are measurable with one command

**R13. CLI (Engine)**
Interactive: query, mode switch, course switch, ingest trigger, graph view (text), JSON output mode (machine-readable, used by GUI and future JARVIS integration).

### P1: Nice-to-Have (build only after all P0 demo-ready; hard gate)

**R14. Weakness scoring (Engine)**
Per-topic average of quiz scores in a hash map; weakest-K via min-heap. Deliberately simple: averaging, not a recommendation algorithm.

**R15. Revision pack (both)**
For a registered assessment (priority queue by date): weakest topics, BFS-expanded related topics from the concept graph, linked slides, past questions. Reuses existing retrieval only.

**R16. Simple GUI (thin layer)**
Streamlit (or equivalent) shell over the Engine's JSON mode: search box with autocomplete, results list with source jump info, course selector, topic graph view, revision pack view, quiz entry form.
- [ ] Zero business logic in the GUI; it renders Engine/Brain outputs
- [ ] CLI remains fully functional without it

**R17. Easy installation for students (distribution)**
Target user: a classmate with a normal Windows laptop, no compilers, no Python knowledge. One downloaded installer or a single command sets up everything.
- [ ] Prebuilt Engine binary shipped per platform (Windows .exe first; Linux/macOS binaries best-effort since the author can build Windows and Linux, macOS deferred if no test machine)
- [ ] Brain packaged so students never touch pip manually: either a PyInstaller-bundled executable or a bootstrap script that creates a venv and installs pinned dependencies silently
- [ ] Embedding model and Tesseract downloaded/installed automatically on first run, with total download size stated up front (target under 500 MB)
- [ ] `install.bat` / `install.sh` plus a 5-step README with screenshots; a classmate must go from zip file to first successful search in under 10 minutes without help
- [ ] Ask Mode's Ollama dependency is optional and never blocks installation; the installer works fully offline-capable after first setup
- [ ] Uninstall is deleting one folder; no registry edits, no admin rights required
- Given a fresh Windows laptop, when a student runs the installer and ingests a sample folder, then their first search succeeds within 10 minutes with no manual dependency steps.

**R18. Ask Mode (Brain, bonus, last in build order)**
Retrieved chunks to a local LLM via Ollama; short answer with mandatory source citations. Stated in both reports as: "Ask Mode is a demonstration layer over the retrieval engine."
- [ ] No retrieval means no answer, never a hallucinated one

### P2: Future Considerations (design for, don't build)

- Live file watching (ingestion already idempotent)
- Handwriting OCR (ingestion already pluggable per file type)
- JARVIS tool integration (JSON mode already exists)
- Index sharing between classmates (index files self-contained)
- Mobile/web deployment

## 10. Interface Contract (frozen week 1; changes require editing this section first)

All files carry a header: `format_version, checksum (CRC32), created_at`.

1. **Chunk file (JSONL):** `chunk_id, course_id, doc_type (lecture|quiz|notes|past_paper|handout_image), source_file, page_or_slide, text, topic_tags[], ocr_confidence?`
2. **Embedding file (binary):** header adds `count, dimension, dtype (float32)`; row i corresponds to chunk line i.
3. **TF-IDF vocabulary file (JSON):** term to index mapping, for classifier reproducibility.
4. **Quiz metadata file (JSON):** `assessment_id, course_id, type, date, marks_obtained, marks_total, question_chunk_ids[], topic_scores{}`
5. **Topic model artifacts (Brain-internal but versioned):** trained model files plus a `topics.json` per course (topic list, centroid vectors, label provenance: auto|manual).
6. **Concept graph file (JSON):** nodes (topics), weighted edges, edge provenance (co-occurrence|manual).
7. **Query protocol:** Brain or GUI invokes Engine as subprocess; JSON on stdin `{mode: keyword|semantic|hybrid|graph, course, k, query_text, query_embedding?}`; JSON results on stdout.
8. **Registry file (JSON):** `course_id → {semester, index_paths, chunk_count, last_indexed, format_version}`

## 11. Success Metrics

**Leading**
- Author uses Madad in real study sessions 4+ days/week from week 9 (logged by the Engine).
- 5 classmates onboarded before finals; 3+ active during finals week.
- Median query latency under 100 ms on a 20k-chunk index (measured).
- recall@5 at least 0.8 (stretch 0.9) on the standing evaluation set.
- Topic classifier: at least 75% accuracy (stretch 85%), with full metric table.
- Indexed keyword search at least 50x faster than linear scan at the 50k tier (synthetic chunks permitted and disclosed).

**Lagging**
- Both projects graded A-range; benchmark and comparison plots cited by evaluators.
- Post-finals beta survey: 3 of 5 users would use it next semester.
- Project appears on resume as the systems + ML story bridging JARVIS/Raabta (AI products) and CMS (databases).

**Measurement:** Engine logs every query with latency and mode; Brain's evaluation script outputs all IR and ML metrics in one run; usage counter in Engine logs.

## 12. Open Questions

- **[Both instructors, blocking, week 1]** Approval for one system with two separated deliverables. If refused: Engine demos standalone with keyword+graph+AVL (no embeddings needed); Brain swaps the Engine for FAISS in its own demo. Zero rework by design.
- **[DSA instructor, blocking, week 1]** Confirm STL policy. Assumption: all index/graph/tree structures from scratch; STL permitted for strings and I/O only.
- **[AI instructor, non-blocking, week 3]** Confirm that trained classical ML + MLP satisfies CLO-3, or whether a deeper architecture is expected. MLP assumed sufficient given course scope.
- **[Self, week 2]** Embedding model choice (small local sentence-transformer) and dimension; affects KD-tree/LSH analysis. Decide by ingestion benchmark on one course.
- **[Self, week 4]** Chunking strategy: fixed 300 tokens vs. slide/heading boundaries. Resolve with the evaluation set.
- **[Self, week 6]** Topic label seed set: which 2 courses get hand-labeled first (likely DBS and OOP, richest material).

## 13. Timeline (12 weeks, alongside Stayza, coursework, internship apps)

Budget: roughly 60% of project hours to the Engine, 40% to the Brain (the Brain grew in v2 with the classifier work).

**Phase 1: Foundations (weeks 1 to 3)**
- W1: instructor approvals; freeze interface contract; collect one course's materials; label plan for topic dataset.
- W2: Brain ingestion v1 (PDF+PPTX parse, clean, chunk, embed, write versioned files).
- W3: Engine skeleton, file loaders with checksum validation, CLI shell; DOCX and OCR ingestion added to Brain.

**Phase 2: Core engine (weeks 4 to 7)**
- W4: custom linked lists, hash table (separate chaining), inverted index; linear-scan baseline.
- W5: BM25 + top-K heap; keyword search end to end. Begin hand-labeling topic dataset (parallel, low-focus task).
- W6: KD-tree; start KD-tree vs. LSH study; BST baseline for AVL module.
- W7: hybrid fusion + trie autocomplete + AVL module. **Milestone: v1 search demoable.**

**Phase 3: Graph, persistence, assessments (weeks 8 to 9)**
- W8: serialization with version+checksum, sub-second load, registry; concept graph build (co-occurrence edges), BFS/DFS.
- W9: Dijkstra learning paths; quiz ingestion with metadata; LSH complete. **Milestone: all Engine P0 complete. Hard gate.**

**Phase 4: AI centerpiece (weeks 8 to 11, Brain track in parallel)**
- W8 to 9: standing evaluation dataset (50 questions); TF-IDF pipeline; train LogReg, SVM, RF.
- W10: train MLP with curves; full metric suite (precision, recall, F1, confusion matrices); pick production tagger; retrieval evaluation (recall@5, MRR) and Engine benchmark plots (1k/10k/50k with synthetic tier).
- W11: weakness scoring + revision pack (P1); GUI thin shell; installer build (PyInstaller bundle + prebuilt Engine exe + first-run downloader); classmate beta onboarding using the installer itself as its first real test.

**Phase 5: Polish and reports (week 12)**
- Ask Mode (bonus, only if everything else is done); feature freeze; two reports; two rehearsed demos. Deliberately light for exam season.

**Scope rule:** any addition after week 1 removes something of equal size or goes to the P2 parking lot in writing.

## 14. Risks and Mitigations

1. **Shared-project approval refused →** halves designed to demo independently from day one; documented fallback per half. Zero rework.
2. **v2 scope is heavier than v1 (graph, AVL, classifiers, OCR, GUI added) →** mitigated three ways: GUI and Ask Mode are thin P1 layers with zero business logic; OCR is a library call inside existing ingestion; the week 9 Engine gate and week 10 Brain gate are non-negotiable. If behind at W9: LSH comparison shrinks to a smaller study; if behind at W10: RF is dropped (LogReg, SVM, MLP suffice for CLOs).
3. **Topic labeling is tedious and gets skipped →** started week 5 as a background task, 15 minutes daily; 300 labels is 2 focused hours total if batched.
4. **Curse of dimensionality makes KD-tree look "broken" →** reframed as the point: the report proves where it degrades and where LSH wins. Weakness becomes the analysis chapter.
5. **50k real chunks unavailable →** synthetic chunks explicitly permitted for the top benchmark tier and disclosed in the report.
6. **OCR garbage text pollutes the index →** confidence threshold; low-confidence chunks flagged and excluded from ranking by default.
7. **GUI eats engine time →** GUI has a one-week budget, renders JSON only, and is cut first if the schedule slips. CLI is the graded interface.
8. **Founder-brain scope creep →** every new idea goes to the P2 parking lot in writing; the scope rule in Section 13 is enforced.
9. **Interface drift →** contract frozen week 1; versioned headers; weekly integration test from week 3.
10. **Time collision with Stayza and finals →** week 12 kept near-empty; both hard gates protect the graded cores over the optional layers.
11. **Packaging pain (PyInstaller + Tesseract + model downloads is fiddly) →** installer is Windows-first only, budgeted 3 to 4 days in W11, and is NOT graded material in either course. If it slips, beta testers get a documented manual setup guide instead, and the installer ships after finals. Distribution never competes with the Engine or classifier work.
