# CLAUDE.md — Madad Project Guide

Guide for AI coding agents. Source of truth for scope: [Madad_PRD_v2.md](Madad_PRD_v2.md). Deeper docs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md), [docs/INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md), [docs/ENGINEERING_RULES.md](docs/ENGINEERING_RULES.md), [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md), [docs/TASKS.md](docs/TASKS.md).

## What Madad Is

An **offline, local-first semantic study search engine** for university course materials (PDF/PPTX/DOCX/images via OCR): keyword (BM25), semantic (KD-tree/LSH), and hybrid search, plus topic classification, quiz-based weakness tracking, and revision packs. Single user, single machine, no cloud.

It is also **two university deliverables**: the C++ **Engine** is a Data Structures course project; the Python **Brain** is an AI course project. The graded artifacts are the from-scratch data structures and the trained classifiers — this shapes almost every engineering decision. The retrieval system is the innovation; the LLM "Ask Mode" is a bonus demo layer, never the point.

## Core Architecture

- **Brain (Python, `brain/`):** parsing, OCR, cleaning, chunking, TF-IDF + embeddings, trained topic classifiers (LogReg/SVM/RF/MLP vs. embedding-centroid baseline), from-scratch evaluation suite, optional Ask Mode.
- **Engine (C++, `engine/`):** all index structures from scratch (hash table with separate chaining, inverted index, trie, heaps, AVL, KD-tree, LSH, concept graph with BFS/DFS/Dijkstra), BM25 + hybrid ranking, binary serialization with version + checksum, CLI with JSON mode.
- **They communicate only through the interface contract** (versioned files + a JSON-over-stdin/stdout subprocess protocol). The Brain never searches; the Engine never parses, embeds, or trains.
- GUI and Ask Mode are thin presentation layers with zero business logic.

## Important Constraints

1. **The interface contract is frozen.** To change any interchange format or the query protocol, edit `docs/INTERFACE_CONTRACT.md` first and bump the format version. Every interface file carries `format_version`, CRC32 checksum, `created_at`.
2. **From-scratch means from scratch.** Never substitute STL containers/algorithms or third-party libraries for the Engine's graded structures, nor metric libraries for the Brain's evaluation suite. Libraries are fine for parsing, OCR, embeddings, scikit-learn training, and thin layers. Check the PRD's component ownership table when unsure.
3. **Each half must demo standalone** — never introduce a dependency that breaks that.
4. **Performance budgets:** keyword <50 ms and semantic <100 ms at 10k chunks; autocomplete <10 ms; index load <1 s at 20–50k chunks.
5. **Fail loud:** corrupt/mismatched files → clear error, never a crash; unparseable files reported by name; low-confidence OCR flagged and excluded from ranking by default.
6. **Priority gates:** P1 (weakness scoring, revision packs, GUI, installer, Ask Mode) starts only when all P0 is demo-ready. Ask Mode is strictly last and must never answer without retrieved sources.

## Development Philosophy

- Simplicity first; optimize only against the stated budgets, with benchmarks as proof. The linear-scan baseline is permanent — it's the comparison story.
- Everything measurable with one command: retrieval changes run against the standing 50-question evaluation set; performance claims run through the benchmark suite.
- Ingestion and index builds are idempotent; re-running is always safe.
- Benchmarks and comparison studies (indexed vs. linear, AVL vs. trie vs. hash, KD-tree vs. LSH, hybrid vs. single-mode) are report deliverables — keep them runnable and report-ready. KD-tree degrading at high dimension is the analysis, not a bug.
- Where the PRD leaves a decision open (chunking strategy, embedding model, fusion method, MLP framework), make a reasonable choice, keep it swappable, and record it — don't over-design.

## What to Avoid

- Business logic in the GUI or Ask Mode.
- Cross-half imports, shared source code, or undocumented data flowing between Brain and Engine.
- Scope creep: no handwriting OCR, mobile, cloud/sync, file watching, or LLM fine-tuning (v1 non-goals). New ideas go to the P2 parking lot in writing.
- Silent failure of any kind — swallowed parse errors, skipped files, partial loads.
- Hard-coding the embedding dimension anywhere (it's data, read from file headers).
- Spending Engine/classifier time on the installer or GUI — both are explicitly not graded and are cut first.

## Approaching New Features

1. Check the PRD: is it P0, P1, or P2? P2 means design-for but don't build.
2. Decide which half owns it using the hard rule (search/structures → Engine; parsing/ML/evaluation → Brain; rendering → thin layer).
3. If it needs new data across the boundary, update the interface contract first.
4. Prefer reusing existing retrieval/structures (the revision pack is the model: it composes existing pieces, adds no machinery).
5. Verify against the evaluation set and performance budgets before calling it done.
