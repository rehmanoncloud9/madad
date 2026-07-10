# Madad — Engineering Rules

Guiding principles for anyone (human or AI agent) writing code in this repository. These are conventions, not laws — but deviating from the **hard boundaries** section requires updating the docs first.

## Hard Boundaries

1. **The Brain never searches. The Engine never parses, embeds, or trains.** No exceptions, no "just this once" shortcuts.
2. **The halves communicate only through the [interface contract](INTERFACE_CONTRACT.md).** No shared code, no direct linking, no reaching into each other's internals or private files.
3. **Each half must demo standalone.** Don't build anything that makes the Engine require the Brain to show keyword search, graph, and AVL features — or the Brain require this specific Engine (a vector-store swap must remain possible).
4. **The interface contract is frozen.** Changing it means editing `INTERFACE_CONTRACT.md` first, bumping `format_version`, and handling old files gracefully.
5. **Thin layers stay thin.** GUI and Ask Mode contain zero business logic. If a feature needs logic, it belongs in the Engine or Brain, exposed via JSON.

## From-Scratch Requirements

These exist because they're the graded artifact. Using a library here defeats the project's purpose even if the code works.

**Engine (C++) — from scratch, always:** hash table (separate chaining with custom linked lists), inverted index, BM25, trie, binary heaps, priority queue, KD-tree, LSH, BST/AVL tree, concept graph with BFS/DFS/Dijkstra, result-ranking sorts (at least two algorithms), binary serialization with version + checksum. Working assumption (pending instructor confirmation): STL is permitted for strings and I/O only — not for containers or algorithms that replace graded structures.

**Brain (Python) — from scratch:** chunking and text-cleaning pipeline; the entire evaluation suite (recall@K, MRR, precision, recall, F1, confusion matrix — no metric libraries).

**Libraries are correct for:** document parsing (pypdf, python-pptx, python-docx), OCR (Tesseract), embeddings (pretrained sentence-transformers), classical classifier training (scikit-learn), the Ask Mode LLM (Ollama), and the GUI shell. Model *training and evaluation* is our work; model *machinery* may be library.

When in doubt: if it maps to a CS250 syllabus row or a CS272 CLO, build it; if it's plumbing around the graded core, use the boring library.

## Coding Principles

- **Simplicity first, optimization second.** Write the clear version, benchmark it, then optimize only what the measured targets demand. The linear-scan baseline exists precisely to make speedups measurable — premature optimization steals time from graded work.
- **Optimize only against a stated budget.** The budgets that matter: keyword query <50 ms @10k chunks, semantic <100 ms @10k, autocomplete <10 ms, index load <1 s @20–50k chunks, median query <100 ms @20k. If code meets its budget, it's fast enough.
- **Fail loud, degrade gracefully.** Corrupt files, version mismatches, and unparseable documents produce clear, named errors — never crashes, never silent skips. Low-confidence OCR is flagged, not discarded and not trusted.
- **Everything measurable, one command.** Any retrieval change must be checkable by running the evaluation suite; any performance claim must be reproducible by the benchmark suite. Don't hand-tune against vibes.
- **Idempotent by design.** Re-running ingestion, re-building an index, or re-running evaluation must be safe and produce the same state.
- **Design for the P2 list, build for P0.** Pluggable parsers, idempotent ingestion, self-contained index files, and the JSON protocol already leave doors open (file watching, handwriting OCR, JARVIS, index sharing). Leave the doors open; do not walk through them.

## Scope Discipline

- P1 work starts only after **all P0 is demo-ready** (hard gate). Ask Mode is strictly last.
- Any new idea goes to the P2 parking lot in writing; any post-week-1 addition removes something of equal size.
- Documented cut order when behind: GUI first, then LSH study shrinks, then Random Forest is dropped. The Engine core and classifier work are never cut.

## General Conventions

- **Comments** explain constraints and non-obvious invariants (e.g., "row i must align with chunk line i"), not what the next line does.
- **Naming** follows the contract's vocabulary: chunk, course, doc type, topic, assessment. Don't invent synonyms for contract terms.
- **Benchmarks and comparison studies are deliverables**, not test scaffolding — keep them runnable, versioned, and producing report-ready numbers/plots (measured vs. theoretical complexity where relevant).
- **Logging:** the Engine logs every query with latency and mode (success-metric requirement). In JSON mode, stdout carries only JSON; logs go elsewhere.
- **Weekly integration test** (evaluation suite → real Engine subprocess) runs from week 3; a red run blocks contract-adjacent changes.
- Language tooling (formatters, build system, test framework) is an implementation choice — pick something standard, pin it, and stay consistent within each half.
