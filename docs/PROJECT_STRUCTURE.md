# Madad — Project Structure

Repository layout by responsibility. Exact file names inside each area are implementation decisions unless the [interface contract](INTERFACE_CONTRACT.md) or PRD names them (e.g., `evaluation/question_NN.json`, `topics.json`, `install.bat`/`install.sh`).

```
madad/
├── CLAUDE.md              # AI-agent project guide
├── Madad_PRD_v2.md        # Source of truth for scope
├── docs/                  # This documentation set + reports material
├── brain/                 # Madad Brain (Python, CS272)
├── engine/                # Madad Engine (C++, CS250)
├── evaluation/            # Standing evaluation dataset (question_01..50.json)
├── data/                  # Local, per-user: interface files, indexes, registry (gitignored)
├── gui/                   # Thin GUI shell (P1)
└── installer/             # Distribution scripts and packaging (P1, not graded)
```

## `brain/` — Python, CS272 deliverable

Everything that parses, extracts features, trains, and evaluates. Expected areas of responsibility (organize into packages as the code demands, not preemptively):

- **Ingestion** — parsing per file type (PDF/PPTX/DOCX/image+OCR), cleaning, chunking, interface-file writing, per-file status reporting.
- **Features** — TF-IDF pipeline and vocabulary persistence; embedding generation.
- **Classification** — labeled dataset management, training for LogReg/SVM/RF/MLP, the embedding-centroid baseline, model artifacts, `topics.json` production.
- **Evaluation** — from-scratch IR and ML metrics; the one-command run that drives the Engine through the query protocol.
- **Ask Mode** — optional, last; isolated so its absence (or Ollama's absence) affects nothing else.

The Brain has no C++ dependencies; it talks to the Engine only as a subprocess.

## `engine/` — C++, CS250 deliverable

All from-scratch data structures, ranking, persistence, and the CLI. Natural groupings:

- **Core structures** — linked lists, hash table, heaps, priority queue, BST/AVL, trie, KD-tree, LSH, graph. Each structure should be independently testable and benchmarkable (they're graded individually).
- **Retrieval** — inverted index, BM25, vector search, hybrid fusion, tokenization.
- **Graph module** — concept graph build/load, BFS, DFS, Dijkstra.
- **Persistence** — binary serialization, version + checksum handling, registry reading.
- **CLI** — interactive shell and JSON stdin/stdout mode, query logging.
- **Benchmarks** — linear-scan baseline, 1k/10k/50k tiers, synthetic-chunk generation, AVL/trie/hash and KD-tree/LSH comparison studies. Report-ready output.

The Engine has no Python dependencies and never reads Brain-private files (model artifacts).

## `evaluation/`

The standing dataset: 50 question files (`question_NN.json`) with question text, expected chunk IDs, expected document, expected topic. Versioned in git — it is the measuring stick for every retrieval change and the weekly integration test input.

## `data/` (gitignored)

Per-user, generated content: chunk files, embedding files, serialized indexes, registry, quiz metadata, trained model artifacts. Layout within it follows the registry; index files stay self-contained per course. Deleting this folder is a full reset (and, by design, most of "uninstall").

## `gui/` and `installer/`

Both are thin and expendable:

- `gui/` renders the Engine's JSON output only; no business logic; the project must work fully without it.
- `installer/` holds packaging scripts (prebuilt Engine binary handling, Brain bundling, first-run model/Tesseract download, `install.bat`/`install.sh`, setup README). Not graded material; ships after finals if it slips.

## Conventions

- The two halves never share source code. Anything both need is defined in the interface contract, not in a shared library.
- Keep report-feeding outputs (benchmark tables, plots, metric runs) generated into a predictable place under `docs/` or a `reports/` area so they're easy to cite in both course reports.
- Add structure when a directory gets crowded, not before.
