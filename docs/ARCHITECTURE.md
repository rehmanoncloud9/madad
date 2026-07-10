# Madad — Architecture Overview

Madad is an **offline, local-first semantic study search engine**. A student points it at folders of course material (PDF, PPTX, DOCX, images); it ingests, indexes, and answers keyword, semantic, and hybrid queries in milliseconds — plus topic tagging, weakness tracking, and revision packs built on the same retrieval core.

The headline is the **search and retrieval system**, not the AI assistant. The optional LLM Ask Mode is a demonstration layer over retrieval, never the contribution.

## The Two Halves

The system is deliberately split into two independently gradeable deliverables joined by a **frozen, versioned file interface** (see [INTERFACE_CONTRACT.md](INTERFACE_CONTRACT.md)).

| | Madad Brain | Madad Engine |
|---|---|---|
| Language | Python | C++ |
| Course | CS272 (AI) | CS250 (DSA) |
| Owns | Parsing, OCR, cleaning, chunking, feature extraction (TF-IDF, embeddings), trained topic classifiers, evaluation suite, Ask Mode | All index structures (from scratch), BM25 and hybrid ranking, autocomplete, concept graph, serialization, CLI |

**The hard rule:** the Brain never searches; the Engine never parses, embeds, or trains. All communication goes through interface files on disk and the JSON query protocol. Neither half imports, links, or reaches into the other.

This separation exists for a reason beyond cleanliness: if instructors refuse a shared project, each half must demo standalone (Engine with keyword+graph+AVL, Brain with a drop-in vector store). Nothing may be built that breaks that fallback.

## Data Flow

1. **Ingestion (Brain):** documents → parse/OCR → clean → chunk → TF-IDF + embeddings → topic tags (trained classifier) → versioned interface files written to disk, registry updated.
2. **Index build (Engine):** reads chunk/embedding files, validates version + checksum, builds in-memory structures (inverted index, KD-tree/LSH, trie, AVL, concept graph), serializes to custom binary format.
3. **Query (Engine):** query arrives via CLI or JSON-on-stdin → keyword (BM25), semantic (KD-tree/LSH), or hybrid fusion → top-K via heap → JSON results with source file, page/slide, snippet, score.
4. **Presentation (thin layers):** GUI and Ask Mode consume the Engine's JSON output. Zero business logic lives in them.
5. **Evaluation (Brain):** standing 50-question dataset measures recall@5, MRR, and classifier metrics on every retrieval change — one command.

```mermaid
flowchart LR
    subgraph Brain["Madad Brain (Python)"]
        ING[Ingestion:<br/>parse, OCR, clean, chunk]
        FEAT[Features:<br/>TF-IDF, embeddings]
        CLF[Topic classifiers<br/>trained models]
        EVAL[Evaluation suite]
        ASK[Ask Mode<br/>optional, Ollama]
    end

    subgraph Contract["Interface Contract (files + JSON protocol)"]
        FILES[(Chunks · Embeddings ·<br/>Registry · Quiz metadata ·<br/>Topics · Concept graph)]
    end

    subgraph Engine["Madad Engine (C++)"]
        IDX[Index structures:<br/>hash table, inverted index,<br/>trie, AVL, KD-tree, LSH, heaps]
        RANK[BM25 + hybrid ranking]
        GRAPH[Concept graph:<br/>BFS, DFS, Dijkstra]
        SER[Binary serialization<br/>version + checksum]
        CLI[CLI + JSON mode]
    end

    DOCS[Course files:<br/>PDF, PPTX, DOCX, images] --> ING --> FEAT --> FILES
    CLF --> FILES
    FILES --> IDX
    IDX --> RANK --> CLI
    GRAPH --> CLI
    SER <--> IDX
    CLI -->|JSON results| GUI[GUI thin shell]
    CLI -->|JSON results| ASK
    EVAL -->|queries via protocol| CLI
```

## Major Modules

**Brain:** ingestion pipeline · feature extraction · topic classification (LogReg, SVM, RF, MLP vs. embedding-centroid baseline) · evaluation suite · Ask Mode (P1, last).

**Engine:** inverted index on from-scratch hash table (separate chaining, custom linked lists) · BM25 scoring · KD-tree and LSH vector search · hybrid fusion + top-K heaps · trie autocomplete · AVL vocabulary module (comparison study) · concept graph with BFS/DFS/Dijkstra · binary serialization with version + checksum · CLI with JSON mode.

**Thin layers:** Streamlit-class GUI and Ask Mode — presentation only, cut first if schedule slips.

## Design Principles

1. **Contract first.** The interface contract is frozen; changes require editing the contract document before any code.
2. **Halves demo alone.** Every design decision preserves the standalone-demo fallback for each course.
3. **From scratch where it's graded.** All Engine data structures and algorithms are handwritten (STL for strings and I/O only, pending instructor confirmation). The Brain uses libraries for parsing/OCR/embeddings but hand-builds chunking, evaluation, and owns model training.
4. **Everything measurable.** The standing evaluation set and Engine benchmark suite make every retrieval or performance change checkable with one command.
5. **Fail loud, never crash.** Corrupt or version-mismatched files produce clear errors; unparseable documents are reported by name; low-confidence OCR is flagged, not silently indexed.
6. **Thin edges.** GUI and Ask Mode render outputs; they contain no logic worth grading and no logic that would be missed if deleted.
7. **Offline, single-user, one folder.** No cloud, no accounts, no background services. Uninstall is deleting a folder.
