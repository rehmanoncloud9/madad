# Madad — Interface Contract

**This document is the integration contract between the Brain (Python) and the Engine (C++). It is frozen. Any change requires editing this document first, bumping the relevant `format_version`, and keeping a migration or clear-error path for old files.**

The Brain never searches. The Engine never parses, embeds, or trains. Everything they exchange is defined here — files on disk plus one subprocess protocol. If a piece of data isn't in this contract, the other half must not depend on it.

## Universal File Header

Every interface file carries:

```
format_version   (integer, per file type)
checksum         (CRC32 of the payload)
created_at       (ISO 8601 timestamp)
```

For JSON/JSONL files these are header fields; for binary files they open the file. **On any checksum or version mismatch, the reader fails with a clear error identifying the file and the expected vs. found values — never a crash, never a silent partial load.**

## 1. Chunk File (JSONL)

One chunk per line. Fields:

| Field | Notes |
|---|---|
| `chunk_id` | Unique within the course; stable across a single ingestion |
| `course_id` | Matches the registry |
| `doc_type` | One of `lecture \| quiz \| notes \| past_paper \| handout_image` |
| `source_file` | Original file path/name for jump-to-source |
| `page_or_slide` | Provenance within the source file |
| `text` | Cleaned chunk text |
| `topic_tags[]` | Topic labels (may be empty before classification) |
| `ocr_confidence` | Optional; present for OCR-derived chunks. Low-confidence chunks are flagged and excluded from ranking by default |

## 2. Embedding File (Binary)

Header adds: `count`, `dimension`, `dtype` (float32). Payload: `count × dimension` float32 values.

**Invariant: row `i` corresponds to chunk line `i` in the matching chunk file.** Readers must verify `count` equals the chunk file's line count and treat mismatch as corruption. The dimension is data, not a constant — nothing on either side hard-codes it.

## 3. TF-IDF Vocabulary File (JSON)

Term → index mapping. Exists so classifier features are reproducible across runs and reports. Brain-written; the Engine does not consume it.

## 4. Quiz Metadata File (JSON)

```
assessment_id, course_id, type, date,
marks_obtained, marks_total,
question_chunk_ids[], topic_scores{}
```

Question chunks referenced here live in the chunk file (`doc_type: quiz` or `past_paper`) and are searchable like any other chunk.

## 5. Topic Model Artifacts (Brain-internal but versioned)

Trained model files plus a per-course `topics.json`: topic list, centroid vectors, and **label provenance (`auto | manual`)** — manual corrections must survive re-tagging. The Engine consumes `topics.json` only as the source of topic names for graph and weakness features; model files are Brain-private.

## 6. Concept Graph File (JSON)

Nodes: topics. Edges: weighted, with provenance `co-occurrence | manual`. Consumed by the Engine's graph module for BFS/DFS/Dijkstra and revision-pack expansion.

## 7. Query Protocol (subprocess)

The Brain, GUI, or evaluation suite invokes the Engine as a subprocess:

- **stdin:** one JSON request: `{mode: keyword|semantic|hybrid|graph, course, k, query_text, query_embedding?}`
- **stdout:** JSON results.

Rules:

- `query_embedding` is required for `semantic` and `hybrid` modes — the Engine never embeds text. Its dimension must match the loaded index.
- `course` scopes the search; a global scope spans all registered courses.
- Results include at minimum: chunk ID, source file, page/slide, snippet, and score, so any caller can render jump-to-source without reading chunk files itself.
- Errors are returned as JSON with a machine-readable error field — the Engine process must not emit non-JSON noise on stdout while in JSON mode (logs go to stderr or a log file).
- This protocol is the only runtime coupling between the halves, and the same surface the GUI and any future integration (e.g., JARVIS) uses. Extend it by adding optional fields, never by repurposing existing ones.

## 8. Registry File (JSON)

```
course_id → { semester, index_paths, chunk_count, last_indexed, format_version }
```

Single source of truth for which courses exist and where their index files live. The Brain writes it during ingestion; the Engine reads it to load courses. Re-ingesting a course replaces its entry and files cleanly (idempotent ingestion).

## Versioning Expectations

- Each file type versions independently; bump on any field addition, removal, or semantic change.
- Readers **must** accept files with unknown *additional* JSON fields (forward-tolerant) but **must** refuse a `format_version` newer than they understand, with a clear error.
- Old-version files: either migrate explicitly or fail with a message telling the user to re-ingest. Never guess.
- Index files are self-contained per course (enables future index sharing between classmates without redesign).
- A weekly integration test (the evaluation suite driving the real Engine through the query protocol) is the drift alarm from week 3 onward.
