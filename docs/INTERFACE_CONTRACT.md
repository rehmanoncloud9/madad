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

## Appendix A — Concrete Encodings (v1)

Byte-level encodings both halves implement. This appendix resolves ambiguity in the formats above; it does not change them. Every file type starts at `format_version: 1`.

### A.1 JSON-family files (chunk JSONL, TF-IDF vocabulary, quiz metadata, topics.json, concept graph, registry)

- **Line 1 (header):** one compact JSON object terminated by `\n` (LF, no CR):
  `{"format_version": <int>, "checksum": <uint32>, "created_at": "<ISO 8601 UTC>"}`
- **Payload:** every byte after the header line's `\n`, encoded UTF-8.
  - JSONL files (chunks): one JSON object per LF-terminated line.
  - Single-document JSON files (registry, vocab, quiz, topics, graph): one JSON document (pretty-printing allowed — the checksum covers the bytes as written).
- **Checksum:** CRC32 (IEEE 802.3, polynomial `0xEDB88320`, i.e. `zlib.crc32`) of the exact payload bytes, as an unsigned 32-bit decimal integer.

### A.2 Embedding file (binary)

Little-endian throughout, fields in this exact order:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic, ASCII `MDEB` |
| 4 | 4 | `format_version`, uint32 |
| 8 | 4 | `checksum`, uint32 — CRC32 (as A.1) of the payload bytes |
| 12 | 24 | `created_at`, ASCII ISO 8601 UTC, NUL-padded |
| 36 | 4 | `count`, uint32 |
| 40 | 4 | `dimension`, uint32 |
| 44 | 8 | `dtype`, ASCII NUL-padded; v1 is always `float32` |
| 52 | `count × dimension × 4` | payload: row-major float32 values |

### A.3 Chunk IDs

`chunk_id` is written by the Brain and **opaque to the Engine** (a unique string key). The Brain generates deterministic IDs from `(course_id, source_file, page_or_slide, sequence, text)` so unchanged content keeps its ID across re-ingestions — this keeps the standing evaluation dataset's expected-chunk references stable.

### A.4 Optional query-protocol fields (v1, additive per §7)

| Field | Applies to | Meaning |
|---|---|---|
| `ann` | `semantic`, `hybrid` | Vector structure: `"kdtree"` (default, exact) or `"lsh"` (approximate) |
| `fusion` | `hybrid` | `{"keyword": <w>, "semantic": <w>}` fusion weights (default 0.5/0.5) |
| `include_flagged` | all search modes | `true` ranks low-confidence OCR chunks too (default `false`) |
| `doc_type` | `keyword`, `semantic`, `hybrid` | Restrict results to one doc type (`lecture` \| `quiz` \| `notes` \| `past_paper` \| `handout_image`) |

Additive mode (v1): `mode: "autocomplete"` — `query_text` is a prefix (3+
characters); the response's `suggestions` array holds up to `k` vocabulary
terms. Additive response field (v1): zero-result keyword/hybrid searches may
include `suggestions` (nearby vocabulary terms for the unmatched query terms).

Additive modes for weakness tracking (v1, P1): `mode: "weakness"` returns
per-topic score averages and the weakest topics (`k` limits them);
`mode: "revision"` returns a revision pack: weakest topics, BFS-related
topics, linked lecture chunks, and past questions — composed entirely from
existing retrieval.

Graph mode (v1): optional `from` and `to` fields select the operation —
neither → graph summary (topics with neighbors); `from` only → BFS expansion
of related topics (depth-limited by `k`); both → Dijkstra learning path.
Path cost of an edge is `1 / weight` (strongly related topics are "closer").

### A.5 Concept graph file payload (v1)

Header line per A.1, then one JSON document:

```json
{"nodes": ["normalization", "keys"],
 "edges": [{"a": "keys", "b": "normalization", "weight": 2.0, "provenance": "manual"}]}
```

Edges are **undirected** in v1; `provenance` is `co-occurrence | manual`. The
Engine also derives co-occurrence edges directly from chunk `topic_tags`
(weight = number of chunks where both topics appear) and merges this file's
edges on top — the file is where manual prerequisite knowledge lives.

Unknown optional fields are ignored by older Engines (forward-tolerant readers).

### A.6 Quiz metadata file payload (v1)

Header line per A.1, then one JSON document collecting the course's
assessments (idempotent per `assessment_id` — re-adding replaces):

```json
{"assessments": [{"assessment_id": "DEMO:quiz_02_keys.txt", "course_id": "DEMO",
  "type": "quiz", "date": "2026-07-01", "marks_obtained": 7.5, "marks_total": 10,
  "source_file": "quiz_02_keys.txt", "question_chunk_ids": ["…"], "topic_scores": {}}]}
```

`question_chunk_ids` reference chunks in the chunk file (`doc_type: quiz` or
`past_paper`), which stay searchable like any other chunk. `topic_scores` is
filled once the classifier tags questions (weakness tracking, P1).

**Upcoming assessments** (v1, additive): a registered-but-not-yet-taken
assessment carries `"marks_obtained": null` (and may have empty
`question_chunk_ids`); an optional `title` names it. The Engine's assessment
priority queue orders these by date; recording real marks later replaces the
entry (same `assessment_id`).

### A.7 Registry payload shape

```json
{"courses": {"<course_id>": {"semester": "...", "index_paths": {"chunks": "...", "embeddings": "...", "tfidf_vocab": "..."},
             "chunk_count": 0, "last_indexed": "<ISO 8601>", "format_version": 1}}}
```

`index_paths` are relative to the registry file's directory. Data layout: `data/registry.json`, `data/courses/<course_id>/…` — one self-contained directory per course.

## Versioning Expectations

- Each file type versions independently; bump on any field addition, removal, or semantic change.
- Readers **must** accept files with unknown *additional* JSON fields (forward-tolerant) but **must** refuse a `format_version` newer than they understand, with a clear error.
- Old-version files: either migrate explicitly or fail with a message telling the user to re-ingest. Never guess.
- Index files are self-contained per course (enables future index sharing between classmates without redesign).
- A weekly integration test (the evaluation suite driving the real Engine through the query protocol) is the drift alarm from week 3 onward.
