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

A registry entry may carry an optional **`signature`** (DESIGN_V2 F1): a compact fingerprint used by course detection to place new files against known courses. Brain-written and Brain-private — the Engine ignores it (forward-tolerant readers). Details in A.7.

## 9. Course Package (`.madad`) — Portable Interchange (DESIGN_V2 F3)

A `.madad` file is a **ZIP container** that carries one course's derived index between machines, so the expensive work (parsing, OCR, embedding, labeling) is done once. It is a Brain-side interchange format — the Engine never reads `.madad` files; import unpacks into the normal per-course layout (§8) and the Engine loads it as any other course.

**Contents** (only interface files already defined above travel; the cache and personal data never do):

| Entry | Source | Required |
|---|---|---|
| `manifest.json` | package metadata (below) | yes |
| `chunks.jsonl` | format #1 | yes |
| `embeddings.bin` | format #2 | yes |
| `tfidf_vocab.json` | format #3 | if present |
| `topics.json` | format #5 (topic list + centroids + label provenance) | if present |
| `concept_graph.json` | format #6 (manual edges) | if present |

**Never packaged:** `quizzes.json` (personal marks/attempts), `engine_index.bin` (a rebuildable cache), and anything under the personal store (`data/personal/…`). This is the privacy split by construction — course data is portable, personal data is not. Trained classifier *model files* are also excluded (pickles are an arbitrary-code-execution risk on import of an untrusted package); `topics.json` centroids carry enough for centroid-based classification, and a portable model format (ONNX) is a future addition.

**Versioning & compatibility.** The manifest carries `package_format_version` and `min_reader_version`; a reader refuses a package whose `min_reader_version` exceeds its own (clear error, per the universal rule). The `embedding_model` block records the model name and **dimension** — the compatibility gate, since the packaged embeddings, index, and centroids are all in that model's space. Import as a **new** course uses the packaged embeddings as-is; re-embedding or keyword-only fallback only arise when merging into an existing course in a different embedding space (a future concern — v1 import is create-or-replace).

**Copyright.** `chunks.jsonl` holds extracted text (arguably derivative of the source material); raw source files are **not** packaged by default. The manifest carries a `license` field, and sharing beyond one's own machines is the exporter's responsibility. This is documented, not enforced.

Byte-level layout in A.8.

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

Additive field for hybrid re-ranking (v1, DESIGN_V2 F7): `rerank` — an
optional object, valid only with `mode: "hybrid"` (any other mode →
`bad_request`). When present it replaces `fusion` (which is ignored): the
candidate pool is the union of the keyword and semantic lists, and each
candidate is scored `Σ weight_f × feature_f` over these features, all in
[0, 1]:

| Feature | Definition |
|---|---|
| `bm25` | Min-max normalized BM25 within the candidate pool; 0 if absent from the keyword list |
| `semantic` | Min-max normalized cosine within the candidate pool; 0 if absent from the semantic list |
| `topic_match` | `\|topic_tags ∩ query_topics\| / \|query_topics\|`; 0 when `query_topics` is empty |
| `type_prior` | Fixed table: lecture 1.0, notes 0.8, past_paper 0.6, quiz 0.5, handout_image 0.4 |
| `ocr_conf` | 1.0 for non-OCR chunks; `ocr_confidence / 100` clamped to [0, 1] otherwise |
| `weakness` | `1 − topic average` from quiz-derived topic scores, max over the chunk's tags; 0 with no quiz data. Only computed when its weight is nonzero (opt-in "study mode") |
| `quality_prior` | Beta-smoothed helpfulness of the chunk from user feedback (DESIGN_V2 F13), supplied per query in `quality_priors`; `0.5` (neutral) for any chunk with no feedback. Personal and opt-in like `weakness` — only computed when its weight is nonzero |

The `rerank` object's fields, all optional:

```json
{"weights": {"bm25": 0.4, "semantic": 0.4, "topic_match": 0.1,
             "type_prior": 0.05, "ocr_conf": 0.05, "weakness": 0.0,
             "quality_prior": 0.0},
 "query_topics": ["normalization"],
 "quality_priors": {"DBS-lec1-0007": 0.83, "DBS-lab2-0002": 0.21},
 "explain_features": false}
```

Omitted weights take the defaults shown. `query_topics` carries the
Brain-side query topic prediction — the Engine never classifies.
`quality_priors` maps `chunk_id` → helpfulness in `[0, 1]` (the Brain's
Beta-smoothed feedback aggregate); it is **personal** data passed per query,
never written to any interface file or `.madad` package, and a chunk absent
from the map scores the neutral `0.5`. `quality_prior` is set by feedback,
not fit against the evaluation set (which carries no feedback), so — like
`weakness` — the Brain pins its weight rather than tuning it.
`explain_features: true` adds a `features` object (the per-feature values
above) to every result, so weight fitting can re-score candidates offline
without re-querying. Weight values are the caller's business (the Brain fits
them against the evaluation set and stores them Brain-side); the Engine only
evaluates the linear model.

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

**Graph mode `op` field (v2, DESIGN_V2 F5/F6, additive).** An optional `op`
string selects a different operation, overriding the `from`/`to` dispatch
above (this documents `order`/`mst`/`prereqs`, shipped with F5 part 1 but
missed in this contract at the time — retroactively documented here):

| `op` | Needs | Returns | Notes |
|---|---|---|---|
| `order` | — | `{had_cycle, order[], dropped[]}` | Topological order (Kahn's) over the directed prerequisite graph (A.5); `dropped` lists `"from -> to"` edges removed to break a cycle, lowest-confidence first |
| `mst` | — | `{backbone: [{a, b, weight}]}` | Maximum spanning tree/forest of the undirected relatedness graph (Kruskal) — the course-map backbone |
| `prereqs` | `from` | `{topic, prerequisites[]}` | Directed prerequisites of `from` (edges pointing into it) |
| `importance` | — | `{importance: [{topic, score}]}` | Weighted PageRank over the undirected relatedness graph, descending by score, scores sum to ~1.0 |
| `neighbors` | `from` | `{topic, neighbors: [{topic, weight, provenance}]}` | Full weighted adjacency of one topic — the edge weights BFS depth alone doesn't expose, needed by weakness propagation (F6) |

`op` is ignored for `from`/`to`-only requests (unknown `op` values are a
`bad_request` error, not silently ignored, so typos surface immediately).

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

**Directed prerequisite edges (v2, DESIGN_V2 F5, additive).** The same file
may carry a second, optional array `prerequisites` of **directed** edges
`from → to` meaning "learn `from` before `to`":

```json
{"nodes": ["disk-storage", "b-trees", "b-plus-trees"],
 "edges": [...],
 "prerequisites": [
   {"from": "disk-storage", "to": "b-trees", "confidence": 0.82, "provenance": "inferred"},
   {"from": "b-trees", "to": "b-plus-trees", "confidence": 0.90, "provenance": "manual"}]}
```

`confidence` ∈ (0, 1] (default 1.0); `provenance` is `inferred | manual`
(manual wins on a repeated pair). These form a **directed** graph kept
separate from the undirected relatedness graph: the Engine exposes a
topological order over it (Kahn's) and detects cycles (a prerequisite graph
must be a DAG — the lowest-confidence edge on a cycle is dropped, reported).
The `prerequisites` array is additive: a v1 Engine ignores it (forward-
tolerant), so `format_version` stays `1`; only readers that act on directed
edges need this section. The Brain writes `prerequisites` from its
prerequisite predictor (DESIGN_V2 F5); manual entries are authored by hand.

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

**Optional `signature`** (DESIGN_V2 F1, additive): a Brain-private course fingerprint for AI course detection. Shape:

```json
{"signature": {
   "embedding_centroid": [0.01, -0.03, ...],   
   "embedding_dimension": 384,
   "top_terms": {"normalization": 0.4, "schema": 0.31, ...},
   "aliases": ["dbs", "cs220"],
   "built_at": "<ISO 8601 UTC>"}}
```

`embedding_centroid` is the L2-normalized mean of the course's chunk embeddings (dimension recorded so a detector can refuse to compare across embedding models). `top_terms` are the course's most distinctive terms with normalized weights (lexical matching that works without embedding a candidate). `aliases` are the course id plus mined course-code tokens (e.g. `cs220`) for the heuristic first stage. The Engine never reads this; it is regenerated by the Brain (`build-signatures`) and safe to omit or drop.

### A.8 Course package (`.madad`) — §9

A standard ZIP archive. `manifest.json` is stored uncompressed-or-deflated like any entry; all payload entries are the **exact bytes** of the corresponding interface files (their own headers and checksums intact, per A.1/A.2). The manifest is plain JSON (no A.1 header line) and is authoritative for integrity:

```json
{"madad_package": true,
 "package_format_version": 1,
 "min_reader_version": 1,
 "package_version": "1.0.0",
 "course_id": "DBS",
 "semester": "Spring 2026",
 "chunk_count": 809,
 "embedding_model": {"name": "sentence-transformers/all-MiniLM-L6-v2", "dimension": 384},
 "author": "",
 "license": "unspecified — sharing is the exporter's responsibility",
 "created_at": "<ISO 8601 UTC>",
 "includes_sources": false,
 "entries": {"chunks.jsonl": {"crc32": 123, "bytes": 45678},
             "embeddings.bin": {"crc32": 456, "bytes": 1244160}}}
```

Import order (fail loud, never a partial course): valid ZIP → `manifest.json` present and `madad_package: true` → `min_reader_version` ≤ reader → `package_format_version` ≤ reader → every entry's CRC32 matches the manifest → `embeddings.bin` row count equals `chunks.jsonl` line count and its dimension equals `embedding_model.dimension` (the §2 invariant) → write the course directory and registry entry atomically (temp-dir swap, like ingestion). Import into an existing `course_id` replaces it (idempotent), unless the caller passes a new id.

## Versioning Expectations

- Each file type versions independently; bump on any field addition, removal, or semantic change.
- Readers **must** accept files with unknown *additional* JSON fields (forward-tolerant) but **must** refuse a `format_version` newer than they understand, with a clear error.
- Old-version files: either migrate explicitly or fail with a message telling the user to re-ingest. Never guess.
- Index files are self-contained per course (enables future index sharing between classmates without redesign).
- A weekly integration test (the evaluation suite driving the real Engine through the query protocol) is the drift alarm from week 3 onward.
