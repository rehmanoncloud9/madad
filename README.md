# Madad — Offline Semantic Study Search Engine

> **Author:** Abdul Rehman  
> **Version:** 2.0 (PRD v2, DESIGN_V2)  
> **Status:** Active development — v1 P0/P1 complete, v2 Phase 2 in progress  
> **Dual deliverable:** C++ **Engine** (CS250 Data Structures) + Python **Brain** (CS272 AI)

---

## Table of Contents

1. [What is Madad?](#1-what-is-madad)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Tokenizer — Complete Structure](#3-tokenizer--complete-structure)
4. [Vocabulary — Structure, Size, and Storage](#4-vocabulary--structure-size-and-storage)
5. [Embedding Model (Semantic Search)](#5-embedding-model-semantic-search)
6. [Topic Classification Models (AI Centerpiece)](#6-topic-classification-models-ai-centerpiece)
7. [Engine — Data Structures From Scratch](#7-engine--data-structures-from-scratch)
8. [Retrieval Algorithms in Detail](#8-retrieval-algorithms-in-detail)
9. [Hybrid Ranking & Re-ranking](#9-hybrid-ranking--re-ranking)
10. [Ask Mode (LLM Layer)](#10-ask-mode-llm-layer)
11. [Concept Graph Module](#11-concept-graph-module)
12. [Evaluation Suite](#12-evaluation-suite)
13. [Interface Contract (Brain <-> Engine)](#13-interface-contract-brain--engine)
14. [Performance Budgets](#14-performance-budgets)
15. [Project Structure](#15-project-structure)
16. [Current Status & Numbers](#16-current-status--numbers)
17. [How to Run](#17-how-to-run)
18. [Non-Goals (v1)](#18-non-goals-v1)

---

## 1. What is Madad?

**Madad** (Arabic: مدد, meaning "help/assistance") is an **offline, local-first semantic study search engine** for university course materials. A student points it at a folder of PDFs, PowerPoint files, Word documents, and scanned images — and it ingests, indexes, and answers queries in milliseconds.

It is **not** an AI chatbot. The headline feature is the search and retrieval system. The optional LLM "Ask Mode" is a thin demo layer over that retrieval core, explicitly described in both course reports as a demonstration layer only.

**What it does:**
- **Keyword search** (BM25) over course materials
- **Semantic search** (dense vector k-NN) using local embeddings
- **Hybrid search** (fused BM25 + semantic, configurable weights)
- **Topic classification** — automatically tags chunks and quiz questions to course topics
- **Weakness tracking** — tracks per-topic quiz performance, identifies weak areas
- **Revision packs** — generates targeted study material before assessments
- **Concept graph** — topic graph with BFS/DFS/Dijkstra "learning paths"
- **Autocomplete** — trie-backed vocabulary suggestions in <10 ms
- **Ask Mode** (bonus) — retrieval-grounded Q&A via a local LLM (Ollama)

**Key Constraint:** Fully **offline**, single machine, no cloud, no accounts. Uninstall = delete one folder.

---

## 2. High-Level Architecture

The system is **two independently gradeable halves** joined by a frozen, versioned file interface:

```
+-----------------------------------------------------------------+
|                   Madad Brain  (Python)                         |
|  Ingestion -> Parsing -> OCR -> Cleaning -> Chunking            |
|  Feature Extraction: TF-IDF + Embeddings                        |
|  Topic Classifiers: LogReg / SVM / RF / MLP                     |
|  Evaluation Suite (from scratch)                                |
|  Ask Mode (Ollama, optional, last)                              |
+-----------------------------------------------------------------+
                      |  Interface Contract (files + JSON protocol)
                      |  chunks.jsonl * embeddings.bin * registry.json
                      |  topics.json * concept_graph.json * quizzes.json
                      v
+-----------------------------------------------------------------+
|                  Madad Engine  (C++)                            |
|  Index Structures (all from scratch):                           |
|    Hash Table (FNV-1a, separate chaining)                       |
|    Inverted Index + BM25                                        |
|    KD-tree + LSH (vector search)                                |
|    Trie (autocomplete)                                          |
|    AVL Tree (vocabulary, comparison study)                      |
|    Binary Heap (top-K, weakness ranking)                        |
|    Concept Graph (BFS, DFS, Dijkstra)                           |
|  Binary Serialization (CRC32 + version header)                  |
|  CLI + JSON mode (the integration surface)                      |
+-----------------------------------------------------------------+
```

**Hard rules:**
- The Brain **never** searches — all search goes through the Engine.
- The Engine **never** parses, embeds, or trains — all ML runs in the Brain.
- Neither half imports or links the other's source code.
- GUI and Ask Mode are thin presentation layers with **zero business logic**.

---

## 3. Tokenizer — Complete Structure

The tokenizer lives in the Engine (`engine/src/retrieval/tokenizer.cpp/.hpp`) and is used by:
- The **inverted index** (BM25 keyword search)
- The **trie autocomplete** (vocabulary building)
- The **AVL tree vocabulary module** (comparison study)

### 3.1 Tokenizer Algorithm

```
Input text
    |
    v
Character scan (byte-by-byte)
    |  is_alnum(c) ?
    +- YES -> fold to lowercase (ASCII A-Z -> a-z; UTF-8 bytes >= 0x80 kept as-is)
    |         accumulate into `current` token buffer
    +- NO  -> flush `current` buffer if non-empty
                  |
                  +- token length < 2?          -> DROP (too short)
                  +- token in stopword list?     -> DROP
                  +- else                        -> EMIT token
```

### 3.2 Case Folding

ASCII only. Characters `A-Z` are lowercased to `a-z`. All other bytes (including UTF-8 multi-byte sequences) pass through unchanged. Urdu/Arabic text embedded in slides survives tokenization intact but is not folded.

```cpp
char fold(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                  : static_cast<char>(c);
}
```

### 3.3 Stopword List (34 words)

A deliberately **small** list. Course-specific terminology is **never** filtered — only generic English function words. Larger stopword lists risk swallowing course vocabulary.

```
a, an, and, are, as, at, be, but, by, for, from,
has, have, if, in, into, is, it, its, of, on, or,
that, the, their, then, there, these, this, to,
was, were, which, will, with
```

### 3.4 Token Minimum Length

Tokens with `length < 2` are dropped (single-character tokens including punctuation fragments).

### 3.5 UTF-8 Handling

Bytes >= `0x80` are treated as alphanumeric, so UTF-8 continuation bytes are included in tokens. This preserves multi-language terms without full Unicode parsing.

### 3.6 Brain vs. Engine Tokenizer

The Engine tokenizer is **separate** from the Brain's TF-IDF tokenizer:
- **Engine tokenizer** (C++): inverted index, trie, BM25 scoring, AVL study
- **Brain TF-IDF vectorizer** (Python/scikit-learn): classifier input features (max 20,000 features), `lowercase=True, stop_words="english"`

---

## 4. Vocabulary — Structure, Size, and Storage

### 4.1 Vocabulary Size

| Tier | Approximate vocabulary size |
|---|---|
| 1 course (~1k chunks) | ~5,000–15,000 unique terms |
| 10k chunks (full-semester) | ~20,000–80,000 unique terms |
| TF-IDF feature cap (classifier) | 20,000 terms (max_features) |

The vocabulary is **dynamic** — data read from files, never a compile-time constant.

### 4.2 Hash Table (Inverted Index)

**Purpose:** Fast O(1) average lookup for BM25 search.  
**Structure:** `HashTable<Vec<Posting>>` — custom hash table, separate chaining.

**FNV-1a hashing (64-bit):**
```
h = 14695981039346656037    (FNV offset basis)
for each byte b in key:
    h = h XOR b
    h = h * 1099511628211   (FNV prime)
bucket = h mod nbuckets
```

| Property | Value |
|---|---|
| Collision strategy | Separate chaining with custom `SinglyList<Entry>` |
| Rehash trigger | Load factor >= 1.0 (`size_ + 1 > nbuckets_`) |
| Growth factor | 2x |
| Rehash method | Relink existing nodes (no copy) |
| Initial bucket count | 16 |

### 4.3 Trie (Autocomplete)

**Purpose:** Prefix-completion in <10 ms for 3+ character prefixes.

| Property | Value |
|---|---|
| Children structure | `Vec<Edge>` sorted edge list per node (not 256-slot array — saves memory) |
| Terminal marker | `terminal_count > 0` (stores corpus frequency) |
| Minimum prefix | 3 characters (`kMinPrefix = 3`) |
| Max suggestions | 5, ranked by corpus frequency (highest first) |
| Memory metric | `node_count()` for comparison study |

### 4.4 AVL Tree (Comparison Study)

**Purpose:** Vocabulary dictionary for the CS250 graded AVL vs. BST vs. trie vs. hash comparison.  
**Not on the query path** — only used for benchmarking.

| Property | AVL guarantee |
|---|---|
| Height | O(log n) |
| Insert | O(log n) with rebalance |
| Find | O(log n) |
| Erase | O(log n) with in-order successor + rebalance |

Rotations: Left (LL), Right (RR), Left-Right (LR), Right-Left (RL). Balance invariant: `|height(left) - height(right)| <= 1` at every node.

### 4.5 TF-IDF Vocabulary File (Brain)

**Format:** JSON `{term: index}` mapping  
**Path:** `data/courses/<course_id>/tfidf_vocab.json`  
**Max features:** 20,000 terms  
**Purpose:** Classifier feature reproducibility across runs and reports (interface contract §3)

### 4.6 Edit-Distance Suggestions (Zero-Result Queries)

When keyword search returns zero results, the vocabulary module suggests nearby terms:
- Maximum edit distance: **2**
- **Early exit:** stops DP if running distance exceeds cap (avoids O(n²) work)
- Sorted: nearest edit distance first, then by corpus frequency
- Max results: 5

---

## 5. Embedding Model (Semantic Search)

The embedding model is **pretrained and local** (allowed per PRD component ownership table).

### 5.1 Default Model

| Property | Value |
|---|---|
| **Model** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Architecture** | 6-layer MiniLM (distilled transformer) |
| **Embedding dimension** | **384** |
| **Max input tokens** | 512 (WordPiece tokens) |
| **Output** | L2-normalized dense vector (float32) |
| **Inference device** | CPU (local, no GPU required) |
| **Library** | `sentence-transformers >= 3.0` |
| **Batch size** | 64 |
| **Download size** | ~22 MB |

> **Critical rule:** The embedding dimension is **data, not a constant**. It is written into the binary embedding file header and read from there. Nothing hard-codes 384 — the KD-tree, LSH, and all consumers read it from the file header.

### 5.2 Embedding File Binary Format

```
Offset  Size   Field
  0      4     magic: ASCII "MDEB"
  4      4     format_version (uint32, little-endian)
  8      4     checksum (CRC32 of payload, uint32)
 12     24     created_at (ASCII ISO 8601 UTC, NUL-padded)
 36      4     count (uint32) — number of chunks
 40      4     dimension (uint32) — 384 for all-MiniLM-L6-v2
 44      8     dtype (ASCII NUL-padded) — "float32" in v1
 52    count * dimension * 4   payload: row-major float32
```

**Invariant:** Row `i` = chunk line `i`. Count mismatch = corruption.

### 5.3 How Embeddings Are Used

- **Index build:** Engine reads binary file, L2-normalizes all vectors, builds KD-tree and LSH
- **Query time:** Brain computes query embedding, Engine receives it via JSON protocol (`query_embedding` field), normalizes and runs k-NN
- **The Engine never embeds text** — text-to-vector is always done by the Brain
- **For classification:** Same model produces feature vectors for LogReg, SVM, RF variants

### 5.4 Vector Math Convention

All vector search structures operate on L2-normalized embeddings so that:
```
cosine_similarity(a, b) = 1 - squared_l2(a, b) / 2    (for unit vectors)
```
Reported scores are cosine similarity in [0, 1].

---

## 6. Topic Classification Models (AI Centerpiece)

The graded CS272 AI deliverable. Trains and compares models that automatically tag course material chunks and quiz questions to course topics (e.g., "Normalization", "Keys", "Polymorphism").

### 6.1 Training Setup

| Property | Value |
|---|---|
| Seed set minimum | 300 hand-labeled items across >= 2 courses |
| Current corpus | DBS and OOP courses, fully tagged |
| Train/test split | 80% train / 20% test, stratified by class |
| Split seed | 42 (deterministic) |
| Holdout fraction | 20% (min 1 item per class when class has >= 2 examples) |

### 6.2 Feature Sets

1. **TF-IDF features:** `TfidfVectorizer(max_features=20000, lowercase=True, stop_words="english")`
2. **Dense embeddings:** 384-dim `all-MiniLM-L6-v2` vectors

### 6.3 Models Trained

#### Logistic Regression
- `sklearn.linear_model.LogisticRegression(max_iter=2000)`
- Trained on TF-IDF **and** embeddings (2 models)

#### Linear SVM
- `sklearn.svm.LinearSVC()`
- Trained on TF-IDF **and** embeddings (2 models)

#### Random Forest
- `sklearn.ensemble.RandomForestClassifier(n_estimators=200, random_state=42)`
- Trained on TF-IDF **and** embeddings (2 models)

#### MLP Neural Network (CLO-3 deliverable)

| Property | Value |
|---|---|
| Library | `sklearn.neural_network.MLPClassifier` |
| Architecture | `hidden_layer_sizes=(128,)` — 1 hidden layer, 128 units |
| Input | TF-IDF features |
| Output | Softmax over topic classes |
| Learning rate | 0.001 (initial) |
| Batch size | `min(32, max(1, n_train))` |
| Epochs | **120** (`MLP_EPOCHS = 120`) |
| Training method | `partial_fit()` per epoch (records per-epoch curves for CLO-3) |
| Recorded curves | `{loss: [...], train_accuracy: [...], val_accuracy: [...]}` |

#### Embedding-Cosine Baseline (no training)
- Compute per-topic centroid (mean of training embeddings, L2-normalized)
- Predict: `argmax(cosine_similarity(query_embedding, centroid))` over all topics
- Demonstrates why trained models outperform pretrained-only pipelines

### 6.4 Evaluation Metrics (from scratch — graded, no metric libraries)

| Metric | Formula |
|---|---|
| Accuracy | exact match fraction |
| Per-class Precision | TP / (TP + FP) |
| Per-class Recall | TP / (TP + FN) |
| Per-class F1 | 2P*R / (P+R) |
| Macro F1 | unweighted mean of per-class F1 |
| Confusion matrix | rows=true label, cols=predicted label |

### 6.5 Accuracy Results (real corpus)

| Course | Accuracy |
|---|---|
| DBS (Database Systems) | **90.5%** |
| OOP (Object-Oriented Programming) | **80.6%** |

Target: >= 75% (stretch 85%). Both courses exceeded the target.

### 6.6 Production Tagger

Best model by accuracy is saved in `data/models/<course>/production.json`. It runs automatically after every `python -m brain ingest` when a trained model exists for the course. Manual label corrections survive re-tagging (provenance `auto|manual` is recorded).

---

## 7. Engine — Data Structures From Scratch

All index and graph structures in the Engine (C++) are implemented from scratch. STL is permitted only for `std::string` and I/O.

### 7.1 Dynamic Array `Vec<T>`
Replaces `std::vector`. Used everywhere in the Engine. (`engine/src/core/vec.hpp`)

### 7.2 Singly Linked List
`SinglyList<T>` — collision chain for the hash table + demonstrates CS250 linked list requirement. (`engine/src/core/list.hpp`)

### 7.3 Hash Table `HashTable<V>`

| Property | Value |
|---|---|
| Collision strategy | Separate chaining with `SinglyList<Entry>` |
| Hash function | FNV-1a 64-bit |
| Rehash trigger | `size_ + 1 > nbuckets_` |
| Growth | 2x buckets, relink (no copy) |
| Initial buckets | 16 |

### 7.4 Binary Heap `BinaryHeap<T, Higher>`

Array-backed, comparator-templated. Serves as both min-heap (top-K results: min-heap of size K) and max-heap (result re-ordering).

| Op | Complexity |
|---|---|
| push | O(log n) sift-up |
| pop | O(log n) sift-down |
| top | O(1) |

### 7.5 Sorting Algorithms (from scratch, both benchmarked)

1. **Heap sort** — used after heap-based top-K extraction
2. **Quick sort** — used in benchmark comparison study

### 7.6 Trie (`Trie`)

| Property | Value |
|---|---|
| Children | Sorted `Vec<Edge>` (not 256-slot array) |
| Terminal | `terminal_count > 0` |
| Min prefix | 3 chars |
| Max results | 5, by corpus frequency |

### 7.7 BST and AVL Tree (both in `engine/src/vocab/search_tree.hpp`)

**BST (`Bst<V>`):** Plain unbalanced BST — degrades to O(n) on sorted input (the comparison story).

**AVL Tree (`AvlTree<V>`):**
- Balance factor = `height(left) - height(right)` in `{-1, 0, +1}`
- Rotations: LL (right rotate), RR (left rotate), LR (left then right), RL (right then left)
- `rebalance()` on every `insert` and `erase`
- `is_balanced()` test hook

### 7.8 Union-Find

Used by Kruskal's MST algorithm in the concept graph. (`engine/src/core/union_find.hpp`)

---

## 8. Retrieval Algorithms in Detail

### 8.1 BM25 Keyword Search

**Budget:** <50 ms per query at 10,000 chunks.

#### BM25 Constants

```
k1 = 1.2    (term frequency saturation)
b  = 0.75   (document length normalization)
δ  = 1.0    (BM25+ lower bound — Lv & Zhai 2011; stops long chunks from
             hiding rare-term matches; Lucene/Anserini default)
```

#### BM25 Formulas

```
IDF(q) = log((N - df(q) + 0.5) / (df(q) + 0.5) + 1)

TF(q, D) = tf(q,D) * (k1 + 1) / (tf(q,D) + k1 * (1 - b + b * |D| / avgdl)) + δ

score(D, Q) = SUM_q [ IDF(q) * TF(q, D) ]
```

Where:
- `N` = total chunks
- `df(q)` = chunks containing term q
- `tf(q,D)` = raw term frequency in D
- `|D|` = token count of D
- `avgdl` = average token count across all chunks

#### BM25 Search Pipeline

```
query text
    -> tokenize() (fold + stopwords)
    -> for each term: lookup postings in HashTable
    -> dense accumulator array [ndocs]
    -> score += IDF * BM25_TF for each posting
    -> min-heap top-K (size K, worst-on-top)
    -> heap_sort() score-descending
    -> make_snippet() 160-char window around first hit
```

#### Linear-Scan Baseline (permanent)

Identical BM25 formula, re-tokenizes every chunk on every query. Target speedup: **>=50x faster** with index at 50k chunks.

### 8.2 Semantic Vector Search

**Budget:** <100 ms per query at 10,000 chunks.

#### KD-Tree (Exact k-NN)

| Property | Value |
|---|---|
| Split strategy | Max-variance axis; median via from-scratch quickselect |
| Node type | `{left, right, axis, split, first, count}` |
| Leaf | `count > 0` (range `[first, first+count)` in `order_[]`) |
| Search | Recursive best-first with squared-distance pruning |
| Result | Exact top-K by cosine similarity |
| High-dim behavior | Degrades to full scan (curse of dimensionality — **the point** of the study) |
| Study metric | `last_visited()` — nodes touched by last search |

**One node structure:**
```cpp
struct Node {
    int32_t  left  = -1;    // -1 = leaf
    int32_t  right = -1;
    uint32_t axis  = 0;     // splitting dimension
    float    split = 0.0f;  // hyperplane value
    uint32_t first = 0;     // leaf range start in order_[]
    uint32_t count = 0;     // > 0 iff leaf
};
```

#### LSH (Approximate k-NN, High-Dimension)

| Property | Value |
|---|---|
| Hash type | Random-hyperplane cosine LSH |
| Tables (L) | **8** (default) |
| Bits per table (b) | **12** (default) |
| Seed | **42** (deterministic hyperplane generation) |
| Probing | **Multi-probe** (Lv et al., VLDB 2007): per table, the query probes its base bucket plus buckets reached by flipping the smallest-\|margin\| signature bits — default 4 probes/table, protocol-tunable via `ann_probes` (1 = classic single-probe) |
| Signature | b-bit string: sign(v · hᵢ) for each random hyperplane |
| Query | Union of probed buckets across tables -> exact-score candidates |
| Recall dial | More tables/bits **or more probes** -> higher recall; probes cost no extra memory (the paper's space argument: same recall with ~14× fewer tables) |
| Study metric | `last_candidates()` — candidates exact-scored by last search |

#### Brute-Force Baseline (Exact)

Full cosine scan — permanent correctness baseline for the benchmark study.

---

## 9. Hybrid Ranking & Re-ranking

### 9.1 Fusion Methods (selectable per query)

**Weighted sum (classic, default).**
```
score_hybrid(d) = w_keyword * norm_BM25(d) + w_semantic * norm_cosine(d)
```
Each list min-max normalized to [0, 1]; defaults `keyword=0.5, semantic=0.5`.

**Reciprocal Rank Fusion (`fusion.method = "rrf"`).**
```
RRF(d) = Σ_r w_r / (k + rank_r(d)),   k = 60
```
Rank-based fusion from Cormack, Clarke & Büttcher (SIGIR 2009) — robust to
the BM25/cosine scale mismatch and to outlier scores that break min-max
normalization. Optional `rrf_k` overrides the smoothing constant. Both
methods are measured on the evaluation set; see `docs/RESEARCH_NOTES.md`.

### 9.2 Feature-Based Re-ranker (DESIGN_V2 F7)

Second-stage re-ranking over the union of keyword and semantic result pools:

```
score(d) = SUM_f [ weight_f * feature_f(d) ]
```

| Feature | Definition | Default weight |
|---|---|---|
| `bm25` | Min-max normalized BM25 | **0.40** |
| `semantic` | Min-max normalized cosine | **0.40** |
| `topic_match` | `|chunk_topics ∩ query_topics| / |query_topics|` | **0.10** |
| `type_prior` | lecture=1.0, notes=0.8, past_paper=0.6, quiz=0.5, image=0.4 | **0.05** |
| `ocr_conf` | `ocr_confidence/100`; 1.0 for non-OCR | **0.05** |
| `weakness` | `1 - topic_average` from quiz marks (opt-in study mode) | **0.00** |
| `quality_prior` | Beta-smoothed user feedback (opt-in, personal) | **0.00** |

All features in [0, 1]. The Engine evaluates the linear model; the Brain fits the weights.

---

## 10. Ask Mode (LLM Layer)

A **demonstration layer** over the retrieval engine. P1 priority (built last). Optional (Ollama must be running). Not the contribution.

### 10.1 LLM Details

| Property | Value |
|---|---|
| Runtime | Ollama (local HTTP API at `http://localhost:11434`) |
| Default model | `llama3.2` |
| Tested model | `qwen2.5:7b` |
| Streaming | `stream: false` |
| Timeout | 300 seconds |
| Temperature | Ollama defaults (not overridden) |

### 10.2 Context Window Usage

| Property | Value |
|---|---|
| Max context chars per chunk | **1,400** |
| Chunks retrieved | **k=5** (hybrid search) |
| Total context budget | ~7,000 chars (~1,750 tokens) |
| Answer word limit | **150 words** |

### 10.3 The Hard Rule: No Retrieval = No Answer

```python
sources = engine.search(question, mode="hybrid", k=5)
if not sources:
    raise AskError("no relevant material found — refusing to answer without sources")
# LLM is never called without retrieved chunks
```

### 10.4 Prompt Template

```
You are a study assistant. Answer the student's question using ONLY
the numbered course excerpts below. Cite the excerpts you use as [1],
[2], etc. If the excerpts do not contain the answer, say exactly:
"The retrieved material does not answer this." Keep it under 150 words.

EXCERPTS:
[1] <source_file> (<page_or_slide>):
    <up to 1400 chars of chunk text>
[2] ...

QUESTION: <user question>

ANSWER:
```

Source citations are printed from the **actual retrieved chunks**, not from what the LLM says.

### 10.5 AI Tutor (DESIGN_V2 F8)

An enhanced variant (`brain/tutor.py`):
- **Intent router:** trained `MLPClassifier` routing to: explain / compare / example / quiz / summarize / practice
- **Extractive floor:** TextRank-style sentence extraction when Ollama is unavailable (`--no-llm`)
- **Same hard rule:** never answers without retrieved sources

---

## 11. Concept Graph Module

`ConceptGraph` (`engine/src/graph/concept_graph.hpp/.cpp`)

### 11.1 Graph Structure

```
Nodes: course topics (strings, interned to uint32_t IDs via hash table)

Undirected relatedness edges:
  - co-occurrence: weight = chunks where both topics appear in topic_tags[]
  - manual: from concept_graph.json, provenance "manual"

Directed prerequisite edges (v2):
  - from -> to: "learn `from` before `to`"
  - confidence in (0,1], provenance inferred|manual
```

**Internal adjacency:**
```cpp
Vec<std::string>          topics_;          // topic names
HashTable<uint32_t>       topic_ids_;       // name -> index
Vec<Vec<GraphEdge>>       adjacency_;       // undirected edges
Vec<Vec<PrereqEdge>>      prereq_adjacency_;// directed prerequisite edges
```

### 11.2 Graph Algorithms (all from scratch)

| Algorithm | Data structure | Use case |
|---|---|---|
| **BFS** | From-scratch queue | Related-topic expansion for revision packs; depth-limited |
| **DFS** | Recursive | Topic graph traversal |
| **Dijkstra** | Binary heap priority queue | Learning path, edge cost = 1/weight |
| **Kruskal's MST** | Union-Find + sort | Max-weight spanning tree = course-map backbone |
| **Kahn's topo sort** | Queue + in-degree array | Prerequisite DAG ordering; cycle detection + repair |
| **PageRank** | Power iteration | Topic importance; damping=0.85, iterations=50 |

---

## 12. Evaluation Suite

### 12.1 Standing Dataset

- **Size:** 23 questions (target 50)
- **Format:** `evaluation/question_NN.json`
- **Each file:** `{question_text, expected_chunk_ids[], expected_document, expected_topic}`

### 12.2 IR Metrics (from scratch, no libraries)

| Metric | Formula |
|---|---|
| **recall@K** | `|expected ∩ top-K| / |expected|` |
| **MRR** | `1 / rank_of_first_relevant_result` |
| **nDCG@K** | `DCG / IDCG` where `DCG = SUM_i [ 1/log2(i+1) ]` for relevant at rank i |

**Current numbers:**
- nDCG@10 ≈ **0.50** (hybrid mode, 23 questions)
- recall@5 ≈ **0.50**
- Target: recall@5 >= **0.80**

### 12.3 Clustering Metrics

- **ARI (Adjusted Rand Index):** pair-counting agreement, chance-corrected. Range: 0=random, 1=identical.
- **NMI (Normalized Mutual Information):** with sqrt normalization; range [0, 1].

### 12.4 One-Command Evaluation

```bash
python -m brain evaluate          # full IR + classifier metric report
python -m brain fit-ranking       # fit re-ranker weights
```

---

## 13. Interface Contract (Brain <-> Engine)

The contract is **frozen**. Any change requires editing `docs/INTERFACE_CONTRACT.md` first and bumping `format_version`.

### 13.1 Universal File Header

Every interface file:
```json
{"format_version": 1, "checksum": <CRC32_uint32>, "created_at": "<ISO 8601 UTC>"}
```
CRC32 = IEEE 802.3 (`0xEDB88320`, same as `zlib.crc32`) of payload bytes. Mismatch -> clear error, never crash.

### 13.2 Interface Files Summary

| File | Format | Direction | Key fields |
|---|---|---|---|
| `chunks.jsonl` | JSONL | Brain -> Engine | `chunk_id, course_id, doc_type, source_file, page_or_slide, text, topic_tags[], ocr_confidence?` |
| `embeddings.bin` | Binary | Brain -> Engine | Header: `count, dimension, dtype`. Payload: row-major float32 |
| `tfidf_vocab.json` | JSON | Brain only | `{term: index}` mapping |
| `quizzes.json` | JSON | Brain -> Engine | `assessment_id, marks_obtained, marks_total, question_chunk_ids[], topic_scores{}` |
| `topics.json` | JSON | Brain -> Engine | `topics[], centroids{}, labels[{chunk_id, topic, provenance}]` |
| `concept_graph.json` | JSON | Brain -> Engine | `nodes[], edges[], prerequisites[]` |
| `registry.json` | JSON | Brain -> Engine | `course_id -> {semester, index_paths, chunk_count, last_indexed}` |

### 13.3 Query Protocol (subprocess JSON)

**stdin:**
```json
{
  "mode": "keyword|semantic|hybrid|graph|autocomplete|weakness|revision",
  "course": "<course_id>",
  "k": 5,
  "query_text": "<query>",
  "query_embedding": [0.1, ...],
  "ann": "kdtree|lsh",
  "rerank": {"weights": {...}, "query_topics": [...]}
}
```

**stdout:**
```json
{
  "results": [{"chunk_id": "...", "source_file": "...", "page_or_slide": "...", "snippet": "...", "score": 0.87}]
}
```

Errors are JSON: `{"error": "..."}`. Non-JSON on stdout is a protocol violation.

---

## 14. Performance Budgets

| Operation | Budget | Measured at |
|---|---|---|
| Keyword search (BM25) | **< 50 ms** | 10,000 chunks |
| Semantic search (KD-tree/LSH) | **< 100 ms** | 10,000 chunks |
| Autocomplete (trie) | **< 10 ms** | 3+ char prefix |
| Index load from disk | **< 1 s** | 20,000–50,000 chunks |
| Indexed vs. linear scan speedup | **>= 50x** | 50,000 chunks |

**Current corpus:** 11 courses, ~39,000 chunks ingested.

---

## 15. Project Structure

```
madad/
+-- CLAUDE.md               - AI agent guide
+-- INSTALL.md              - Installation instructions
+-- Madad_PRD_v2.md         - Product Requirements Document
+-- requirements.txt        - Python dependencies
+-- install.bat             - Windows installer
|
+-- brain/                  - Python (CS272 AI deliverable)
|   +-- __main__.py         - Brain CLI entry point
|   +-- ingest.py           - Multi-format ingestion
|   +-- parsers.py          - PDF/PPTX/DOCX/image parsers
|   +-- chunking.py         - From-scratch chunker (~300 tokens)
|   +-- cleaning.py         - Text normalization
|   +-- features.py         - Embeddings (SentenceTransformerEmbedder) + TF-IDF
|   +-- classification.py   - LogReg, SVM, RF, MLP, centroid baseline
|   +-- metrics.py          - From-scratch IR + ML metrics (graded)
|   +-- evaluation.py       - Evaluation dataset runner
|   +-- tagging.py          - Auto-tagging via production classifier
|   +-- ranking.py          - Re-ranker weight fitting
|   +-- detection.py        - AI course detection (F1)
|   +-- discovery.py        - Topic discovery (F2)
|   +-- packaging.py        - .madad course package (F3)
|   +-- scheduler.py        - Adaptive learning scheduler (F6)
|   +-- flashcards.py       - Flashcard/MCQ generation (F9)
|   +-- tutor.py            - AI tutor + intent router (F8)
|   +-- bkt.py              - Bayesian Knowledge Tracing + Fenwick tree (F14)
|   +-- ask.py              - Ask Mode (Ollama, P1 bonus)
|   +-- engine_client.py    - JSON protocol client
|   +-- interface_files.py  - Read/write interface files with CRC32
|   +-- tests/              - 246 passing unit tests
|
+-- engine/                 - C++ (CS250 DSA deliverable)
|   +-- build.bat           - Build script (MinGW g++, C++14)
|   +-- src/
|       +-- cli/main.cpp    - CLI + JSON mode
|       +-- core/
|       |   +-- vec.hpp         - Custom Vec<T>
|       |   +-- list.hpp        - Singly linked list
|       |   +-- hash_table.hpp  - FNV-1a hash table
|       |   +-- heap.hpp        - Binary heap (min/max)
|       |   +-- sort.hpp        - Heap sort + quick sort
|       |   +-- queue.hpp       - Queue (BFS)
|       |   +-- union_find.hpp  - Union-Find (Kruskal)
|       |   +-- json.hpp/cpp    - JSON parser (from scratch)
|       |   +-- crc32.hpp/cpp   - CRC32
|       +-- vocab/
|       |   +-- trie.hpp/cpp    - Trie autocomplete
|       |   +-- search_tree.hpp - BST + AVL tree
|       |   +-- vocabulary.hpp  - Levenshtein suggestions
|       +-- vector/
|       |   +-- common.hpp/cpp  - NormalizedVectors, brute-force baseline
|       |   +-- kdtree.hpp/cpp  - KD-tree (exact k-NN)
|       |   +-- lsh.hpp/cpp     - LSH (approximate k-NN)
|       +-- retrieval/
|       |   +-- tokenizer.hpp/cpp  - ASCII tokenizer, 34 stopwords
|       |   +-- keyword.hpp/cpp    - InvertedIndex + BM25 + linear-scan
|       |   +-- rerank.hpp/cpp     - 7-feature re-ranker (F7)
|       |   +-- hybrid.hpp/cpp     - Hybrid fusion
|       +-- graph/
|       |   +-- concept_graph.hpp/cpp  - BFS, DFS, Dijkstra, MST, PageRank
|       +-- assess/
|       |   +-- weakness.hpp/cpp  - Per-topic weakness scoring (P1)
|       +-- io/
|           +-- binio.hpp          - Binary read/write
|           +-- loaders.hpp/cpp    - Chunk + embedding loaders
|           +-- course_cache.hpp   - Registry + index cache
|
+-- gui/app.py              - Streamlit thin shell (zero business logic)
+-- evaluation/             - 23 x question_NN.json
+-- labels/                 - Hand-labeled chunks
+-- reports/                - Generated metric reports
+-- docs/
|   +-- ARCHITECTURE.md
|   +-- TECHNICAL_DESIGN.md
|   +-- INTERFACE_CONTRACT.md
|   +-- ENGINEERING_RULES.md
|   +-- DESIGN_V2.md
|   +-- STATUS.md
|   +-- TASKS.md
+-- scripts/                - Benchmark + plot utilities
```

---

## 16. Current Status & Numbers

*(as of 2026-07-18, branch `main`)*

| Signal | Value |
|---|---|
| Brain unit tests | **369 passing** (+45 for the v3 batch) |
| Engine self-tests | **11,221 checks passing** (+36 for HNSW/MMR/wildcards/snippets) |
| Evaluation nDCG@10 | **~0.50** baseline (hybrid, 23 questions) — re-measure after BM25+/RRF landing; gate via `--save-baseline`/`--gate` |
| Real corpus | **11 courses, ~39,000 chunks** |
| Tagged courses | **DBS 90.5% + OOP 80.6%** |
| Compiler | MinGW g++, C++14 |

### Efficiency & Research Upgrades (this iteration)

- **RRF hybrid fusion** (`--rrf`) and **BM25+ δ lower bound** — retrieval
  quality, grounded in Cormack 2009 / Lv & Zhai 2011.
- **Multi-probe LSH** (`--ann-probes`) — recall without memory (Lv 2007).
- **NDJSON batch protocol + course cache** — evaluation loads each course
  once per mode instead of once per question.
- **Embedding disk cache** (`data/cache/embeddings/`, content-addressed) —
  repeated texts are never re-embedded by tagging/ranking/tutor/eval.
- **Class-balanced classifiers** — rare topics stop collapsing under
  accuracy-optimal majority bias.
- Engine hot-path work: reused accumulators, block-copy `Vec` growth,
  single-hash inserts, binary-search stopwords/trie edges, sampled KD-tree
  axis selection, PageRank ping-pong buffers, lazy reverse prerequisite
  index. See `docs/RESEARCH_NOTES.md` for the full map.

### v3 Feature Batch (graph ANN + adaptive study loop)

Engine (contract A.4d, all additive):

| Feature | How |
|---|---|
| **HNSW index** (from-scratch, Malkov & Yashunin TPAMI 2018) | `"ann": "hnsw"`, `"hnsw_ef": 64` — the comparison study is now exact KD-tree vs. graph HNSW vs. LSH |
| Wildcard prefix queries | `norm*` expands via the trie to ≤8 completions |
| Best-window snippets | window anchors where query terms are densest, not merely earliest |
| MMR diversification | `"diversify": 0.7` over the fused pool (Carbonell & Goldstein 1998) |
| Honest pagination | response carries `total_hits` (post-filter, pre-cut) |
| Reading-order results | `"sort": "source"` (natural page order) |

Brain study loop:

| Feature | Command / module |
|---|---|
| **FSRS scheduler** (Ye; DSR model, power curve) | `practice --fsrs` · `brain/fsrs.py` |
| **Elo adaptive practice** (~75% success targeting) | `practice --adaptive` · `brain/elo.py` |
| Real-exam MCQ mining from ingested papers | `practice --papers` · `brain/quizparse.py` |
| True relevance feedback (👍 chunks as Rocchio positives) | `query --rf` |
| Answerability gate for Ask Mode | `ask --min-score 0.35` |
| Bootstrap significance between eval modes | `evaluate --modes keyword rrf --compare keyword rrf` |
| Regression gate / baselines (CI drift alarm) | `evaluate --save-baseline b.json` → `evaluate --gate b.json` |
| KeyBERT-style keyphrases (MMR-diversified) | `brain keywords --course X [--topic Y]` |
| Personal notes & highlights (searchable) | `brain note add/list/search/del` |
| Saved searches | `brain searches save/run/list/delete` |
| Reading-list queue | `brain readlist add/list/pop` |
| Glossary sheet (definition mining) | `brain glossary --course X [--out]` |
| Mastery trend sparklines | `brain trends --course X` (+ GUI Analytics) |
| Essay-ready citations | `brain cite --course X --chunk ID` |
| Assessment countdown | `brain upcoming --course X [--within N]` |
| One-page course dashboard | `brain summary --course X` |
| Weekly progress report (markdown) | `brain report weekly [--course] [--out]` |
| Study timer feeding streaks | `brain focus start / stop` |
| Named config presets | `.madad.json` profiles + `query --profile exam` |
| Doctor now reports streak/activity/cache size | `brain doctor` |

GUI: federated "Search ALL courses" toggle, 🃏 Practice tab, 🗒 Notes panel,
saved-searches quick-run, and mastery trajectory sparklines in Analytics.

### v2 Feature Batch (search power + study workflow)

New Engine query surfaces (contract A.4b/A.4c — all additive):

| Feature | How |
|---|---|
| Exact-phrase gate + boost | `"phrases": ["third normal form"]` |
| Negation syntax | `-term` in `query_text` excludes docs |
| Pagination | `"offset"` |
| Score floor | `"min_score"` (cut before the k-count) |
| Term document frequencies | `"counts": true` → `term_counts[]` |
| Per-result BM25 breakdown | `"explain_terms": true` → `bm25_terms[]` |
| Snippet highlighting | `"highlight": true` → `<<term>>` markers |
| Reading context | `"expand": N` → same-file `neighbors[]` |
| Fuzzy autocomplete | `"fuzzy": true` (1-edit vocabulary neighbors) |
| More-like-this | `mode: "more"`, seeded by `chunk_id` |
| Index statistics | `mode: "stats"` |
| Near-duplicate detection | `mode: "duplicates"` (LSH candidates + exact cosine) |
| Deterministic practice sample | `mode: "random"` with `seed`/`topic`/`doc_type` |
| Global multi-course search | `course: "*"` (results carry `course`) |

New Brain features:

| Feature | Command / module |
|---|---|
| Pseudo-relevance feedback (Rocchio α=1, β=0.75) | `query --prf` · `brain/prf.py` |
| OCR post-correction via BK-tree (Burkhard & Keller 1973) | `brain/ocr_correct.py` |
| Partial-credit BKT (Wang & Heffernan 2013) | `stats --partial-credit` |
| Ask Mode citation validation + follow-up memory | `brain/ask.py`, `brain/session.py` |
| MAP / precision@k / hit rate / latency p50-p95 in evaluation | `python -m brain evaluate` |
| RRF A/B evaluation mode | `evaluate --modes rrf` (+ `--save` to reports/) |
| Installation health check | `python -m brain doctor [--deep]` |
| User defaults file | `.madad.json` (`k`, `mode`, `ann`, …) |
| Markdown study-sheet export | `query --export notes.md` |
| Anki-compatible card export | `flashcards.export_anki_tsv()` |
| Interactive practice sessions + scorecard | `python -m brain practice --course X` |
| Study streaks & activity log | `data/personal/activity.jsonl` |
| Exact-duplicate report | `python -m brain dedupe --course X` |
| Course-overlap report (centroid cosine) | `python -m brain compare A B` |
| Topic digest (TextRank extractive) | `python -m brain digest --topic X` |

GUI additions: 💬 Ask chat tab (with session memory + citation warnings),
📈 Analytics tab (BKT mastery bars, streaks), type filter chips, markdown
export button, fuzzy autocomplete, and a warm dark theme toggle (charcoal +
teal — still no blue/purple).

### Complete Features

- Full ingestion pipeline (PDF, PPTX, DOCX, OCR images via Tesseract 5.4)
- Engine: hash table, inverted index + BM25, trie, AVL, KD-tree, LSH, concept graph, serialization, CLI
- Topic classifiers (LogReg, SVM, RF, MLP) + from-scratch evaluation suite
- Weakness scoring + revision packs + Streamlit GUI + Ask Mode
- Re-ranking F7 + feedback logging F13a + online LTR with eval safety rail F13b
- Prerequisite graph v2 F5: Kahn's topo-sort, Kruskal MST, PageRank (damping=0.85)
- Adaptive scheduling F6 + flashcards/MCQ F9
- AI tutor with intent router F8 + extractive floor
- Bayesian Knowledge Tracing + Baum-Welch EM + Fenwick tree F14
- Course detection F1 + topic discovery F2 + .madad packages F3 + universal import F17a

### In Progress

- F15 OCR post-correction: BK-tree + weighted Levenshtein + bigram LM

---

## 17. How to Run

### Windows Installation

```bat
install.bat
```

### Manual Setup

```bash
pip install -r requirements.txt
engine\build.bat          # requires MinGW g++ in PATH
```

### Key Commands

```bash
# Ingest a course folder
python -m brain ingest ./my_slides --course DBS --semester SP26

# Search (hybrid with re-ranking + feedback)
python -m brain query "normalization" --course DBS --mode hybrid --rerank --use-feedback

# Search variants (research-backed)
python -m brain query "normalization" --course DBS --mode hybrid --rrf        # RRF fusion
python -m brain query "normalization" --course DBS --ann lsh --ann-probes 6   # multi-probe LSH

# Train classifiers
python -m brain train --courses DBS OOP

# Evaluate retrieval
python -m brain evaluate

# AI tutor (--no-llm for extractive-only mode)
python -m brain tutor "explain JDBC" --course OOP

# Ask Mode (Ollama must be running)
python -m brain ask "what is 3NF?" --course DBS --model qwen2.5:7b

# Learning analytics (BKT)
python -m brain stats --course OOP

# GUI
streamlit run gui/app.py

# Engine tests
engine\build.bat test
```

---

## 18. Non-Goals (v1)

| Non-goal | Reason |
|---|---|
| Handwriting OCR | Unreliable; separate problem |
| Mobile app | Out of scope; CLI is the graded interface |
| Cloud / sync | Single user, offline by design |
| LLM fine-tuning | Trained models are the topic classifiers |
| Background file watching | On-demand ingestion (v2 P2) |
| Video / audio | Text-bearing documents and images only |
| Multi-user | Single user, single machine |

---

## Component Ownership (PRD §3)

| Component | Implementation |
|---|---|
| Hash table (separate chaining, custom linked lists) | **From scratch (C++)** |
| Inverted index + BM25 scoring | **From scratch (C++)** |
| Trie (autocomplete) | **From scratch (C++)** |
| Binary heap (top-K, weakness) | **From scratch (C++)** |
| KD-tree (vector search) | **From scratch (C++)** |
| LSH (high-dimension comparison) | **From scratch (C++)** |
| AVL tree (vocabulary, comparison study) | **From scratch (C++)** |
| Concept graph + BFS/DFS/Dijkstra/MST/PageRank | **From scratch (C++)** |
| Sorting (heap sort + quick sort) | **From scratch (C++)** |
| Binary serialization + CRC32 | **From scratch (C++)** |
| Chunking + text cleaning | **From scratch (Python)** |
| Evaluation metrics (recall@K, MRR, nDCG, F1, etc.) | **From scratch (Python)** |
| Topic classifiers training (LogReg, SVM, RF) | scikit-learn machinery; training/eval ours |
| MLP neural classifier (training loop + per-epoch curves) | scikit-learn MLPClassifier; training ours |
| PDF/PPTX/DOCX parsing | Libraries (pypdf, python-pptx, python-docx) |
| OCR | Library (Tesseract via pytesseract) |
| Embedding model | Pretrained (sentence-transformers/all-MiniLM-L6-v2) |
| LLM for Ask Mode | External (Ollama), presentation layer only |
| GUI | Thin layer (Streamlit), not graded |

---

*For deeper detail: see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md), [docs/INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md), [docs/DESIGN_V2.md](docs/DESIGN_V2.md), and [Madad_PRD_v2.md](Madad_PRD_v2.md).*
