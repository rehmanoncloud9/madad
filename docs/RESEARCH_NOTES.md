# Research Notes — What We Adopted and Why

Every retrieval change in this project is grounded in a paper and measured
against the standing evaluation set (`python -m brain evaluate`). This file
maps the research to the code so report writing is honest and cheap.

---

## 1. Reciprocal Rank Fusion (hybrid search)

**Paper:** G. V. Cormack, C. L. A. Clarke, S. Büttcher — *"Reciprocal Rank
Fusion outperforms Condorcet and individual Rank Learning Methods"*, SIGIR
2009.

**Idea:** fuse ranked lists on **rank**, not score:
`RRF(d) = Σ_r weight_r / (k + rank_r(d))`, `k = 60`.

**Why it applies here:** BM25 scores are unbounded and query-dependent;
cosine similarities live in [0, 1]. Any weighted-sum fusion must normalize,
and min-max normalization is fragile (one outlier score compresses the whole
list; single-result lists are arbitrary). The paper shows the trivial
rank-based formula consistently beats both individual systems and learned
fusion of its era with one robust constant. It remains the default hybrid
fusion in Elasticsearch/OpenSearch/Weaviate/Qdrant.

**Where it landed:**
- `engine/src/retrieval/hybrid.{hpp,cpp}` — `fuse_rrf()` alongside the
  classic `fuse()`; selected per query via `fusion.method = "rrf"`
  (+ optional `rrf_k`), contract A.4 additive.
- `brain/engine_client.py` / `brain/__main__.py` — `search(fusion=...)` /
  `query --rrf [--rrf-k K]`.
- Tests: `test_rrf_fusion` (exact-score checks, zero-weight lists,
  scratch-buffer equivalence).

## 2. Multi-Probe LSH (memory-efficient vector recall)

**Paper:** Q. Lv, W. Josephson, Z. Wang, M. Charikar, K. Li — *"Multi-Probe
LSH: Efficient Indexing for High-Dimensional Similarity Search"*, VLDB 2007.

**Idea:** a query whose projection sits close to a hyperplane easily misses
its neighbors' bucket. Instead of buying recall with more hash tables
(memory), probe several buckets per table in a **query-directed order**:
flip the signature bits with the smallest |margin| first, then pairs of the
closest bits. The paper reports equal recall with ~14× fewer hash tables
than basic multi-table LSH.

**Why it applies here:** our LSH stored exactly one bucket per table per
query (recall knob = tables × bits only). Probing costs no extra stored
state — hyperplanes are already resident — so it converts a few cheap extra
bucket lookups into recall, directly improving the memory column of the
KD-tree vs. LSH comparison study.

**Where it landed:**
- `engine/src/vector/lsh.{hpp,cpp}` — `signature_with_margins()`,
  deterministic margin-sorted probing, per-query budget override.
- Protocol: additive `ann_probes` field (1 reproduces single-probe).
- CLI: `query --ann lsh --ann-probes N`.
- Tests: `test_lsh_multiprobe_recall` (multi ≥ single recall on clustered
  data with fewer tables than the single-probe fixture).

## 3. BM25+ lower-bounded term frequency (keyword scoring)

**Paper:** Y. Lv, C. Zhai — *"Lower-bounding term frequency normalization"*
(ICTIR 2011; TOIS 2012). Also adopted by Lucene ≥ 4.4 and Anserini.

**Idea:** plain BM25 lets the document-length normalization push a single
occurrence of a rare term arbitrarily close to zero score in long documents
— an exact match systematically hidden because the chunk happens to be long.
Adding a floor δ to the TF component,
`tf·(k1+1)/(tf + k1·norm) + δ` (δ = 1.0), removes the pathology without
changing ranking behavior elsewhere.

**Where it landed:**
- `engine/src/retrieval/keyword.cpp` — shared `bm25_tf()` used by BOTH the
  inverted index and the linear-scan baseline, so their equality invariant
  (tested at 1e-9) still holds and the benchmark still measures structure,
  not scoring differences.

## 4. BK-tree OCR post-correction (F15)

**Paper:** W. A. Burkhard, R. M. Keller — *"Some approaches to best-match
file searching"*, CACM 16(2), 1973.

**Idea:** a metric tree over Levenshtein distance. Insert walks the child
edge labeled with the distance to the node's word; search visits only
children whose edge label lies in `[d − n, d + n]` (triangle inequality),
pruning most of the dictionary per query — sublinear fuzzy lookups vs. the
linear scan the Engine vocabulary used for zero-result suggestions.

**Where it landed:** `brain/ocr_correct.py` (`BKTree`, `correct_text`) —
conservative policy: only unknown alphabetic tokens ≥4 chars are corrected,
unique nearest neighbor required (ties refuse), digits untouched.

## 5. Pseudo-relevance feedback via Rocchio expansion

**Papers:** Rocchio (1971), as formalized in Manning, Raghavan & Schütze,
*Introduction to Information Retrieval*, ch. 9.

**Idea:** `q_m = α·q₀ + β·mean(D_r) − γ·mean(D_nr)`; PRF assumes the top-k
first-pass docs are relevant (γ=0). Literature defaults α=1.0, β=0.75 kept
as constants of record.

**Where it landed:** `brain/prf.py` (`search_with_prf`) — Brain-side second
pass (the Engine never embeds); `query --prf` on the CLI. Falls back to the
plain result when pass one returns nothing (PRF never manufactures results).

## 6. Partial-credit BKT

**Paper:** Y. Wang, N. T. Heffernan — *"Extending Knowledge Tracing to Allow
Partial Credit: Using Continuous versus Binary Nodes"*, AIED 2013.

**Idea:** quiz quality in [0,1] replaces binary correct/incorrect evidence.
Graded likelihoods interpolate the classic BKT extremes:
`L(q|known) = (1−s)·q + s·(1−q)`, `L(q|unknown) = g·q + (1−g)·(1−q)`; q=1/0
reduce exactly to the binary update. The paper reports significantly better
student-performance prediction than binary BKT.

**Where it landed:** `brain/bkt.py` (`posterior_known_partial`,
`forward_trajectory_partial`, opt-in `knowledge_state(partial_credit=True)`,
CLI `stats --partial-credit`). Parameter fitting stays on the binary
sequence; only the forward pass consumes graded values (documented choice).

## 7. v3 additions — graph ANN, memory modeling, adaptive practice

**HNSW** (`engine/src/vector/hnsw.*`, `ann: "hnsw"`): Yu. A. Malkov &
D. A. Yashunin, *"Efficient and robust approximate nearest neighbor search
using Hierarchical Navigable Small World graphs"*, IEEE TPAMI 42(4), 2018
(arXiv:1603.09320). Multi-layer proximity graph; level = floor(-ln(u)*mL),
mL = 1/ln(M); M=16, M_max0=2M; greedy upper-layer descent then beam search
of width `ef` on layer 0 (`hnsw_ef` protocol field, default 64). Insertion
follows Algorithm 1 faithfully: link through min(L, top)..0, promote the
entry point after linking, and the candidate list W enters the next layer
down. Tests assert recall@10 >= 0.90 vs brute force on clustered data plus
a serialization round-trip.

**FSRS** (`brain/fsrs.py`, `practice --fsrs`): Jarrett Ye, *Free Spaced
Repetition Scheduler* (open-spaced-repetition, 2021); DSR lineage
(Difficulty-Stability-Retrievability, Woźniak's three-component memory
model); FSRS-4.5 power forgetting curve `R(t,S) = (1 + 19t/81S)^-0.5`, so
R(S,S)=0.9 exactly. Post-lapse/post-success stability formulas use the
published default weights; intervals target configurable retention
(default 0.9). Wired into practice as due-first ordering + per-card review
logging in the personal store.

**Elo adaptive practice** (`brain/elo.py`, `practice --adaptive`):
Pelánek et al., *"Elo-based Learner Modeling for the Adaptive Practice of
Facts"*, UMUAI 2017; Klinkenberg, Straatemeier & van der Maas, Computers &
Education 2011. P(correct) = sigmoid(theta - d); both ratings update by
K*(outcome - P). Card selection targets ~75% predicted success — the Maths
Garden sweet spot.

**Bootstrap significance for IR comparisons** (`metrics.paired_bootstrap`,
`evaluate --compare A B`): Smucker, Allan & Carterette, *"A Comparison of
Statistical Significance Tests for Information Retrieval Evaluation"*,
SIGIR 2007 — paired resampling of per-query metric deltas, two-sided p.
Also powers the regression gate (`evaluate --save-baseline/--gate`), the
project's CI drift alarm.

**MMR diversification** (`diversify` protocol field,
`vector/common.cpp mmr_diversify`): Carbonell & Goldstein, *"The Use of MMR,
Diversity-Based Reranking..."*, SIGIR 1998 — lambda*relevance minus
(1-lambda)*max-similarity-to-selected over the fused pool.

**KeyBERT-style keyphrases** (`brain/keywords.py`, `brain keywords`):
Grootendorst, *KeyBERT* (2020) — candidate n-grams scored by embedding
similarity to the document centroid, diversified by MMR.

## 8. Engineering-level efficiency work (no new research)

| Change | File(s) | Effect |
|---|---|---|
| NDJSON batch mode + course cache | `engine/cli/main.cpp`, `engine_client.py`, `evaluation.py` | evaluation pays the index load once per mode instead of once per question |
| Trivially-copyable `Vec` growth via block copy | `core/vec.hpp` | embedding-matrix / postings growth stops move-looping floats |
| Single-hash `get_or_insert` | `core/hash_table.hpp` | build path hashes each miss once instead of twice |
| Reused BM25 accumulator + fusion scratch | `retrieval/keyword.*`, `retrieval/hybrid.*` | repeat queries reset O(results) instead of reallocating O(corpus) |
| Sorted stopwords + binary search; token reserve | `retrieval/tokenizer.cpp` | per-token membership O(log n) |
| Trie byte-sorted edges + binary-search walk; bounded top-k heap | `vocab/trie.cpp` | prefix walks O(log degree); completion sort O(V log k) |
| KD-tree axis selection on bounded samples | `vector/kdtree.cpp` | cold builds stop rescanning every point × dimension per node |
| PageRank ping-pong buffers; lazy reverse prereq index | `graph/concept_graph.*` | 50 fewer allocations per PageRank call; scheduler's N-topic prereq fan-out drops from O(V(V+E)) to near-linear after the first query |
| Snippet fold-buffer reuse | `retrieval/keyword.cpp` | k results per query cost ~zero allocations after the first |

## 8. Brain-side AI improvements

- **Content-addressed embedding disk cache** (`brain/features.py`):
  sha1(model+text) → `.npy` under `data/cache/embeddings/`; tagging, ranking,
  tutoring, and evaluation re-embed overlapping corpora constantly, and this
  makes every repeated text free. Best-effort by design: any cache failure
  degrades to a recompute, never an error.
- **Class-balanced classifiers** (`brain/classification.py`): LogReg/SVM/
  RF train with balanced class weights — real label sets skew, and accuracy
  hides rare-topic collapse that macro-F1 exposes.
- **Batched evaluation**: all questions per mode through one Engine process.
- **Ask Mode missing-file degradation**: a missing chunks file now falls back
  to snippet-only context instead of crashing the answer; corrupt files
  still fail loud (checksum/version).
- **Citation validation + session memory**: answers carry a machine-checkable
  `citations` verdict; follow-up questions replay the last 3 turns so
  referents resolve (`brain/session.py`).
- **Evaluation upgrade**: MAP, precision@k, hit rate, latency p50/p95 per
  mode; an `rrf` A/B mode against weighted hybrid; `--save` to reports/.

---

*Measurement discipline: any future change to these paths must run
`engine\build.bat test`, `python -m unittest discover -s brain/tests`, and
`python -m brain evaluate` before landing.*
