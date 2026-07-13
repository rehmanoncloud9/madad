# Madad Engine — CS250 Data Structures Project Report

**Deliverable:** the C++ search engine half of Madad, an offline semantic study-search system for university course material. This report covers only the Engine; the Python ingestion/AI half (Brain) is a separate CS272 deliverable, and the two communicate exclusively through versioned interface files and a JSON-over-stdin/stdout protocol (`docs/INTERFACE_CONTRACT.md`). The Engine demos standalone against pre-ingested data.

**Environment for all measurements:** AMD Ryzen 5 4500U, 16 GB RAM, Windows 11, MinGW g++ 6.3.0, `-std=c++14 -O2`. Every number below is reproducible with one command (listed per section). Synthetic corpora are used for controlled scaling tiers and are disclosed as such; the real corpus (11 courses, 39,151 chunks ingested from actual course material) backs the end-to-end demos.

---

## 1. From-scratch component inventory

Per the course rules, every graded data structure is implemented from scratch — no STL containers or algorithms anywhere in the Engine (strings and stream I/O only). `engine/src/core/vec.hpp` provides the only dynamic array (`Vec<T>`), used everywhere a container is needed.

| Structure | File | Used for | Key operations (complexity) |
|---|---|---|---|
| Dynamic array `Vec<T>` | core/vec.hpp | universal container | amortized O(1) push, O(1) index |
| Singly linked list | core/list.hpp | hash-table chains | O(1) prepend, O(chain) find |
| Doubly linked list | core/list.hpp | query history | O(1) push/pop both ends |
| Hash table (FNV-1a, separate chaining) | core/hash_table.hpp | inverted index, vocab, dedup maps | O(1) avg find/insert; rehash by node relink |
| Binary heap (comparator-parameterized) | core/heap.hpp | top-K results, Dijkstra PQ, weakest-K, assessment queue | O(log n) push/pop, O(k log n) top-K |
| Quicksort (median-of-3) + heapsort | core/sort.hpp | result ranking | O(n log n) avg / O(n log n) worst |
| Queue | core/queue.hpp | BFS frontier | O(1) enqueue/dequeue |
| Inverted index + BM25 | retrieval/keyword.* | keyword search | O(q · postings) query |
| Trie | vocab/trie.* | autocomplete | O(prefix + suggestions) |
| BST → AVL | vocab/search_tree.hpp | vocabulary comparison study | O(log n) guaranteed (AVL) |
| KD-tree | vector/kdtree.* | exact k-NN | O(log n) low-dim, degrades high-dim (§4) |
| LSH (random hyperplane, 8 tables × 12 bits) | vector/lsh.* | approximate k-NN | O(tables · bucket) |
| Concept graph + BFS/DFS/Dijkstra | graph/concept_graph.* | topic navigation, learning paths | Dijkstra O((V+E) log V) |
| Binary serialization (BinWriter/BinReader) | io/course_cache.* | <1 s index loads | O(bytes), CRC32-checked |
| CRC32 (slicing-by-8) | core/crc32.* | every interface + cache file | O(bytes) |

A linear-scan search baseline is kept permanently (`retrieval/keyword.cpp`) as the comparison story — it is the "what if we had no data structures" control.

Correctness: **11,029 assertion checks pass** (`engine\build.bat test`), covering every structure directly plus end-to-end protocol tests, corrupt-file rejection, and cross-course state isolation.

## 2. Keyword search: inverted index vs linear scan

*Reproduce: `engine\build.bat bench` → `reports/bench_raw/keyword.txt`; figure: `figures/keyword_scaling.png`*

![indexed vs linear](figures/keyword_scaling.png)

| chunks | indexed median | linear median | speedup | budget |
|---|---|---|---|---|
| 1,000 | 0.17 ms | 199.9 ms | 1165× | <50 ms ✅ |
| 10,000 | 2.04 ms | 2252 ms | 1102× | <50 ms ✅ |
| 50,000 | 9.35 ms | 10,945 ms | 1171× | <50 ms ✅ (target ≥50× beaten by 23×) |

**Measured vs theoretical.** The linear scan recomputes TF against every chunk: O(n) per query, and the measured times scale almost exactly linearly (200 ms → 2.25 s → 10.9 s across 1k → 10k → 50k). The inverted index touches only the postings lists of the query terms, so its growth tracks postings length, not corpus size — the measured 0.17 → 2.0 → 9.3 ms growth reflects postings lists growing with the corpus while the constant ~1100× gap to the baseline holds. BM25 (k1 = 1.2, b = 0.75) is computed on the postings walk; the top-K results are served through the from-scratch max-heap, never a full sort of all scored chunks.

## 3. Vocabulary structures: hash table vs trie vs AVL (and why BSTs need balancing)

*Reproduce: `build\bench_vocab.exe` → `reports/bench_raw/vocab.txt`; figures: `vocab_lookup.png`, `bst_vs_avl_height.png`, `sorts.png`*

![lookup comparison](figures/vocab_lookup.png)

| structure | build (20k terms) | lookup | memory note |
|---|---|---|---|
| hash table | 11.1 ms | **0.098 µs** | 32,768 buckets |
| trie | 23.1 ms | 0.485 µs | 78,552 nodes ≈ 3.0 MB — priciest, but the only one that answers *prefix* queries |
| AVL | 15.7 ms | 0.654 µs | height 15 on sorted insert |

Each structure wins its own job: the hash table is the raw-lookup king (O(1) average) and backs the inverted index; the trie costs ~5× per exact lookup but supports autocomplete — measured **3.8 ms** for prefix → 5 suggestions against a 10 ms budget; the AVL gives ordered iteration with guaranteed O(log n).

![BST vs AVL](figures/bst_vs_avl_height.png)

The degenerate-BST exhibit is the motivation for balancing: inserting the same 20k terms in sorted order gives a plain BST of **height 20,000** (a linked list, ~5.0 s to build because each insert walks the whole spine) vs the AVL's **height 15** (theory: ⌈1.44 · log₂(20001)⌉ ≈ 21 bound, log₂(20000) ≈ 14.3).

![sorts](figures/sorts.png)

Ranking sorts head-to-head at 200k scores: quicksort (median-of-3) beats heapsort on random data (46 vs 85 ms) and demolishes it on sorted/reverse inputs (7 vs ~50 ms) where median-of-3 picks near-perfect pivots. Heapsort's value is the guaranteed O(n log n) worst case — quicksort with a bad pivot scheme would be O(n²), which is exactly why median-of-3 was chosen.

## 4. KD-tree vs LSH: the curse of dimensionality (comparison study)

*Reproduce: `build\bench_vector.exe` → `reports/bench_raw/vector.txt`; figure: `vector_kd_vs_lsh.png`*

![kd vs lsh](figures/vector_kd_vs_lsh.png)

At 10,000 vectors (cosine similarity over normalized embeddings, avg of 30 queries, k = 10):

| dim | KD-tree (exact) | LSH | brute force | LSH recall@10 |
|---|---|---|---|---|
| 16 | ~0.00 ms (113 nodes visited) | 0.10 ms | 0.80 ms | 1.00 |
| 64 | 1.47 ms (1,186 visited) | 0.16 ms | 1.99 ms | 0.98 |
| 384 | **13.2 ms (2,047 visited)** | **0.36 ms** | 11.7 ms | 0.56 |

**This degradation is the analysis, not a bug.** At 16 dimensions the KD-tree's pruning works as designed: it visits ~1% of nodes and is effectively free. As dimension grows, the bounding-hypersphere test prunes almost nothing — at 384 dimensions it visits every leaf region (2,047 of 2,047 internal nodes) and becomes *slower than brute force* because it pays tree-traversal overhead for zero pruning. This is the classic curse of dimensionality: the volume argument says that in high dimensions all points are nearly equidistant, so no axis-aligned split can rule out subtrees.

LSH is the engineered answer: random-hyperplane signatures (8 tables × 12 bits, hyperplanes regenerated from a stored seed rather than serialized) keep query time flat (~0.36 ms, **36× faster than exact search** at 384 dims) by exactly scoring only the candidates that collide in some table — at the cost of candidate recall (0.56 at k=10). Because the production budget (<100 ms at 10k) is met even by exact search at 384 dims, Madad defaults to the exact KD-tree and exposes LSH through the `ann` protocol field — the right trade-off flips only at corpus scales beyond a single semester, which is exactly what the study demonstrates.

## 5. Binary serialization: <1 s course switching

*Reproduce: `build\bench_load.exe` → `reports/bench_raw/load.txt`; figure: `load_times.png`*

![load times](figures/load_times.png)

| chunks × 384 dims | cold rebuild | serialize | warm load | speedup |
|---|---|---|---|---|
| 20,000 | 6.78 s | 152 ms | **222 ms** | 30.5× |
| 50,000 | 19.4 s | 449 ms | **551 ms** | 35.2× (<1 s budget ✅) |

Every index structure (chunk table, inverted index, KD-tree, LSH) serializes into one per-course `engine_index.bin` via from-scratch `BinWriter`/`BinReader` with a version + CRC32 header. Staleness is detected by peeking the source interface-file checksums stored in the cache header; a stale or corrupt cache falls back to a rebuild — never a crash, never a silently wrong index. Hitting the budget required two optimizations found by profiling: slicing-by-8 CRC32 (8 bytes per table step instead of 1) and bulk `memcpy` embedding loads.

## 6. Concept graph

Topics become vertices; an undirected edge connects two topics whenever tagged chunks share them, weighted by co-occurrence count (traversal cost = 1/weight, so strongly related topics are "close"). Manual prerequisite edges load from `concept_graph.json` with provenance. BFS (on the from-scratch queue) powers "related topics" and revision-pack expansion; Dijkstra (lazy-deletion min-heap) renders learning paths, e.g. on real DBS tags: `er-model → sql → normalization`, cost 1.17. These structures are exercised by the P1 weakness/revision features, which compose the graph, hash maps, heaps, and BM25 search with no new machinery — evidence the structures generalize.

## 7. Engineering rules that shaped the code

- **Fail loud:** every file carries format version + CRC32; corrupt, truncated, or version-mismatched inputs produce a clear error naming the file. Unit tests cover each rejection path.
- **Idempotent, isolated state:** switching courses clears every structure (a real bug found by test — postings/buckets/trie merged across courses before `clear()` existed).
- **MinGW 6.3 constraints:** C++14 only, msvcrt `printf` lacks `%zu`/`%lld` (worked around with `%lu` + casts), plain `build.bat` instead of CMake.
- **One-command everything:** `build.bat` (build), `build.bat test` (11,029 checks), `build.bat bench` + three bench exes (all numbers above), `python scripts/make_plots.py` (all figures).

## 8. Summary of budget compliance

| Requirement | Budget | Measured | Margin |
|---|---|---|---|
| Keyword search @10k | <50 ms | 2.0 ms | 25× |
| Semantic search @10k×384 | <100 ms | 13.2 ms exact / 0.4 ms LSH | 7×–250× |
| Autocomplete | <10 ms | 3.8 ms | 2.6× |
| Index load @50k | <1 s | 551 ms | 1.8× |
| Indexed vs linear @50k | ≥50× | 1171× | 23× over target |
