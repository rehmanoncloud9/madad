# CS250 Demo Runbook — the Engine, standalone

Ten minutes, no Python required on stage (all data is pre-built). Run everything from `E:\Startups\Madad`. Rehearse once the night before; every command below is copy-pasteable.

**Prep (before the demo, once):** `cd engine && build.bat test` — confirms the binary is fresh and 11,000+ checks pass. Have `reports/figures/` open in a folder window for the plots.

---

## 1. Open — what this is (30 s)

"An offline search engine over my actual course materials — 11 courses, 39,000 chunks — where every data structure is built from scratch: no STL containers anywhere. The Python half only produces data files; everything you'll see is C++."

## 2. Instant load = serialization (1 min)

```
engine\build\madad_engine.exe --data data
> use MVC
```

Point out the load line: ~8,300 chunks with embeddings in well under a second — that's the custom binary serialization (version + CRC32 header). Mention: cold rebuild takes ~20 s at 50k; the cache loads 35× faster (`build\bench_load.exe` if asked).

## 3. Keyword search + the baseline story (2 min)

```
> find chain rule partial derivatives
```

Results in ~1 ms. Then the money quote: "the permanent linear-scan baseline answers the same query in ~2 seconds at 10k chunks — the inverted index over my from-scratch hash table is ~1100× faster, and the gap is why inverted indexes exist." (Plot: `keyword_scaling.png`.)

Autocomplete (trie) and did-you-mean (edit distance over the AVL vocabulary):

```
> suggest der
> find derivitive
```

## 4. Semantic + hybrid (1.5 min)

The Engine never embeds text (that's the Brain's job by contract), so semantic queries arrive pre-embedded through the JSON protocol. Demo it from a second window:

```
python -m brain query "how steep is a surface in a given direction" --course MVC --mode hybrid
```

Same C++ Engine doing the search — the Brain only embedded the sentence and spoke the protocol. State the numbers: exact KD-tree k-NN in 13 ms at 10k×384 (budget 100 ms).

**The comparison-study beat (this is the graded analysis):** show `vector_kd_vs_lsh.png`. "At 16 dimensions the KD-tree prunes 99% of the tree. At 384 it visits every node and loses to brute force — the curse of dimensionality, measured. LSH stays flat at 0.36 ms, 36× faster, trading recall (0.56). Both are from scratch; the study is where each survives."

## 5. Graph + quizzes + revision (2 min)

```
> use DBS
> topics
> path er-model normalization
> weakness
> revision
```

Dijkstra learning path over co-occurrence edges (cost 1/weight, lazy-deletion min-heap). Weakness = per-topic averages in a hash map, weakest-K via min-heap; revision pack composes graph BFS + BM25 search + heaps with zero new machinery. *(Needs quiz marks recorded — re-enter with `python -m brain add-quiz` before the demo if `weakness` prints nothing.)*

## 6. Fail-loud (30 s, if time)

Corrupt a byte in a copy of a data file, `use` that course → clean error naming the file and checksum mismatch, no crash.

## 7. Close (30 s)

"Every number I quoted reruns with one command: `build.bat test`, `build.bat bench`, three bench exes, `python scripts/make_plots.py`. The full write-up with complexity analysis is reports/CS250_Engine_Report.md."

---

**If something breaks on stage:** `reindex` rebuilds the course cache; `build.bat` rebuilds the binary; the bench exes prove performance claims independently of the interactive demo.
