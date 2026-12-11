# Results

[Home](../../README.md) / Guide

Every number, where it came from, and what it does not prove. Tests ran on a laptop with a Ryzen 5 4500U and no graphics card in use, unless a report says otherwise.

## Summary

| Question | Answer | Trust it? |
|---|---|---|
| Does it sort ordinary folders into courses? | 16 of 16 | Yes, for folders. 6 courses were unseen |
| Does it sort a pile with no folders? | Partly | It is a suggestion to review |
| Does it catch unsupported sentences? | 28 of 30 | Small set, written by us |
| Is search fast? | 2 ms by words, under 14 ms by meaning | Yes, at 10,000 passages |
| Is search accurate? | Recall@5 of 0.44 to 0.50 | Below our target of 0.80 |
| Does the planner beat SM-2? | **No** | Simulation only |
| Does Madad raise marks? | **Not measured** | Nobody has tested it |

---

## Sorting courses

ARI is agreement with the true grouping: 1 is perfect, 0 is chance. Purity is the share of files in their group's main course.

| Test | Files | Found | ARI | Purity |
|---|---|---|---|---|
| Folders, tuned on | 434 | 10 of 10 | 1.000 | 1.000 |
| **Folders, unseen** | 359 | 6 of 6 | 1.000 | 1.000 |
| Pile, unseen | 359 | 9 for 6 | 0.601 | 0.915 |
| Small pile, unseen | 48 | 7 for 6 | 0.686 | 0.973 |
| Small pile, renamed, unseen | 48 | 6 for 6 | 0.664 | 0.895 |

**Eight messy semesters**, 17 courses, 219 study files and 60 others, before and after the work of 11 December 2026:

| | Before | After |
|---|---|---|
| Right course | 165 of 219 | 218 of 219 |
| Right semester | 0 of 219 | 218 of 219 |
| Other files kept out | Some became courses | 58 of 58 checked |
| First reading, 207 documents | 250 s | 90 s |

This folder was looked at while improving, so it is not an unseen test.

**Filing one file** (research model, held-out files): 96.3% of 54 with no text in common with training, 95% interval 87 to 99. A filename-only rule scored 53.7%.

## Trusting answers

60 sentences written by hand, never used for training:

| Checker | Right |
|---|---|
| Our trained network | 28 of 60 |
| **Number check and strict judge, shipped** | **58 of 60** |

The shipped one kept 30 of 30 true sentences and caught 28 of 30 false ones. The trained network reached 95% on its own made-up test, which is the lesson: it had learned to spot copying, not truth.

## Quizzes

| Source | Good | Shipped? |
|---|---|---|
| Questions the model wrote | 14 of 40 | No |
| Those that passed all our checks | 0 of 2 | No |
| Definitions from notes | 39 of 50 | Yes, with rules tightened since |
| Computed, 44 generators | Matched independent code on 200 seeds each | Yes |

The first three rows were judged by an AI labeller, not a person.

## Search speed

| Task | Budget | Measured |
|---|---|---|
| Words, 10,000 passages | 50 ms | 2.0 ms |
| Words, 50,000 passages | none | 9.4 ms, against 10.9 s for a plain scan |
| Meaning, 10,000 passages | 100 ms | 13.2 ms exact, 0.4 ms approximate |
| Autocomplete | 10 ms | 3.8 ms |
| Loading 50,000 passages | 1 s | 0.55 s |

**The curse of dimensionality**, at 10,000 vectors:

| Dimensions | KD-tree | LSH | Scan | LSH recall@10 |
|---|---|---|---|---|
| 16 | about 0 ms | 0.10 ms | 0.80 ms | 1.00 |
| 64 | 1.47 ms | 0.16 ms | 1.99 ms | 0.98 |
| 384 | **13.2 ms** | **0.36 ms** | 11.7 ms | **0.56** |

At 384 dimensions the KD-tree is slower than a scan, and fast LSH misses nearly half. HNSW was added afterwards for this reason.

## Search accuracy

23 questions, five results each:

| Mode | Recall@5 | MRR |
|---|---|---|
| Words | 0.441 | 0.465 |
| Meaning | 0.497 | 0.437 |
| Hybrid | 0.475 | 0.521 |

Measured in July 2026 on the Engine alone, before Studio added its own routing and ordering.

## Topic classifiers

| Course | Best model | Accuracy | Macro F1 | Test size |
|---|---|---|---|---|
| Databases | SVM on TF-IDF | 0.905 | 0.737 | 42 |
| OOP | SVM on vectors | 0.806 | 0.623 | 36 |

On Databases a simple centroid matched the best accuracy.

## Memory

Simulated students who forget by a different theory (ACT-R), so Madad could not cheat. Recall on exam day:

| Setting | Madad | SM-2 | Cram in the last 3 days |
|---|---|---|---|
| 30 topics, 7 days | 0.354 | 0.354 | **0.447** |
| 40 topics, 14 days | 0.380 | 0.380 | **0.556** |
| 60 topics, 30 days | 0.524 | 0.535 | **0.801** |
| 80 topics, 60 days | 0.575 | 0.618 | **0.861** |

A month later, at 60 days:

| Madad | SM-2 | Cram |
|---|---|---|
| 0.374 | **0.398** | 0.212 |

Cramming wins on the day and loses a month later. Madad ties SM-2 over short spans and is slightly worse over long ones. We claim no better scheduler. The percentages inside the app are forecasts.

## Tests

| Suite | Result |
|---|---|
| Python | 623 tests passed, 1 skipped |
| Engine | 11,237 checks passed |

## Not tested

- Whether students learn more.
- Other universities' notes, or notes not in English.
- Laptops slower than ours.
- Against NotebookLM, ChatGPT or Anki. We make no claim of being better.

Raw reports are in [`reports/`](../../reports).
