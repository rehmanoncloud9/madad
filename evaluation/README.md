# Standing Evaluation Dataset

50 question files (`question_01.json` … `question_50.json`), each shaped:

```json
{"question": "how does normalization reduce redundancy",
 "course": "DBS",
 "expected_chunk_ids": ["3f60209ff5358a1c"],
 "expected_document": "Lectures/2026-03-01/lec3.pdf",
 "expected_topic": "normalization"}
```

`expected_chunk_ids` come from the course's `data/courses/<course>/chunks.jsonl`
(chunk IDs are deterministic across re-ingestions of unchanged content, so
they are stable enough to version here).

Versioned in git — this is the measuring stick for every retrieval change and
the weekly integration test input. Run it with:

```
python -m brain evaluate            # keyword + semantic + hybrid, recall@5 + MRR
python -m brain evaluate --modes keyword
```

Targets (PRD): recall@5 ≥ 0.8 (stretch 0.9); the hybrid vs. keyword-only vs.
vector-only comparison in the report comes from this same run.

**Authoring lessons from the first baseline run** (reports/retrieval_baseline_2026-07-11.txt):

- List **every acceptable chunk** in `expected_chunk_ids`, not just one. Big
  textbooks discuss a topic across dozens of chunks; expecting one exact
  chunk punishes retrieval for finding an equally correct page.
- Prefer questions about **distinctive content** (a specific example, rule,
  or slide) over broad topics ("how do you find eigenvalues" matches
  hundreds of book chunks — recall@5 against one chunk ID is near-random).
- Phrase questions the way you'd actually ask while studying — that's what
  the semantic mode is being graded on.
