# Standing Evaluation Dataset

50 question files (`question_01.json` … `question_50.json`), each with:
question text, expected chunk IDs, expected document, expected topic.

Versioned in git — this is the measuring stick for every retrieval change and
the input to the weekly integration test (evaluation suite → real Engine via
the JSON query protocol). Built in Phase 4 once real course material is
ingested; see docs/TASKS.md.
