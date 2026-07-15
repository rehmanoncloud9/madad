# CS272 Demo Runbook — the Brain, standalone

Ten minutes. Run from `E:\Startups\Madad`. The Brain's story: real data in, trained classifiers beating a baseline, everything measured with from-scratch metrics.

**Prep:** `python -m unittest discover -s brain/tests` green (OCR tests auto-skip without Tesseract); have `reports/figures/` open.

---

## 1. Open — grounding (1 min)

"Everything here runs on my real course folders — 11 courses, 39,000+ chunks from PDF/PPTX/DOCX and OCR'd images. The graded work is the trained topic classifiers and the from-scratch evaluation suite; scikit-learn trains models, but every metric — accuracy, P/R/F1, confusion matrices, recall@K, MRR — is implemented and unit-tested by hand."

## 2. Ingestion with honest reporting (1.5 min)

```
python -m brain ingest "D:\Study Material\Semester 2\DBS" --course DBS
```

Point at the per-file report scrolling by: parsed / failed-by-name / OCR-with-confidence / unsupported-aggregated / skipped node_modules. "Nothing disappears silently. Low-confidence OCR chunks get flagged and excluded from ranking by default." Re-running is idempotent and never touches user data (quiz marks survive).

## 3. The classifier centerpiece (3 min)

```
python -m brain train --courses OOP
```

While it trains (~1 min), show `classifiers_OOP.png`: "Eight models on the same held-out split. DBS saturates at 90.5% — even the training-free centroid baseline gets there, which is itself a finding: 7 well-separated topics need no training. OOP is the real test: 14 overlapping topics, and the trained SVM on embeddings beats the baseline by 8.4 points, 0.806 vs 0.722."

Then `confusion_OOP.png`: "The residual errors are semantically adjacent — polymorphism confused with inheritance. And `mlp_curves_OOP.png` is a textbook overfitting diagnosis: 100% train, 69% validation on 10 examples per class; the fix is labels, not epochs."

Labeling disclosure (say it before being asked): 384 seed labels, assigned with an AI assistant under my topic scheme, every label auditable in `labels/` with its text snapshot, versioned in git.

## 4. The classifier in production (1.5 min)

```
python -m brain tag --course DBS
```

Auto-tags every chunk with provenance; manual labels always win and survive re-tagging (unit-tested). Tags feed the Engine's concept graph — that's the bridge between the two course projects, crossing only through versioned interface files.

## 5. Retrieval evaluation (2 min)

```
python -m brain evaluate
```

From-scratch recall@5/MRR, driving the *real* C++ Engine through the JSON protocol — this is an integration test, not a mock. Show `retrieval_baseline.png`: hybrid has the best MRR and ties the best recall because keyword and semantic miss different questions. "Recall went *down* when I grew the set from 10 to 18 questions — the new ones target thousand-page textbooks where correct-but-unlisted chunks crowd out listed ones. That's why I won't tune fusion until the set reaches 50: tuning against 18 questions is overfitting the exam."

## 6. Ask Mode kicker (1 min, only if time — start Ollama beforehand)

```
python -m brain ask "what is normalization and why do we need it" --course DBS --model qwen2.5:7b
```

"Retrieval-augmented answer from a local LLM, citations mandatory, sources printed from what was actually retrieved. If retrieval returns nothing, it refuses — the LLM is never called. The retrieval system is the contribution; this is a demo of composing it."

## 7. Close

"One command reruns anything I claimed: train, evaluate, make_plots. Full write-up: reports/CS272_Brain_Report.md."

---

**Failure modes:** no Tesseract → image files fail loud by name, demo continues; no Ollama → Ask Mode prints a clean pointer and you skip §6; slow first embed → the model download already happened in prep.
