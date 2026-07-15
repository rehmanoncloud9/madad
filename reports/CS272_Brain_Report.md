# Madad Brain — CS272 AI Project Report

**Deliverable:** the Python AI half of Madad, an offline semantic study-search system. The Brain owns parsing, cleaning, chunking, feature extraction, **trained topic classifiers**, and a **from-scratch evaluation suite**; the C++ search engine is a separate CS250 deliverable. The halves share nothing but versioned interface files and a JSON subprocess protocol, and each demos standalone.

**Grounding:** everything below runs on real course material — 11 courses ingested from the author's actual study folders into **39,000+ chunks** (PDF, PPTX, DOCX, and images via Tesseract OCR with word-confidence capture; chunks under 60 mean confidence are flagged and excluded from ranking unless explicitly requested). The two classifier courses are **DBS** (Database Systems, 207 labeled chunks, 7 topics) and **OOP** (Object-Oriented Programming, 177 labeled chunks, 14 topics).

*Reproduce any number:* `python -m brain train --courses <c>` (classifiers + report), `python -m brain evaluate` (retrieval), `python scripts/make_plots.py` (all figures). Training is seeded and deterministic.

---

## 1. Pipeline: from lecture folder to features

1. **Parsing** — pluggable per-format parsers (pypdf / python-pptx / python-docx) keep page/slide provenance per unit; unparseable files are reported by name, never skipped silently.
2. **Cleaning + chunking (from scratch)** — bullet/whitespace collapsing, hyphenated line-break joining, control-char stripping; chunks split at page/slide boundaries and packed to ~300 words at sentence boundaries, with deterministic SHA1 chunk IDs so re-ingestion is idempotent.
3. **Features** — TF-IDF (persisted vocabulary, shared with the Engine via the interface contract) and 384-dim sentence embeddings (`all-MiniLM-L6-v2`, running locally; the dimension is never hard-coded — it is data read from file headers).
4. Everything is written as versioned, CRC32-checksummed interface files; 38 unit tests cover the pipeline, including corruption and idempotency cases.

## 2. Labeling methodology (and disclosure)

The seed set was built with an interactive labeling CLI (`python -m brain label`) that shows each chunk and records topic choices crash-safely to `labels/<course>.jsonl`, versioned in git *with the labeled text snapshot* so every label is auditable.

**Disclosure:** the 384 seed labels were assigned by an AI coding assistant under the author's direction and topic scheme, then spot-reviewed by the author. Labels are individually auditable in `labels/`. Topic taxonomies (7 DBS / 14 OOP topics) were chosen from the course syllabi.

Splits are stratified per class with a fixed seed: DBS 165 train / 42 test, OOP 141 train / 36 test.

## 3. Metrics: implemented from scratch

Per the course requirement, no metric libraries were used. `brain/metrics.py` implements accuracy, per-class precision/recall/F1, macro-F1, confusion matrix, recall@K, reciprocal rank, and MRR — all unit-tested against hand-computed cases, including degenerate classes (zero predictions for a class must yield F1 = 0, not a crash). scikit-learn is used only to *train* models, never to score them.

## 4. Model comparison

Six trained models (LogReg, SVM, Random Forest × TF-IDF/embedding features), a 120-epoch MLP on TF-IDF, and the required no-training **embedding-centroid baseline** (cosine to per-class mean embedding), all evaluated on the same held-out split with the from-scratch metrics.

![DBS classifiers](figures/classifiers_DBS.png)
![OOP classifiers](figures/classifiers_OOP.png)

| model | DBS acc | DBS macro-F1 | OOP acc | OOP macro-F1 |
|---|---|---|---|---|
| SVM (embeddings) | 0.905 | 0.737 | **0.806** | 0.623 |
| SVM (TF-IDF) | **0.905** | **0.737** | 0.722 | 0.597 |
| MLP (TF-IDF) | 0.905 | 0.727 | 0.694 | 0.592 |
| **centroid baseline** | 0.905 | 0.730 | 0.722 | **0.669** |
| LogReg (embeddings) | 0.786 | 0.403 | 0.611 | 0.325 |
| RF (embeddings) | 0.738 | 0.424 | 0.667 | 0.457 |
| RF (TF-IDF) | 0.667 | 0.241 | 0.583 | 0.372 |
| LogReg (TF-IDF) | 0.619 | 0.156 | 0.472 | 0.240 |

**Reading the table honestly.** DBS (7 well-separated topics) is nearly saturated: four methods tie at 90.5%, *including the training-free baseline* — with topics this distinct, class centroids in embedding space are already enough, and the interesting comparison collapses. OOP is the discriminative test: 14 finer-grained topics with heavy vocabulary overlap (`inheritance` vs `polymorphism` vs `classes-objects`). There the trained SVM on embeddings **beats the centroid baseline by 8.4 points** (0.806 vs 0.722) — the clearest evidence that training adds value over geometry. Both courses beat their targets (≥75% required: DBS 90.5% also beats the 85% stretch; OOP 80.6%).

Two consistent patterns: (a) embedding features beat TF-IDF for every model on OOP — semantic features matter once topics share vocabulary; (b) LogReg/RF trail badly in macro-F1 because they collapse small classes into the majority topic (visible as a `java-basics` column smear in their confusion matrices), while max-margin SVM resists this on ~10 examples per class.

![OOP confusion](figures/confusion_OOP.png)

The production tagger's confusion matrix (OOP, SVM on embeddings) shows the residual errors are semantically adjacent pairs — `polymorphism → inheritance`, `interfaces → collections-generics`, `uml → classes-objects` — exactly the mistakes a human grader would half-forgive.

## 5. MLP training curves

![DBS MLP](figures/mlp_curves_DBS.png)
![OOP MLP](figures/mlp_curves_OOP.png)

The MLP (scikit-learn `partial_fit` loop, per-epoch loss and train/validation accuracy recorded for 120 epochs) reaches 99.4% train / 90.5% val on DBS, and 100% train / 69.4% val on OOP — a textbook overfitting gap on 141 training examples across 14 classes. The curves make the diagnosis visible: OOP validation accuracy plateaus around epoch 40 while training accuracy climbs to 100%. With ~10 examples per class, the fix is more labels, not more epochs; this motivates the correction-feedback loop in §7.

## 6. Retrieval evaluation (from-scratch recall@5 / MRR, real Engine in the loop)

The standing evaluation set is versioned in `evaluation/` (23 questions authored from the real corpus across 10 courses, growing toward 50; each names its expected chunks, document, and topic). `python -m brain evaluate` embeds each question, drives the *actual* C++ Engine through the subprocess protocol, and scores results with the from-scratch IR metrics.

![retrieval baseline](figures/retrieval_baseline.png)

| mode | recall@5 | MRR |
|---|---|---|
| keyword (BM25) | 0.441 | 0.465 |
| semantic (k-NN) | 0.497 | 0.437 |
| **hybrid (fused)** | 0.475 | **0.521** |

Hybrid has the clearly best MRR while semantic edges recall — keyword and semantic modes miss *different* questions (keyword fails paraphrased questions like `question_02`; semantic fails rare-token questions like `question_10` and `question_22`, where PDF ligature noise degrades the chunk's embedding more than its token stream), and min-max-normalized score fusion recovers ranking quality from both. The 0.8 recall target is not yet met, and the numbers *dropped* as the set grew from 10 to 23 questions — the newer questions deliberately target large multi-thousand-chunk textbooks where many correct-but-unlisted chunks crowd out the listed ones. That is the honest reading of recall against an incomplete gold set, and it is why **no fusion tuning will be done against 23 questions** — the set grows to 50 first (authoring lessons are documented in `evaluation/README.md` and in each dated baseline in `reports/`, e.g. `question_08` shows that a single worked example in a 6,000-chunk textbook is a needle no ranker should be expected to find at k=5).

## 7. The classifier in production: auto-tagging with correction survival

The winning tagger (SVM on embeddings) is wired into ingestion: `python -m brain tag` (also automatic post-ingest) writes `topics.json` with provenance for every chunk — DBS: 691 chunks / 7 topics; OOP: 4,324 chunks / 14 topics. A temperature-scaled softmax over SVM margins adds a secondary topic when the runner-up clears 0.30, which feeds the Engine's concept-graph co-occurrence edges.

Two properties are unit-tested because they matter for a study tool: **manual corrections always override predictions and survive re-tagging** (labels are the source of truth; a contradicting label wins forever), and re-running tagging is idempotent. Corrections also grow the training set, closing the loop on §5's diagnosis.

## 8. Ask Mode (bonus layer, not the contribution)

A thin RAG demo over the retrieval system: hybrid search retrieves chunks, a local Ollama model answers *only* from them with mandatory `[n]` citations, and the sources list is printed from the actually-retrieved chunks regardless of what the LLM claims. Hard rules, unit-tested: no retrieval ⇒ refusal (the LLM is never called), empty answers fail loud, and the feature degrades gracefully to plain search when Ollama is absent. The retrieval system remains the innovation; Ask Mode is presentation.

## 9. Summary against targets

| Requirement | Target | Result |
|---|---|---|
| Labeled seed set | ≥300 items, 2 courses | 384 items (207 DBS / 177 OOP), auditable in git |
| Classifier accuracy | ≥75% | DBS 90.5% (stretch 85% ✅), OOP 80.6% ✅ |
| Beat the untrained baseline | — | +8.4 pts on OOP (0.806 vs 0.722) |
| Metrics from scratch | all | accuracy, P/R/F1, confusion, recall@K, MRR — unit-tested |
| MLP with curves | per-epoch | 120 epochs, loss + train/val accuracy recorded |
| Retrieval eval | recall@5 ≥0.8 | 0.48 hybrid (best MRR 0.52) on the 23-question set — set must reach 50 before tuning |
