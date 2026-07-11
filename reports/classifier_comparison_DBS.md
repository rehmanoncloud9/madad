# Topic Classifier Comparison (2026-07-11T19:32:41Z)

Courses: DBS — 165 train / 42 test, 7 topics

| Model | Accuracy | Macro F1 |
|---|---|---|
| svm_tfidf **(best)** | 0.905 | 0.737 |
| svm_embeddings | 0.905 | 0.737 |
| mlp_tfidf | 0.905 | 0.727 |
| centroid_baseline | 0.905 | 0.730 |
| logreg_embeddings | 0.786 | 0.403 |
| random_forest_embeddings | 0.738 | 0.424 |
| random_forest_tfidf | 0.667 | 0.241 |
| logreg_tfidf | 0.619 | 0.156 |

Target: >=0.75 accuracy (stretch 0.85). Best: svm_tfidf.
