# Topic Classifier Comparison (2026-07-11T14:24:24Z)

Courses: DBS, OOP — 21 train / 7 test, 5 topics

| Model | Accuracy | Macro F1 |
|---|---|---|
| logreg_tfidf **(best)** | 0.571 | 0.145 |
| logreg_embeddings | 0.571 | 0.145 |
| svm_tfidf | 0.571 | 0.145 |
| svm_embeddings | 0.571 | 0.160 |
| random_forest_tfidf | 0.571 | 0.145 |
| random_forest_embeddings | 0.571 | 0.145 |
| mlp_tfidf | 0.571 | 0.160 |
| centroid_baseline | 0.429 | 0.314 |

Target: >=0.75 accuracy (stretch 0.85). Best: logreg_tfidf.
