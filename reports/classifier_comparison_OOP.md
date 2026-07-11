# Topic Classifier Comparison (2026-07-11T19:34:20Z)

Courses: OOP — 141 train / 36 test, 14 topics

| Model | Accuracy | Macro F1 |
|---|---|---|
| svm_embeddings **(best)** | 0.806 | 0.623 |
| svm_tfidf | 0.722 | 0.597 |
| centroid_baseline | 0.722 | 0.669 |
| mlp_tfidf | 0.694 | 0.592 |
| random_forest_embeddings | 0.667 | 0.457 |
| logreg_embeddings | 0.611 | 0.325 |
| random_forest_tfidf | 0.583 | 0.372 |
| logreg_tfidf | 0.472 | 0.240 |

Target: >=0.75 accuracy (stretch 0.85). Best: svm_embeddings.
