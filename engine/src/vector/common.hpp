// Madad Engine — shared vector-search pieces: cosine-ready normalization,
// distances, and the exact brute-force baseline every approximate/pruned
// method is validated and benchmarked against.
//
// Convention: all vector-search structures operate on L2-normalized copies of
// the embeddings, so Euclidean distance is monotonic with cosine similarity
// (for unit vectors: cos = 1 − d²/2). Reported scores are cosine similarity.
// The embedding dimension is data from the file header — never a constant.
#pragma once

#include <cstdint>

#include "../core/vec.hpp"
#include "../retrieval/keyword.hpp"  // ScoredDoc, top_k

namespace madad {

// Contiguous row-major matrix of L2-normalized vectors.
struct NormalizedVectors {
    Vec<float> data;
    uint32_t count = 0;
    uint32_t dimension = 0;

    void build(const float* raw, uint32_t n, uint32_t dim);
    const float* row(uint32_t i) const {
        return data.begin() + static_cast<size_t>(i) * dimension;
    }
};

double dot(const float* a, const float* b, uint32_t dim);
double squared_l2(const float* a, const float* b, uint32_t dim);

// Normalize `v` in place; zero vectors are left as-is.
void normalize(float* v, uint32_t dim);

// cos = 1 − d²/2 for unit vectors.
inline double cosine_from_squared_l2(double d2) { return 1.0 - d2 / 2.0; }

// Exact k-NN by full scan — the semantic-search analogue of the linear-scan
// baseline; permanent, for correctness checks and the benchmark story.
Vec<ScoredDoc> brute_force_knn(const NormalizedVectors& vectors,
                               const float* unit_query, size_t k);

// Maximal Marginal Relevance selection (Carbonell & Goldstein, SIGIR 1998):
// greedily build a result set trading relevance against redundancy — each
// pick maximizes λ·rel(d) − (1−λ)·max cosine(d, already-picked). `ranked`
// must be score-descending; relevance is normalized by the top score so
// both terms live in [0, 1]. Deterministic.
Vec<ScoredDoc> mmr_diversify(const Vec<ScoredDoc>& ranked,
                             const NormalizedVectors& vectors,
                             double lambda, size_t k);

}  // namespace madad
