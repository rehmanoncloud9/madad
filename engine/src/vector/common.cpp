#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace madad {

void NormalizedVectors::build(const float* raw, uint32_t n, uint32_t dim) {
    count = n;
    dimension = dim;
    data.resize(static_cast<size_t>(n) * dim);
    // One bulk copy — an element loop over a 50k×384 matrix costs real
    // milliseconds inside the <1 s load budget.
    if (n && dim)
        std::memcpy(data.begin(), raw, static_cast<size_t>(n) * dim * sizeof(float));
    for (uint32_t r = 0; r < n; ++r)
        normalize(data.begin() + static_cast<size_t>(r) * dim, dim);
}

double dot(const float* a, const float* b, uint32_t dim) {
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) sum += static_cast<double>(a[i]) * b[i];
    return sum;
}

double squared_l2(const float* a, const float* b, uint32_t dim) {
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        double d = static_cast<double>(a[i]) - b[i];
        sum += d * d;
    }
    return sum;
}

void normalize(float* v, uint32_t dim) {
    double norm2 = 0.0;
    for (uint32_t i = 0; i < dim; ++i) norm2 += static_cast<double>(v[i]) * v[i];
    if (norm2 <= 0.0) return;
    double inv = 1.0 / std::sqrt(norm2);
    for (uint32_t i = 0; i < dim; ++i) v[i] = static_cast<float>(v[i] * inv);
}

Vec<ScoredDoc> brute_force_knn(const NormalizedVectors& vectors,
                               const float* unit_query, size_t k) {
    Vec<ScoredDoc> scored;
    scored.reserve(vectors.count);
    for (uint32_t i = 0; i < vectors.count; ++i) {
        double d2 = squared_l2(vectors.row(i), unit_query, vectors.dimension);
        scored.push_back(ScoredDoc{i, cosine_from_squared_l2(d2)});
    }
    return top_k(scored, k);
}

Vec<ScoredDoc> mmr_diversify(const Vec<ScoredDoc>& ranked,
                             const NormalizedVectors& vectors,
                             double lambda, size_t k) {
    Vec<ScoredDoc> out;
    if (ranked.empty() || k == 0) return out;
    if (lambda >= 1.0 || ranked.size() <= 1 || vectors.count == 0) {
        for (size_t i = 0; i < ranked.size() && out.size() < k; ++i)
            out.push_back(ranked[i]);
        return out;
    }

    const double top = ranked[0].score > 0.0 ? ranked[0].score : 1.0;
    HashTable<char> selected;
    Vec<uint32_t> picked;
    picked.reserve(k);

    while (out.size() < k && picked.size() < ranked.size()) {
        double best_mmr = -1e300;
        size_t best_i = ranked.size();
        Vec<ScoredDoc> candidates;
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (selected.find(std::to_string(ranked[i].chunk_index)))
                continue;
            double rel = ranked[i].score / top;
            double max_sim = -1e300;
            for (size_t p = 0; p < picked.size(); ++p)
                max_sim = std::max(max_sim,
                                   dot(vectors.row(picked[p]),
                                       vectors.row(ranked[i].chunk_index),
                                       vectors.dimension));
            double mmr = lambda * rel - (1.0 - lambda) * (max_sim > 0 ? max_sim : 0.0);
            // Strictly-greater keeps the earliest (highest-scoring) winner
            // on ties: stable, deterministic ordering.
            if (mmr > best_mmr + 1e-15) {
                best_mmr = mmr;
                best_i = i;
            }
        }
        if (best_i == ranked.size()) break;
        selected.get_or_insert(std::to_string(ranked[best_i].chunk_index)) = 1;
        picked.push_back(ranked[best_i].chunk_index);
        out.push_back(ranked[best_i]);
    }
    return out;
}

}  // namespace madad
