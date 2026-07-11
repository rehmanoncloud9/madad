#include "common.hpp"

#include <cmath>
#include <cstring>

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

}  // namespace madad
