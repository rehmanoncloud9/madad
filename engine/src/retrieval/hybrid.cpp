#include "hybrid.hpp"

namespace madad {

namespace {

// Min-max normalize scores into [0,1]; a single-result list maps to 1.0.
void add_normalized(const Vec<ScoredDoc>& hits, double weight,
                    Vec<double>& acc, Vec<uint32_t>& touched) {
    if (hits.empty() || weight == 0.0) return;
    double mn = hits[0].score, mx = hits[0].score;
    for (size_t i = 1; i < hits.size(); ++i) {
        if (hits[i].score < mn) mn = hits[i].score;
        if (hits[i].score > mx) mx = hits[i].score;
    }
    double range = mx - mn;
    for (size_t i = 0; i < hits.size(); ++i) {
        double norm = range > 0.0 ? (hits[i].score - mn) / range : 1.0;
        if (acc[hits[i].chunk_index] == 0.0) touched.push_back(hits[i].chunk_index);
        acc[hits[i].chunk_index] += weight * norm;
    }
}

}  // namespace

Vec<ScoredDoc> fuse(const Vec<ScoredDoc>& keyword_hits,
                    const Vec<ScoredDoc>& semantic_hits,
                    const FusionWeights& weights, size_t k, uint32_t ndocs) {
    Vec<double> acc;
    acc.resize(ndocs);
    Vec<uint32_t> touched;

    add_normalized(keyword_hits, weights.keyword, acc, touched);
    add_normalized(semantic_hits, weights.semantic, acc, touched);

    Vec<ScoredDoc> scored;
    scored.reserve(touched.size());
    for (size_t i = 0; i < touched.size(); ++i)
        scored.push_back(ScoredDoc{touched[i], acc[touched[i]]});
    return top_k(scored, k);
}

}  // namespace madad
