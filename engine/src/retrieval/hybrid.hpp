// Madad Engine — hybrid ranking (R4, the headline feature).
//
// Two fusion methods, selectable per query:
//
//   WeightedSum (classic): each list's scores are min-max normalized to
//   [0,1] (the two scales aren't comparable raw), then combined per chunk
//   with configurable weights through the top-K heap.
//
//   ReciprocalRank (RRF; Cormack, Clarke & Büttcher, SIGIR 2009,
//   "Reciprocal Rank Fusion outperforms Condorcet and individual Rank
//   Learning Methods"): ignores raw scores entirely — a document's fused
//   score is Σ_r weight_r / (k + rank_r(d)) over the lists that contain it.
//   RRF is robust to score-scale mismatch and to long-tailed score
//   distributions that break min-max normalization; k=60 is the value fixed
//   in the paper and used unchanged across validation (stable for k≈40..80).
//
// Both methods are measured against single-mode retrieval on the evaluation
// set; the benchmark study reports hybrid vs. keyword-only vs. vector-only.
#pragma once

#include <cstdint>

#include "keyword.hpp"

namespace madad {

enum class FusionMethod {
    WeightedSum,      // min-max normalize + weighted sum (the v1 default)
    ReciprocalRank    // RRF, k=60 (research-backed default)
};

struct FusionWeights {
    double keyword = 0.5;
    double semantic = 0.5;
    FusionMethod method = FusionMethod::WeightedSum;
    double rrf_k = 60.0;  // RRF smoothing constant (paper default)
};

// Reusable per-query buffers. Dense accumulators sized to the corpus are
// the right structure (chunk indexes are 0..N-1 by contract), but paying a
// fresh ndocs-sized allocation per query is not: callers that issue many
// queries share one scratch, which resets itself from the touched list
// (O(results) instead of O(corpus)).
struct FusionScratch {
    Vec<double> acc;
    Vec<bool> seen;
    Vec<uint32_t> touched;
    void reset(uint32_t ndocs);  // grow once, then cheap-clear per query
};

Vec<ScoredDoc> fuse(const Vec<ScoredDoc>& keyword_hits,
                    const Vec<ScoredDoc>& semantic_hits,
                    const FusionWeights& weights, size_t k, uint32_t ndocs,
                    FusionScratch* scratch = nullptr);

Vec<ScoredDoc> fuse_rrf(const Vec<ScoredDoc>& keyword_hits,
                        const Vec<ScoredDoc>& semantic_hits,
                        const FusionWeights& weights, size_t k, uint32_t ndocs,
                        FusionScratch* scratch = nullptr);

}  // namespace madad
