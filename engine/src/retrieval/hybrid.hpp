// Madad Engine — hybrid ranking (R4, the headline feature).
//
// Fuses the keyword (BM25) and semantic (cosine) result lists: each list's
// scores are min-max normalized to [0,1] (the two scales aren't comparable
// raw), then combined per chunk with configurable weights through the top-K
// heap. The fusion method is an implementation decision; what's required is
// configurable weights and a measured hybrid vs. single-mode comparison on
// the evaluation set.
#pragma once

#include <cstdint>

#include "keyword.hpp"

namespace madad {

struct FusionWeights {
    double keyword = 0.5;
    double semantic = 0.5;
};

Vec<ScoredDoc> fuse(const Vec<ScoredDoc>& keyword_hits,
                    const Vec<ScoredDoc>& semantic_hits,
                    const FusionWeights& weights, size_t k, uint32_t ndocs);

}  // namespace madad
