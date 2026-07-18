// Madad Engine — feature-based hybrid re-ranking (DESIGN_V2 F7).
//
// Second stage of two-stage retrieval: the candidate pool is the union of
// the keyword (BM25) and semantic (cosine) lists, and each candidate is
// scored as a weighted sum of [0,1] features (contract A.4 `rerank`). The
// Engine only evaluates the linear model — the weights are the caller's
// business (the Brain fits them against the evaluation set), and the
// query's topic prediction arrives from the Brain (the Engine never
// classifies). With default weights and no query topics this reduces to
// the classic fusion plus small static priors.
#pragma once

#include <string>

#include "../assess/weakness.hpp"
#include "keyword.hpp"

namespace madad {

// Contract A.4 defaults; `weakness` and `quality_prior` are opt-in (a nonzero
// weight enables them — study mode and feedback learning respectively).
struct RerankWeights {
    double bm25 = 0.4;
    double semantic = 0.4;
    double topic_match = 0.1;
    double type_prior = 0.05;
    double ocr_conf = 0.05;
    double weakness = 0.0;
    double quality_prior = 0.0;
};

// Per-candidate feature values, all in [0,1] (contract A.4 table).
struct RerankFeatures {
    double bm25 = 0.0;
    double semantic = 0.0;
    double topic_match = 0.0;
    double type_prior = 0.0;
    double ocr_conf = 0.0;
    double weakness = 0.0;
    double quality_prior = 0.0;
};

struct RerankedDoc {
    uint32_t chunk_index = 0;
    double score = 0.0;
    RerankFeatures features;
};

// Fixed doc-type prior table (contract A.4). Unknown types score 0.5.
double doc_type_prior(const std::string& doc_type);

// Re-rank the union of both hit lists down to the top k. `topic_scores` may
// be empty (no quiz data, or weakness weight is zero); `query_topics` may be
// empty (no query classification available). `quality_ids`/`quality_values`
// are a parallel chunk_id → helpfulness map (contract A.4 `quality_priors`),
// consulted only when the `quality_prior` weight is nonzero; both empty means
// no feedback data (every chunk scores the neutral 0.5).
Vec<RerankedDoc> rerank(const Vec<ScoredDoc>& keyword_hits,
                        const Vec<ScoredDoc>& semantic_hits,
                        const Vec<ChunkRecord>& chunks,
                        const Vec<TopicScore>& topic_scores,
                        const Vec<std::string>& query_topics,
                        const RerankWeights& weights, size_t k,
                        const Vec<std::string>& quality_ids = Vec<std::string>(),
                        const Vec<double>& quality_values = Vec<double>());

}  // namespace madad
