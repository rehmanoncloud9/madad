#include "rerank.hpp"

#include "../core/sort.hpp"

namespace madad {

namespace {

// Min-max normalize one hit list into a per-chunk column; membership in the
// candidate pool is tracked separately because 0.0 is a legitimate
// normalized score (the list minimum), not an "absent" marker.
void normalize_into(const Vec<ScoredDoc>& hits, Vec<double>& column,
                    Vec<bool>& in_pool, Vec<uint32_t>& pool) {
    if (hits.empty()) return;
    double mn = hits[0].score, mx = hits[0].score;
    for (size_t i = 1; i < hits.size(); ++i) {
        if (hits[i].score < mn) mn = hits[i].score;
        if (hits[i].score > mx) mx = hits[i].score;
    }
    double range = mx - mn;
    for (size_t i = 0; i < hits.size(); ++i) {
        uint32_t doc = hits[i].chunk_index;
        column[doc] = range > 0.0 ? (hits[i].score - mn) / range : 1.0;
        if (!in_pool[doc]) {
            in_pool[doc] = true;
            pool.push_back(doc);
        }
    }
}

double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

}  // namespace

double doc_type_prior(const std::string& doc_type) {
    if (doc_type == "lecture") return 1.0;
    if (doc_type == "notes") return 0.8;
    if (doc_type == "past_paper") return 0.6;
    if (doc_type == "quiz") return 0.5;
    if (doc_type == "handout_image") return 0.4;
    return 0.5;
}

Vec<RerankedDoc> rerank(const Vec<ScoredDoc>& keyword_hits,
                        const Vec<ScoredDoc>& semantic_hits,
                        const Vec<ChunkRecord>& chunks,
                        const Vec<TopicScore>& topic_scores,
                        const Vec<std::string>& query_topics,
                        const RerankWeights& weights, size_t k,
                        const Vec<std::string>& quality_ids,
                        const Vec<double>& quality_values) {
    const size_t ndocs = chunks.size();
    Vec<double> kw_norm;
    kw_norm.resize(ndocs);
    Vec<double> sem_norm;
    sem_norm.resize(ndocs);
    Vec<bool> in_pool;
    in_pool.resize(ndocs);
    Vec<uint32_t> pool;

    normalize_into(keyword_hits, kw_norm, in_pool, pool);
    normalize_into(semantic_hits, sem_norm, in_pool, pool);

    Vec<RerankedDoc> candidates;
    candidates.reserve(pool.size());
    for (size_t p = 0; p < pool.size(); ++p) {
        uint32_t doc = pool[p];
        const ChunkRecord& chunk = chunks[doc];
        RerankedDoc cand;
        cand.chunk_index = doc;
        cand.features.bm25 = kw_norm[doc];
        cand.features.semantic = sem_norm[doc];

        if (!query_topics.empty()) {
            size_t matched = 0;
            for (size_t q = 0; q < query_topics.size(); ++q)
                for (size_t t = 0; t < chunk.topic_tags.size(); ++t)
                    if (chunk.topic_tags[t] == query_topics[q]) {
                        ++matched;
                        break;
                    }
            cand.features.topic_match =
                static_cast<double>(matched) / query_topics.size();
        }

        cand.features.type_prior = doc_type_prior(chunk.doc_type);
        cand.features.ocr_conf = chunk.ocr_confidence < 0.0
                                     ? 1.0
                                     : clamp01(chunk.ocr_confidence / 100.0);

        // Weakness is opt-in: skip the topic-score scan entirely when its
        // weight is zero so default queries pay nothing for it.
        if (weights.weakness != 0.0 && !topic_scores.empty()) {
            double weakest = 0.0;
            for (size_t t = 0; t < chunk.topic_tags.size(); ++t)
                for (size_t s = 0; s < topic_scores.size(); ++s)
                    if (topic_scores[s].topic == chunk.topic_tags[t]) {
                        double w = 1.0 - topic_scores[s].average;
                        if (w > weakest) weakest = w;
                        break;
                    }
            cand.features.weakness = clamp01(weakest);
        }

        // Quality prior is opt-in like weakness: only when the weight is
        // nonzero do we look up the chunk's feedback aggregate. The map is
        // small (single-user feedback), so a linear scan over the pool is
        // fine; an absent chunk scores the neutral 0.5 (contract A.4).
        if (weights.quality_prior != 0.0) {
            double qp = 0.5;
            for (size_t j = 0; j < quality_ids.size(); ++j)
                if (quality_ids[j] == chunk.chunk_id) {
                    qp = clamp01(quality_values[j]);
                    break;
                }
            cand.features.quality_prior = qp;
        }

        cand.score = weights.bm25 * cand.features.bm25 +
                     weights.semantic * cand.features.semantic +
                     weights.topic_match * cand.features.topic_match +
                     weights.type_prior * cand.features.type_prior +
                     weights.ocr_conf * cand.features.ocr_conf +
                     weights.weakness * cand.features.weakness +
                     weights.quality_prior * cand.features.quality_prior;
        candidates.push_back(cand);
    }

    // Candidate pools are small (a few hundred), so a full sort is cheaper
    // than being clever; chunk_index breaks ties for deterministic output.
    quick_sort(candidates.begin(), candidates.size(),
               [](const RerankedDoc& a, const RerankedDoc& b) {
                   if (a.score != b.score) return a.score > b.score;
                   return a.chunk_index < b.chunk_index;
               });
    if (candidates.size() > k) {
        Vec<RerankedDoc> top;
        top.reserve(k);
        for (size_t i = 0; i < k; ++i) top.push_back(candidates[i]);
        return top;
    }
    return candidates;
}

}  // namespace madad
