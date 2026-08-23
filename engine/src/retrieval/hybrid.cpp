#include "hybrid.hpp"

namespace madad {

namespace {

// Min-max normalize scores into [0,1]; a single-result list maps to 1.0.
// Membership is tracked in `seen`, not by acc == 0.0 — zero is a legitimate
// accumulated score (the list minimum normalizes to 0), and treating it as
// "not seen" duplicated a chunk that was the minimum of both lists.
void add_normalized(const Vec<ScoredDoc>& hits, double weight,
                    Vec<double>& acc, Vec<bool>& seen, Vec<uint32_t>& touched) {
    if (hits.empty() || weight == 0.0) return;
    double mn = hits[0].score, mx = hits[0].score;
    for (size_t i = 1; i < hits.size(); ++i) {
        if (hits[i].score < mn) mn = hits[i].score;
        if (hits[i].score > mx) mx = hits[i].score;
    }
    double range = mx - mn;
    for (size_t i = 0; i < hits.size(); ++i) {
        double norm = range > 0.0 ? (hits[i].score - mn) / range : 1.0;
        if (!seen[hits[i].chunk_index]) {
            seen[hits[i].chunk_index] = true;
            touched.push_back(hits[i].chunk_index);
        }
        acc[hits[i].chunk_index] += weight * norm;
    }
}

void add_scratch(Vec<double>& acc, Vec<bool>& seen, Vec<uint32_t>& touched,
                 uint32_t chunk_index, double contribution) {
    if (!seen[chunk_index]) {
        seen[chunk_index] = true;
        touched.push_back(chunk_index);
    }
    acc[chunk_index] += contribution;
}

}  // namespace

void FusionScratch::reset(uint32_t ndocs) {
    // First call (or a corpus-size change) pays the resize; afterwards the
    // buffers keep their capacity and only the touched entries are cleared,
    // so repeated queries cost O(candidates), never O(corpus).
    if (acc.size() != ndocs) {
        acc.resize(ndocs);  // zero-fills on growth
        seen.resize(ndocs);
        for (size_t i = 0; i < touched.size(); ++i) {
            acc[touched[i]] = 0.0;
            seen[touched[i]] = false;
        }
        touched.clear();
        return;
    }
    for (size_t i = 0; i < touched.size(); ++i) {
        acc[touched[i]] = 0.0;
        seen[touched[i]] = false;
    }
    touched.clear();
}

Vec<ScoredDoc> fuse(const Vec<ScoredDoc>& keyword_hits,
                    const Vec<ScoredDoc>& semantic_hits,
                    const FusionWeights& weights, size_t k, uint32_t ndocs,
                    FusionScratch* scratch) {
    FusionScratch local;
    FusionScratch& s = scratch ? *scratch : local;
    s.reset(ndocs);

    add_normalized(keyword_hits, weights.keyword, s.acc, s.seen, s.touched);
    add_normalized(semantic_hits, weights.semantic, s.acc, s.seen, s.touched);

    Vec<ScoredDoc> scored;
    scored.reserve(s.touched.size());
    for (size_t i = 0; i < s.touched.size(); ++i)
        scored.push_back(ScoredDoc{s.touched[i], s.acc[s.touched[i]]});
    return top_k(scored, k);
}

Vec<ScoredDoc> fuse_rrf(const Vec<ScoredDoc>& keyword_hits,
                        const Vec<ScoredDoc>& semantic_hits,
                        const FusionWeights& weights, size_t k, uint32_t ndocs,
                        FusionScratch* scratch) {
    FusionScratch local;
    FusionScratch& s = scratch ? *scratch : local;
    s.reset(ndocs);

    const double kk = weights.rrf_k > 0.0 ? weights.rrf_k : 60.0;
    // RRF (Cormack et al. 2009): score(d) = Σ_r w_r / (k + rank_r(d)).
    // Ranks are 1-based; a document absent from a list gets no vote from it,
    // and a zero-weighted list votes for nothing.
    if (weights.keyword != 0.0)
        for (size_t i = 0; i < keyword_hits.size(); ++i)
            add_scratch(s.acc, s.seen, s.touched, keyword_hits[i].chunk_index,
                        weights.keyword / (kk + static_cast<double>(i) + 1.0));
    if (weights.semantic != 0.0)
        for (size_t i = 0; i < semantic_hits.size(); ++i)
            add_scratch(s.acc, s.seen, s.touched, semantic_hits[i].chunk_index,
                        weights.semantic / (kk + static_cast<double>(i) + 1.0));

    Vec<ScoredDoc> scored;
    scored.reserve(s.touched.size());
    for (size_t i = 0; i < s.touched.size(); ++i)
        scored.push_back(ScoredDoc{s.touched[i], s.acc[s.touched[i]]});
    return top_k(scored, k);
}

}  // namespace madad
