#include "hnsw.hpp"

#include <cmath>

#include "../core/heap.hpp"
#include "../core/sort.hpp"
#include "../io/binio.hpp"
#include "../retrieval/sample.hpp"

namespace madad {

namespace {

// Deterministic xorshift64* — same generator family as the LSH tables.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 1) {}
    uint64_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 2685821657736338717ULL;
    }
    double unit_open() {  // (0, 1) — log() must not see zero
        return (static_cast<double>(next() >> 11) + 1.0) / 4503599627370497.0;
    }
};

// Distance-ordered helpers over ScoredDoc-like pairs (`score` carries
// squared distance during graph work). Heap convention follows keyword.cpp:
// the comparator is "less-than", and the heap TOP is its minimum.
struct CloserFirst {
    bool operator()(const ScoredDoc& a, const ScoredDoc& b) const {
        return a.score < b.score;  // min-heap: top = closest candidate
    }
};
struct FartherFirst {
    bool operator()(const ScoredDoc& a, const ScoredDoc& b) const {
        return a.score > b.score;  // top = FARTHEST result of W
    }
};

}  // namespace

int Hnsw::random_level() {
    Rng rng(rng_state_);
    // Draw and advance the shared state so insertion order stays fixed.
    double u = rng.unit_open();
    rng_state_ = rng.state;
    int level = static_cast<int>(std::floor(-std::log(u) * mult_));
    if (level < 0) level = 0;
    return level;
}

double Hnsw::dist(uint32_t a, uint32_t b) const {
    return squared_l2(vectors_->row(a), vectors_->row(b), vectors_->dimension);
}

double Hnsw::dist_q(const float* q, uint32_t b) const {
    return squared_l2(q, vectors_->row(b), vectors_->dimension);
}

uint32_t Hnsw::greedy_descend(const float* q, uint32_t entry,
                              uint32_t layer) const {
    uint32_t cur = entry;
    double cur_d = dist_q(q, cur);
    bool improved = true;
    while (improved) {
        improved = false;
        ++last_visited_;
        const Vec<uint32_t>& links = nodes_[cur].neighbors[layer];
        for (size_t i = 0; i < links.size(); ++i) {
            double d = dist_q(q, links[i]);
            // A real decrease, not rounding noise: 32-bit x87 compares an
            // 80-bit register against a 64-bit stored value, so two identical
            // vectors could each look "closer" than the other forever.
            if (d < cur_d - 1e-9) {
                cur_d = d;
                cur = links[i];
                improved = true;
            }
        }
    }
    return cur;
}

Vec<uint32_t> Hnsw::search_layer(const float* q, const Vec<uint32_t>& entries,
                                 uint32_t ef, uint32_t layer,
                                 size_t* visited_out) const {
    Vec<char> visited;
    visited.reserve(vectors_->count);
    for (uint32_t i = 0; i < vectors_->count; ++i) visited.push_back(0);
    BinaryHeap<ScoredDoc, CloserFirst> candidates;   // closest to expand next
    BinaryHeap<ScoredDoc, FartherFirst> results;     // worst-of-W on top

    for (size_t i = 0; i < entries.size(); ++i) {
        if (visited[entries[i]]) continue;
        visited[entries[i]] = 1;
        double d = dist_q(q, entries[i]);
        candidates.push(ScoredDoc{entries[i], d});
        results.push(ScoredDoc{entries[i], d});
    }
    while (results.size() > ef) results.pop();

    while (!candidates.empty()) {
        ScoredDoc c = candidates.pop();
        if (!results.empty() && c.score > results.top().score) break;
        ++last_visited_;
        const Vec<uint32_t>& links = nodes_[c.chunk_index].neighbors[layer];
        for (size_t i = 0; i < links.size(); ++i) {
            if (visited[links[i]]) continue;
            visited[links[i]] = 1;
            double d = dist_q(q, links[i]);
            if (results.size() < ef || d < results.top().score) {
                candidates.push(ScoredDoc{links[i], d});
                results.push(ScoredDoc{links[i], d});
                if (results.size() > ef) results.pop();
            }
        }
    }

    Vec<ScoredDoc> popped;
    popped.reserve(results.size());
    while (!results.empty()) popped.push_back(results.pop());
    heap_sort(popped.begin(), popped.size(), CloserFirst());
    if (visited_out) *visited_out = last_visited_;

    Vec<uint32_t> out;
    out.reserve(popped.size());
    for (size_t i = 0; i < popped.size(); ++i)
        out.push_back(popped[i].chunk_index);
    return out;
}

Vec<uint32_t> Hnsw::select_neighbors(const float* q,
                                     const Vec<uint32_t>& candidates,
                                     uint32_t limit) const {
    Vec<ScoredDoc> scored;
    scored.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i)
        scored.push_back(ScoredDoc{candidates[i], dist_q(q, candidates[i])});
    quick_sort(scored.begin(), scored.size(), CloserFirst());
    Vec<uint32_t> out;
    out.reserve(limit);
    for (size_t i = 0; i < scored.size() && out.size() < limit; ++i)
        out.push_back(scored[i].chunk_index);
    return out;
}

void Hnsw::build(const NormalizedVectors& vectors) {
    vectors_ = &vectors;
    rng_state_ = seed_ ? seed_ : 1;
    nodes_.clear();
    entry_point_ = -1;
    max_level_ = 0;
    last_visited_ = 0;

    const uint32_t n = vectors.count;
    if (n == 0) return;

    // Fixed-size node table: shuffled insertion indexes land anywhere.
    nodes_.resize(n);

    // Insert in a seeded shuffled order: clustered corpora (one file per
    // topic) otherwise produce degenerate layer graphs.
    Vec<uint32_t> order;
    order.reserve(n);
    for (uint32_t i = 0; i < n; ++i) order.push_back(i);
    {
        Sampler shuffler(seed_ ^ 0x9E3779B97F4A7C15ULL);
        for (size_t i = n; i-- > 1;) {
            size_t j = shuffler.below(static_cast<uint32_t>(i + 1));
            uint32_t tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
    }

    for (size_t oi = 0; oi < order.size(); ++oi) {
        uint32_t idx = order[oi];
        int level = random_level();

        if (nodes_[entry_point_ < 0 ? idx : static_cast<uint32_t>(entry_point_)]
                .neighbors.empty() &&
            entry_point_ < 0) {
            // Very first element: it IS the graph.
            max_level_ = static_cast<uint32_t>(level);
            entry_point_ = static_cast<int32_t>(idx);
            nodes_[idx].level = static_cast<uint32_t>(level);
            nodes_[idx].neighbors.resize(static_cast<size_t>(level) + 1);
            continue;
        }

        NodeLinks node;
        node.level = static_cast<uint32_t>(level);
        node.neighbors.resize(static_cast<size_t>(level) + 1);

        const float* q = vectors.row(idx);
        uint32_t ep = static_cast<uint32_t>(entry_point_);

        // Upper layers (paper Algorithm 1): simple greedy descent with
        // ef = 1 while the element is not yet present in the layer.
        for (uint32_t lc = max_level_; lc > static_cast<uint32_t>(level); --lc)
            ep = greedy_descend(q, ep, lc);

        // Linking phase reaches DOWN TO layer 0 but never above the
        // previous top: layers beyond it are empty by construction.
        uint32_t top_link =
            static_cast<uint32_t>(level) < max_level_
                ? static_cast<uint32_t>(level) : max_level_;
        Vec<uint32_t> eps;
        eps.push_back(ep);
        for (int l = static_cast<int>(top_link); l >= 0; --l) {
            Vec<uint32_t> found =
                search_layer(q, eps, ef_construction_,
                             static_cast<uint32_t>(l), nullptr);
            uint32_t m_max = l == 0 ? m_max0_ : m_;
            Vec<uint32_t> selected = select_neighbors(q, found, m_);
            node.neighbors[l] = selected;
            for (size_t s = 0; s < selected.size(); ++s) {
                uint32_t other = selected[s];
                Vec<uint32_t>& back = nodes_[other].neighbors[l];
                back.push_back(idx);
                if (back.size() > m_max) {
                    // Prune the neighbor's list to its own M closest.
                    const float* oq = vectors.row(other);
                    Vec<uint32_t> pruned = select_neighbors(oq, back, m_max);
                    back.clear();
                    for (size_t p = 0; p < pruned.size(); ++p)
                        back.push_back(pruned[p]);
                }
            }
            // The whole candidate list enters the next layer (paper: ep ← W).
            eps = found;
        }
        nodes_[idx] = std::move(node);

        // Promotion happens AFTER linking (Algorithm 1's final step).
        if (static_cast<uint32_t>(level) > max_level_) {
            max_level_ = static_cast<uint32_t>(level);
            entry_point_ = static_cast<int32_t>(idx);
        }
    }
}

Vec<ScoredDoc> Hnsw::search(const float* unit_query, size_t k,
                            uint32_t ef) const {
    last_visited_ = 0;
    Vec<ScoredDoc> out;
    if (nodes_.empty() || k == 0 || entry_point_ < 0) return out;

    uint32_t beam = ef ? ef : ef_;
    if (beam < k) beam = static_cast<uint32_t>(k);

    // Paper Algorithm 4: greedy (ef=1) descent through every upper layer,
    // then a bounded beam search on layer 0.
    uint32_t ep =
        greedy_descend(unit_query, static_cast<uint32_t>(entry_point_),
                       max_level_);
    for (uint32_t l = max_level_; l >= 1; --l)
        ep = greedy_descend(unit_query, ep, l - 1);

    Vec<uint32_t> seeds;
    seeds.push_back(ep);
    Vec<uint32_t> found =
        search_layer(unit_query, seeds, beam, 0, nullptr);

    Vec<ScoredDoc> scored;
    scored.reserve(found.size());
    for (size_t i = 0; i < found.size(); ++i)
        scored.push_back(
            ScoredDoc{found[i],
                      cosine_from_squared_l2(dist_q(unit_query, found[i]))});
    return top_k(scored, k);
}

void Hnsw::serialize(BinWriter& out) const {
    out.u32(m_);
    out.u32(ef_construction_);
    out.u64(seed_);
    out.u64(static_cast<uint64_t>(static_cast<int64_t>(entry_point_)));
    out.u32(max_level_);
    out.u32(static_cast<uint32_t>(nodes_.size()));
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const NodeLinks& n = nodes_[i];
        out.u32(n.level);
        for (uint32_t l = 0; l <= n.level; ++l) {
            const Vec<uint32_t>& links = n.neighbors[l];
            out.u32(static_cast<uint32_t>(links.size()));
            for (size_t j = 0; j < links.size(); ++j) out.u32(links[j]);
        }
    }
}

void Hnsw::deserialize(BinReader& in, const NormalizedVectors& vectors) {
    vectors_ = &vectors;
    m_ = in.u32();
    m_max0_ = m_ * 2;
    ef_construction_ = in.u32();
    seed_ = in.u64();
    mult_ = 1.0 / std::log(static_cast<double>(m_ > 1 ? m_ : 2));
    entry_point_ = static_cast<int32_t>(
        static_cast<int64_t>(in.u64()));
    max_level_ = in.u32();
    uint32_t count = in.u32();

    if (count != vectors.count)
        throw EngineError("HNSW node count " + std::to_string(count) +
                          " does not match embedding count " +
                          std::to_string(vectors.count) + " — corrupt");

    if (max_level_ > 64)
        throw EngineError("HNSW max_level " + std::to_string(max_level_) +
                          " exceeds maximum allowed (64) — corrupt");

    if (count == 0) {
        if (entry_point_ != -1 || max_level_ != 0)
            throw EngineError("HNSW empty corpus has invalid entry_point or max_level — corrupt");
        nodes_.clear();
        return;
    }

    if (entry_point_ < 0 || static_cast<uint32_t>(entry_point_) >= count)
        throw EngineError("HNSW entry point " + std::to_string(entry_point_) +
                          " out of bounds for " + std::to_string(count) +
                          " nodes — corrupt");

    nodes_.clear();
    nodes_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        NodeLinks n;
        n.level = in.u32();
        if (n.level > max_level_)
            throw EngineError("HNSW node " + std::to_string(i) + " level " +
                              std::to_string(n.level) + " exceeds max_level " +
                              std::to_string(max_level_) + " — corrupt");
        n.neighbors.resize(static_cast<size_t>(n.level) + 1);
        for (uint32_t l = 0; l <= n.level; ++l) {
            uint32_t links = in.u32();
            Vec<uint32_t>& list = n.neighbors[l];
            list.reserve(links);
            for (uint32_t j = 0; j < links; ++j) {
                uint32_t to = in.u32();
                if (to >= count)
                    throw EngineError("HNSW adjacency references node " +
                                      std::to_string(to) + " of " +
                                      std::to_string(count) + " — corrupt");
                if (to == i)
                    throw EngineError("HNSW self-loop detected at node " +
                                      std::to_string(i) + " — corrupt");
                list.push_back(to);
            }
        }
        nodes_.push_back(std::move(n));
    }

    if (nodes_[static_cast<uint32_t>(entry_point_)].level < max_level_)
        throw EngineError("HNSW entry point level " +
                          std::to_string(nodes_[static_cast<uint32_t>(entry_point_)].level) +
                          " is less than max_level " + std::to_string(max_level_) +
                          " — corrupt");

    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t l = 0; l <= nodes_[i].level; ++l) {
            const Vec<uint32_t>& links = nodes_[i].neighbors[l];
            for (size_t j = 0; j < links.size(); ++j) {
                uint32_t to = links[j];
                if (nodes_[to].level < l)
                    throw EngineError("HNSW node " + std::to_string(i) +
                                      " references neighbor " + std::to_string(to) +
                                      " at layer " + std::to_string(l) +
                                      ", but neighbor only has level " +
                                      std::to_string(nodes_[to].level) + " — corrupt");
            }
        }
    }
}

}  // namespace madad
