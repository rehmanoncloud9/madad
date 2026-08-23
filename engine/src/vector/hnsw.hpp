// Madad Engine — from-scratch HNSW (v3): Hierarchical Navigable Small World
// graphs, after Malkov & Yashunin, "Efficient and robust approximate nearest
// neighbor search using Hierarchical Navigable Small World graphs",
// IEEE TPAMI 42(4), 2018 (arXiv:1603.09320).
//
// Multi-layer proximity graph: every vector lives in layer 0; each element
// is also promoted to higher layers with an exponentially decaying
// probability (floor(-ln(u) * mL), mL = 1/ln(M)) — skip-list-like sparse
// upper layers give long-range navigation, dense layer 0 gives precision.
// Search greedily descends from the top layer (ef=1) then runs a bounded
// beam search of width ef on layer 0.
//
// Parameters follow the paper's guidance: M = 16 links per node
// (M_max0 = 2M on the bottom layer), efConstruction controls build quality,
// ef (search time beam) is the query-time recall dial — our `hnsw_ef`
// protocol field. Deterministic given seed + insertion order.
#pragma once

#include <cmath>
#include <cstdint>

#include "../core/hash_table.hpp"
#include "common.hpp"

namespace madad {

class BinWriter;
class BinReader;

class Hnsw {
public:
    explicit Hnsw(uint32_t m = 16, uint32_t ef_construction = 200,
                  uint64_t seed = 42)
        : m_(m ? m : 1), m_max0_(m_ * 2),
          ef_construction_(ef_construction ? ef_construction : 16),
          seed_(seed), mult_(1.0 / std::log(static_cast<double>(m_ > 1 ? m_ : 2))) {}

    void build(const NormalizedVectors& vectors);

    // Approximate top-k by cosine. `ef` overrides the search beam width
    // (0 keeps the configured default). `last_visited()` exposes nodes
    // touched for the comparison study.
    Vec<ScoredDoc> search(const float* unit_query, size_t k,
                          uint32_t ef = 0) const;

    void set_ef(uint32_t ef) { if (ef) ef_ = ef; }
    uint32_t ef() const { return ef_; }
    size_t last_visited() const { return last_visited_; }
    uint32_t max_level() const { return max_level_; }

    // Persistence: params + entry point + per-node levels/adjacency;
    // hyperplanes are not needed (distances come from `vectors`).
    void serialize(BinWriter& out) const;
    void deserialize(BinReader& in, const NormalizedVectors& vectors);

private:
    struct NodeLinks {
        uint32_t level = 0;
        Vec<Vec<uint32_t>> neighbors;  // neighbors[l] for l in [0, level]
    };

    int random_level();
    double dist(uint32_t a, uint32_t b) const;
    double dist_q(const float* q, uint32_t b) const;

    // Greedy walk toward q within one layer, stopping at a local minimum
    // (paper Algorithm 1's upper-layer phase with ef=1).
    uint32_t greedy_descend(const float* q, uint32_t entry,
                            uint32_t layer) const;

    // Bounded best-first search within one layer (paper Algorithm 2):
    // returns up to `ef` closest elements to q discovered from `entries`.
    Vec<uint32_t> search_layer(const float* q, const Vec<uint32_t>& entries,
                               uint32_t ef, uint32_t layer,
                               size_t* visited_out) const;

    // Shrink a candidate list to at most `limit` closest to q (simple
    // selection; the paper's diversity heuristic is a documented future
    // refinement).
    Vec<uint32_t> select_neighbors(const float* q, const Vec<uint32_t>& candidates,
                                   uint32_t limit) const;

    uint32_t m_;
    uint32_t m_max0_;
    uint32_t ef_construction_;
    uint64_t seed_;
    uint32_t ef_ = 64;      // default query-time beam width
    double mult_;            // level-generation normalization factor
    mutable size_t last_visited_ = 0;

    const NormalizedVectors* vectors_ = nullptr;
    uint64_t rng_state_ = 0;             // deterministic level generation
    int32_t entry_point_ = -1;
    uint32_t max_level_ = 0;
    Vec<NodeLinks> nodes_;
};

}  // namespace madad
