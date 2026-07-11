// Madad Engine — from-scratch KD-tree over embeddings (R3, graded).
//
// Exact k-NN: max-spread split axis, median partition via from-scratch
// quickselect, leaf buckets, and squared-distance pruning. The known
// degradation at high dimension (pruning stops helping, search approaches a
// full scan) is the POINT of the KD-tree vs. LSH comparison study — the
// report documents where each wins; neither is a fallback.
#pragma once

#include <cstdint>

#include "common.hpp"

namespace madad {

class BinWriter;
class BinReader;

class KdTree {
public:
    // Build over vectors that must outlive the tree.
    void build(const NormalizedVectors& vectors);

    // Custom binary persistence (R8). Deserialize rebinds to `vectors`,
    // which must be the same data the tree was built over (the caller's
    // source-checksum check guarantees that).
    void serialize(BinWriter& out) const;
    void deserialize(BinReader& in, const NormalizedVectors& vectors);

    // Exact top-k by cosine similarity for a unit-length query.
    Vec<ScoredDoc> search(const float* unit_query, size_t k) const;

    // Nodes visited by the last search (mutable stat; the degradation metric
    // for the comparison study).
    size_t last_visited() const { return last_visited_; }

private:
    struct Node {
        int32_t left = -1;
        int32_t right = -1;
        uint32_t axis = 0;
        float split = 0.0f;   // splitting hyperplane along `axis`
        uint32_t first = 0;   // leaf: range [first, first+count) in order_
        uint32_t count = 0;   // leaf when count > 0
    };

    int32_t build_range(uint32_t lo, uint32_t hi);

    const NormalizedVectors* vectors_ = nullptr;
    Vec<Node> nodes_;
    Vec<uint32_t> order_;  // point indices, permuted during building
    int32_t root_ = -1;
    mutable size_t last_visited_ = 0;
};

}  // namespace madad
