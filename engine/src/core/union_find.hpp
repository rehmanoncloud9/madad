// Madad Engine — disjoint-set union (CS250 graded structure).
//
// Union by rank + path halving, both near-constant amortized (inverse-
// Ackermann). Kruskal's MST uses it to reject cycle-forming edges; the same
// structure backs duplicate-cluster merging (DESIGN_V2 F4).
#pragma once

#include <cstdint>
#include <utility>

#include "vec.hpp"

namespace madad {

class UnionFind {
public:
    explicit UnionFind(size_t n) {
        parent_.resize(n);
        rank_.resize(n);
        for (uint32_t i = 0; i < n; ++i) parent_[i] = i;  // each its own set
    }

    uint32_t find(uint32_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];  // path halving
            x = parent_[x];
        }
        return x;
    }

    // Merge the sets of a and b; false if they were already joined.
    bool unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent_[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
        return true;
    }

    bool connected(uint32_t a, uint32_t b) { return find(a) == find(b); }

private:
    Vec<uint32_t> parent_;
    Vec<uint32_t> rank_;
};

}  // namespace madad
