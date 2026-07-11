// Madad Engine — from-scratch LSH (R3, graded): the high-dimension
// alternative in the KD-tree vs. LSH comparison study.
//
// Random-hyperplane (cosine) LSH: each of L tables hashes a vector to a
// b-bit signature of dot-product signs; near-identical directions collide.
// A query gathers the union of its L buckets and exact-scores only those
// candidates — approximate recall, sublinear candidate counts.
#pragma once

#include <cstdint>

#include "../core/hash_table.hpp"
#include "common.hpp"

namespace madad {

class BinWriter;
class BinReader;

class Lsh {
public:
    // tables × bits are the recall/speed dials the comparison study turns.
    explicit Lsh(uint32_t tables = 8, uint32_t bits = 12, uint64_t seed = 42)
        : tables_(tables), bits_(bits), seed_(seed) {}

    void build(const NormalizedVectors& vectors);

    // Approximate top-k by cosine; exact-scores the candidate union.
    Vec<ScoredDoc> search(const float* unit_query, size_t k) const;

    // Candidates exact-scored by the last search (the study's cost metric).
    size_t last_candidates() const { return last_candidates_; }

    // Custom binary persistence (R8): stores params + buckets; hyperplanes
    // regenerate deterministically from the seed. Rebinds to `vectors`.
    void serialize(BinWriter& out) const;
    void deserialize(BinReader& in, const NormalizedVectors& vectors);

private:
    std::string signature(uint32_t table, const float* v) const;
    void regenerate_hyperplanes(uint32_t dim);

    uint32_t tables_;
    uint32_t bits_;
    uint64_t seed_;
    const NormalizedVectors* vectors_ = nullptr;
    Vec<float> hyperplanes_;  // tables × bits × dimension
    HashTable<Vec<uint32_t>> buckets_;
    mutable size_t last_candidates_ = 0;
};

}  // namespace madad
