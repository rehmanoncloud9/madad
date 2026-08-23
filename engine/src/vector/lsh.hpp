// Madad Engine — from-scratch LSH (R3, graded): the high-dimension
// alternative in the KD-tree vs. LSH comparison study.
//
// Random-hyperplane (cosine) LSH: each of L tables hashes a vector to a
// b-bit signature of dot-product signs; near-identical directions collide.
//
// Multi-probe querying (Lv, Josephson, Wang, Charikar & Li, VLDB 2007,
// "Multi-Probe LSH: Efficient Indexing for High-Dimensional Similarity
// Search"): a query near a hyperplane boundary easily misses its true
// neighbors' bucket. Instead of buying recall with more tables (memory),
// we derive a probing sequence that flips the bits whose |margin|
// (|dot(q, h_i)|) is smallest — the flips most likely to recover the
// missed bucket — and probe several buckets per table. The paper shows
// this reaches the same recall as basic LSH with an order of magnitude
// fewer hash tables. Probing costs no extra stored state: hyperplanes are
// already resident, so it trades a few cheap extra bucket lookups for
// recall. The paper's "query-directed" ordering beats step-wise probing.
#pragma once

#include <cstdint>

#include "../core/hash_table.hpp"
#include "common.hpp"

namespace madad {

class BinWriter;
class BinReader;
class Lsh;

// One near-duplicate pair (mode "duplicates", contract A.4c): chunk indexes
// and their exact cosine similarity.
struct DuplicatePair {
    uint32_t a = 0;
    uint32_t b = 0;
    double score = 0.0;
};

// Candidate pairs from LSH bucket collisions, exact-scored by cosine, kept
// when score >= threshold, best first, truncated to k. Deterministic.
Vec<DuplicatePair> duplicate_pairs(const Lsh& lsh,
                                   const NormalizedVectors& vectors,
                                   double threshold, size_t k);

class Lsh {
public:
    // tables × bits are the recall/space dials the comparison study turns;
    // probes_per_table is the third dial (multi-probe, default 4 = the base
    // bucket plus three perturbations).
    explicit Lsh(uint32_t tables = 8, uint32_t bits = 12, uint64_t seed = 42,
                 uint32_t probes_per_table = 4)
        : tables_(tables), bits_(bits), seed_(seed), probes_(probes_per_table) {}

    void build(const NormalizedVectors& vectors);

    // Approximate top-k by cosine; exact-scores the candidate union.
    // `max_probes` overrides the configured probes-per-table for this call
    // (1 reproduces classic single-probe LSH exactly).
    Vec<ScoredDoc> search(const float* unit_query, size_t k,
                          uint32_t max_probes = 0) const;

    void set_probes(uint32_t probes) { if (probes) probes_ = probes; }
    uint32_t probes() const { return probes_; }

    // Candidates exact-scored by the last search (the study's cost metric).
    size_t last_candidates() const { return last_candidates_; }

    // Visit every bucket: fn(bucket_key, doc_indexes). Exposes the table
    // contents for near-duplicate detection (mode "duplicates") without
    // breaking encapsulation of the underlying hash table.
    template <typename Fn>
    void for_each_bucket(Fn fn) const {
        buckets_.for_each([&](const std::string& key, const Vec<uint32_t>& docs) {
            fn(key, docs);
        });
    }

    // Custom binary persistence (R8): stores params + buckets; hyperplanes
    // regenerate deterministically from the seed. Rebinds to `vectors`.
    // The probe count is a query-time dial, not persisted state.
    void serialize(BinWriter& out) const;
    void deserialize(BinReader& in, const NormalizedVectors& vectors);

private:
    std::string signature(uint32_t table, const float* v) const;
    // Signs plus per-bit margins |dot(q, h_i)| for multi-probe ordering.
    uint32_t signature_with_margins(uint32_t table, const float* v,
                                    float* margins_out) const;
    void regenerate_hyperplanes(uint32_t dim);

    uint32_t tables_;
    uint32_t bits_;
    uint64_t seed_;
    uint32_t probes_;          // buckets probed per table (>= 1)
    const NormalizedVectors* vectors_ = nullptr;
    Vec<float> hyperplanes_;   // tables × bits × dimension
    HashTable<Vec<uint32_t>> buckets_;
    mutable size_t last_candidates_ = 0;
};

}  // namespace madad
