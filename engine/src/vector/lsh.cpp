#include "lsh.hpp"

#include <cstdio>

#include "../core/sort.hpp"
#include "../io/binio.hpp"

namespace madad {

namespace {

// Deterministic xorshift64* — reproducible tables without seeding games.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 1) {}
    uint64_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 2685821657736338717ULL;
    }
    // Uniform in [-1, 1) — sign hashing only needs symmetric directions.
    float symmetric() {
        return static_cast<float>(next() >> 11) / 4503599627370496.0f - 1.0f;
    }
};

}  // namespace

std::string Lsh::signature(uint32_t table, const float* v) const {
    uint32_t dim = vectors_->dimension;
    const float* planes =
        hyperplanes_.begin() + static_cast<size_t>(table) * bits_ * dim;
    uint32_t sig = 0;
    for (uint32_t b = 0; b < bits_; ++b)
        if (dot(planes + static_cast<size_t>(b) * dim, v, dim) >= 0.0)
            sig |= (1u << b);
    // Key = table id + signature bytes; tables never share buckets.
    char key[5];
    key[0] = static_cast<char>('A' + table);
    key[1] = static_cast<char>(sig & 0xFF);
    key[2] = static_cast<char>((sig >> 8) & 0xFF);
    key[3] = static_cast<char>((sig >> 16) & 0xFF);
    key[4] = static_cast<char>((sig >> 24) & 0xFF);
    return std::string(key, 5);
}

uint32_t Lsh::signature_with_margins(uint32_t table, const float* v,
                                     float* margins_out) const {
    uint32_t dim = vectors_->dimension;
    const float* planes =
        hyperplanes_.begin() + static_cast<size_t>(table) * bits_ * dim;
    uint32_t sig = 0;
    for (uint32_t b = 0; b < bits_; ++b) {
        double p = dot(planes + static_cast<size_t>(b) * dim, v, dim);
        margins_out[b] = static_cast<float>(p < 0.0 ? -p : p);
        if (p >= 0.0) sig |= (1u << b);
    }
    return sig;
}

void Lsh::regenerate_hyperplanes(uint32_t dim) {
    Rng rng(seed_);
    hyperplanes_.resize(static_cast<size_t>(tables_) * bits_ * dim);
    for (size_t i = 0; i < hyperplanes_.size(); ++i)
        hyperplanes_[i] = rng.symmetric();
}

void Lsh::build(const NormalizedVectors& vectors) {
    vectors_ = &vectors;
    regenerate_hyperplanes(vectors.dimension);
    buckets_.clear();  // a reused structure must not merge courses
    for (uint32_t i = 0; i < vectors.count; ++i)
        for (uint32_t t = 0; t < tables_; ++t)
            buckets_.get_or_insert(signature(t, vectors.row(i))).push_back(i);
}

void Lsh::serialize(BinWriter& out) const {
    out.u32(tables_);
    out.u32(bits_);
    out.u64(seed_);
    out.u32(static_cast<uint32_t>(buckets_.size()));
    buckets_.for_each([&](const std::string& key, const Vec<uint32_t>& docs) {
        out.str(key);
        out.u32(static_cast<uint32_t>(docs.size()));
        for (size_t i = 0; i < docs.size(); ++i) out.u32(docs[i]);
    });
}

void Lsh::deserialize(BinReader& in, const NormalizedVectors& vectors) {
    vectors_ = &vectors;
    buckets_.clear();
    tables_ = in.u32();
    bits_ = in.u32();
    seed_ = in.u64();
    regenerate_hyperplanes(vectors.dimension);
    uint32_t bucket_count = in.u32();
    for (uint32_t b = 0; b < bucket_count; ++b) {
        std::string key = in.str();
        uint32_t docs = in.u32();
        Vec<uint32_t>& list = buckets_.get_or_insert(key);
        list.clear();
        list.reserve(docs);
        for (uint32_t i = 0; i < docs; ++i) {
            uint32_t doc = in.u32();
            if (doc >= vectors.count)
                throw EngineError("serialized LSH bucket references doc " +
                                  std::to_string(doc) + " of " +
                                  std::to_string(vectors.count) + " — index corrupt");
            list.push_back(doc);
        }
    }
}

Vec<ScoredDoc> Lsh::search(const float* unit_query, size_t k,
                           uint32_t max_probes) const {
    uint32_t probes = max_probes ? max_probes : probes_;
    if (probes > bits_ * 2u + 1u) probes = bits_ * 2u + 1u;

    Vec<bool> seen;
    seen.resize(vectors_->count);
    Vec<ScoredDoc> scored;
    // Scratch reused across tables: per-bit margins and the |margin| order.
    Vec<float> margins;
    margins.resize(bits_);
    Vec<uint32_t> order;  // bit indexes sorted by |margin| ascending
    order.resize(bits_);

    for (uint32_t t = 0; t < tables_; ++t) {
        uint32_t sig = signature_with_margins(t, unit_query, margins.begin());
        for (uint32_t b = 0; b < bits_; ++b) order[b] = b;
        // Insertion sort by |margin| ascending — the query-directed probing
        // order (flip the bits closest to their hyperplane first). bits_ is
        // tiny (12 by default), so a hand sort beats anything heavier.
        for (uint32_t i = 1; i < bits_; ++i) {
            uint32_t v = order[i];
            float m = margins[v];
            uint32_t j = i;
            while (j > 0 && margins[order[j - 1]] > m) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = v;
        }

        // Probe sequence: base bucket, then single-bit flips of the closest
        // bits, then (budget permitting) the pair-flip of the two closest.
        // Scores Σ|m| are non-decreasing along this prefix, matching the
        // paper's query-directed ordering on the prefixes that matter.
        uint32_t used = 0;
        char key[5];
        key[0] = static_cast<char>('A' + t);
        auto probe = [&](uint32_t perturbed) {
            if (++used > probes) return;
            key[1] = static_cast<char>(perturbed & 0xFF);
            key[2] = static_cast<char>((perturbed >> 8) & 0xFF);
            key[3] = static_cast<char>((perturbed >> 16) & 0xFF);
            key[4] = static_cast<char>((perturbed >> 24) & 0xFF);
            const Vec<uint32_t>* bucket =
                buckets_.find(std::string(key, 5));
            if (!bucket) return;
            for (size_t i = 0; i < bucket->size(); ++i) {
                uint32_t doc = (*bucket)[i];
                if (seen[doc]) continue;
                seen[doc] = true;
                double d2 = squared_l2(vectors_->row(doc), unit_query,
                                       vectors_->dimension);
                scored.push_back(ScoredDoc{doc, cosine_from_squared_l2(d2)});
            }
        };

        probe(sig);
        for (uint32_t p = 0; used < probes && p < bits_; ++p)
            probe(sig ^ (1u << order[p]));
        if (used < probes && bits_ >= 2)
            probe(sig ^ (1u << order[0]) ^ (1u << order[1]));
    }
    last_candidates_ = scored.size();
    return top_k(scored, k);
}

Vec<DuplicatePair> duplicate_pairs(const Lsh& lsh,
                                   const NormalizedVectors& vectors,
                                   double threshold, size_t k) {
    Vec<DuplicatePair> pairs;
    if (vectors.count < 2 || k == 0) return pairs;

    // Candidate generation: any two docs sharing one LSH bucket. Bucket
    // sizes are small by construction; a hard cap keeps pathological
    // all-in-one-bucket corpora from going quadratic.
    const size_t kMaxBucket = 256;
    HashTable<char> seen;  // pair key "a\x1fb" with a < b
    auto note_pair = [&](uint32_t x, uint32_t y) {
        if (x == y) return;
        uint32_t lo = x < y ? x : y;
        uint32_t hi = x < y ? y : x;
        uint64_t packed = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        std::string key(reinterpret_cast<const char*>(&packed), sizeof(packed));
        if (seen.find(key)) return;
        seen.get_or_insert(key) = 1;

        double d2 = squared_l2(vectors.row(lo), vectors.row(hi), vectors.dimension);
        double cos = cosine_from_squared_l2(d2);
        if (cos >= threshold)
            pairs.push_back(DuplicatePair{lo, hi, cos});
    };

    lsh.for_each_bucket([&](const std::string&, const Vec<uint32_t>& docs) {
        size_t n = docs.size() < kMaxBucket ? docs.size() : kMaxBucket;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j)
                note_pair(docs[i], docs[j]);
    });

    quick_sort(pairs.begin(), pairs.size(),
               [](const DuplicatePair& x, const DuplicatePair& y) {
                   return x.score > y.score;
               });
    if (pairs.size() > k) pairs.remove_last_n(pairs.size() - k);
    return pairs;
}

}  // namespace madad
