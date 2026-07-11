#include "lsh.hpp"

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
    char key[10];
    key[0] = static_cast<char>('A' + table);
    key[1] = static_cast<char>(sig & 0xFF);
    key[2] = static_cast<char>((sig >> 8) & 0xFF);
    key[3] = static_cast<char>((sig >> 16) & 0xFF);
    key[4] = static_cast<char>((sig >> 24) & 0xFF);
    return std::string(key, 5);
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

Vec<ScoredDoc> Lsh::search(const float* unit_query, size_t k) const {
    Vec<bool> seen;
    seen.resize(vectors_->count);
    Vec<ScoredDoc> scored;

    for (uint32_t t = 0; t < tables_; ++t) {
        const Vec<uint32_t>* bucket = buckets_.find(signature(t, unit_query));
        if (!bucket) continue;
        for (size_t i = 0; i < bucket->size(); ++i) {
            uint32_t doc = (*bucket)[i];
            if (seen[doc]) continue;
            seen[doc] = true;
            double d2 = squared_l2(vectors_->row(doc), unit_query,
                                   vectors_->dimension);
            scored.push_back(ScoredDoc{doc, cosine_from_squared_l2(d2)});
        }
    }
    last_candidates_ = scored.size();
    return top_k(scored, k);
}

}  // namespace madad
