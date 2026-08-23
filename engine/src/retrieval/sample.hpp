// Madad Engine — deterministic random sampling (contract A.4c mode
// "random"): seeded xorshift64* plus a partial Fisher-Yates shuffle, so the
// same seed always yields the same practice set — reproducible study
// sessions, no platform rand() dependence.
#pragma once

#include <cstdint>

#include "../core/vec.hpp"

namespace madad {

struct Sampler {
    uint64_t state;
    explicit Sampler(uint64_t seed) : state(seed ? seed : 1) {}

    uint64_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 2685821657736338717ULL;
    }

    uint32_t below(uint32_t n) {
        return n ? static_cast<uint32_t>(next() % n) : 0u;
    }
};

// Pick `k` elements of `pool` uniformly without replacement (k > pool size
// clamps to the pool). Deterministic in (pool, k, seed).
Vec<uint32_t> pick_k(const Vec<uint32_t>& pool, size_t k, uint64_t seed);

}  // namespace madad
