#include "sample.hpp"

namespace madad {

Vec<uint32_t> pick_k(const Vec<uint32_t>& pool, size_t k, uint64_t seed) {
    Vec<uint32_t> out;
    if (pool.empty() || k == 0) return out;
    if (k > pool.size()) k = pool.size();

    // Copy, then a partial Fisher-Yates: position i draws uniformly from
    // [i, n). Only the first k slots are touched — O(k) work for small
    // samples over large corpora.
    Vec<uint32_t> shuffled;
    shuffled.reserve(pool.size());
    for (size_t i = 0; i < pool.size(); ++i) shuffled.push_back(pool[i]);

    Sampler rng(seed);
    for (size_t i = 0; i < k; ++i) {
        size_t j = i + rng.below(static_cast<uint32_t>(shuffled.size() - i));
        uint32_t tmp = shuffled[i];
        shuffled[i] = shuffled[j];
        shuffled[j] = tmp;
        out.push_back(shuffled[i]);
    }
    return out;
}

}  // namespace madad
