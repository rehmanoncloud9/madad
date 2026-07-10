// Madad Engine — vector search benchmark: the KD-tree vs. LSH comparison
// study (R3, report deliverable).
//
// For each (chunk count, dimension) tier: build both structures over
// clustered synthetic embeddings, then measure per-query latency, recall@10
// against exact brute force, and work done (KD-tree nodes visited / LSH
// candidates scored). KD-tree degrading as dimension grows is the expected
// analysis, not a failure. Budget: semantic <100 ms at 10k chunks.
//
// Usage: bench_vector [n dim]...   (default: {1k,10k} × {16, 64, 384})

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "../src/vector/common.hpp"
#include "../src/vector/kdtree.hpp"
#include "../src/vector/lsh.hpp"

using namespace madad;

namespace {

struct Rng {
    uint64_t state = 0xA5A5A5A5DEADBEEFULL;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float uniform() { return static_cast<float>(next() % 20000) / 10000.0f - 1.0f; }
};

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

Vec<float> clustered(uint32_t n, uint32_t dim, Rng& rng) {
    const uint32_t kClusters = 40;  // topic-like structure
    Vec<float> centers;
    for (uint32_t i = 0; i < kClusters * dim; ++i) centers.push_back(rng.uniform());
    Vec<float> pts;
    pts.reserve(static_cast<size_t>(n) * dim);
    for (uint32_t p = 0; p < n; ++p) {
        uint32_t c = static_cast<uint32_t>(rng.next() % kClusters);
        for (uint32_t d = 0; d < dim; ++d)
            pts.push_back(centers[c * dim + d] + rng.uniform() * 0.15f);
    }
    return pts;
}

double overlap_at_10(const Vec<ScoredDoc>& got, const Vec<ScoredDoc>& exact) {
    size_t hits = 0;
    for (size_t i = 0; i < got.size(); ++i)
        for (size_t j = 0; j < exact.size(); ++j)
            if (got[i].chunk_index == exact[j].chunk_index) {
                ++hits;
                break;
            }
    return exact.empty() ? 1.0 : static_cast<double>(hits) / exact.size();
}

void run_tier(uint32_t n, uint32_t dim) {
    Rng rng;
    Vec<float> pts = clustered(n, dim, rng);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), n, dim);

    double t0 = now_ms();
    KdTree tree;
    tree.build(vectors);
    double kd_build = now_ms() - t0;

    t0 = now_ms();
    Lsh lsh;
    lsh.build(vectors);
    double lsh_build = now_ms() - t0;

    const int kQueries = 30;
    double kd_ms = 0, lsh_ms = 0, brute_ms = 0;
    double kd_recall = 0, lsh_recall = 0;
    double kd_visited = 0, lsh_cand = 0;

    for (int q = 0; q < kQueries; ++q) {
        // Queries near real points, like paraphrased study questions.
        uint32_t target = static_cast<uint32_t>(rng.next() % n);
        Vec<float> query;
        for (uint32_t d = 0; d < dim; ++d)
            query.push_back(vectors.row(target)[d] + rng.uniform() * 0.05f);
        normalize(query.begin(), dim);

        t0 = now_ms();
        Vec<ScoredDoc> exact = brute_force_knn(vectors, query.begin(), 10);
        brute_ms += now_ms() - t0;

        t0 = now_ms();
        Vec<ScoredDoc> kd = tree.search(query.begin(), 10);
        kd_ms += now_ms() - t0;
        kd_visited += static_cast<double>(tree.last_visited());
        kd_recall += overlap_at_10(kd, exact);

        t0 = now_ms();
        Vec<ScoredDoc> ls = lsh.search(query.begin(), 10);
        lsh_ms += now_ms() - t0;
        lsh_cand += static_cast<double>(lsh.last_candidates());
        lsh_recall += overlap_at_10(ls, exact);
    }

    std::printf("%6u x %4u | build kd %7.0f ms, lsh %6.0f ms | "
                "query kd %7.3f ms (r@10 %.2f, visit %5.0f) | "
                "lsh %7.3f ms (r@10 %.2f, cand %5.0f) | brute %8.3f ms\n",
                n, dim, kd_build, lsh_build,
                kd_ms / kQueries, kd_recall / kQueries, kd_visited / kQueries,
                lsh_ms / kQueries, lsh_recall / kQueries, lsh_cand / kQueries,
                brute_ms / kQueries);
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("Madad vector benchmark: KD-tree vs LSH vs brute force "
                "(clustered synthetic, avg of 30 queries, k=10)\n");
    if (argc > 2 && (argc - 1) % 2 == 0) {
        for (int i = 1; i + 1 < argc; i += 2)
            run_tier(static_cast<uint32_t>(std::atol(argv[i])),
                     static_cast<uint32_t>(std::atol(argv[i + 1])));
    } else {
        const uint32_t dims[] = {16, 64, 384};
        for (uint32_t dim : dims) run_tier(1000, dim);
        for (uint32_t dim : dims) run_tier(10000, dim);
    }
    return 0;
}
