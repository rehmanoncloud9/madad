// Madad Engine — keyword search benchmark (report deliverable, R2/G4).
//
// Generates synthetic chunks (disclosed in reports; permitted by the PRD for
// large tiers), builds the inverted index, and measures indexed vs.
// linear-scan latency at each tier. Budgets: keyword <50 ms at 10k chunks;
// ≥50× speedup over linear scan at the 50k tier.
//
// Usage: bench_keyword [tier ...]   (default tiers: 1000 10000 50000)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../src/core/sort.hpp"
#include "../src/io/loaders.hpp"
#include "../src/retrieval/keyword.hpp"

using namespace madad;

namespace {

// Deterministic xorshift so runs are reproducible without seeding games.
struct Rng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>(next() % n); }
};

// A vocabulary shaped like course material: a few hundred "topic" words that
// recur, plus a long tail of rarer terms.
const char* kCoreTerms[] = {
    "database", "normalization", "index", "btree", "hash", "table", "query",
    "transaction", "locking", "serializability", "join", "key", "foreign",
    "primary", "schema", "relation", "tuple", "attribute", "constraint",
    "recovery", "logging", "buffer", "page", "heap", "sort", "merge",
    "partition", "replication", "consistency", "isolation", "durability",
    "atomicity", "cursor", "trigger", "view", "procedure", "optimizer",
    "selectivity", "cardinality", "projection", "selection", "aggregation",
};
const size_t kCoreCount = sizeof(kCoreTerms) / sizeof(kCoreTerms[0]);

std::string synth_word(Rng& rng) {
    if (rng.below(100) < 70) return kCoreTerms[rng.below(kCoreCount)];
    char buf[16];
    std::snprintf(buf, sizeof(buf), "term%u", rng.below(20000));  // long tail
    return buf;
}

Vec<ChunkRecord> synth_chunks(size_t n, Rng& rng) {
    Vec<ChunkRecord> chunks;
    chunks.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ChunkRecord c;
        char id[24];
        std::snprintf(id, sizeof(id), "synth%08lu", static_cast<unsigned long>(i));
        c.chunk_id = id;
        size_t words = 40 + rng.below(80);  // ~40–120 tokens per chunk
        for (size_t w = 0; w < words; ++w) {
            if (w) c.text += ' ';
            c.text += synth_word(rng);
        }
        chunks.push_back(std::move(c));
    }
    return chunks;
}

double median_of(Vec<double>& v) {
    quick_sort(v.begin(), v.size(), [](double a, double b) { return a < b; });
    return v[v.size() / 2];
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void run_tier(size_t n) {
    Rng rng;
    Vec<ChunkRecord> chunks = synth_chunks(n, rng);

    double t0 = now_ms();
    InvertedIndex index;
    index.build(chunks);
    double build_ms = now_ms() - t0;

    const char* queries[] = {
        "btree index range", "transaction locking serializability",
        "primary key foreign", "query optimizer selectivity",
        "normalization schema", "buffer page recovery",
    };
    const size_t kRuns = sizeof(queries) / sizeof(queries[0]);

    Vec<double> indexed_ms, linear_ms;
    for (size_t q = 0; q < kRuns; ++q) {
        // Indexed queries finish below timer resolution; average a batch.
        const int kReps = 25;
        t0 = now_ms();
        Vec<ScoredDoc> hits;
        for (int r = 0; r < kReps; ++r)
            hits = index.search(queries[q], 10);
        indexed_ms.push_back((now_ms() - t0) / kReps);

        t0 = now_ms();
        Vec<ScoredDoc> base = linear_scan_search(chunks, queries[q], 10);
        linear_ms.push_back(now_ms() - t0);

        // Sanity: the baseline must agree with the index, or the speedup is fake.
        if (hits.size() != base.size() ||
            (hits.size() && hits[0].chunk_index != base[0].chunk_index)) {
            std::printf("  MISMATCH on '%s' — benchmark invalid\n", queries[q]);
            std::exit(1);
        }
    }

    double med_idx = median_of(indexed_ms);
    double med_lin = median_of(linear_ms);
    std::printf("%8lu chunks | build %8.1f ms | indexed median %8.3f ms | "
                "linear median %10.2f ms | speedup %7.0fx | vocab %lu\n",
                static_cast<unsigned long>(n), build_ms, med_idx, med_lin,
                med_lin / (med_idx > 0 ? med_idx : 0.001),
                static_cast<unsigned long>(index.vocabulary_size()));
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("Madad keyword benchmark (synthetic chunks, disclosed; "
                "median of 6 queries, k=10)\n");
    if (argc > 1) {
        for (int i = 1; i < argc; ++i)
            run_tier(static_cast<size_t>(std::atol(argv[i])));
    } else {
        run_tier(1000);
        run_tier(10000);
        run_tier(50000);
    }
    return 0;
}
