// Madad Engine â€” index load benchmark (R8, report deliverable).
//
// Budget: a full-semester course (20â€“50k chunks) must load in <1 s. Compares
// the cold path (parse chunk JSONL + rebuild every structure) against the
// warm path (deserialize engine_index.bin), both including the embedding
// load, normalization, and vocabulary rebuild a real `use <course>` performs.
// Synthetic chunks, 384-dim embeddings (the real model's dimension).
//
// Usage: bench_load [tier ...]   (default tiers: 20000 50000)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "../src/core/crc32.hpp"
#include "../src/core/json.hpp"
#include "../src/io/course_cache.hpp"
#include "../src/vocab/vocabulary.hpp"

using namespace madad;

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    uint64_t state = 0xFEEDFACE12345678ULL;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float uniform() { return static_cast<float>(next() % 20000) / 10000.0f - 1.0f; }
};

const char* kWords[] = {
    "database", "normalization", "index", "btree", "hash", "table", "query",
    "transaction", "locking", "serializability", "join", "key", "foreign",
    "primary", "schema", "relation", "tuple", "attribute", "constraint",
    "recovery", "logging", "buffer", "page", "optimizer", "selectivity",
};

void write_fixtures(size_t n, uint32_t dim, const std::string& chunks_path,
                    const std::string& emb_path, Rng& rng) {
    std::string payload;
    payload.reserve(n * 400);
    for (size_t i = 0; i < n; ++i) {
        std::string text;
        size_t words = 30 + rng.next() % 60;
        for (size_t w = 0; w < words; ++w) {
            if (w) text += ' ';
            text += kWords[rng.next() % 25];
        }
        char line[160];
        std::snprintf(line, sizeof(line),
                      "{\"chunk_id\":\"s%08lu\",\"course_id\":\"BENCH\","
                      "\"doc_type\":\"lecture\",\"source_file\":\"synth.pdf\","
                      "\"page_or_slide\":\"page %lu\",\"topic_tags\":[],\"text\":\"",
                      static_cast<unsigned long>(i),
                      static_cast<unsigned long>(i / 12 + 1));
        payload += line;
        payload += text;
        payload += "\"}\n";
    }
    char header[128];
    std::snprintf(header, sizeof(header),
                  "{\"format_version\":1,\"checksum\":%u,"
                  "\"created_at\":\"2026-07-11T00:00:00Z\"}\n",
                  crc32(payload.data(), payload.size()));
    std::ofstream cf(chunks_path.c_str(), std::ios::binary | std::ios::trunc);
    cf << header << payload;
    cf.close();

    // Embedding file per contract A.2.
    Vec<float> data;
    data.resize(n * dim);
    for (size_t i = 0; i < data.size(); ++i) data[i] = rng.uniform();
    std::string body(reinterpret_cast<const char*>(data.begin()), data.size() * 4);
    std::string out = "MDEB";
    uint32_t v1 = 1, sum = crc32(body.data(), body.size());
    out.append(reinterpret_cast<const char*>(&v1), 4);
    out.append(reinterpret_cast<const char*>(&sum), 4);
    std::string stamp = "2026-07-11T00:00:00Z";
    stamp.resize(24, '\0');
    out += stamp;
    uint32_t count = static_cast<uint32_t>(n);
    out.append(reinterpret_cast<const char*>(&count), 4);
    out.append(reinterpret_cast<const char*>(&dim), 4);
    std::string dtype = "float32";
    dtype.resize(8, '\0');
    out += dtype;
    out += body;
    std::ofstream ef(emb_path.c_str(), std::ios::binary | std::ios::trunc);
    ef.write(out.data(), static_cast<std::streamsize>(out.size()));
}

void run_tier(size_t n, const std::string& dir) {
    const uint32_t dim = 384;
    Rng rng;
    std::string chunks_path = dir + "/chunks.jsonl";
    std::string emb_path = dir + "/embeddings.bin";
    std::string cache_path = dir + "/engine_index.bin";
    write_fixtures(n, dim, chunks_path, emb_path, rng);

    // Cold path: everything a first `use <course>` does.
    double t0 = now_ms();
    EmbeddingMatrix emb = load_embeddings(emb_path);
    NormalizedVectors vectors;
    vectors.build(emb.data, emb.count, emb.dimension);
    Vec<ChunkRecord> chunks = load_chunks(chunks_path);
    InvertedIndex keyword;
    keyword.build(chunks);
    KdTree tree;
    tree.build(vectors);
    Lsh lsh;
    lsh.build(vectors);
    Hnsw hnsw(16, 100);
    hnsw.build(vectors);
    Vocabulary vocab;
    vocab.build(keyword);
    double cold_ms = now_ms() - t0;

    uint32_t source = source_checksum(chunks_path, emb_path);
    t0 = now_ms();
    save_course_cache(cache_path, chunks, keyword, tree, lsh, hnsw, source);
    double save_ms = now_ms() - t0;

    // Warm path: everything a later `use <course>` does.
    t0 = now_ms();
    EmbeddingMatrix emb2 = load_embeddings(emb_path);
    NormalizedVectors vectors2;
    vectors2.build(emb2.data, emb2.count, emb2.dimension);
    uint32_t source2 = source_checksum(chunks_path, emb_path);
    Vec<ChunkRecord> chunks2;
    InvertedIndex keyword2;
    KdTree tree2;
    Hnsw hnsw2;
    Lsh lsh2;
    std::string why;
    bool ok = load_course_cache(cache_path, source2, vectors2, chunks2,
                                keyword2, tree2, lsh2, hnsw2, why);
    Vocabulary vocab2;
    vocab2.build(keyword2);
    double warm_ms = now_ms() - t0;

    if (!ok) {
        std::printf("CACHE REFUSED: %s â€” benchmark invalid\n", why.c_str());
        std::exit(1);
    }
    // Sanity: warm answers must match cold answers.
    Vec<ScoredDoc> a = keyword.search("btree index optimizer", 5);
    Vec<ScoredDoc> b = keyword2.search("btree index optimizer", 5);
    if (a.size() != b.size() || (a.size() && a[0].chunk_index != b[0].chunk_index)) {
        std::printf("MISMATCH after cache load â€” benchmark invalid\n");
        std::exit(1);
    }

    std::printf("%8lu chunks x %u dims | cold build %7.0f ms | serialize %6.0f ms | "
                "warm load %7.0f ms %s | speedup %.1fx\n",
                static_cast<unsigned long>(n), dim, cold_ms, save_ms, warm_ms,
                warm_ms < 1000.0 ? "(<1 s budget: PASS)" : "(<1 s budget: FAIL)",
                cold_ms / (warm_ms > 0 ? warm_ms : 1));
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("Madad index load benchmark (synthetic, disclosed; "
                "includes embedding load + vocabulary rebuild)\n");
    std::string dir = "build/bench_tmp";
    if (argc > 1) {
        for (int i = 1; i < argc; ++i)
            run_tier(static_cast<size_t>(std::atol(argv[i])), dir);
    } else {
        run_tier(20000, dir);
        run_tier(50000, dir);
    }
    return 0;
}
