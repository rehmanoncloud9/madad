// Madad Engine â€” assert-based test runner (no framework dependency).
// Tests write their own fixture files (valid and deliberately corrupt) into a
// temp directory, so the suite is self-contained.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "../src/core/crc32.hpp"
#include "../src/core/hash_table.hpp"
#include "../src/core/heap.hpp"
#include "../src/core/json.hpp"
#include "../src/core/list.hpp"
#include "../src/core/sort.hpp"
#include "../src/core/vec.hpp"
#include "../src/io/loaders.hpp"
#include "../src/retrieval/hybrid.hpp"
#include "../src/retrieval/keyword.hpp"
#include "../src/retrieval/rerank.hpp"
#include "../src/retrieval/sample.hpp"
#include "../src/retrieval/tokenizer.hpp"
#include "../src/vector/common.hpp"
#include "../src/vector/hnsw.hpp"
#include "../src/vector/kdtree.hpp"
#include "../src/vector/lsh.hpp"
#include "../src/assess/weakness.hpp"
#include "../src/core/queue.hpp"
#include "../src/graph/concept_graph.hpp"
#include "../src/io/binio.hpp"
#include "../src/io/course_cache.hpp"
#include "../src/vocab/search_tree.hpp"
#include "../src/vocab/trie.hpp"
#include "../src/vocab/vocabulary.hpp"

using namespace madad;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                    \
    } while (0)

#define CHECK_THROWS_MSG(expr, substr)                                       \
    do {                                                                     \
        ++g_checks;                                                          \
        bool caught = false;                                                 \
        try { (void)(expr); }                                                \
        catch (const EngineError& e) {                                       \
            caught = std::string(e.what()).find(substr) != std::string::npos;\
            if (!caught)                                                     \
                std::printf("FAIL %s:%d: wrong message: %s (wanted '%s')\n", \
                            __FILE__, __LINE__, e.what(), substr);           \
        }                                                                    \
        if (!caught) {                                                       \
            ++g_failures;                                                    \
            std::printf("FAIL %s:%d: expected EngineError('%s') from %s\n",  \
                        __FILE__, __LINE__, substr, #expr);                  \
        }                                                                    \
    } while (0)

static std::string g_tmp_dir;

static std::string tmp_path(const std::string& name) {
    return g_tmp_dir + "/" + name;
}

static void write_bytes(const std::string& path, const std::string& bytes) {
    std::ofstream out(path.c_str(), std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Build a JSON-family file exactly as the Brain would (contract A.1).
static std::string json_family_file(const std::string& payload, int version) {
    char header[160];
    std::snprintf(header, sizeof(header),
                  "{\"format_version\":%d,\"checksum\":%u,"
                  "\"created_at\":\"2026-07-11T00:00:00Z\"}\n",
                  version, crc32(payload.data(), payload.size()));
    return std::string(header) + payload;
}

static void append_u32le(std::string& out, uint32_t v) {
    out += static_cast<char>(v & 0xFF);
    out += static_cast<char>((v >> 8) & 0xFF);
    out += static_cast<char>((v >> 16) & 0xFF);
    out += static_cast<char>((v >> 24) & 0xFF);
}

// Build an embedding file exactly as the Brain would (contract A.2).
static std::string embedding_file(uint32_t count, uint32_t dim, const float* values,
                                  int version = 1) {
    std::string payload(reinterpret_cast<const char*>(values),
                        static_cast<size_t>(count) * dim * 4);
    std::string out = "MDEB";
    append_u32le(out, static_cast<uint32_t>(version));
    append_u32le(out, crc32(payload.data(), payload.size()));
    std::string created = "2026-07-11T00:00:00Z";
    created.resize(24, '\0');
    out += created;
    append_u32le(out, count);
    append_u32le(out, dim);
    std::string dtype = "float32";
    dtype.resize(8, '\0');
    out += dtype;
    out += payload;
    return out;
}

// --- Vec -------------------------------------------------------------------

static void test_vec() {
    Vec<int> v;
    for (int i = 0; i < 100; ++i) v.push_back(i * 3);
    CHECK(v.size() == 100);
    CHECK(v[0] == 0 && v[99] == 297);
    Vec<int> copy = v;
    copy[0] = -1;
    CHECK(v[0] == 0 && copy[0] == -1);
    Vec<int> moved = std::move(copy);
    CHECK(moved.size() == 100 && moved[0] == -1);
}

// --- CRC32 -------------------------------------------------------------------

static void test_crc32() {
    // Standard check value for CRC-32/IEEE.
    CHECK(crc32("123456789", 9) == 0xCBF43926u);
    CHECK(crc32("", 0) == 0u);
    // Must match zlib.crc32(b"madad") on the Brain side.
    CHECK(crc32("madad", 5) == 0x5dfd48dcu);
}

// --- JSON --------------------------------------------------------------------

static void test_json() {
    std::string err;
    JsonValue* v = json_parse(
        "{\"mode\":\"hybrid\",\"k\":5,\"nested\":{\"a\":[1,2.5,true,null]},"
        "\"text\":\"caf\\u00e9 \\\"quoted\\\"\\n\"}", err);
    CHECK(v != nullptr);
    if (v) {
        CHECK(v->getString("mode") == "hybrid");
        CHECK(v->getNumber("k") == 5);
        const JsonValue* nested = v->get("nested");
        CHECK(nested && nested->get("a") && nested->get("a")->items().size() == 4);
        CHECK(nested->get("a")->items()[1]->asNumber() == 2.5);
        CHECK(nested->get("a")->items()[2]->asBool() == true);
        CHECK(nested->get("a")->items()[3]->isNull());
        CHECK(v->getString("text") == "caf\xC3\xA9 \"quoted\"\n");  // Ã© â†’ UTF-8
        delete v;
    }
    // Errors are reported, not crashed on.
    CHECK(json_parse("{\"unterminated\": \"", err) == nullptr);
    CHECK(json_parse("{\"a\":1,}", err) == nullptr);
    CHECK(json_parse("[1,2", err) == nullptr);
    CHECK(json_parse("", err) == nullptr);
    // Round-trip escaping.
    CHECK(json_escape("a\"b\\c\nd\te") == "a\\\"b\\\\c\\nd\\te");
    // Surrogate pair â†’ 4-byte UTF-8.
    v = json_parse("\"\\ud83d\\ude00\"", err);
    CHECK(v && v->asString() == "\xF0\x9F\x98\x80");
    delete v;
}

// --- Header verification -------------------------------------------------------

static void test_header_io() {
    std::string good = tmp_path("good.json");
    write_bytes(good, json_family_file("{\"courses\": {}}", 1));
    CHECK(read_json_family_payload(good, 1) == "{\"courses\": {}}");

    std::string corrupt = tmp_path("corrupt.json");
    std::string file = json_family_file("{\"courses\": {}}", 1);
    file[file.size() - 2] = 'X';  // flip a payload byte
    write_bytes(corrupt, file);
    CHECK_THROWS_MSG(read_json_family_payload(corrupt, 1), "checksum mismatch");

    std::string newer = tmp_path("newer.json");
    write_bytes(newer, json_family_file("{}", 99));
    CHECK_THROWS_MSG(read_json_family_payload(newer, 1), "newer than supported");

    CHECK_THROWS_MSG(read_json_family_payload(tmp_path("missing.json"), 1), "not found");

    std::string headerless = tmp_path("headerless.json");
    write_bytes(headerless, "no newline here");
    CHECK_THROWS_MSG(read_json_family_payload(headerless, 1), "missing header");
}

// --- Chunk + embedding loaders --------------------------------------------------

static const char* kChunkLines =
    "{\"chunk_id\":\"aa11\",\"course_id\":\"DBS\",\"doc_type\":\"lecture\","
    "\"source_file\":\"lec1.pdf\",\"page_or_slide\":\"page 1\","
    "\"text\":\"normalization removes redundancy\",\"topic_tags\":[\"normalization\"]}\n"
    "{\"chunk_id\":\"bb22\",\"course_id\":\"DBS\",\"doc_type\":\"handout_image\","
    "\"source_file\":\"scan.png\",\"page_or_slide\":\"image\","
    "\"text\":\"blurry scan text\",\"topic_tags\":[],\"ocr_confidence\":41.5}\n";

static void test_chunk_loader() {
    std::string path = tmp_path("chunks.jsonl");
    write_bytes(path, json_family_file(kChunkLines, 1));
    Vec<ChunkRecord> chunks = load_chunks(path);
    CHECK(chunks.size() == 2);
    CHECK(chunks[0].chunk_id == "aa11");
    CHECK(chunks[0].topic_tags.size() == 1 && chunks[0].topic_tags[0] == "normalization");
    CHECK(chunks[0].ocr_confidence < 0 && !chunks[0].low_confidence);
    CHECK(chunks[1].ocr_confidence == 41.5);
    CHECK(chunks[1].low_confidence);  // below 60 â†’ excluded from ranking by default

    std::string bad = tmp_path("badchunks.jsonl");
    write_bytes(bad, json_family_file("{this is not json}\n", 1));
    CHECK_THROWS_MSG(load_chunks(bad), "bad chunk on payload line 1");
}

static void test_embedding_loader() {
    float values[6] = {1.5f, -2.0f, 0.25f, 4.0f, 5.5f, -6.75f};
    std::string path = tmp_path("emb.bin");
    write_bytes(path, embedding_file(2, 3, values));
    EmbeddingMatrix m = load_embeddings(path);
    CHECK(m.count == 2 && m.dimension == 3);
    CHECK(m.row(0)[0] == 1.5f && m.row(1)[2] == -6.75f);

    std::string corrupt = tmp_path("emb_corrupt.bin");
    std::string file = embedding_file(2, 3, values);
    file[file.size() - 1] ^= 0x1;
    write_bytes(corrupt, file);
    CHECK_THROWS_MSG(load_embeddings(corrupt), "checksum mismatch");

    std::string truncated = tmp_path("emb_trunc.bin");
    write_bytes(truncated, embedding_file(2, 3, values).substr(0, 60));
    CHECK_THROWS_MSG(load_embeddings(truncated), "payload is");

    std::string notmagic = tmp_path("emb_magic.bin");
    file = embedding_file(2, 3, values);
    file[0] = 'X';
    write_bytes(notmagic, file);
    CHECK_THROWS_MSG(load_embeddings(notmagic), "bad magic");
}

// --- Registry + full course load ---------------------------------------------

static void test_registry_and_course_load() {
    float values[6] = {1, 2, 3, 4, 5, 6};
    write_bytes(tmp_path("chunks.jsonl"), json_family_file(kChunkLines, 1));
    write_bytes(tmp_path("emb.bin"), embedding_file(2, 3, values));

    std::string registry = tmp_path("registry.json");
    std::string payload =
        "{\"courses\": {\"DBS\": {\"semester\": \"FA26\", \"chunk_count\": 2,"
        " \"index_paths\": {\"chunks\": \"chunks.jsonl\", \"embeddings\": \"emb.bin\"}}}}";
    write_bytes(registry, json_family_file(payload, 1));

    Vec<CourseEntry> entries = load_registry(registry);
    CHECK(entries.size() == 1);
    CHECK(entries[0].course_id == "DBS" && entries[0].chunk_count == 2);

    CourseIndex index = load_course(registry, "DBS");
    CHECK(index.chunks.size() == 2);
    CHECK(index.embeddings.count == 2 && index.embeddings.dimension == 3);

    CHECK_THROWS_MSG(load_course(registry, "NOPE"), "not in registry");

    // Row-alignment violation: 3 embedding rows for 2 chunks â†’ corruption.
    float three_rows[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    write_bytes(tmp_path("emb.bin"), embedding_file(3, 3, three_rows));
    CHECK_THROWS_MSG(load_course(registry, "DBS"), "embedding count");
}

// --- Core structures (Phase 3) -----------------------------------------------

static void test_linked_lists() {
    SinglyList<int> s;
    s.push_front(1);
    s.push_front(2);
    s.push_front(3);  // list: 3 2 1
    CHECK(s.size() == 3);
    CHECK(*s.find_if([](int v) { return v == 2; }) == 2);
    CHECK(s.find_if([](int v) { return v == 9; }) == nullptr);
    CHECK(s.remove_first([](int v) { return v == 2; }));
    CHECK(s.size() == 2 && s.head()->value == 3 && s.head()->next->value == 1);

    SinglyList<int>::Node* n = s.pop_node();
    CHECK(n->value == 3 && s.size() == 1);
    SinglyList<int> other;
    other.adopt(n);
    CHECK(other.size() == 1 && other.head()->value == 3);

    DoublyList<std::string> d;
    d.push_back("first");
    d.push_back("second");
    d.push_front("zeroth");
    CHECK(d.size() == 3);
    CHECK(d.head()->value == "zeroth" && d.tail()->value == "second");
    CHECK(d.tail()->prev->value == "first" && d.head()->next->value == "first");
    d.pop_front();
    CHECK(d.head()->value == "first" && d.head()->prev == nullptr);
}

static void test_hash_table() {
    HashTable<int> t(4);  // tiny initial size forces rehashing
    for (int i = 0; i < 200; ++i) {
        char key[16];
        std::snprintf(key, sizeof(key), "term%d", i);
        t.get_or_insert(key) = i * 7;
    }
    CHECK(t.size() == 200);
    CHECK(t.bucket_count() > 4);  // rehash happened
    CHECK(*t.find("term0") == 0 && *t.find("term199") == 199 * 7);
    CHECK(t.find("absent") == nullptr);
    t.get_or_insert("term5") = -1;  // update, not duplicate
    CHECK(t.size() == 200 && *t.find("term5") == -1);
    CHECK(t.erase("term5") && t.find("term5") == nullptr && t.size() == 199);
    CHECK(!t.erase("term5"));

    size_t visited = 0;
    t.for_each([&](const std::string&, const int&) { ++visited; });
    CHECK(visited == 199);
}

static void test_heap_and_sorts() {
    struct Max { bool operator()(int a, int b) const { return a > b; } };
    BinaryHeap<int, Max> h;
    int input[] = {5, 1, 9, 3, 9, 0, 7};
    for (int v : input) h.push(v);
    CHECK(h.top() == 9);
    int prev = h.pop();
    while (!h.empty()) {
        int cur = h.pop();
        CHECK(prev >= cur);  // max-heap pops descending
        prev = cur;
    }

    // Both sorts, same comparator, same expected order (descending).
    auto desc = [](int a, int b) { return a > b; };
    int a1[] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5};
    int a2[] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5};
    quick_sort(a1, 11, desc);
    heap_sort(a2, 11, desc);
    for (size_t i = 0; i < 11; ++i) {
        if (i) CHECK(a1[i - 1] >= a1[i]);
        CHECK(a1[i] == a2[i]);
    }
    // Larger adversarial case: already sorted ascending, sort descending.
    Vec<int> big1, big2;
    for (int i = 0; i < 5000; ++i) { big1.push_back(i); big2.push_back(i); }
    quick_sort(big1.begin(), big1.size(), desc);
    heap_sort(big2.begin(), big2.size(), desc);
    for (size_t i = 0; i < big1.size(); ++i) {
        CHECK(big1[i] == 4999 - static_cast<int>(i));
        CHECK(big1[i] == big2[i]);
    }
}

// --- Retrieval (Phase 3) --------------------------------------------------------

static void test_tokenizer() {
    Vec<std::string> tokens;
    tokenize("The B-tree indexes support RANGE queries, and the hash-index doesn't!",
             tokens);
    // "the"/"and" are stopwords; 1-char "b" dropped; case folded.
    bool has_tree = false, has_range = false, has_the = false;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == "tree") has_tree = true;
        if (tokens[i] == "range") has_range = true;
        if (tokens[i] == "the") has_the = true;
    }
    CHECK(has_tree && has_range && !has_the);
    CHECK(is_stopword("the") && !is_stopword("normalization"));
}

static Vec<ChunkRecord> retrieval_corpus() {
    const char* texts[] = {
        "A primary key uniquely identifies each row in a relational table.",
        "Foreign keys enforce referential integrity between related tables.",
        "Normalization organizes tables to reduce redundancy and anomalies.",
        "B-tree indexes support range queries and speed up lookups.",
        "Two-phase locking guarantees serializability of transactions.",
        "The primary key of the fact table is often a composite key key key.",
    };
    Vec<ChunkRecord> chunks;
    for (int i = 0; i < 6; ++i) {
        ChunkRecord c;
        char id[8];
        std::snprintf(id, sizeof(id), "c%d", i);
        c.chunk_id = id;
        c.text = texts[i];
        chunks.push_back(std::move(c));
    }
    return chunks;
}

static void test_keyword_search() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);
    CHECK(index.indexed_docs() == 6);
    CHECK(index.vocabulary_size() > 20);

    Vec<ScoredDoc> hits = index.search("primary key", 3);
    CHECK(hits.size() >= 2);
    // Docs 0 and 5 both match both terms; 5 has more "key"s but is longer.
    CHECK(hits[0].chunk_index == 0 || hits[0].chunk_index == 5);
    CHECK(hits[0].score >= hits[1].score);  // ranked descending

    // Single strong term.
    hits = index.search("normalization", 3);
    CHECK(hits.size() == 1 && hits[0].chunk_index == 2);

    // No matches â†’ empty, not an error.
    CHECK(index.search("astrophysics", 3).size() == 0);
    CHECK(index.search("", 3).size() == 0);

    // k truncates.
    CHECK(index.search("table tables key", 2).size() == 2);
}

static void test_linear_scan_agrees_with_index() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);
    const char* queries[] = {"primary key", "range queries", "tables", "locking"};
    for (const char* q : queries) {
        Vec<ScoredDoc> a = index.search(q, 6);
        Vec<ScoredDoc> b = linear_scan_search(chunks, q, 6);
        CHECK(a.size() == b.size());
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            CHECK(a[i].chunk_index == b[i].chunk_index);
            CHECK(a[i].score - b[i].score < 1e-9 && b[i].score - a[i].score < 1e-9);
        }
    }
}

static void test_low_confidence_excluded_by_default() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    chunks[2].low_confidence = true;  // the only "normalization" doc
    InvertedIndex index;
    index.build(chunks);
    CHECK(index.search("normalization", 3).size() == 0);
    CHECK(index.search("normalization", 3, /*include_flagged=*/true).size() == 1);
    CHECK(linear_scan_search(chunks, "normalization", 3).size() == 0);
}

static void test_snippet() {
    Vec<std::string> terms;
    tokenize("serializability", terms);
    std::string text = "Padding padding padding. Two-phase locking guarantees "
                       "serializability of transactions even under contention. "
                       "More trailing text follows here to force the window.";
    std::string snip = make_snippet(text, terms);
    CHECK(snip.find("serializability") != std::string::npos);
    CHECK(snip.size() < text.size() + 8);
}

// --- Vector search (Phase 3) -----------------------------------------------------

struct TestRng {
    uint64_t state = 12345;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float uniform() {  // [-1, 1)
        return static_cast<float>(next() % 20000) / 10000.0f - 1.0f;
    }
};

// Clustered points look like real embeddings: centers + small noise.
static Vec<float> clustered_points(uint32_t n, uint32_t dim, uint32_t clusters,
                                   TestRng& rng) {
    Vec<float> centers;
    for (uint32_t i = 0; i < clusters * dim; ++i) centers.push_back(rng.uniform());
    Vec<float> pts;
    pts.reserve(static_cast<size_t>(n) * dim);
    for (uint32_t p = 0; p < n; ++p) {
        uint32_t c = static_cast<uint32_t>(rng.next() % clusters);
        for (uint32_t d = 0; d < dim; ++d)
            pts.push_back(centers[c * dim + d] + rng.uniform() * 0.1f);
    }
    return pts;
}

static void test_kdtree_matches_brute_force() {
    TestRng rng;
    const uint32_t dims[] = {8, 64};
    for (uint32_t dim : dims) {
        Vec<float> pts = clustered_points(600, dim, 12, rng);
        NormalizedVectors vectors;
        vectors.build(pts.begin(), 600, dim);
        KdTree tree;
        tree.build(vectors);

        for (int q = 0; q < 20; ++q) {
            Vec<float> query;
            for (uint32_t d = 0; d < dim; ++d) query.push_back(rng.uniform());
            normalize(query.begin(), dim);

            Vec<ScoredDoc> exact = brute_force_knn(vectors, query.begin(), 10);
            Vec<ScoredDoc> tree_hits = tree.search(query.begin(), 10);
            CHECK(tree_hits.size() == exact.size());
            // KD-tree k-NN is exact: identical scores in identical order
            // (indexes may differ only on exact ties).
            for (size_t i = 0; i < exact.size() && i < tree_hits.size(); ++i) {
                double diff = exact[i].score - tree_hits[i].score;
                CHECK(diff < 1e-9 && diff > -1e-9);
            }
        }
    }
}

static void test_lsh_recall_on_clusters() {
    TestRng rng;
    const uint32_t dim = 64;
    Vec<float> pts = clustered_points(800, dim, 10, rng);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), 800, dim);
    Lsh lsh(12, 10);
    lsh.build(vectors);

    // Query = an indexed point, jittered: its cluster must be found.
    int found_top1 = 0;
    const int kQueries = 30;
    for (int q = 0; q < kQueries; ++q) {
        uint32_t target = static_cast<uint32_t>(rng.next() % 800);
        Vec<float> query;
        for (uint32_t d = 0; d < dim; ++d)
            query.push_back(vectors.row(target)[d] + rng.uniform() * 0.02f);
        normalize(query.begin(), dim);

        Vec<ScoredDoc> exact = brute_force_knn(vectors, query.begin(), 1);
        Vec<ScoredDoc> approx = lsh.search(query.begin(), 1);
        if (!approx.empty() && !exact.empty() &&
            approx[0].chunk_index == exact[0].chunk_index)
            ++found_top1;
        CHECK(lsh.last_candidates() < 800);  // must not degenerate to full scan
    }
    // Approximate structure: demand good-but-not-perfect recall.
    CHECK(found_top1 >= kQueries * 2 / 3);
}

static void test_hybrid_fusion() {
    // Doc 0 only in keyword list, doc 1 strong in both, doc 2 only in the
    // semantic list, doc 3 the keyword minimum (normalizes to 0).
    Vec<ScoredDoc> kw, sem;
    kw.push_back(ScoredDoc{0, 8.0});
    kw.push_back(ScoredDoc{1, 4.0});
    kw.push_back(ScoredDoc{3, 1.0});
    sem.push_back(ScoredDoc{1, 0.9});
    sem.push_back(ScoredDoc{2, 0.8});

    FusionWeights even;
    Vec<ScoredDoc> fused = fuse(kw, sem, even, 4, 5);
    CHECK(fused.size() == 4);
    CHECK(fused[0].chunk_index == 1);  // strong in both lists wins on merit

    // Weights are configurable and change the order: all-keyword ranks doc 0 first.
    FusionWeights kw_only;
    kw_only.keyword = 1.0;
    kw_only.semantic = 0.0;
    fused = fuse(kw, sem, kw_only, 4, 5);
    CHECK(fused.size() == 3);  // semantic-only doc 2 contributes nothing
    CHECK(fused[0].chunk_index == 0);
    for (size_t i = 0; i < fused.size(); ++i)
        CHECK(fused[i].chunk_index != 2);

    // Empty lists are fine.
    CHECK(fuse(Vec<ScoredDoc>(), Vec<ScoredDoc>(), even, 3, 5).size() == 0);

    // A chunk that is the minimum of BOTH lists (normalized score 0) must
    // appear once, not twice â€” membership isn't "accumulated score is 0".
    Vec<ScoredDoc> kw2, sem2;
    kw2.push_back(ScoredDoc{0, 8.0});
    kw2.push_back(ScoredDoc{1, 4.0});   // keyword minimum
    sem2.push_back(ScoredDoc{1, 0.5});  // semantic minimum too
    sem2.push_back(ScoredDoc{2, 0.9});
    fused = fuse(kw2, sem2, even, 5, 5);
    size_t doc1_count = 0;
    for (size_t i = 0; i < fused.size(); ++i)
        if (fused[i].chunk_index == 1) ++doc1_count;
    CHECK(doc1_count == 1);
}

static void test_rrf_fusion() {
    // RRF (Cormack et al. 2009) fuses on ranks: doc 1 sits at rank 2 in both
    // lists; docs 0/2 lead exactly one list each â€” consensus wins.
    Vec<ScoredDoc> kw, sem;
    kw.push_back(ScoredDoc{0, 8.0});
    kw.push_back(ScoredDoc{1, 4.0});
    sem.push_back(ScoredDoc{1, 0.9});
    sem.push_back(ScoredDoc{2, 0.8});

    FusionWeights even;  // method defaults to WeightedSum; select RRF
    even.method = FusionMethod::ReciprocalRank;
    Vec<ScoredDoc> fused = fuse_rrf(kw, sem, even, 3, 5);
    CHECK(fused.size() == 3);
    CHECK(fused[0].chunk_index == 1);  // strong in both lists ranks highest

    // Exact score check: RRF(d) = Î£ w / (k + rank), k=60, ranks 1-based.
    double expected_doc1 = 0.5 / 61.0 + 0.5 / 62.0;
    CHECK(fused[0].score - expected_doc1 < 1e-12 &&
          expected_doc1 - fused[0].score < 1e-12);
    double expected_doc0 = 0.5 / 61.0;
    CHECK(fused[1].chunk_index == 0 || fused[1].chunk_index == 2);
    CHECK(fused[1].score - expected_doc0 < 1e-12 &&
          expected_doc0 - fused[1].score < 1e-12);

    // Weights tilt the fusion: all-keyword RRF ranks by keyword rank alone.
    FusionWeights kw_only;
    kw_only.method = FusionMethod::ReciprocalRank;
    kw_only.keyword = 1.0;
    kw_only.semantic = 0.0;
    fused = fuse_rrf(kw, sem, kw_only, 3, 5);
    CHECK(fused.size() == 2);  // semantic-only doc 2 gets no vote
    CHECK(fused[0].chunk_index == 0);

    // A custom k scales every contribution identically.
    FusionWeights custom_k = even;
    custom_k.rrf_k = 10.0;
    fused = fuse_rrf(kw, sem, custom_k, 3, 5);
    double expected_custom = 0.5 / 11.0 + 0.5 / 12.0;
    CHECK(fused[0].chunk_index == 1);
    CHECK(fused[0].score - expected_custom < 1e-12 &&
          expected_custom - fused[0].score < 1e-12);

    // Empty inputs are fine.
    CHECK(fuse_rrf(Vec<ScoredDoc>(), Vec<ScoredDoc>(), even, 3, 5).size() == 0);

    // Scratch reuse gives identical answers to fresh buffers.
    FusionScratch scratch;
    Vec<ScoredDoc> a = fuse_rrf(kw, sem, even, 3, 5);
    Vec<ScoredDoc> b = fuse_rrf(kw, sem, even, 3, 5, &scratch);
    Vec<ScoredDoc> c = fuse_rrf(kw, sem, even, 3, 5, &scratch);
    CHECK(a.size() == b.size() && b.size() == c.size());
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].chunk_index == b[i].chunk_index &&
              b[i].chunk_index == c[i].chunk_index);
        CHECK(a[i].score - b[i].score < 1e-12 && b[i].score - a[i].score < 1e-12);
        CHECK(a[i].score - c[i].score < 1e-12 && c[i].score - a[i].score < 1e-12);
    }
}

static void test_lsh_multiprobe_recall() {
    TestRng rng;
    const uint32_t dim = 64;
    Vec<float> pts = clustered_points(800, dim, 10, rng);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), 800, dim);
    Lsh lsh(8, 10);  // fewer tables than the single-probe test: multi-probe
                     // must recover the recall (the paper's space argument)
    lsh.build(vectors);

    int found_single = 0, found_multi = 0;
    const int kQueries = 30;
    size_t candidates_single = 0, candidates_multi = 0;
    for (int q = 0; q < kQueries; ++q) {
        uint32_t target = static_cast<uint32_t>(rng.next() % 800);
        Vec<float> query;
        for (uint32_t d = 0; d < dim; ++d)
            query.push_back(vectors.row(target)[d] + rng.uniform() * 0.03f);
        normalize(query.begin(), dim);

        Vec<ScoredDoc> exact = brute_force_knn(vectors, query.begin(), 1);
        Vec<ScoredDoc> one = lsh.search(query.begin(), 1, 1);
        candidates_single += lsh.last_candidates();
        Vec<ScoredDoc> many = lsh.search(query.begin(), 1, 6);
        candidates_multi += lsh.last_candidates();
        if (!one.empty() && !exact.empty() &&
            one[0].chunk_index == exact[0].chunk_index)
            ++found_single;
        if (!many.empty() && !exact.empty() &&
            many[0].chunk_index == exact[0].chunk_index)
            ++found_multi;
    }
    // The core multi-probe property: more probes never hurt recall here and
    // recovered what extra tables would otherwise buy.
    CHECK(found_multi >= found_single);
    CHECK(candidates_multi >= candidates_single);
    CHECK(candidates_multi < 800u * static_cast<size_t>(kQueries));
}

// --- Vocabulary structures (Phase 3) ---------------------------------------------

static void test_trie_autocomplete() {
    Trie trie;
    trie.insert("normalization", 12);
    trie.insert("normal", 30);
    trie.insert("norms", 4);
    trie.insert("network", 9);
    trie.insert("node", 2);

    Vec<Suggestion> sugg = trie.complete("nor", 5);
    CHECK(sugg.size() == 3);
    CHECK(sugg[0].term == "normal" && sugg[0].count == 30);  // frequency-ranked
    CHECK(sugg[1].term == "normalization");
    CHECK(sugg[2].term == "norms");

    CHECK(trie.complete("no", 5).size() == 0);      // below 3-char minimum
    CHECK(trie.complete("xyz", 5).size() == 0);     // no such prefix
    CHECK(trie.complete("normali", 5).size() == 1); // deep prefix
    CHECK(trie.complete("network", 5).size() == 1); // full term completes itself

    Vec<Suggestion> capped = trie.complete("nor", 2);
    CHECK(capped.size() == 2);                       // max 5 honored (here 2)

    CHECK(trie.contains("node") && !trie.contains("nod"));
    trie.insert("node", 3);                          // re-insert accumulates
    CHECK(trie.complete("nod", 5)[0].count == 5);
}

static void test_bst_and_avl() {
    Bst<int> bst;
    AvlTree<int> avl;
    // Sorted insertion: the BST's worst case, the AVL's proof of value.
    const int kN = 500;
    for (int i = 0; i < kN; ++i) {
        char key[16];
        std::snprintf(key, sizeof(key), "term%05d", i);
        bst.insert(key, i);
        avl.insert(key, i);
    }
    CHECK(bst.size() == kN && avl.size() == kN);
    CHECK(bst.height() == kN);        // degenerated to a linked list
    CHECK(avl.height() <= 10);        // ~log2(500) â‰ˆ 9, balance enforced
    CHECK(avl.is_balanced());

    CHECK(*bst.find("term00250") == 250 && *avl.find("term00250") == 250);
    CHECK(bst.find("absent") == nullptr && avl.find("absent") == nullptr);

    // Update-in-place, not duplicate.
    avl.insert("term00250", -7);
    CHECK(avl.size() == kN && *avl.find("term00250") == -7);

    // Deletion: leaf, one-child, and two-child paths, balance kept throughout.
    for (int i = 0; i < kN; i += 3) {
        char key[16];
        std::snprintf(key, sizeof(key), "term%05d", i);
        CHECK(avl.erase(key));
        CHECK(bst.erase(key));
    }
    CHECK(avl.is_balanced());
    CHECK(avl.size() == bst.size());
    CHECK(avl.find("term00000") == nullptr && avl.find("term00001") != nullptr);
    CHECK(!avl.erase("term00000"));  // already gone
}

static void test_levenshtein_and_nearby() {
    CHECK(levenshtein_capped("normalization", "normalization", 2) == 0);
    CHECK(levenshtein_capped("normalizaton", "normalization", 2) == 1);   // deletion
    CHECK(levenshtein_capped("normelizatun", "normalization", 2) > 2);    // too far
    CHECK(levenshtein_capped("kitten", "sitting", 3) == 3);
    CHECK(levenshtein_capped("abc", "xyz", 2) == 3);                      // capped

    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);
    Vocabulary vocab;
    vocab.build(index);
    CHECK(vocab.term_count() == index.vocabulary_size());
    CHECK(vocab.contains("normalization"));

    // Misspelled query term â†’ the real term comes back.
    Vec<Suggestion> near = vocab.nearby("normalizatio", 3);
    CHECK(!near.empty() && near[0].term == "normalization");

    // Autocomplete through the vocabulary facade.
    Vec<Suggestion> sugg = vocab.autocomplete("ser", 5);
    CHECK(!sugg.empty() && sugg[0].term == "serializability");
}

// --- Serialization & course cache (Phase 3) ---------------------------------------

static bool same_results(const Vec<ScoredDoc>& a, const Vec<ScoredDoc>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].chunk_index != b[i].chunk_index) return false;
        double diff = a[i].score - b[i].score;
        if (diff > 1e-12 || diff < -1e-12) return false;
    }
    return true;
}

static void test_binio_round_trip() {
    BinWriter w;
    w.u8(7);
    w.u32(0xDEADBEEFu);
    w.u64(1234567890123456789ULL);
    w.f32(3.25f);
    w.f64(-2.5e10);
    w.str("naÃ¯ve cafÃ©");  // UTF-8 bytes survive
    w.str("");

    BinReader r(w.buffer().data(), w.buffer().size(), "test");
    CHECK(r.u8() == 7);
    CHECK(r.u32() == 0xDEADBEEFu);
    CHECK(r.u64() == 1234567890123456789ULL);
    CHECK(r.f32() == 3.25f);
    CHECK(r.f64() == -2.5e10);
    CHECK(r.str() == "naÃ¯ve cafÃ©");
    CHECK(r.str() == "" && r.done());

    // Truncated reads fail loud, never read garbage.
    BinReader short_reader(w.buffer().data(), 3, "test");
    short_reader.u8();
    CHECK_THROWS_MSG(short_reader.u32(), "truncated");
}

static void test_structure_serialization_round_trip() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);

    TestRng rng;
    Vec<float> pts = clustered_points(6, 16, 3, rng);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), 6, 16);
    KdTree tree;
    tree.build(vectors);
    Lsh lsh(6, 8);
    lsh.build(vectors);

    BinWriter w;
    index.serialize(w);
    tree.serialize(w);
    lsh.serialize(w);

    BinReader r(w.buffer().data(), w.buffer().size(), "test");
    InvertedIndex index2;
    KdTree tree2;
    Lsh lsh2;
    index2.deserialize(r);
    tree2.deserialize(r, vectors);
    lsh2.deserialize(r, vectors);
    CHECK(r.done());

    // A deserialized index answers identically to the one serialized.
    CHECK(index2.indexed_docs() == index.indexed_docs());
    CHECK(index2.vocabulary_size() == index.vocabulary_size());
    const char* queries[] = {"primary key", "normalization", "locking table"};
    for (const char* q : queries)
        CHECK(same_results(index.search(q, 6), index2.search(q, 6)));

    Vec<float> query;
    for (uint32_t d = 0; d < 16; ++d) query.push_back(rng.uniform());
    normalize(query.begin(), 16);
    CHECK(same_results(tree.search(query.begin(), 4), tree2.search(query.begin(), 4)));
    CHECK(same_results(lsh.search(query.begin(), 4), lsh2.search(query.begin(), 4)));
}

static void test_course_cache_file() {
    // Fixture interface files (source of the staleness checksum).
    float values[6 * 3] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 0, 1, 2, 0, 2, 3, 0, 3};
    std::string chunks_path = tmp_path("cc_chunks.jsonl");
    std::string emb_path = tmp_path("cc_emb.bin");
    write_bytes(chunks_path, json_family_file(kChunkLines, 1));
    write_bytes(emb_path, embedding_file(2, 3, values));  // only 2 rows used

    Vec<ChunkRecord> chunks = load_chunks(chunks_path);
    NormalizedVectors vectors;
    vectors.build(values, 2, 3);
    InvertedIndex keyword;
    keyword.build(chunks);
    KdTree tree;
    tree.build(vectors);
    Lsh lsh(4, 6);
    lsh.build(vectors);
    Hnsw hnsw(4, 16);
    hnsw.build(vectors);

    uint32_t source = source_checksum(chunks_path, emb_path);
    std::string cache_path = tmp_path("cc_engine_index.bin");
    save_course_cache(cache_path, chunks, keyword, tree, lsh, hnsw, source);

    Vec<ChunkRecord> chunks2;
    InvertedIndex keyword2;
    KdTree tree2;
    Lsh lsh2;
    Hnsw hnsw2;
    std::string why;

    // Fresh cache loads and matches.
    CHECK(load_course_cache(cache_path, source, vectors, chunks2, keyword2,
                            tree2, lsh2, hnsw2, why));
    CHECK(chunks2.size() == chunks.size());
    CHECK(chunks2[1].chunk_id == "bb22" && chunks2[1].low_confidence);
    CHECK(same_results(keyword.search("normalization", 5),
                       keyword2.search("normalization", 5)));

    // Stale: source checksum changed (as after re-ingestion).
    CHECK(!load_course_cache(cache_path, source ^ 0x1234u, vectors, chunks2,
                             keyword2, tree2, lsh2, hnsw2, why));
    CHECK(why.find("changed") != std::string::npos);

    // Corrupt: payload byte flipped â†’ checksum failure, not a crash.
    std::ifstream in(cache_path.c_str(), std::ios::binary);
    std::ostringstream buf;
    buf << in.rdbuf();
    std::string raw = buf.str();
    raw[raw.size() - 2] ^= 0x40;
    write_bytes(tmp_path("cc_corrupt.bin"), raw);
    CHECK(!load_course_cache(tmp_path("cc_corrupt.bin"), source, vectors, chunks2,
                             keyword2, tree2, lsh2, hnsw2, why));
    CHECK(why.find("checksum") != std::string::npos);

    // Missing file is a rebuild, not an error.
    CHECK(!load_course_cache(tmp_path("cc_missing.bin"), source, vectors, chunks2,
                             keyword2, tree2, lsh2, hnsw2, why));
}

// --- Concept graph (Phase 3) ------------------------------------------------------

static void add_tagged_chunk(Vec<ChunkRecord>& chunks, const char* id,
                             const char* t1, const char* t2 = nullptr,
                             const char* t3 = nullptr) {
    ChunkRecord c;
    c.chunk_id = id;
    c.text = "text";
    c.topic_tags.push_back(t1);
    if (t2) c.topic_tags.push_back(t2);
    if (t3) c.topic_tags.push_back(t3);
    chunks.push_back(std::move(c));
}

static void test_queue() {
    Queue<int> q;
    CHECK(q.empty());
    q.push(1);
    q.push(2);
    q.push(3);
    CHECK(q.size() == 3 && q.front() == 1);
    CHECK(q.pop() == 1 && q.pop() == 2 && q.pop() == 3);  // FIFO
    CHECK(q.empty());
}

static void test_concept_graph_build_and_traversals() {
    // keysâ€“normalization co-occur twice; keysâ€“indexing once;
    // indexingâ€“btrees once; "orphan" has no co-occurrences.
    Vec<ChunkRecord> chunks;
    add_tagged_chunk(chunks, "c1", "keys", "normalization");
    add_tagged_chunk(chunks, "c2", "keys", "normalization", "indexing");
    add_tagged_chunk(chunks, "c3", "indexing", "btrees");
    add_tagged_chunk(chunks, "c4", "orphan");
    ConceptGraph graph;
    graph.build_from_chunks(chunks);

    CHECK(graph.topic_count() == 5);
    CHECK(graph.edge_count() == 4);  // keys-norm, keys-idx, norm-idx, idx-btrees
    CHECK(graph.has_topic("orphan") && !graph.has_topic("nothere"));

    // Co-occurrence weight = number of chunks sharing the pair.
    const Vec<GraphEdge>& kn = graph.neighbors("keys");
    double keys_norm_weight = 0;
    for (size_t i = 0; i < kn.size(); ++i)
        if (graph.topics()[kn[i].to] == "normalization")
            keys_norm_weight = kn[i].weight;
    CHECK(keys_norm_weight == 2.0);

    // BFS depths from keys: norm/idx at 1, btrees at 2, orphan unreachable.
    Vec<BfsVisit> visits = graph.bfs("keys", 3);
    CHECK(visits.size() == 3);
    uint32_t btrees_depth = 0;
    bool saw_orphan = false;
    for (size_t i = 0; i < visits.size(); ++i) {
        if (visits[i].topic == "btrees") btrees_depth = visits[i].depth;
        if (visits[i].topic == "orphan") saw_orphan = true;
    }
    CHECK(btrees_depth == 2 && !saw_orphan);
    CHECK(graph.bfs("keys", 1).size() == 2);  // depth limit honored

    // DFS reaches the same connected component.
    CHECK(graph.dfs("keys").size() == 3);
    CHECK(graph.dfs("orphan").size() == 0);

    CHECK_THROWS_MSG(graph.bfs("nothere", 2), "unknown topic");
}

static void test_concept_graph_dijkstra_and_manual_edges() {
    Vec<ChunkRecord> chunks;
    // Chain: aâ€”b (weight 1), bâ€”c (weight 1); plus aâ€”c via a weak direct
    // edge from a single co-occurrence. Path aâ†’c: direct cost 1.0 vs
    // a-b-c cost 0.5+0.5 = 1.0 â€” tie; strengthen aâ€”b to weight 4.
    add_tagged_chunk(chunks, "c1", "a", "b");
    add_tagged_chunk(chunks, "c2", "a", "b");
    add_tagged_chunk(chunks, "c3", "a", "b");
    add_tagged_chunk(chunks, "c4", "a", "b");
    add_tagged_chunk(chunks, "c5", "b", "c");
    add_tagged_chunk(chunks, "c6", "b", "c");
    add_tagged_chunk(chunks, "c7", "b", "c");
    add_tagged_chunk(chunks, "c8", "b", "c");
    add_tagged_chunk(chunks, "c9", "a", "c");
    ConceptGraph graph;
    graph.build_from_chunks(chunks);

    // Through b: 1/4 + 1/4 = 0.5 < direct 1/1 = 1.0.
    LearningPath path = graph.dijkstra("a", "c");
    CHECK(path.topics.size() == 3);
    CHECK(path.topics[0] == "a" && path.topics[1] == "b" && path.topics[2] == "c");
    CHECK(path.cost == 0.5);

    // Unreachable topic â†’ empty path, not an error.
    add_tagged_chunk(chunks, "c10", "island");
    graph.build_from_chunks(chunks);
    CHECK(graph.dijkstra("a", "island").topics.size() == 0);

    // Manual edges from the contract A.5 file connect the island.
    std::string payload =
        "{\"nodes\": [\"island\"], \"edges\": ["
        "{\"a\": \"c\", \"b\": \"island\", \"weight\": 2.0, "
        "\"provenance\": \"manual\"}]}";
    std::string path_file = tmp_path("concept_graph.json");
    write_bytes(path_file, json_family_file(payload, 1));
    CHECK(graph.merge_graph_file(path_file));
    LearningPath to_island = graph.dijkstra("a", "island");
    CHECK(to_island.topics.size() == 4);  // a -> b -> c -> island
    CHECK(to_island.topics[3] == "island");

    const Vec<GraphEdge>& c_edges = graph.neighbors("island");
    CHECK(c_edges.size() == 1 &&
          c_edges[0].provenance == EdgeProvenance::Manual);

    // Missing file: no manual edges, not an error. Corrupt file: loud.
    CHECK(!graph.merge_graph_file(tmp_path("no_such_graph.json")));
    write_bytes(tmp_path("bad_graph.json"),
                json_family_file("{\"edges\": [{\"weight\": 1}]}", 1));
    CHECK_THROWS_MSG(graph.merge_graph_file(tmp_path("bad_graph.json")),
                     "missing 'a' or 'b'");
}

static void test_prerequisite_topo_and_mst() {
    // Undirected relatedness: a strong chain a-b-c-d plus a weak shortcut
    // a-d, so the MST keeps the three strong edges and drops the weak one.
    Vec<ChunkRecord> chunks;
    for (int i = 0; i < 4; ++i) add_tagged_chunk(chunks, "ab", "a", "b");
    for (int i = 0; i < 3; ++i) add_tagged_chunk(chunks, "bc", "b", "c");
    for (int i = 0; i < 2; ++i) add_tagged_chunk(chunks, "cd", "c", "d");
    add_tagged_chunk(chunks, "ad", "a", "d");  // weak shortcut, weight 1
    // Fix duplicate chunk_ids (add_tagged_chunk reuses the id) â€” ok for the
    // graph, which only reads topic_tags.
    ConceptGraph graph;
    graph.build_from_chunks(chunks);

    // Directed prerequisites: aâ†’bâ†’câ†’d (a DAG).
    std::string payload =
        "{\"prerequisites\": ["
        "{\"from\": \"a\", \"to\": \"b\", \"confidence\": 0.9},"
        "{\"from\": \"b\", \"to\": \"c\", \"confidence\": 0.8},"
        "{\"from\": \"c\", \"to\": \"d\", \"confidence\": 0.7, \"provenance\": \"manual\"}]}";
    write_bytes(tmp_path("prereq_graph.json"), json_family_file(payload, 1));
    CHECK(graph.merge_graph_file(tmp_path("prereq_graph.json")));
    CHECK(graph.prerequisite_count() == 3);

    // prerequisites_of: edges point INTO the topic.
    Vec<std::string> before_c = graph.prerequisites_of("c");
    CHECK(before_c.size() == 1 && before_c[0] == "b");
    CHECK(graph.prerequisites_of("a").size() == 0);

    // Topological order: a before b before c before d, no cycle.
    TopoOrder topo = graph.topological_order();
    CHECK(!topo.had_cycle && topo.dropped.size() == 0);
    CHECK(topo.order.size() == 4);
    auto pos = [&](const std::string& t) {
        for (size_t i = 0; i < topo.order.size(); ++i)
            if (topo.order[i] == t) return static_cast<int>(i);
        return -1;
    };
    CHECK(pos("a") < pos("b") && pos("b") < pos("c") && pos("c") < pos("d"));

    // MST backbone: 3 edges for 4 connected topics, the weak a-d dropped.
    Vec<MstEdge> mst = graph.mst_backbone();
    CHECK(mst.size() == 3);
    bool has_weak = false;
    for (size_t i = 0; i < mst.size(); ++i)
        if ((mst[i].a == "a" && mst[i].b == "d") ||
            (mst[i].a == "d" && mst[i].b == "a"))
            has_weak = true;
    CHECK(!has_weak);                 // weakest edge excluded
    CHECK(mst[0].weight == 4.0);      // strongest edge (a-b) first

    // A cycle aâ†’bâ†’câ†’a is broken by dropping its lowest-confidence edge.
    Vec<ChunkRecord> cyc;
    add_tagged_chunk(cyc, "x", "a", "b");
    ConceptGraph cgraph;
    cgraph.build_from_chunks(cyc);
    std::string cycle_payload =
        "{\"prerequisites\": ["
        "{\"from\": \"a\", \"to\": \"b\", \"confidence\": 0.9},"
        "{\"from\": \"b\", \"to\": \"c\", \"confidence\": 0.5},"
        "{\"from\": \"c\", \"to\": \"a\", \"confidence\": 0.8}]}";
    write_bytes(tmp_path("cycle_graph.json"), json_family_file(cycle_payload, 1));
    CHECK(cgraph.merge_graph_file(tmp_path("cycle_graph.json")));
    TopoOrder ct = cgraph.topological_order();
    CHECK(ct.had_cycle && ct.dropped.size() == 1);
    CHECK(ct.dropped[0] == "b -> c");   // the 0.5 edge, lowest confidence
    CHECK(ct.order.size() == 3);        // still a full order after breaking

    // Manual provenance wins over a lower-confidence inferred re-add.
    std::string override_payload =
        "{\"prerequisites\": ["
        "{\"from\": \"a\", \"to\": \"b\", \"confidence\": 0.4}]}";
    write_bytes(tmp_path("ovr_graph.json"),
                json_family_file(override_payload, 1));
    // 'a->b' manual at 0.9 already; an inferred 0.4 must not overwrite it.
    ConceptGraph mgraph;
    mgraph.build_from_chunks(cyc);
    std::string manual_first =
        "{\"prerequisites\": [{\"from\": \"a\", \"to\": \"b\", "
        "\"confidence\": 0.9, \"provenance\": \"manual\"}]}";
    write_bytes(tmp_path("manual_first.json"), json_family_file(manual_first, 1));
    CHECK(mgraph.merge_graph_file(tmp_path("manual_first.json")));
    CHECK(mgraph.merge_graph_file(tmp_path("ovr_graph.json")));
    CHECK(mgraph.prerequisite_count() == 1);  // still one edge, not overwritten
}

static double pagerank_of(const ConceptGraph& g, const Vec<double>& rank,
                          const char* topic) {
    const Vec<std::string>& topics = g.topics();
    for (size_t i = 0; i < topics.size(); ++i)
        if (topics[i] == topic) return rank[i];
    return -1.0;
}

static void test_pagerank_and_neighbors() {
    // Hub-and-spoke: "hub" co-occurs with a/b/c/d (4 edges), each spoke only
    // co-occurs with hub (1 edge each) â€” hub must rank highest by a wide
    // margin, and total rank must still sum to ~1.0 (mass conserved).
    Vec<ChunkRecord> chunks;
    add_tagged_chunk(chunks, "c1", "hub", "a");
    add_tagged_chunk(chunks, "c2", "hub", "b");
    add_tagged_chunk(chunks, "c3", "hub", "c");
    add_tagged_chunk(chunks, "c4", "hub", "d");
    ConceptGraph graph;
    graph.build_from_chunks(chunks);

    Vec<double> rank = graph.pagerank();
    CHECK(rank.size() == 5);
    double total = 0.0;
    for (size_t i = 0; i < rank.size(); ++i) total += rank[i];
    CHECK(total > 0.99 && total < 1.01);  // mass conserved

    double hub_rank = pagerank_of(graph, rank, "hub");
    double a_rank = pagerank_of(graph, rank, "a");
    CHECK(hub_rank > 0.0 && a_rank > 0.0);
    CHECK(hub_rank > a_rank * 2.0);  // hub dominates by a wide margin
    // Symmetric spokes rank equally (no reason for a/b/c/d to differ).
    double b_rank = pagerank_of(graph, rank, "b");
    CHECK(a_rank > b_rank - 1e-9 && a_rank < b_rank + 1e-9);

    // A topic with real edges but an unequal split: "strong" co-occurs with
    // hub 3x, "weak" only 1x â€” importance should favor the well-connected
    // side of an asymmetric graph too (a slightly richer topology check).
    Vec<ChunkRecord> chunks2;
    add_tagged_chunk(chunks2, "d1", "x", "strong");
    add_tagged_chunk(chunks2, "d2", "x", "strong");
    add_tagged_chunk(chunks2, "d3", "x", "strong");
    add_tagged_chunk(chunks2, "d4", "x", "weak");
    ConceptGraph graph2;
    graph2.build_from_chunks(chunks2);
    Vec<double> rank2 = graph2.pagerank();
    CHECK(pagerank_of(graph2, rank2, "strong") >
          pagerank_of(graph2, rank2, "weak"));

    // Orphan (zero-degree) topic still gets a share via dangling-mass
    // redistribution, not zero and not a crash.
    Vec<ChunkRecord> chunks3;
    add_tagged_chunk(chunks3, "e1", "linked1", "linked2");
    add_tagged_chunk(chunks3, "e2", "orphan");
    ConceptGraph graph3;
    graph3.build_from_chunks(chunks3);
    Vec<double> rank3 = graph3.pagerank();
    CHECK(pagerank_of(graph3, rank3, "orphan") > 0.0);

    // neighbors() already existed (used by the interactive 'graph <topic>'
    // command); confirm weight is directly readable per edge, which is what
    // F6 weakness propagation needs beyond what BFS depth alone exposes.
    const Vec<GraphEdge>& hub_neighbors = graph.neighbors("hub");
    CHECK(hub_neighbors.size() == 4);
    for (size_t i = 0; i < hub_neighbors.size(); ++i)
        CHECK(hub_neighbors[i].weight == 1.0);
}

// --- Weakness tracking & revision packs (P1) ---------------------------------

static Assessment make_assessment(const char* id, const char* date,
                                  double obtained, double total,
                                  std::initializer_list<const char*> qids) {
    Assessment a;
    a.assessment_id = id;
    a.date = date;
    a.type = "quiz";
    a.marks_obtained = obtained;
    a.marks_total = total;
    a.has_marks = total > 0;
    for (const char* q : qids) a.question_chunk_ids.push_back(q);
    return a;
}

static void test_weakness_scoring() {
    // Chunks: q1..q3 are quiz questions with tags; s1 a lecture slide.
    Vec<ChunkRecord> chunks;
    add_tagged_chunk(chunks, "q1", "normalization");
    add_tagged_chunk(chunks, "q2", "sql", "normalization");
    add_tagged_chunk(chunks, "q3", "sql");
    chunks[0].doc_type = chunks[1].doc_type = chunks[2].doc_type = "quiz";
    add_tagged_chunk(chunks, "s1", "normalization");
    chunks[3].doc_type = "lecture";
    chunks[3].text = "normalization removes redundancy from relations";

    Vec<Assessment> assessments;
    // Quiz A: 40% touching normalization+sql. Quiz B: 90% touching sql only.
    assessments.push_back(make_assessment("A", "2026-03-01", 4, 10, {"q1", "q2"}));
    assessments.push_back(make_assessment("B", "2026-04-01", 9, 10, {"q3"}));
    // Upcoming (no marks) and an unparsable stale id (skipped, not fatal).
    Assessment up = make_assessment("C", "2026-08-01", 0, 0, {});
    up.title = "final";
    assessments.push_back(up);
    assessments.push_back(make_assessment("D", "2026-05-01", 5, 10, {"ghost"}));

    Vec<TopicScore> scores = topic_scores(chunks, assessments);
    CHECK(scores.size() == 2);
    // normalization: only quiz A â†’ 0.40. sql: (0.40 + 0.90)/2 = 0.65.
    CHECK(scores[0].topic == "normalization");
    CHECK(scores[0].average > 0.399 && scores[0].average < 0.401);
    CHECK(scores[0].samples == 1);
    CHECK(scores[1].topic == "sql");
    CHECK(scores[1].average > 0.649 && scores[1].average < 0.651);

    Vec<TopicScore> weakest = weakest_topics(scores, 1);
    CHECK(weakest.size() == 1 && weakest[0].topic == "normalization");

    Vec<Assessment> next = upcoming_assessments(assessments);
    CHECK(next.size() == 1 && next[0].assessment_id == "C");
}

static void test_rerank_features_and_ordering() {
    // c0 lecture[normalization], c1 notes[sql], c2 low-OCR handout[sql],
    // c3 lecture[sql].
    Vec<ChunkRecord> chunks;
    add_tagged_chunk(chunks, "c0", "normalization");
    add_tagged_chunk(chunks, "c1", "sql");
    add_tagged_chunk(chunks, "c2", "sql");
    add_tagged_chunk(chunks, "c3", "sql");
    chunks[0].doc_type = "lecture";
    chunks[1].doc_type = "notes";
    chunks[2].doc_type = "handout_image";
    chunks[2].ocr_confidence = 40.0;
    chunks[3].doc_type = "lecture";

    // Keyword: c0 max, c1 min. Semantic: c1 max, c2 min, c3 middle.
    Vec<ScoredDoc> kw, sem;
    kw.push_back(ScoredDoc{0, 8.0});
    kw.push_back(ScoredDoc{1, 4.0});
    sem.push_back(ScoredDoc{1, 0.9});
    sem.push_back(ScoredDoc{2, 0.5});
    sem.push_back(ScoredDoc{3, 0.7});

    Vec<TopicScore> no_scores;
    Vec<std::string> no_topics;

    auto find = [](const Vec<RerankedDoc>& docs, uint32_t idx) -> const RerankedDoc* {
        for (size_t i = 0; i < docs.size(); ++i)
            if (docs[i].chunk_index == idx) return &docs[i];
        return nullptr;
    };

    // Pool is the union of both lists; per-list min-max features, 0 if absent.
    RerankWeights bm25_only;
    bm25_only.bm25 = 1.0;
    bm25_only.semantic = bm25_only.topic_match = 0.0;
    bm25_only.type_prior = bm25_only.ocr_conf = bm25_only.weakness = 0.0;
    Vec<RerankedDoc> out = rerank(kw, sem, chunks, no_scores, no_topics,
                                  bm25_only, 10);
    CHECK(out.size() == 4);
    CHECK(out[0].chunk_index == 0 && out[0].score > 0.999);
    CHECK(find(out, 1)->features.bm25 == 0.0);       // keyword minimum
    CHECK(find(out, 1)->features.semantic == 1.0);   // semantic maximum
    CHECK(find(out, 2)->features.bm25 == 0.0);       // absent from keyword
    CHECK(find(out, 2)->features.semantic == 0.0);   // semantic minimum
    CHECK(find(out, 3)->features.semantic > 0.499 &&
          find(out, 3)->features.semantic < 0.501);
    // Static features are computed regardless of the active weights.
    CHECK(find(out, 0)->features.type_prior == 1.0);   // lecture
    CHECK(find(out, 1)->features.type_prior == 0.8);   // notes
    CHECK(find(out, 2)->features.ocr_conf > 0.399 &&
          find(out, 2)->features.ocr_conf < 0.401);    // 40 / 100
    CHECK(find(out, 0)->features.ocr_conf == 1.0);     // not OCR-derived

    // topic_match = |tags âˆ© query_topics| / |query_topics|, ties broken by
    // chunk_index for deterministic output.
    Vec<std::string> sql_topic;
    sql_topic.push_back("sql");
    RerankWeights topic_only;
    topic_only.bm25 = topic_only.semantic = 0.0;
    topic_only.topic_match = 1.0;
    topic_only.type_prior = topic_only.ocr_conf = topic_only.weakness = 0.0;
    out = rerank(kw, sem, chunks, no_scores, sql_topic, topic_only, 10);
    CHECK(out[0].chunk_index == 1);  // sql-tagged, lowest index among ties
    CHECK(find(out, 0)->features.topic_match == 0.0);
    CHECK(find(out, 1)->features.topic_match == 1.0);

    // Weakness: 1 âˆ’ topic average, only when the weight opts in.
    Vec<TopicScore> scores;
    TopicScore sql_score;
    sql_score.topic = "sql";
    sql_score.average = 0.3;
    sql_score.samples = 2;
    scores.push_back(sql_score);
    RerankWeights weak_only;
    weak_only.bm25 = weak_only.semantic = weak_only.topic_match = 0.0;
    weak_only.type_prior = weak_only.ocr_conf = 0.0;
    weak_only.weakness = 1.0;
    out = rerank(kw, sem, chunks, scores, no_topics, weak_only, 10);
    CHECK(out[0].chunk_index == 1);  // weak sql topic, lowest index of ties
    CHECK(find(out, 1)->features.weakness > 0.699 &&
          find(out, 1)->features.weakness < 0.701);
    CHECK(find(out, 0)->features.weakness == 0.0);  // no score for its topic
    out = rerank(kw, sem, chunks, scores, no_topics, bm25_only, 10);
    CHECK(find(out, 1)->features.weakness == 0.0);  // weight 0 â†’ not computed

    // Quality prior (contract A.4, DESIGN_V2 F13b): per-query chunk_id â†’ [0,1]
    // feedback map, opt-in like weakness; a chunk absent from the map scores
    // the neutral 0.5.
    Vec<std::string> quality_ids;
    Vec<double> quality_values;
    quality_ids.push_back("c1");
    quality_values.push_back(0.9);   // c1 helped users
    quality_ids.push_back("c3");
    quality_values.push_back(0.1);   // c3 repeatedly failed them
    RerankWeights quality_only;
    quality_only.bm25 = quality_only.semantic = quality_only.topic_match = 0.0;
    quality_only.type_prior = quality_only.ocr_conf = quality_only.weakness = 0.0;
    quality_only.quality_prior = 1.0;
    out = rerank(kw, sem, chunks, no_scores, no_topics, quality_only, 10,
                 quality_ids, quality_values);
    CHECK(out[0].chunk_index == 1);                    // highest prior (0.9)
    CHECK(out[out.size() - 1].chunk_index == 3);       // lowest prior (0.1)
    CHECK(find(out, 1)->features.quality_prior > 0.899 &&
          find(out, 1)->features.quality_prior < 0.901);
    CHECK(find(out, 3)->features.quality_prior > 0.099 &&
          find(out, 3)->features.quality_prior < 0.101);
    CHECK(find(out, 0)->features.quality_prior == 0.5);  // no feedback â†’ neutral
    // Weight 0 â†’ prior not consulted (stays at the 0.0 default).
    out = rerank(kw, sem, chunks, no_scores, no_topics, bm25_only, 10,
                 quality_ids, quality_values);
    CHECK(find(out, 1)->features.quality_prior == 0.0);

    // k truncates; empty lists are fine.
    CHECK(rerank(kw, sem, chunks, no_scores, no_topics, bm25_only, 2).size() == 2);
    CHECK(rerank(Vec<ScoredDoc>(), Vec<ScoredDoc>(), chunks, no_scores,
                 no_topics, bm25_only, 5).size() == 0);
}

static void test_revision_pack_composes_existing_pieces() {
    Vec<ChunkRecord> chunks;
    add_tagged_chunk(chunks, "q1", "normalization");
    chunks[0].doc_type = "quiz";
    chunks[0].text = "define normalization and its anomalies";
    add_tagged_chunk(chunks, "s1", "normalization", "sql");
    chunks[1].doc_type = "lecture";
    chunks[1].text = "normalization removes redundancy using functional dependencies";
    add_tagged_chunk(chunks, "s2", "sql");
    chunks[2].doc_type = "lecture";
    chunks[2].text = "select statements join tables in sql queries";

    Vec<Assessment> assessments;
    assessments.push_back(make_assessment("A", "2026-03-01", 3, 10, {"q1"}));
    Assessment up = make_assessment("F", "2026-09-01", 0, 0, {});
    up.title = "final exam";
    assessments.push_back(up);

    ConceptGraph graph;
    graph.build_from_chunks(chunks);  // s1 links normalizationâ€”sql
    InvertedIndex keyword;
    keyword.build(chunks);

    RevisionPack pack =
        build_revision_pack(chunks, assessments, graph, keyword, 3, 3);
    CHECK(pack.upcoming.size() == 1 && pack.upcoming[0].title == "final exam");
    CHECK(pack.weak_topics.size() == 1);
    CHECK(pack.weak_topics[0].topic == "normalization");
    // BFS depth-1 pulls the related topic through the co-occurrence edge.
    CHECK(pack.related_topics.size() == 1 && pack.related_topics[0] == "sql");
    // Slides: lecture chunks retrieved by keyword search for the weak topic.
    CHECK(pack.slides.size() >= 1);
    CHECK(chunks[pack.slides[0].chunk_index].doc_type == "lecture");
    // Past questions tagged with the weak topic come back for retry.
    CHECK(pack.questions.size() == 1);
    CHECK(chunks[pack.questions[0].chunk_index].chunk_id == "q1");
}

// --- v2 additive search features (contract A.4b / A.4c) ---------------------

static void test_parse_query_syntax() {
    ParsedQuery p = parse_query_syntax("normalization -oracle keys");
    CHECK(p.text == "normalization keys");
    CHECK(p.negations.size() == 1 && p.negations[0] == "oracle");

    ParsedQuery folded = parse_query_syntax("-ALPHA beta");
    CHECK(folded.text == "beta");
    CHECK(folded.negations.size() == 1 && folded.negations[0] == "alpha");

    ParsedQuery bare = parse_query_syntax("plain query text");
    CHECK(bare.text == "plain query text" && bare.negations.empty());

    // A lone dash is text, not a negation.
    ParsedQuery dash = parse_query_syntax("- rest");
    CHECK(dash.text == "- rest" && dash.negations.empty());
}

static void test_apply_negations_and_phrases() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);

    Vec<ScoredDoc> hits = index.search("primary key", 10);
    CHECK(hits.size() == 2);  // docs c0 and c5

    // "uniquely" appears only in doc c0: negation drops exactly that one.
    Vec<std::string> negs;
    negs.push_back("uniquely");
    Vec<ScoredDoc> filtered =
        apply_negations(hits, index, negs, hits.size() + 1);
    CHECK(filtered.size() == 1);
    CHECK(chunks[filtered[0].chunk_index].chunk_id == "c5");

    // Phrase gate over ALL docs: case-insensitive, AND across phrases,
    // +1.5 boost per phrase on survivors.
    Vec<ScoredDoc> all;
    for (size_t i = 0; i < chunks.size(); ++i)
        all.push_back(ScoredDoc{static_cast<uint32_t>(i), 1.0});
    Vec<std::string> phrases;
    phrases.push_back("PRIMARY key");
    Vec<ScoredDoc> ph = apply_phrases(all, chunks, phrases);
    CHECK(ph.size() == 2);  // c0 ("primary key") and c5 ("primary key")
    for (size_t i = 0; i < ph.size(); ++i)
        CHECK(ph[i].score - 2.5 < 1e-9 && 2.5 - ph[i].score < 1e-9);

    phrases.push_back("composite");
    ph = apply_phrases(all, chunks, phrases);
    CHECK(ph.size() == 1);
    CHECK(chunks[ph[0].chunk_index].chunk_id == "c5");
    CHECK(ph[0].score - 4.0 < 1e-9 && 4.0 - ph[0].score < 1e-9);

    // A phrase nobody has empties the result set.
    Vec<std::string> miss;
    miss.push_back("no such phrase here");
    CHECK(apply_phrases(all, chunks, miss).empty());
}

static void test_document_frequency_and_explain() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);

    CHECK(index.document_frequency("key") == 2);      // c0, c5
    CHECK(index.document_frequency("keys") == 1);     // c1
    CHECK(index.document_frequency("nosuchterm") == 0);
    CHECK(index.doc_has_term("key", 0));
    CHECK(!index.doc_has_term("key", 2));
    CHECK(index.average_document_length() > 0.0);

    // explain_doc contributions must sum EXACTLY to the BM25 search score.
    Vec<std::string> terms;
    tokenize("primary key", terms);
    Vec<ScoredDoc> hits = index.search("primary key", 10);
    CHECK(hits.size() == 2);
    Vec<TermContribution> parts =
        index.explain_doc(hits[0].chunk_index, terms);
    CHECK(parts.size() == 2);
    double sum = 0.0;
    for (size_t i = 0; i < parts.size(); ++i) sum += parts[i].score;
    CHECK(sum - hits[0].score < 1e-9 && hits[0].score - sum < 1e-9);
}

static void test_highlighted_snippet() {
    Vec<std::string> terms;
    terms.push_back("key");
    const std::string text = "The Primary KEY uniquely identifies each row.";
    std::string plain = make_snippet(text, terms);
    std::string marked = make_snippet_highlighted(text, terms);
    CHECK(plain.find("<<") == std::string::npos);   // plain path untouched
    CHECK(marked.find("<<") != std::string::npos);
    CHECK(marked.find(">>") != std::string::npos);
    CHECK(marked.find("<<KEY>>") != std::string::npos);  // original casing kept
    // Both windows describe the same content once markers are stripped.
    std::string stripped;
    for (size_t i = 0; i < marked.size(); ++i)
        if (marked[i] != '<' && marked[i] != '>') stripped += marked[i];
    CHECK(stripped == plain);
}

static void test_pick_random_sample() {
    Vec<uint32_t> pool;
    for (uint32_t i = 0; i < 50; ++i) pool.push_back(i);

    Vec<uint32_t> a = pick_k(pool, 8, 42);
    Vec<uint32_t> b = pick_k(pool, 8, 42);
    CHECK(a.size() == 8 && b.size() == 8);
    for (size_t i = 0; i < 8; ++i) CHECK(a[i] == b[i]);  // seed-deterministic

    HashTable<char> seen;  // picks are distinct (without replacement)
    for (size_t i = 0; i < a.size(); ++i) {
        std::string key = std::to_string(a[i]);
        CHECK(seen.find(key) == nullptr);
        seen.get_or_insert(key) = 1;
        CHECK(a[i] < 50);  // drawn from the pool
    }

    Vec<uint32_t> clamped = pick_k(pool, 500, 7);
    CHECK(clamped.size() == 50);  // k > pool clamps to the pool

    Vec<uint32_t> none = pick_k(Vec<uint32_t>(), 5, 1);
    CHECK(none.empty());
}

static void test_chunk_lookup_and_neighbors() {
    Vec<ChunkRecord> chunks;
    const char* files[] = {"a.pdf", "a.pdf", "a.pdf", "b.pdf"};
    const char* ids[] = {"x0", "x1", "x2", "x3"};
    for (int i = 0; i < 4; ++i) {
        ChunkRecord c;
        c.chunk_id = ids[i];
        c.source_file = files[i];
        char page[16];
        std::snprintf(page, sizeof(page), "page %d", i);
        c.page_or_slide = page;
        chunks.push_back(c);
    }

    CHECK(chunk_index_of(chunks, "x2") == 2);
    CHECK(chunk_index_of(chunks, "missing") == -1);

    // Same-file neighbors only, reading order, Â±span.
    Vec<NeighborRef> nb = chunk_neighbors(chunks, 1, 2);
    CHECK(nb.size() == 2);  // x3 is a DIFFERENT file â€” never a neighbor
    bool saw_prev = false, saw_next = false;
    for (size_t i = 0; i < nb.size(); ++i) {
        if (nb[i].position == -1) {
            saw_prev = true;
            CHECK(nb[i].chunk_id == "x0");
        }
        if (nb[i].position == 1) {
            saw_next = true;
            CHECK(nb[i].chunk_id == "x2");
        }
    }
    CHECK(saw_prev && saw_next);

    // Span reaches across the file boundary on one side but not the other:
    // from x2 with span 3 we get x1 (-1) and x0 (-2); x3 is a different file.
    Vec<NeighborRef> edge = chunk_neighbors(chunks, 2, 3);
    CHECK(edge.size() == 2);
    bool saw_minus_one = false, saw_minus_two = false;
    for (size_t i = 0; i < edge.size(); ++i) {
        if (edge[i].position == -1) {
            saw_minus_one = true;
            CHECK(edge[i].chunk_id == "x1");
        }
        if (edge[i].position == -2) {
            saw_minus_two = true;
            CHECK(edge[i].chunk_id == "x0");
        }
    }
    CHECK(saw_minus_one && saw_minus_two);
    // Span 1 stops at the immediate neighbors only.
    CHECK(chunk_neighbors(chunks, 2, 1).size() == 1);

    // Isolated single-chunk file: no neighbors at all.
    CHECK(chunk_neighbors(chunks, 3, 2).empty());
    CHECK(chunk_neighbors(chunks, 99, 2).empty());  // out of range safe
}

static void test_duplicate_pairs() {
    // Four 8-dim unit vectors: rows 0 and 1 identical, 2 and 3 orthogonal.
    Vec<float> pts;
    float base[3][8] = {
        {1, 0, 0, 0, 0, 0, 0, 0},
        {0, 1, 0, 0, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0, 0, 0},
    };
    const int order[4] = {0, 0, 1, 2};  // duplicate row 0
    for (int i = 0; i < 4; ++i)
        for (int d = 0; d < 8; ++d) pts.push_back(base[order[i]][d]);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), 4, 8);

    Lsh lsh(6, 12);
    lsh.build(vectors);

    Vec<DuplicatePair> pairs = duplicate_pairs(lsh, vectors, 0.98, 10);
    CHECK(pairs.size() == 1);
    CHECK(pairs[0].a == 0 && pairs[0].b == 1);
    CHECK(pairs[0].score > 0.999);

    // An impossible threshold keeps nothing.
    CHECK(duplicate_pairs(lsh, vectors, 1.5, 10).empty());
}


// --- v3 engine features (contract A.4d) -------------------------------------

static void test_hnsw_recall_and_roundtrip() {
    TestRng rng;
    const uint32_t dim = 64;
    Vec<float> pts = clustered_points(600, dim, 10, rng);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), 600, dim);
    Hnsw hnsw(16, 200);
    hnsw.build(vectors);

    // Approximate structure, high recall at a generous beam width.
    double recall_sum = 0.0;
    const int kQueries = 15;
    Vec<ScoredDoc> first_hits;
    Vec<float> first_query;
    for (int q = 0; q < kQueries; ++q) {
        uint32_t target = static_cast<uint32_t>(rng.next() % 600);
        Vec<float> query;
        for (uint32_t d = 0; d < dim; ++d)
            query.push_back(vectors.row(target)[d] + rng.uniform() * 0.02f);
        normalize(query.begin(), dim);

        Vec<ScoredDoc> exact = brute_force_knn(vectors, query.begin(), 10);
        Vec<ScoredDoc> approx = hnsw.search(query.begin(), 10, 128);
        CHECK(approx.size() == 10);

        size_t hits = 0;
        for (size_t i = 0; i < exact.size(); ++i)
            for (size_t j = 0; j < approx.size(); ++j)
                if (exact[i].chunk_index == approx[j].chunk_index) {
                    ++hits;
                    break;
                }
        recall_sum += static_cast<double>(hits) / 10.0;

        if (q == 0) {
            first_query = query;
            first_hits = approx;
        }
    }
    CHECK(recall_sum / kQueries >= 0.90);
    CHECK(hnsw.last_visited() > 0);

    // Determinism: the identical query returns an identical ranking.
    Vec<ScoredDoc> repeat = hnsw.search(first_query.begin(), 10, 128);
    CHECK(same_results(repeat, first_hits));

    // Persistence: serialize -> deserialize -> identical answers.
    BinWriter writer;
    hnsw.serialize(writer);
    const std::string& raw = writer.buffer();
    BinReader reader(raw.data(), raw.size(), "hnsw-roundtrip");
    Hnsw restored;
    restored.deserialize(reader, vectors);
    CHECK(same_results(restored.search(first_query.begin(), 10, 128),
                       first_hits));
}

static void test_mmr_diversify() {
    // v0 and v1 point almost the same direction; v2 is orthogonal.
    Vec<float> pts;
    float raw[3][2] = {{1.0f, 0.0f}, {0.99f, 0.1f}, {0.0f, 1.0f}};
    for (int i = 0; i < 3; ++i)
        for (int d = 0; d < 2; ++d) pts.push_back(raw[i][d]);
    NormalizedVectors vectors;
    vectors.build(pts.begin(), 3, 2);

    Vec<ScoredDoc> ranked;
    ranked.push_back(ScoredDoc{0, 1.00});
    ranked.push_back(ScoredDoc{1, 0.95});
    ranked.push_back(ScoredDoc{2, 0.90});

    // Balanced lambda: the near-duplicate is deferred behind the diverse hit.
    Vec<ScoredDoc> out = mmr_diversify(ranked, vectors, 0.5, 3);
    CHECK(out.size() == 3);
    CHECK(out[0].chunk_index == 0);
    CHECK(out[1].chunk_index == 2);
    CHECK(out[2].chunk_index == 1);

    // Pure relevance (lambda=1) reproduces the input ranking exactly.
    out = mmr_diversify(ranked, vectors, 1.0, 3);
    CHECK(out[0].chunk_index == 0 && out[1].chunk_index == 1 &&
          out[2].chunk_index == 2);

    // k clamps.
    out = mmr_diversify(ranked, vectors, 0.5, 1);
    CHECK(out.size() == 1 && out[0].chunk_index == 0);
}

static void test_wildcard_vocab_expansion() {
    Vec<ChunkRecord> chunks = retrieval_corpus();
    InvertedIndex index;
    index.build(chunks);
    Vocabulary vocab;
    vocab.build(index);

    std::string expanded = vocab.expand_wildcards("norm* keys");
    CHECK(expanded.find("normalization") != std::string::npos);
    CHECK(expanded.find("keys") != std::string::npos);
    CHECK(expanded.find('*') == std::string::npos);

    expanded = vocab.expand_wildcards("key*");  // trie product rule: >= 3 chars
    CHECK(expanded.find("key") != std::string::npos);

    // No wildcard: byte-identical passthrough.
    CHECK(vocab.expand_wildcards("plain query text") == "plain query text");

    // A token that merely CONTAINS '*' but does not end with one passes
    // through untouched.
    CHECK(vocab.expand_wildcards("a*b c") == "a*b c");

    // Graceful fallback: base term kept when nothing completes.
    std::string miss = vocab.expand_wildcards("zzzzzz*");
    CHECK(miss.find("zzzzzz") != std::string::npos);
}

static void test_best_window_snippet() {
    // The only early "apple" sits far from a dense "kiwi apple kiwi"
    // cluster; the best window covers BOTH terms, so "kiwi" must appear
    // even though earliest-hit anchoring would have missed it.
    std::string text = "apple ";
    for (int i = 0; i < 33; ++i) text += "filler word ";
    text += "kiwi apple kiwi";

    Vec<std::string> terms;
    terms.push_back("apple");
    terms.push_back("kiwi");
    std::string snippet = make_snippet(text, terms);
    CHECK(snippet.find("kiwi") != std::string::npos);
    CHECK(snippet.find("apple") != std::string::npos);

    // Single-term behavior stays sane.
    Vec<std::string> one;
    one.push_back("kiwi");
    CHECK(make_snippet(text, one).find("kiwi") != std::string::npos);

    // Empty terms: no crash, non-empty output.
    Vec<std::string> none;
    CHECK(make_snippet(text, none).size() > 0);
}

// Repeated slides embed to identical vectors. x87 rounding once made greedy
// descent bounce between such twins forever, so this must simply finish.
static void test_hnsw_identical_vectors_terminate() {
    const uint32_t n = 400, dim = 48;
    Vec<float> raw;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t d = 0; d < dim; ++d)
            raw.push_back(static_cast<float>(
                std::sin(0.37 * (i % 9 + 1) * (d + 1)) / 3.0));
    NormalizedVectors vectors;
    vectors.build(raw.begin(), n, dim);
    Hnsw hnsw(4, 32);
    hnsw.build(vectors);
    Vec<ScoredDoc> got = hnsw.search(vectors.row(5), 10, 64);
    CHECK(got.size() == 10);
    CHECK(got[0].score > 0.999);
}

static void test_hnsw_hardening_and_edge_cases() {
    // 1. Empty vector corpus
    {
        NormalizedVectors empty_vecs;
        float dummy[1] = {0.0f};
        empty_vecs.build(dummy, 0, 0);
        Hnsw hnsw(16, 200);
        hnsw.build(empty_vecs);
        CHECK(hnsw.max_level() == 0);
        float q[2] = {1.0f, 0.0f};
        Vec<ScoredDoc> hits = hnsw.search(q, 5);
        CHECK(hits.empty());

        BinWriter writer;
        hnsw.serialize(writer);
        const std::string& raw = writer.buffer();
        BinReader reader(raw.data(), raw.size(), "empty-hnsw");
        Hnsw restored;
        restored.deserialize(reader, empty_vecs);
        CHECK(restored.search(q, 5).empty());
    }

    NormalizedVectors vecs;
    float raw[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    vecs.build(raw, 2, 2);

    // 2. Invalid entry point (out of bounds)
    {
        BinWriter w;
        w.u32(16);
        w.u32(200);
        w.u64(42);
        w.u64(99);                                // entry_point = 99 (count is 2)
        w.u32(0);                                 // max_level = 0
        w.u32(2);                                 // count = 2
        for (int i = 0; i < 2; ++i) {
            w.u32(0);                             // level = 0
            w.u32(1);                             // 1 link
            w.u32(1 - i);                         // link to other
        }
        BinReader r(w.buffer().data(), w.buffer().size(), "test-bad-ep");
        Hnsw h;
        bool threw = false;
        try {
            h.deserialize(r, vecs);
        } catch (const EngineError&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 3. Invalid node level (node level > max_level)
    {
        BinWriter w;
        w.u32(16);
        w.u32(200);
        w.u64(42);
        w.u64(0);                                 // entry_point = 0
        w.u32(1);                                 // max_level = 1
        w.u32(2);                                 // count = 2
        // Node 0 has level 10 (> max_level 1)
        w.u32(10);
        for (int l = 0; l <= 10; ++l) {
            w.u32(1);
            w.u32(1);
        }
        // Node 1 has level 0
        w.u32(0);
        w.u32(1);
        w.u32(0);

        BinReader r(w.buffer().data(), w.buffer().size(), "test-bad-level");
        Hnsw h;
        bool threw = false;
        try {
            h.deserialize(r, vecs);
        } catch (const EngineError&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 4. Truncated cache buffer
    {
        Hnsw valid_hnsw(16, 200);
        valid_hnsw.build(vecs);
        BinWriter w;
        valid_hnsw.serialize(w);
        const std::string& buf = w.buffer();
        CHECK(buf.size() > 10);
        BinReader r(buf.data(), buf.size() / 2, "test-truncated");
        Hnsw h;
        bool threw = false;
        try {
            h.deserialize(r, vecs);
        } catch (const EngineError&) {
            threw = true;
        }
        CHECK(threw);
    }
}

static void test_duplicate_pairs_large_ids() {
    uint32_t lo1 = 1000000;
    uint32_t hi1 = 2000000;
    uint32_t lo2 = 1000000;
    uint32_t hi2 = 2000001;
    uint64_t key1 = (static_cast<uint64_t>(lo1) << 32) | static_cast<uint64_t>(hi1);
    uint64_t key2 = (static_cast<uint64_t>(lo2) << 32) | static_cast<uint64_t>(hi2);
    CHECK(key1 != key2);

    std::string s1(reinterpret_cast<const char*>(&key1), sizeof(key1));
    std::string s2(reinterpret_cast<const char*>(&key2), sizeof(key2));
    CHECK(s1 != s2);

    HashTable<char> seen;
    seen.get_or_insert(s1) = 1;
    CHECK(seen.find(s1) != nullptr);
    CHECK(seen.find(s2) == nullptr);

    NormalizedVectors vectors;
    float pts[4] = {1.0f, 0.0f, 1.0f, 0.0f};
    vectors.build(pts, 2, 2);
    Lsh lsh(4, 8, 42);
    lsh.build(vectors);
    Vec<DuplicatePair> pairs = duplicate_pairs(lsh, vectors, 0.99, 10);
    CHECK(pairs.size() == 1);
    CHECK(pairs[0].a == 0 && pairs[0].b == 1);
    CHECK(pairs[0].score >= 0.99);
}

int main(int argc, char** argv) {
    g_tmp_dir = (argc > 1) ? argv[1] : ".";
    test_vec();
    test_crc32();
    test_json();
    test_header_io();
    test_chunk_loader();
    test_embedding_loader();
    test_registry_and_course_load();
    test_linked_lists();
    test_hash_table();
    test_heap_and_sorts();
    test_tokenizer();
    test_keyword_search();
    test_linear_scan_agrees_with_index();
    test_low_confidence_excluded_by_default();
    test_snippet();
    test_kdtree_matches_brute_force();
    test_hybrid_fusion();
    test_rrf_fusion();
    test_lsh_recall_on_clusters();
    test_lsh_multiprobe_recall();
    test_trie_autocomplete();
    test_bst_and_avl();
    test_levenshtein_and_nearby();
    test_binio_round_trip();
    test_structure_serialization_round_trip();
    test_course_cache_file();
    test_queue();
    test_concept_graph_build_and_traversals();
    test_concept_graph_dijkstra_and_manual_edges();
    test_prerequisite_topo_and_mst();
    test_pagerank_and_neighbors();
    test_weakness_scoring();
    test_rerank_features_and_ordering();
    test_revision_pack_composes_existing_pieces();
    test_parse_query_syntax();
    test_hnsw_recall_and_roundtrip();
    test_hnsw_identical_vectors_terminate();
    test_hnsw_hardening_and_edge_cases();
    test_mmr_diversify();
    test_wildcard_vocab_expansion();
    test_best_window_snippet();
    test_apply_negations_and_phrases();
    test_document_frequency_and_explain();
    test_highlighted_snippet();
    test_pick_random_sample();
    test_chunk_lookup_and_neighbors();
    test_duplicate_pairs();
    test_duplicate_pairs_large_ids();
    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_failures, g_checks);
    return 1;
}
