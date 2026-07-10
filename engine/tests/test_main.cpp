// Madad Engine — assert-based test runner (no framework dependency).
// Tests write their own fixture files (valid and deliberately corrupt) into a
// temp directory, so the suite is self-contained.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "../src/core/crc32.hpp"
#include "../src/core/json.hpp"
#include "../src/core/vec.hpp"
#include "../src/io/loaders.hpp"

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
        CHECK(v->getString("text") == "caf\xC3\xA9 \"quoted\"\n");  // é → UTF-8
        delete v;
    }
    // Errors are reported, not crashed on.
    CHECK(json_parse("{\"unterminated\": \"", err) == nullptr);
    CHECK(json_parse("{\"a\":1,}", err) == nullptr);
    CHECK(json_parse("[1,2", err) == nullptr);
    CHECK(json_parse("", err) == nullptr);
    // Round-trip escaping.
    CHECK(json_escape("a\"b\\c\nd\te") == "a\\\"b\\\\c\\nd\\te");
    // Surrogate pair → 4-byte UTF-8.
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
    CHECK(chunks[1].low_confidence);  // below 60 → excluded from ranking by default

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

    // Row-alignment violation: 3 embedding rows for 2 chunks → corruption.
    float three_rows[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    write_bytes(tmp_path("emb.bin"), embedding_file(3, 3, three_rows));
    CHECK_THROWS_MSG(load_course(registry, "DBS"), "embedding count");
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
    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_failures, g_checks);
    return 1;
}
