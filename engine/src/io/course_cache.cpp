#include "course_cache.hpp"

#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#include "../core/crc32.hpp"
#include "binio.hpp"

namespace madad {

namespace {

const char kMagic[4] = {'M', 'D', 'I', 'X'};
// magic + version + payload checksum + created_at[24] + source checksum
const size_t kHeaderSize = 4 + 4 + 4 + 24 + 4;

void write_u32le(unsigned char* p, uint32_t v) {
    p[0] = v & 0xFF;
    p[1] = (v >> 8) & 0xFF;
    p[2] = (v >> 16) & 0xFF;
    p[3] = (v >> 24) & 0xFF;
}

uint32_t read_u32le(const unsigned char* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

void serialize_chunks(BinWriter& out, const Vec<ChunkRecord>& chunks) {
    out.u32(static_cast<uint32_t>(chunks.size()));
    for (size_t i = 0; i < chunks.size(); ++i) {
        const ChunkRecord& c = chunks[i];
        out.str(c.chunk_id);
        out.str(c.course_id);
        out.str(c.doc_type);
        out.str(c.source_file);
        out.str(c.page_or_slide);
        out.str(c.text);
        out.u32(static_cast<uint32_t>(c.topic_tags.size()));
        for (size_t t = 0; t < c.topic_tags.size(); ++t) out.str(c.topic_tags[t]);
        out.f64(c.ocr_confidence);
        out.u8(c.low_confidence ? 1 : 0);
    }
}

Vec<ChunkRecord> deserialize_chunks(BinReader& in) {
    uint32_t count = in.u32();
    Vec<ChunkRecord> chunks;
    chunks.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ChunkRecord c;
        c.chunk_id = in.str();
        c.course_id = in.str();
        c.doc_type = in.str();
        c.source_file = in.str();
        c.page_or_slide = in.str();
        c.text = in.str();
        uint32_t tags = in.u32();
        for (uint32_t t = 0; t < tags; ++t) c.topic_tags.push_back(in.str());
        c.ocr_confidence = in.f64();
        c.low_confidence = in.u8() != 0;
        chunks.push_back(std::move(c));
    }
    return chunks;
}

}  // namespace

uint32_t source_checksum(const std::string& chunks_path,
                         const std::string& embeddings_path) {
    unsigned char both[8];
    write_u32le(both, peek_json_family_checksum(chunks_path));
    write_u32le(both + 4, peek_embedding_checksum(embeddings_path));
    return crc32(both, 8);
}

void save_course_cache(const std::string& path, const Vec<ChunkRecord>& chunks,
                       const InvertedIndex& keyword, const KdTree& kdtree,
                       const Lsh& lsh, const Hnsw& hnsw, uint32_t source) {
    BinWriter payload;
    serialize_chunks(payload, chunks);
    keyword.serialize(payload);
    kdtree.serialize(payload);
    lsh.serialize(payload);
    hnsw.serialize(payload);
    const std::string& body = payload.buffer();

    unsigned char header[kHeaderSize];
    std::memcpy(header, kMagic, 4);
    write_u32le(header + 4, static_cast<uint32_t>(kCourseCacheVersion));
    write_u32le(header + 8, crc32(body.data(), body.size()));
    char stamp[25] = {0};
    std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::memcpy(header + 12, stamp, 24);
    write_u32le(header + 36, source);

    // Write to a temp file and swap so a crash never leaves a torn cache.
    std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp.c_str(), std::ios::binary | std::ios::trunc);
        if (!out) throw EngineError(tmp + ": cannot write index cache");
        out.write(reinterpret_cast<const char*>(header), kHeaderSize);
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        if (!out) throw EngineError(tmp + ": index cache write failed");
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
        throw EngineError(path + ": cannot replace index cache");
}

bool load_course_cache(const std::string& path, uint32_t expected_source,
                       const NormalizedVectors& vectors, Vec<ChunkRecord>& chunks,
                       InvertedIndex& keyword, KdTree& kdtree, Lsh& lsh,
                       Hnsw& hnsw, std::string& why_not) {
    std::string raw;
    try {
        raw = read_file_bytes(path);
    } catch (const EngineError&) {
        why_not = "no serialized index yet";
        return false;
    }
    if (raw.size() < kHeaderSize) {
        why_not = "serialized index is truncated";
        return false;
    }
    const unsigned char* h = reinterpret_cast<const unsigned char*>(raw.data());
    if (std::memcmp(h, kMagic, 4) != 0) {
        why_not = "serialized index has a bad magic number";
        return false;
    }
    uint32_t version = read_u32le(h + 4);
    if (version > static_cast<uint32_t>(kCourseCacheVersion)) {
        why_not = "serialized index version " + std::to_string(version) +
                  " is newer than supported " + std::to_string(kCourseCacheVersion);
        return false;
    }
    if (read_u32le(h + 36) != expected_source) {
        why_not = "interface files changed since the index was serialized";
        return false;
    }
    uint32_t stored = read_u32le(h + 8);
    uint32_t actual = crc32(raw.data() + kHeaderSize, raw.size() - kHeaderSize);
    if (stored != actual) {
        why_not = "serialized index failed its checksum (corrupt)";
        return false;
    }

    try {
        BinReader reader(raw.data() + kHeaderSize, raw.size() - kHeaderSize, path);
        chunks = deserialize_chunks(reader);
        if (chunks.size() != vectors.count) {
            why_not = "serialized chunk count does not match the embedding matrix";
            return false;
        }
        keyword.deserialize(reader);
        kdtree.deserialize(reader, vectors);
        lsh.deserialize(reader, vectors);
        hnsw.deserialize(reader, vectors);
        if (!reader.done()) {
            why_not = "serialized index has trailing bytes (corrupt)";
            return false;
        }
    } catch (const EngineError& e) {
        why_not = e.what();
        return false;
    }
    return true;
}

}  // namespace madad
