#include "loaders.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include "../core/crc32.hpp"

namespace madad {

std::string read_file_bytes(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
    if (!in) throw EngineError(path + ": file not found or unreadable");
    std::streamoff size = in.tellg();
    if (size < 0) throw EngineError(path + ": cannot determine file size");
    std::string out;
    out.resize(static_cast<size_t>(size));
    in.seekg(0);
    if (size > 0) in.read(&out[0], size);
    if (!in) throw EngineError(path + ": read failed");
    return out;
}

namespace {

// Parent directory of a path ("" when none), tolerating both separators.
std::string dir_of(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

std::string join_path(const std::string& dir, const std::string& rel) {
    if (dir.empty()) return rel;
    return dir + "/" + rel;
}

void check_version_and_crc(const std::string& path, const JsonValue& header,
                           int max_version, const char* payload, size_t payload_len) {
    const JsonValue* ver = header.get("format_version");
    if (!ver || ver->type() != JsonValue::Number)
        throw EngineError(path + ": header has no integer format_version");
    int found_version = static_cast<int>(ver->asInt());
    if (found_version > max_version) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      ": format_version %d is newer than supported %d — upgrade the Engine",
                      found_version, max_version);
        throw EngineError(path + msg);
    }
    const JsonValue* sum = header.get("checksum");
    if (!sum || sum->type() != JsonValue::Number)
        throw EngineError(path + ": header has no checksum");
    uint32_t expected = static_cast<uint32_t>(sum->asNumber());
    uint32_t actual = crc32(payload, payload_len);
    if (expected != actual) {
        char msg[128];
        std::snprintf(msg, sizeof(msg),
                      ": checksum mismatch (expected %u, found %u) — file is corrupt; re-ingest",
                      expected, actual);
        throw EngineError(path + msg);
    }
}

uint32_t read_u32le(const unsigned char* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

}  // namespace

std::string read_json_family_payload(const std::string& path, int max_version) {
    std::string raw = read_file_bytes(path);
    size_t nl = raw.find('\n');
    if (nl == std::string::npos)
        throw EngineError(path + ": missing header line");
    std::string error;
    JsonValue* header = json_parse(raw.substr(0, nl), error);
    if (!header)
        throw EngineError(path + ": unreadable header line: " + error);
    try {
        check_version_and_crc(path, *header, max_version, raw.data() + nl + 1,
                              raw.size() - nl - 1);
    } catch (...) {
        delete header;
        throw;
    }
    delete header;
    return raw.substr(nl + 1);
}

uint32_t peek_json_family_checksum(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) throw EngineError(path + ": file not found or unreadable");
    std::string line;
    if (!std::getline(in, line))
        throw EngineError(path + ": missing header line");
    std::string error;
    JsonValue* header = json_parse(line, error);
    if (!header)
        throw EngineError(path + ": unreadable header line: " + error);
    const JsonValue* sum = header->get("checksum");
    if (!sum || sum->type() != JsonValue::Number) {
        delete header;
        throw EngineError(path + ": header has no checksum");
    }
    uint32_t checksum = static_cast<uint32_t>(sum->asNumber());
    delete header;
    return checksum;
}

uint32_t peek_embedding_checksum(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) throw EngineError(path + ": file not found or unreadable");
    unsigned char head[12];
    in.read(reinterpret_cast<char*>(head), 12);
    if (in.gcount() != 12 || std::memcmp(head, "MDEB", 4) != 0)
        throw EngineError(path + ": not an embedding file");
    return read_u32le(head + 8);
}

Vec<ChunkRecord> load_chunks(const std::string& path) {
    std::string payload = read_json_family_payload(path, kChunksVersion);
    Vec<ChunkRecord> chunks;
    size_t start = 0;
    int line_no = 0;
    while (start < payload.size()) {
        size_t end = payload.find('\n', start);
        if (end == std::string::npos) end = payload.size();
        std::string line = payload.substr(start, end - start);
        start = end + 1;
        ++line_no;
        if (line.empty()) continue;

        std::string error;
        JsonValue* obj = json_parse(line, error);
        if (!obj) {
            char msg[64];
            std::snprintf(msg, sizeof(msg), ": bad chunk on payload line %d: ", line_no);
            throw EngineError(path + msg + error);
        }
        ChunkRecord rec;
        rec.chunk_id = obj->getString("chunk_id");
        rec.course_id = obj->getString("course_id");
        rec.doc_type = obj->getString("doc_type");
        rec.source_file = obj->getString("source_file");
        rec.page_or_slide = obj->getString("page_or_slide");
        rec.text = obj->getString("text");
        const JsonValue* tags = obj->get("topic_tags");
        if (tags && tags->type() == JsonValue::Array)
            for (size_t i = 0; i < tags->items().size(); ++i)
                if (tags->items()[i]->type() == JsonValue::String)
                    rec.topic_tags.push_back(tags->items()[i]->asString());
        const JsonValue* conf = obj->get("ocr_confidence");
        if (conf && conf->type() == JsonValue::Number) {
            rec.ocr_confidence = conf->asNumber();
            rec.low_confidence = rec.ocr_confidence < kOcrLowConfidenceThreshold;
        }
        delete obj;
        if (rec.chunk_id.empty()) {
            char msg[64];
            std::snprintf(msg, sizeof(msg), ": chunk on payload line %d has no chunk_id",
                          line_no);
            throw EngineError(path + msg);
        }
        chunks.push_back(std::move(rec));
    }
    return chunks;
}

EmbeddingMatrix load_embeddings(const std::string& path) {
    // Layout per contract A.2: magic, version, checksum, created_at[24],
    // count, dimension, dtype[8], then count×dimension float32 LE.
    const size_t kHeaderSize = 4 + 4 + 4 + 24 + 4 + 4 + 8;
    std::string raw = read_file_bytes(path);
    if (raw.size() < kHeaderSize)
        throw EngineError(path + ": truncated embedding header");
    const unsigned char* p = reinterpret_cast<const unsigned char*>(raw.data());

    if (std::memcmp(p, "MDEB", 4) != 0)
        throw EngineError(path + ": bad magic, not an embedding file");
    uint32_t version = read_u32le(p + 4);
    if (version > static_cast<uint32_t>(kEmbeddingsVersion)) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), ": format_version %u is newer than supported %d",
                      version, kEmbeddingsVersion);
        throw EngineError(path + msg);
    }
    uint32_t checksum = read_u32le(p + 8);
    uint32_t count = read_u32le(p + 36);
    uint32_t dimension = read_u32le(p + 40);
    if (std::memcmp(p + 44, "float32", 7) != 0)
        throw EngineError(path + ": unsupported dtype (expected float32)");

    size_t expected_payload = static_cast<size_t>(count) * dimension * 4;
    if (raw.size() - kHeaderSize != expected_payload) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      ": payload is %lu bytes, header says %lu (%ux%u float32)",
                      static_cast<unsigned long>(raw.size() - kHeaderSize),
                      static_cast<unsigned long>(expected_payload), count, dimension);
        throw EngineError(path + msg);
    }
    uint32_t actual = crc32(raw.data() + kHeaderSize, expected_payload);
    if (actual != checksum) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), ": checksum mismatch (expected %u, found %u)",
                      checksum, actual);
        throw EngineError(path + msg);
    }

    EmbeddingMatrix m;
    m.count = count;
    m.dimension = dimension;
    m.data = new float[static_cast<size_t>(count) * dimension];
    std::memcpy(m.data, raw.data() + kHeaderSize, expected_payload);
    return m;
}

Vec<CourseEntry> load_registry(const std::string& registry_path) {
    std::string payload = read_json_family_payload(registry_path, kRegistryVersion);
    std::string error;
    JsonValue* doc = json_parse(payload, error);
    if (!doc)
        throw EngineError(registry_path + ": unreadable registry payload: " + error);

    Vec<CourseEntry> entries;
    const JsonValue* courses = doc->get("courses");
    if (!courses || courses->type() != JsonValue::Object) {
        delete doc;
        throw EngineError(registry_path + ": registry payload has no 'courses' object");
    }
    std::string base = dir_of(registry_path);
    for (size_t i = 0; i < courses->members().size(); ++i) {
        const JsonMember& m = courses->members()[i];
        CourseEntry e;
        e.course_id = m.key;
        e.semester = m.value->getString("semester");
        e.chunk_count = static_cast<int64_t>(m.value->getNumber("chunk_count"));
        const JsonValue* paths = m.value->get("index_paths");
        if (paths) {
            e.chunks_path = join_path(base, paths->getString("chunks"));
            e.embeddings_path = join_path(base, paths->getString("embeddings"));
        }
        entries.push_back(std::move(e));
    }
    delete doc;
    return entries;
}

Vec<Assessment> load_quizzes(const std::string& path) {
    Vec<Assessment> assessments;
    std::string payload;
    try {
        payload = read_json_family_payload(path, kQuizVersion);
    } catch (const EngineError& e) {
        if (std::string(e.what()).find("not found") != std::string::npos)
            return assessments;  // no quizzes recorded yet
        throw;
    }
    std::string error;
    JsonValue* doc = json_parse(payload, error);
    if (!doc)
        throw EngineError(path + ": unreadable quiz payload: " + error);
    const JsonValue* list = doc->get("assessments");
    if (!list || list->type() != JsonValue::Array) {
        delete doc;
        throw EngineError(path + ": quiz payload has no 'assessments' list");
    }
    for (size_t i = 0; i < list->items().size(); ++i) {
        const JsonValue* a = list->items()[i];
        Assessment out;
        out.assessment_id = a->getString("assessment_id");
        out.title = a->getString("title");
        out.type = a->getString("type");
        out.date = a->getString("date");
        // marks_obtained: null (or absent) marks a registered upcoming
        // assessment (contract A.6).
        const JsonValue* obtained = a->get("marks_obtained");
        out.has_marks = obtained && obtained->type() == JsonValue::Number;
        if (out.has_marks) out.marks_obtained = obtained->asNumber();
        out.marks_total = a->getNumber("marks_total");
        out.source_file = a->getString("source_file");
        const JsonValue* ids = a->get("question_chunk_ids");
        if (ids && ids->type() == JsonValue::Array)
            for (size_t q = 0; q < ids->items().size(); ++q)
                if (ids->items()[q]->type() == JsonValue::String)
                    out.question_chunk_ids.push_back(ids->items()[q]->asString());
        if (out.assessment_id.empty()) {
            delete doc;
            char msg[64];
            std::snprintf(msg, sizeof(msg), ": assessment %lu has no assessment_id",
                          static_cast<unsigned long>(i));
            throw EngineError(path + msg);
        }
        assessments.push_back(std::move(out));
    }
    delete doc;
    return assessments;
}

CourseIndex load_course(const std::string& registry_path, const std::string& course_id) {
    Vec<CourseEntry> entries = load_registry(registry_path);
    const CourseEntry* found = nullptr;
    for (size_t i = 0; i < entries.size(); ++i)
        if (entries[i].course_id == course_id) { found = &entries[i]; break; }
    if (!found) {
        std::string known;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i) known += ", ";
            known += entries[i].course_id;
        }
        throw EngineError("course '" + course_id + "' not in registry (known: " +
                          (known.empty() ? "none" : known) + ")");
    }

    CourseIndex index;
    index.course_id = course_id;
    index.chunks = load_chunks(found->chunks_path);
    index.embeddings = load_embeddings(found->embeddings_path);

    // Row-alignment invariant (contract §2): row i ↔ chunk line i.
    if (index.embeddings.count != index.chunks.size()) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "course '%s': embedding count %u != chunk count %lu — "
                      "index is corrupt; re-ingest",
                      course_id.c_str(), index.embeddings.count,
                      static_cast<unsigned long>(index.chunks.size()));
        throw EngineError(msg);
    }
    if (static_cast<size_t>(found->chunk_count) != index.chunks.size()) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "course '%s': registry says %lu chunks but chunk file has %lu — "
                      "registry is stale; re-ingest",
                      course_id.c_str(), static_cast<unsigned long>(found->chunk_count),
                      static_cast<unsigned long>(index.chunks.size()));
        throw EngineError(msg);
    }
    return index;
}

int64_t chunk_index_of(const Vec<ChunkRecord>& chunks,
                       const std::string& chunk_id) {
    for (size_t i = 0; i < chunks.size(); ++i)
        if (chunks[i].chunk_id == chunk_id)
            return static_cast<int64_t>(i);
    return -1;
}

Vec<NeighborRef> chunk_neighbors(const Vec<ChunkRecord>& chunks, uint32_t idx,
                                 uint32_t span) {
    Vec<NeighborRef> out;
    if (idx >= chunks.size() || span == 0) return out;
    const std::string& file = chunks[idx].source_file;
    // Walk outward one hop at a time while the same source file continues.
    for (uint32_t d = 1; d <= span; ++d) {
        bool any = false;
        if (idx >= d) {
            const ChunkRecord& prev = chunks[idx - d];
            if (prev.source_file == file) {
                NeighborRef n;
                n.position = -static_cast<int32_t>(d);
                n.chunk_id = prev.chunk_id;
                n.page_or_slide = prev.page_or_slide;
                out.push_back(n);
                any = true;
            }
        }
        if (idx + d < chunks.size()) {
            const ChunkRecord& next = chunks[idx + d];
            if (next.source_file == file) {
                NeighborRef n;
                n.position = static_cast<int32_t>(d);
                n.chunk_id = next.chunk_id;
                n.page_or_slide = next.page_or_slide;
                out.push_back(n);
                any = true;
            }
        }
        if (!any && d > 1) break;  // ran off both ends of the file
    }
    return out;
}

}  // namespace madad
