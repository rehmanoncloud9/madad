// Madad Engine — interface-file loaders (contract Appendix A).
//
// Every reader verifies format_version and CRC32 before trusting a byte.
// Corrupt, truncated, or too-new files throw EngineError with the file name
// and expected vs. found values — never a crash, never a silent partial load.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "../core/json.hpp"
#include "../core/vec.hpp"

namespace madad {

// Highest format_version this Engine understands, per file type.
const int kChunksVersion = 1;
const int kEmbeddingsVersion = 1;
const int kRegistryVersion = 1;
const int kQuizVersion = 1;

// OCR chunks below this confidence are flagged and excluded from ranking by
// default (contract §1). Must agree with the Brain's threshold.
const double kOcrLowConfidenceThreshold = 60.0;

class EngineError : public std::runtime_error {
public:
    explicit EngineError(const std::string& msg) : std::runtime_error(msg) {}
};

struct ChunkRecord {
    std::string chunk_id;
    std::string course_id;
    std::string doc_type;
    std::string source_file;
    std::string page_or_slide;
    std::string text;
    Vec<std::string> topic_tags;
    double ocr_confidence = -1.0;  // <0 means "not OCR-derived"
    bool low_confidence = false;   // flagged: excluded from ranking by default
};

// Index of the chunk with `chunk_id`, or -1 when absent (mode "more").
int64_t chunk_index_of(const Vec<ChunkRecord>& chunks, const std::string& chunk_id);

// One same-file neighbor of chunk `idx` (contract A.4b expand): reading
// order ±1..span within the SAME source_file only, bounds- and course-safe.
struct NeighborRef {
    int32_t position = 0;        // -1 = previous chunk, +1 = next, ...
    std::string chunk_id;
    std::string page_or_slide;
};
Vec<NeighborRef> chunk_neighbors(const Vec<ChunkRecord>& chunks, uint32_t idx,
                                 uint32_t span);

struct EmbeddingMatrix {
    uint32_t count = 0;
    uint32_t dimension = 0;  // data, read from the file header — never assumed
    float* data = nullptr;   // row-major, count × dimension

    ~EmbeddingMatrix() { delete[] data; }
    EmbeddingMatrix() = default;
    EmbeddingMatrix(const EmbeddingMatrix&) = delete;
    EmbeddingMatrix& operator=(const EmbeddingMatrix&) = delete;
    EmbeddingMatrix(EmbeddingMatrix&& o)
        : count(o.count), dimension(o.dimension), data(o.data) {
        o.data = nullptr; o.count = o.dimension = 0;
    }
    EmbeddingMatrix& operator=(EmbeddingMatrix&& o) {
        if (this != &o) {
            delete[] data;
            count = o.count; dimension = o.dimension; data = o.data;
            o.data = nullptr; o.count = o.dimension = 0;
        }
        return *this;
    }
    const float* row(uint32_t i) const { return data + static_cast<size_t>(i) * dimension; }
};

struct CourseEntry {
    std::string course_id;
    std::string semester;
    std::string chunks_path;      // resolved against the registry's directory
    std::string embeddings_path;
    int64_t chunk_count = 0;
};

// A fully loaded course: chunks + row-aligned embeddings.
struct CourseIndex {
    std::string course_id;
    Vec<ChunkRecord> chunks;
    EmbeddingMatrix embeddings;
};

// Whole file → string in one preallocated read (streambuf-based reads are
// too slow for the 70+ MB embedding files at the 50k tier's <1 s budget).
std::string read_file_bytes(const std::string& path);

// JSON-family file: verify header line + CRC32, return the payload bytes.
std::string read_json_family_payload(const std::string& path, int max_version);

// Read only the stored checksum from a file's header — no payload
// verification. Used for cheap staleness checks against the index cache.
uint32_t peek_json_family_checksum(const std::string& path);
uint32_t peek_embedding_checksum(const std::string& path);

// One recorded assessment (contract §4 / A.6). Question chunks live in the
// chunk file and are searchable like any other chunk.
struct Assessment {
    std::string assessment_id;
    std::string title;  // optional; used by upcoming assessments
    std::string type;   // quiz | midterm | final | past_paper | assignment
    std::string date;
    double marks_obtained = 0;
    double marks_total = 0;
    bool has_marks = false;  // false = registered upcoming assessment
    std::string source_file;
    Vec<std::string> question_chunk_ids;
};

Vec<ChunkRecord> load_chunks(const std::string& path);
EmbeddingMatrix load_embeddings(const std::string& path);
Vec<CourseEntry> load_registry(const std::string& registry_path);

// Missing file → empty list (no assessments yet); corrupt file → EngineError.
Vec<Assessment> load_quizzes(const std::string& path);

// Load one course by ID, enforcing the row-alignment invariant
// (embedding count == chunk count, contract §2).
CourseIndex load_course(const std::string& registry_path, const std::string& course_id);

}  // namespace madad
