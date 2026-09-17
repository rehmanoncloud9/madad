// Madad Engine — serialized course index (R8): one Engine-private binary
// file per course holding the chunk table, inverted index, KD-tree, and LSH
// buckets, so `use <course>` is contiguous reads instead of JSONL parsing and
// structure rebuilds. Budget: <1 s load at a 20–50k chunk full-semester index.
//
// Not an interface file (the Brain never reads it), but it follows the same
// header discipline: magic, format version, CRC32, clear errors. Staleness is
// detected by comparing the stored source checksum against the interface
// files' header checksums — re-ingestion changes those, invalidating the
// cache automatically (and re-ingestion replaces the course directory anyway).
#pragma once

#include <cstdint>
#include <string>

#include "../retrieval/keyword.hpp"
#include "../vector/hnsw.hpp"
#include "../vector/kdtree.hpp"
#include "../vector/lsh.hpp"
#include "loaders.hpp"

namespace madad {

// v2: adds the HNSW graph (ann: "hnsw") to the serialized structures. A v1
// cache fails the version check and rebuilds transparently on next load.
const int kCourseCacheVersion = 2;

// CRC32 over both interface files' stored checksums (cheap header peeks).
uint32_t source_checksum(const std::string& chunks_path,
                         const std::string& embeddings_path);

void save_course_cache(const std::string& path, const Vec<ChunkRecord>& chunks,
                       const InvertedIndex& keyword, const KdTree& kdtree,
                       const Lsh& lsh, const Hnsw& hnsw, uint32_t source);

// Load the cache into the given structures. Returns false — with the reason
// in `why_not` — when the file is missing, stale, or corrupt; the caller then
// rebuilds from the interface files (degrade gracefully, never crash).
bool load_course_cache(const std::string& path, uint32_t expected_source,
                       const NormalizedVectors& vectors, Vec<ChunkRecord>& chunks,
                       InvertedIndex& keyword, KdTree& kdtree, Lsh& lsh,
                       Hnsw& hnsw, std::string& why_not);

}  // namespace madad
