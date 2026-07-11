// Madad Engine — keyword search: inverted index + BM25 + top-K (R2).
//
// InvertedIndex: term → postings on the from-scratch hash table; BM25
// scoring; top-K selected with a min-heap of size K, final ordering by
// from-scratch sorts. Budget: <50 ms per query at 10k chunks.
//
// LinearScanSearch: the deliberately naive baseline — identical scoring, no
// index, tokenizes every chunk per query. It is a PERMANENT fixture (the
// benchmark story: ≥50× speedup at 50k chunks), never scaffolding.
//
// Both exclude low-confidence OCR chunks from ranking by default
// (contract §1); include_flagged flips that per query.
#pragma once

#include <cstdint>
#include <string>

#include "../core/hash_table.hpp"
#include "../core/vec.hpp"
#include "../io/loaders.hpp"

namespace madad {

class BinWriter;
class BinReader;

struct ScoredDoc {
    uint32_t chunk_index = 0;  // row in the chunk file / embedding matrix
    double score = 0.0;
};

struct Posting {
    uint32_t doc = 0;
    uint32_t tf = 0;
};

class InvertedIndex {
public:
    // Build over all chunks; flagged (low-confidence OCR) chunks are indexed
    // but only ranked when the query opts in.
    void build(const Vec<ChunkRecord>& chunks);

    Vec<ScoredDoc> search(const std::string& query, size_t k,
                          bool include_flagged = false) const;

    size_t vocabulary_size() const { return postings_.size(); }
    size_t indexed_docs() const { return ndocs_; }

    // Custom binary persistence (R8): a deserialized index must answer
    // queries identically to the one that was serialized.
    void serialize(BinWriter& out) const;
    void deserialize(BinReader& in);

    // Visit every indexed term: fn(term, document_frequency, total_tf).
    // The vocabulary structures (trie, AVL, suggestions) build from this.
    template <typename Fn>
    void for_each_term(Fn fn) const {
        postings_.for_each([&](const std::string& term, const Vec<Posting>& list) {
            uint32_t total_tf = 0;
            for (size_t i = 0; i < list.size(); ++i) total_tf += list[i].tf;
            fn(term, static_cast<uint32_t>(list.size()), total_tf);
        });
    }

private:
    HashTable<Vec<Posting>> postings_;
    Vec<uint32_t> doc_len_;      // token count per doc (0 for empty)
    Vec<bool> flagged_;          // low-confidence OCR, excluded by default
    double avg_doc_len_ = 0.0;
    uint32_t ndocs_ = 0;
};

// Baseline: same BM25 formula and same top-K, no index.
Vec<ScoredDoc> linear_scan_search(const Vec<ChunkRecord>& chunks,
                                  const std::string& query, size_t k,
                                  bool include_flagged = false);

// Select the K highest-scoring docs (min-heap of size K), then order them
// score-descending with the from-scratch sorts.
Vec<ScoredDoc> top_k(const Vec<ScoredDoc>& scored, size_t k);

// ~160-char window around the first query-term hit, for jump-to-source.
std::string make_snippet(const std::string& text, const Vec<std::string>& terms);

}  // namespace madad
