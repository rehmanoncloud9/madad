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

// Per-term BM25 contribution for one document (explain_terms responses).
struct TermContribution {
    std::string term;
    double score = 0.0;
};

// Query syntax parsed BEFORE tokenization (contract A.4b): whitespace
// tokens with a leading '-' are negations and never reach the scorer.
struct ParsedQuery {
    std::string text;            // remaining query text, tokens space-joined
    Vec<std::string> negations;  // folded exclusion terms
};

class InvertedIndex {
public:
    // Build over all chunks; flagged (low-confidence OCR) chunks are indexed
    // but only ranked when the query opts in.
    void build(const Vec<ChunkRecord>& chunks);

    Vec<ScoredDoc> search(const std::string& query, size_t k,
                          bool include_flagged = false) const;

    // Corpus document frequency of `term` (0 when absent) — counts responses.
    uint32_t document_frequency(const std::string& term) const;

    // Average indexed document length (stats responses).
    double average_document_length() const { return avg_doc_len_; }

    // Does one document contain `term`? Postings are doc-ordered, so this
    // early-exits — negation filters cost a walk of the term's postings.
    bool doc_has_term(const std::string& term, uint32_t doc) const;

    // Per-term BM25 breakdown for ONE document: the sum equals that
    // document's BM25 score for `terms` (tested at 1e-9). Zero-contribution
    // terms are omitted; unknown terms contribute nothing.
    Vec<TermContribution> explain_doc(uint32_t doc,
                                      const Vec<std::string>& terms) const;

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

    // Query scratch, reused across searches: the dense BM25 accumulator
    // keeps its capacity between queries and is cleared from the touched
    // list (O(results)) instead of being reallocated and zero-filled
    // O(corpus) every query.
    mutable Vec<double> acc_scratch_;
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

// Same windowing, but query-term hits inside the window are wrapped in
// '<<' '>>' markers (contract A.4b highlight) for client-side rendering.
std::string make_snippet_highlighted(const std::string& text,
                                     const Vec<std::string>& terms);

// Split `-negated terms` out of a raw query (A.4b). Negations keep their
// position in `text` removal — the surviving tokens are space-joined so the
// tokenizer sees ordinary text.
ParsedQuery parse_query_syntax(const std::string& query);

// Drop documents containing ANY negated term, then re-truncate to k.
Vec<ScoredDoc> apply_negations(const Vec<ScoredDoc>& hits,
                               const InvertedIndex& index,
                               const Vec<std::string>& negations, size_t k);

// Exact-phrase gate + bonus (A.4b): candidates must contain EVERY phrase
// (case-insensitive substring on the folded chunk text); survivors gain
// +1.5 per matched phrase, applied before the caller's top-k cut.
Vec<ScoredDoc> apply_phrases(const Vec<ScoredDoc>& hits,
                             const Vec<ChunkRecord>& chunks,
                             const Vec<std::string>& phrases);

}  // namespace madad
