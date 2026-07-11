#include "keyword.hpp"

#include <cmath>

#include "../core/heap.hpp"
#include "../core/sort.hpp"
#include "../io/binio.hpp"
#include "tokenizer.hpp"

namespace madad {

namespace {

// Classic BM25 constants; fusion/tuning experiments belong to the evaluation
// suite, not hard-coded sweeps here.
const double kBm25K1 = 1.2;
const double kBm25B = 0.75;

double bm25_idf(uint32_t ndocs, uint32_t df) {
    return std::log((ndocs - df + 0.5) / (df + 0.5) + 1.0);
}

double bm25_tf(uint32_t tf, uint32_t doc_len, double avg_doc_len) {
    double norm = kBm25K1 * (1.0 - kBm25B + kBm25B * doc_len / avg_doc_len);
    return tf * (kBm25K1 + 1.0) / (tf + norm);
}

struct LowerScore {
    bool operator()(const ScoredDoc& a, const ScoredDoc& b) const {
        return a.score < b.score;  // min-heap: top is the worst kept result
    }
};

struct HigherScore {
    bool operator()(const ScoredDoc& a, const ScoredDoc& b) const {
        return a.score > b.score;
    }
};

}  // namespace

Vec<ScoredDoc> top_k(const Vec<ScoredDoc>& scored, size_t k) {
    BinaryHeap<ScoredDoc, LowerScore> worst_on_top;
    for (size_t i = 0; i < scored.size(); ++i) {
        if (worst_on_top.size() < k) {
            worst_on_top.push(scored[i]);
        } else if (scored[i].score > worst_on_top.top().score) {
            worst_on_top.pop();
            worst_on_top.push(scored[i]);
        }
    }
    Vec<ScoredDoc> out;
    out.reserve(worst_on_top.size());
    while (!worst_on_top.empty()) out.push_back(worst_on_top.pop());
    // Heap pops worst-first; final ranking wants best-first. Both from-scratch
    // sorts stay exercised: heapsort here, quicksort in the benchmark study.
    heap_sort(out.begin(), out.size(), HigherScore());
    return out;
}

void InvertedIndex::build(const Vec<ChunkRecord>& chunks) {
    ndocs_ = static_cast<uint32_t>(chunks.size());
    postings_.clear();  // a reused index must not merge courses
    doc_len_.clear();
    flagged_.clear();

    uint64_t total_len = 0;
    Vec<std::string> tokens;
    for (uint32_t doc = 0; doc < ndocs_; ++doc) {
        tokens.clear();
        tokenize(chunks[doc].text, tokens);
        doc_len_.push_back(static_cast<uint32_t>(tokens.size()));
        flagged_.push_back(chunks[doc].low_confidence);
        total_len += tokens.size();

        for (size_t t = 0; t < tokens.size(); ++t) {
            Vec<Posting>& list = postings_.get_or_insert(tokens[t]);
            // Postings are appended in doc order, so a term's repeat
            // occurrences in one doc always sit at the list's tail.
            if (!list.empty() && list.back().doc == doc) ++list.back().tf;
            else list.push_back(Posting{doc, 1});
        }
    }
    avg_doc_len_ = ndocs_ ? static_cast<double>(total_len) / ndocs_ : 0.0;
}

void InvertedIndex::serialize(BinWriter& out) const {
    out.u32(ndocs_);
    out.f64(avg_doc_len_);
    for (uint32_t i = 0; i < ndocs_; ++i) {
        out.u32(doc_len_[i]);
        out.u8(flagged_[i] ? 1 : 0);
    }
    out.u32(static_cast<uint32_t>(postings_.size()));
    postings_.for_each([&](const std::string& term, const Vec<Posting>& list) {
        out.str(term);
        out.u32(static_cast<uint32_t>(list.size()));
        for (size_t p = 0; p < list.size(); ++p) {
            out.u32(list[p].doc);
            out.u32(list[p].tf);
        }
    });
}

void InvertedIndex::deserialize(BinReader& in) {
    ndocs_ = in.u32();
    avg_doc_len_ = in.f64();
    postings_.clear();
    doc_len_.clear();
    flagged_.clear();
    for (uint32_t i = 0; i < ndocs_; ++i) {
        doc_len_.push_back(in.u32());
        flagged_.push_back(in.u8() != 0);
    }
    uint32_t terms = in.u32();
    for (uint32_t t = 0; t < terms; ++t) {
        std::string term = in.str();
        uint32_t count = in.u32();
        Vec<Posting>& list = postings_.get_or_insert(term);
        list.clear();
        list.reserve(count);
        for (uint32_t p = 0; p < count; ++p) {
            Posting post;
            post.doc = in.u32();
            post.tf = in.u32();
            if (post.doc >= ndocs_)
                throw EngineError("serialized posting references doc " +
                                  std::to_string(post.doc) + " of " +
                                  std::to_string(ndocs_) + " — index corrupt");
            list.push_back(post);
        }
    }
}

Vec<ScoredDoc> InvertedIndex::search(const std::string& query, size_t k,
                                     bool include_flagged) const {
    Vec<std::string> terms;
    tokenize(query, terms);

    // Dense accumulator: chunk indexes are 0..N-1 by contract, so an array
    // beats a map here (and is itself syllabus material).
    Vec<double> acc;
    acc.resize(ndocs_);
    Vec<uint32_t> touched;

    for (size_t t = 0; t < terms.size(); ++t) {
        const Vec<Posting>* list = postings_.find(terms[t]);
        if (!list) continue;
        double idf = bm25_idf(ndocs_, static_cast<uint32_t>(list->size()));
        for (size_t p = 0; p < list->size(); ++p) {
            const Posting& post = (*list)[p];
            if (flagged_[post.doc] && !include_flagged) continue;
            if (acc[post.doc] == 0.0) touched.push_back(post.doc);
            acc[post.doc] += idf * bm25_tf(post.tf, doc_len_[post.doc], avg_doc_len_);
        }
    }

    Vec<ScoredDoc> scored;
    scored.reserve(touched.size());
    for (size_t i = 0; i < touched.size(); ++i)
        scored.push_back(ScoredDoc{touched[i], acc[touched[i]]});
    return top_k(scored, k);
}

Vec<ScoredDoc> linear_scan_search(const Vec<ChunkRecord>& chunks,
                                  const std::string& query, size_t k,
                                  bool include_flagged) {
    Vec<std::string> terms;
    tokenize(query, terms);
    uint32_t ndocs = static_cast<uint32_t>(chunks.size());

    // Pass 1 (the naive part: re-tokenize everything, every query): document
    // frequencies and lengths.
    Vec<uint32_t> doc_len;
    Vec<Vec<uint32_t>> term_tf;  // term_tf[t][doc]
    term_tf.resize(terms.size());
    for (size_t t = 0; t < terms.size(); ++t) term_tf[t].resize(ndocs);

    uint64_t total_len = 0;
    Vec<std::string> tokens;
    for (uint32_t doc = 0; doc < ndocs; ++doc) {
        tokens.clear();
        tokenize(chunks[doc].text, tokens);
        doc_len.push_back(static_cast<uint32_t>(tokens.size()));
        total_len += tokens.size();
        for (size_t i = 0; i < tokens.size(); ++i)
            for (size_t t = 0; t < terms.size(); ++t)
                if (tokens[i] == terms[t]) ++term_tf[t][doc];
    }
    double avg_len = ndocs ? static_cast<double>(total_len) / ndocs : 0.0;

    // Document frequencies once per term — the baseline is naive about
    // indexing, not accidentally quadratic (that would fake the speedup).
    Vec<uint32_t> df;
    for (size_t t = 0; t < terms.size(); ++t) {
        uint32_t n = 0;
        for (uint32_t d = 0; d < ndocs; ++d)
            if (term_tf[t][d] > 0) ++n;
        df.push_back(n);
    }

    // Pass 2: identical BM25 scoring — same formula as the index, so the
    // benchmark measures the data structure, not a scoring difference.
    Vec<ScoredDoc> scored;
    for (uint32_t doc = 0; doc < ndocs; ++doc) {
        if (chunks[doc].low_confidence && !include_flagged) continue;
        double score = 0.0;
        for (size_t t = 0; t < terms.size(); ++t) {
            if (term_tf[t][doc] == 0) continue;
            score += bm25_idf(ndocs, df[t]) * bm25_tf(term_tf[t][doc], doc_len[doc], avg_len);
        }
        if (score > 0.0) scored.push_back(ScoredDoc{doc, score});
    }
    return top_k(scored, k);
}

std::string make_snippet(const std::string& text, const Vec<std::string>& terms) {
    // Case-folded copy for matching; the snippet itself uses original bytes.
    std::string folded;
    folded.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        folded += (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }

    size_t hit = std::string::npos;
    for (size_t t = 0; t < terms.size(); ++t) {
        size_t pos = folded.find(terms[t]);
        if (pos != std::string::npos && (hit == std::string::npos || pos < hit))
            hit = pos;
    }
    if (hit == std::string::npos) hit = 0;

    const size_t kWindow = 160;
    size_t start = hit > kWindow / 3 ? hit - kWindow / 3 : 0;
    size_t end = start + kWindow < text.size() ? start + kWindow : text.size();
    // Snap to word boundaries so snippets never cut multi-byte UTF-8 or words.
    while (start > 0 && text[start] != ' ' && text[start] != '\n') --start;
    while (end < text.size() && text[end] != ' ' && text[end] != '\n') ++end;

    std::string out;
    if (start > 0) out += "...";
    for (size_t i = start; i < end; ++i)
        out += (text[i] == '\n') ? ' ' : text[i];
    if (end < text.size()) out += "...";
    return out;
}

}  // namespace madad
