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
// BM25+ lower bound (Lv & Zhai 2011, "Lower-bounding term frequency
// normalization"): adds a floor δ to the TF component so a rare-term match
// in a long document can never be scored toward zero. Plain BM25 lets the
// length normalization push single occurrences arbitrarily close to 0,
// systematically hiding exact matches inside long chunks. δ=1.0 is the
// value used by Lucene/Anserini. Both scoring paths below share bm25_tf(),
// so indexed and linear-scan stay in exact agreement (tested at 1e-9).
const double kBm25Delta = 1.0;

double bm25_idf(uint32_t ndocs, uint32_t df) {
    return std::log((ndocs - df + 0.5) / (df + 0.5) + 1.0);
}

double bm25_tf(uint32_t tf, uint32_t doc_len, double avg_doc_len) {
    double norm = kBm25K1 * (1.0 - kBm25B + kBm25B * doc_len / avg_doc_len);
    return tf * (kBm25K1 + 1.0) / (tf + norm) + kBm25Delta;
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
    // sorts stay exercised: heapsort here (when there is something to
    // reorder), quicksort in the benchmark study.
    if (out.size() > 1) heap_sort(out.begin(), out.size(), HigherScore());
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

Vec<ScoredDoc> InvertedIndex::search(const std::string& query, size_t k,                                     bool include_flagged) const {
    Vec<std::string> terms;
    tokenize(query, terms);

    // Dense accumulator: chunk indexes are 0..N-1 by contract, so an array
    // beats a map here (and is itself syllabus material). The buffer is a
    // member: it grows to ndocs once, and each query resets only the docs it
    // touched, so back-to-back queries cost O(candidates), not O(corpus).
    Vec<double>& acc = acc_scratch_;
    acc.resize(ndocs_);  // zero-fills on first use / corpus-size change only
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
    for (size_t i = 0; i < touched.size(); ++i) {
        scored.push_back(ScoredDoc{touched[i], acc[touched[i]]});
        acc[touched[i]] = 0.0;  // leave the scratch clean for the next query
    }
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
    // The buffer is reused across calls (one per emitted result): capacity
    // survives, so k results per query cost zero allocations after the first.
    // The Engine CLI is single-threaded by design (process-per-query JSON
    // protocol), so the shared scratch is safe here.
    static std::string folded;
    folded.clear();
    folded.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        folded += (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }

    // Best-window selection: instead of anchoring on the EARLIEST hit,
    // slide a kWindow-sized span and anchor where the most DISTINCT query
    // terms co-occur — one dense region beats a lone first match. Ties
    // keep the earliest window (deterministic).
    struct Hit {
        size_t pos;
        uint32_t term;
    };
    Vec<Hit> hits;
    for (size_t t = 0; t < terms.size(); ++t) {
        if (terms[t].empty()) continue;
        size_t pos = folded.find(terms[t], 0);
        while (pos != std::string::npos) {
            hits.push_back(Hit{pos, static_cast<uint32_t>(t)});
            pos = folded.find(terms[t], pos + terms[t].size());
        }
    }

    const size_t kWindow = 160;
    size_t start = 0, end = text.size() < kWindow ? text.size() : kWindow;
    if (!hits.empty()) {
        quick_sort(hits.begin(), hits.size(),
                   [](const Hit& a, const Hit& b) { return a.pos < b.pos; });

        Vec<uint32_t> in_window;  // per-term occurrence count inside window
        in_window.resize(terms.size());
        size_t distinct = 0, best_distinct = 0;
        size_t wlo = 0;   // leftmost live event
        size_t right = 0; // one past the rightmost live event
        size_t best_start = 0;

        for (size_t anchor = 0; anchor < hits.size(); ++anchor) {
            size_t lo = hits[anchor].pos > kWindow / 3
                            ? hits[anchor].pos - kWindow / 3 : 0;
            size_t hi = lo + kWindow;

            while (wlo < hits.size() && hits[wlo].pos < lo) {
                // Events below `right` were already counted; anything from
                // `right` onward has not been added yet, so just skip it.
                if (wlo < right) {
                    --in_window[hits[wlo].term];
                    if (in_window[hits[wlo].term] == 0) --distinct;
                }
                ++wlo;
            }
            while (right < hits.size() && hits[right].pos < hi) {
                if (right >= wlo) {
                    ++in_window[hits[right].term];
                    if (in_window[hits[right].term] == 1) ++distinct;
                }
                ++right;
            }

            if (distinct > best_distinct) {
                best_distinct = distinct;
                best_start = lo;
            }
        }
        start = best_start;
        end = start + kWindow < text.size() ? start + kWindow : text.size();
    }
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

uint32_t InvertedIndex::document_frequency(const std::string& term) const {
    const Vec<Posting>* list = postings_.find(term);
    return list ? static_cast<uint32_t>(list->size()) : 0;
}

bool InvertedIndex::doc_has_term(const std::string& term, uint32_t doc) const {
    const Vec<Posting>* list = postings_.find(term);
    if (!list) return false;
    for (size_t p = 0; p < list->size(); ++p)
        if ((*list)[p].doc == doc) return true;
    return false;
}

Vec<TermContribution> InvertedIndex::explain_doc(
    uint32_t doc, const Vec<std::string>& terms) const {
    Vec<TermContribution> out;
    for (size_t t = 0; t < terms.size(); ++t) {
        const Vec<Posting>* list = postings_.find(terms[t]);
        if (!list) continue;
        double idf = bm25_idf(ndocs_, static_cast<uint32_t>(list->size()));
        for (size_t p = 0; p < list->size(); ++p) {
            if ((*list)[p].doc != doc) continue;
            TermContribution c;
            c.term = terms[t];
            c.score = idf * bm25_tf((*list)[p].tf, doc_len_[doc], avg_doc_len_);
            out.push_back(c);
            break;
        }
    }
    return out;
}

ParsedQuery parse_query_syntax(const std::string& query) {
    ParsedQuery parsed;
    size_t i = 0;
    while (i < query.size()) {
        while (i < query.size() &&
               (query[i] == ' ' || query[i] == '\t')) ++i;
        size_t start = i;
        while (i < query.size() && query[i] != ' ' && query[i] != '\t') ++i;
        if (start == i) break;
        std::string token = query.substr(start, i - start);
        if (token[0] == '-' && token.size() >= 2) {
            // Fold ASCII like the tokenizer so negations match indexed terms.
            std::string folded;
            for (size_t c = 1; c < token.size(); ++c) {
                char ch = token[c];
                folded += (ch >= 'A' && ch <= 'Z')
                              ? static_cast<char>(ch - 'A' + 'a') : ch;
            }
            parsed.negations.push_back(folded);
        } else {
            if (!parsed.text.empty()) parsed.text += ' ';
            parsed.text += token;
        }
    }
    return parsed;
}

Vec<ScoredDoc> apply_negations(const Vec<ScoredDoc>& hits,
                               const InvertedIndex& index,
                               const Vec<std::string>& negations, size_t k) {
    if (negations.empty()) return hits;
    Vec<ScoredDoc> out;
    out.reserve(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) {
        bool excluded = false;
        for (size_t n = 0; n < negations.size(); ++n)
            if (index.doc_has_term(negations[n], hits[i].chunk_index)) {
                excluded = true;
                break;
            }
        if (!excluded) out.push_back(hits[i]);
        if (out.size() >= k) break;  // keep scanning costs bounded
    }
    return out;
}

namespace {

// ASCII case fold shared by the phrase gate and highlighted snippets.
char ci_fold(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string fold_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) out += ci_fold(s[i]);
    return out;
}

}  // namespace

Vec<ScoredDoc> apply_phrases(const Vec<ScoredDoc>& hits,
                             const Vec<ChunkRecord>& chunks,
                             const Vec<std::string>& phrases) {
    if (phrases.empty()) return hits;
    Vec<std::string> folded_phrases;
    folded_phrases.reserve(phrases.size());
    for (size_t p = 0; p < phrases.size(); ++p)
        folded_phrases.push_back(fold_ascii(phrases[p]));

    Vec<ScoredDoc> out;
    out.reserve(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) {
        const std::string folded_text = fold_ascii(chunks[hits[i].chunk_index].text);
        bool all = true;
        for (size_t p = 0; p < folded_phrases.size() && all; ++p)
            if (folded_text.find(folded_phrases[p]) == std::string::npos)
                all = false;
        if (!all) continue;
        ScoredDoc boosted = hits[i];
        boosted.score += 1.5 * static_cast<double>(phrases.size());
        out.push_back(boosted);
    }
    return out;
}

std::string make_snippet_highlighted(const std::string& text,
                                     const Vec<std::string>& terms) {
    // Base window from the plain snippet logic, then re-scan the window
    // wrapping case-insensitive term matches in '<<' '>>'. Non-overlapping,
    // left-to-right; multi-byte UTF-8 passes through untouched unless a
    // term matches byte-for-byte.
    std::string plain = make_snippet(text, terms);
    if (terms.empty()) return plain;

    std::string out;
    out.reserve(plain.size() + 8);
    size_t i = 0;
    while (i < plain.size()) {
        size_t match_len = 0;
        if (static_cast<unsigned char>(plain[i]) < 0x80) {
            // A match can only START on an ASCII byte — continuation bytes
            // (>= 0x80) are never term-initial after tokenization.
            for (size_t t = 0; t < terms.size() && match_len == 0; ++t) {
                size_t len = terms[t].size();
                if (len == 0 || i + len > plain.size()) continue;
                bool ok = true;
                for (size_t c = 0; c < len; ++c)
                    if (ci_fold(plain[i + c]) != ci_fold(terms[t][c])) {
                        ok = false;
                        break;
                    }
                if (ok) match_len = len;
            }
        }
        if (match_len > 0) {
            out += "<<";
            out += plain.substr(i, match_len);
            out += ">>";
            i += match_len;
        } else {
            out += plain[i];
            ++i;
        }
    }
    return out;
}

}  // namespace madad
