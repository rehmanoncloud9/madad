#include "vocabulary.hpp"

#include "../core/sort.hpp"

namespace madad {

uint32_t levenshtein_capped(const std::string& a, const std::string& b,
                            uint32_t cap) {
    uint32_t la = static_cast<uint32_t>(a.size());
    uint32_t lb = static_cast<uint32_t>(b.size());
    uint32_t diff = la > lb ? la - lb : lb - la;
    if (diff > cap) return cap + 1;

    // Two-row DP; early exit when a full row exceeds the cap.
    Vec<uint32_t> prev, cur;
    prev.resize(lb + 1);
    cur.resize(lb + 1);
    for (uint32_t j = 0; j <= lb; ++j) prev[j] = j;

    for (uint32_t i = 1; i <= la; ++i) {
        cur[0] = i;
        uint32_t row_min = cur[0];
        for (uint32_t j = 1; j <= lb; ++j) {
            uint32_t substitute = prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            uint32_t remove = prev[j] + 1;
            uint32_t insert = cur[j - 1] + 1;
            uint32_t best = substitute < remove ? substitute : remove;
            cur[j] = best < insert ? best : insert;
            if (cur[j] < row_min) row_min = cur[j];
        }
        if (row_min > cap) return cap + 1;
        prev.swap(cur);
    }
    return prev[lb] <= cap ? prev[lb] : cap + 1;
}

void Vocabulary::build(const InvertedIndex& index) {
    trie_.clear();  // a reused vocabulary must not merge courses
    terms_.clear();
    index.for_each_term([&](const std::string& term, uint32_t /*df*/,
                            uint32_t total_tf) {
        trie_.insert(term, total_tf);
        Suggestion s;
        s.term = term;
        s.count = total_tf;
        terms_.push_back(s);
    });
}

Vec<Suggestion> Vocabulary::nearby(const std::string& term,
                                   size_t max_results) const {
    const uint32_t kCap = 2;
    struct Candidate {
        uint32_t distance;
        Suggestion suggestion;
    };
    Vec<Candidate> candidates;
    for (size_t i = 0; i < terms_.size(); ++i) {
        if (terms_[i].term == term) continue;  // itself is not a suggestion
        uint32_t d = levenshtein_capped(terms_[i].term, term, kCap);
        if (d <= kCap)
            candidates.push_back(Candidate{d, terms_[i]});
    }
    quick_sort(candidates.begin(), candidates.size(),
               [](const Candidate& a, const Candidate& b) {
                   if (a.distance != b.distance) return a.distance < b.distance;
                   if (a.suggestion.count != b.suggestion.count)
                       return a.suggestion.count > b.suggestion.count;
                   return a.suggestion.term < b.suggestion.term;
               });
    Vec<Suggestion> out;
    for (size_t i = 0; i < candidates.size() && i < max_results; ++i)
        out.push_back(candidates[i].suggestion);
    return out;
}

std::string Vocabulary::expand_wildcards(const std::string& text) const {
    if (text.find('*') == std::string::npos) return text;
    std::string out;
    size_t i = 0;
    bool first = true;
    auto append_word = [&](const std::string& w) {
        if (!first) out += ' ';
        first = false;
        out += w;
    };
    while (i <= text.size()) {
        // scan one whitespace-delimited token
        size_t start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t') ++i;
        if (i > start) {
            std::string token = text.substr(start, i - start);
            if (token.size() >= 2 && token.back() == '*') {
                std::string base;  // tokenizer-style ASCII fold
                for (size_t c = 0; c + 1 < token.size(); ++c) {
                    char ch = token[c];
                    base += (ch >= 'A' && ch <= 'Z')
                                ? static_cast<char>(ch - 'A' + 'a') : ch;
                }
                Vec<Suggestion> sugg = trie_.complete(base, 8);
                if (sugg.empty()) {
                    if (base.size() >= 2) append_word(base);  // graceful
                } else {
                    for (size_t s = 0; s < sugg.size(); ++s)
                        append_word(sugg[s].term);
                }
            } else {
                append_word(token);
            }
        }
        if (i >= text.size()) break;
        ++i;  // skip the separator
    }
    return out;
}

}  // namespace madad
