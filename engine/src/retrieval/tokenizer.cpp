#include "tokenizer.hpp"

namespace madad {

namespace {

// Small basic list per R2 ("basic stopword handling") — deliberately not a
// full IR stopword corpus; course terminology must never be swallowed.
// Kept sorted so membership is a binary search (checked once per token).
const char* const kStopwords[] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "if", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "then", "there", "these", "this", "to", "was",
    "were", "which", "will", "with",
};
const size_t kStopwordCount = sizeof(kStopwords) / sizeof(kStopwords[0]);

bool is_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c >= 0x80;  // keep UTF-8 continuation bytes
}

char fold(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                  : static_cast<char>(c);
}

}  // namespace

bool is_stopword(const std::string& token) {
    // Binary search over the sorted table — O(log n) instead of a linear
    // scan on every token of every document.
    size_t lo = 0, hi = kStopwordCount;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = token.compare(kStopwords[mid]);
        if (cmp == 0) return true;
        if (cmp > 0) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

void tokenize(const std::string& text, Vec<std::string>& out) {
    std::string current;
    current.reserve(16);
    if (out.empty() && text.size() >= 16)
        out.reserve(text.size() / 5);  // average English word + separator
    for (size_t i = 0; i <= text.size(); ++i) {
        unsigned char c = i < text.size() ? static_cast<unsigned char>(text[i]) : ' ';
        if (is_alnum(c)) {
            current += fold(c);
        } else if (!current.empty()) {
            if (current.size() >= 2 && !is_stopword(current))
                out.push_back(current);
            current.clear();
        }
    }
}

}  // namespace madad
