#include "tokenizer.hpp"

namespace madad {

namespace {

// Small basic list per R2 ("basic stopword handling") — deliberately not a
// full IR stopword corpus; course terminology must never be swallowed.
const char* kStopwords[] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "if", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "then", "there", "these", "this", "to", "was",
    "were", "which", "will", "with",
};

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
    for (size_t i = 0; i < sizeof(kStopwords) / sizeof(kStopwords[0]); ++i)
        if (token == kStopwords[i]) return true;
    return false;
}

void tokenize(const std::string& text, Vec<std::string>& out) {
    std::string current;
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
