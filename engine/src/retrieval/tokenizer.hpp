// Madad Engine — tokenization for the inverted index and (later) trie/AVL
// vocabulary modules: ASCII case folding, split on non-alphanumerics, drop
// 1-char tokens and basic English stopwords.
#pragma once

#include <string>

#include "../core/vec.hpp"

namespace madad {

bool is_stopword(const std::string& token);

// Append folded, stopword-filtered tokens of `text` to `out`.
void tokenize(const std::string& text, Vec<std::string>& out);

}  // namespace madad
