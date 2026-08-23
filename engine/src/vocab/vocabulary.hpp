// Madad Engine — course vocabulary: autocomplete + nearby-term suggestions.
//
// Built from the inverted index's terms. The trie serves autocomplete (R5);
// a from-scratch capped Levenshtein over the term list serves zero-result
// queries ("did you mean") — user story 17: a dead end still moves you
// forward. The AVL module lives beside these for the comparison study, not
// on the query path.
#pragma once

#include <cstdint>
#include <string>

#include "../core/vec.hpp"
#include "../retrieval/keyword.hpp"
#include "trie.hpp"

namespace madad {

// Edit distance with early exit once `cap` is exceeded (returns cap+1).
uint32_t levenshtein_capped(const std::string& a, const std::string& b,
                            uint32_t cap);

class Vocabulary {
public:
    void build(const InvertedIndex& index);

    Vec<Suggestion> autocomplete(const std::string& prefix, size_t k = 5) const {
        return trie_.complete(prefix, k);
    }

    bool contains(const std::string& term) const { return trie_.contains(term); }

    // Terms within edit distance 2 of `term`, nearest-then-most-frequent first.
    Vec<Suggestion> nearby(const std::string& term, size_t max_results = 5) const;

    // A.4d wildcard expansion: whitespace tokens ending '*' become up to 8
    // most-frequent trie completions (graceful fallback: the base term when
    // nothing completes); ordinary tokens pass through verbatim.
    std::string expand_wildcards(const std::string& text) const;

    size_t term_count() const { return terms_.size(); }
    const Trie& trie() const { return trie_; }

private:
    Trie trie_;
    Vec<Suggestion> terms_;  // flat list for the edit-distance scan
};

}  // namespace madad
