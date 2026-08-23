// Madad Engine — from-scratch trie for autocomplete (R5, graded).
//
// Budget: 3+ character prefix → up to 5 suggestions in <10 ms. Children are
// small sorted-insertion edge lists (course vocabularies have low branching),
// not 256-slot arrays — that trade is part of the AVL vs. trie vs. hash
// comparison study's memory column.
#pragma once

#include <cstdint>
#include <string>

#include "../core/vec.hpp"

namespace madad {

struct Suggestion {
    std::string term;
    uint32_t count = 0;  // corpus frequency; ranks completions
};

class Trie {
public:
    Trie() : root_(new Node()) {}
    ~Trie() { delete root_; }
    Trie(const Trie&) = delete;
    Trie& operator=(const Trie&) = delete;

    void clear() {
        delete root_;
        root_ = new Node();
        node_count_ = 1;
    }

    void insert(const std::string& term, uint32_t count);

    // Up to `max_results` completions of `prefix`, highest frequency first.
    // Prefixes shorter than kMinPrefix return nothing (product rule R5).
    Vec<Suggestion> complete(const std::string& prefix, size_t max_results = 5) const;

    bool contains(const std::string& term) const;
    size_t node_count() const { return node_count_; }  // memory metric
    static const size_t kMinPrefix = 3;

private:
    struct Node;
    struct Edge {
        unsigned char byte = 0;
        Node* child = nullptr;
    };
    struct Node {
        Vec<Edge> edges;
        uint32_t terminal_count = 0;  // >0 marks end of a term
        ~Node() {
            for (size_t i = 0; i < edges.size(); ++i) delete edges[i].child;
        }
    };

    // First edge index with byte >= `byte` over the sorted edge list.
    static size_t edge_lower_bound(const Vec<Edge>& edges, unsigned char byte);

    const Node* walk(const std::string& prefix) const;
    void collect(const Node* node, std::string& buffer,
                 Vec<Suggestion>& out) const;

    Node* root_;
    size_t node_count_ = 1;
};

}  // namespace madad
