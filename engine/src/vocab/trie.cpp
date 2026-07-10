#include "trie.hpp"

#include "../core/heap.hpp"
#include "../core/sort.hpp"

namespace madad {

void Trie::insert(const std::string& term, uint32_t count) {
    Node* node = root_;
    for (size_t i = 0; i < term.size(); ++i) {
        unsigned char b = static_cast<unsigned char>(term[i]);
        Node* next = nullptr;
        for (size_t e = 0; e < node->edges.size(); ++e)
            if (node->edges[e].byte == b) {
                next = node->edges[e].child;
                break;
            }
        if (!next) {
            next = new Node();
            ++node_count_;
            Edge edge;
            edge.byte = b;
            edge.child = next;
            node->edges.push_back(edge);
        }
        node = next;
    }
    node->terminal_count += count;
}

const Trie::Node* Trie::walk(const std::string& prefix) const {
    const Node* node = root_;
    for (size_t i = 0; i < prefix.size(); ++i) {
        unsigned char b = static_cast<unsigned char>(prefix[i]);
        const Node* next = nullptr;
        for (size_t e = 0; e < node->edges.size(); ++e)
            if (node->edges[e].byte == b) {
                next = node->edges[e].child;
                break;
            }
        if (!next) return nullptr;
        node = next;
    }
    return node;
}

bool Trie::contains(const std::string& term) const {
    const Node* node = walk(term);
    return node && node->terminal_count > 0;
}

void Trie::collect(const Node* node, std::string& buffer,
                   Vec<Suggestion>& out) const {
    if (node->terminal_count > 0) {
        Suggestion s;
        s.term = buffer;
        s.count = node->terminal_count;
        out.push_back(s);
    }
    for (size_t e = 0; e < node->edges.size(); ++e) {
        buffer += static_cast<char>(node->edges[e].byte);
        collect(node->edges[e].child, buffer, out);
        buffer.resize(buffer.size() - 1);
    }
}

Vec<Suggestion> Trie::complete(const std::string& prefix,
                               size_t max_results) const {
    Vec<Suggestion> out;
    if (prefix.size() < kMinPrefix) return out;
    const Node* start = walk(prefix);
    if (!start) return out;

    Vec<Suggestion> all;
    std::string buffer = prefix;
    collect(start, buffer, all);

    // Rank by frequency (from-scratch sort), keep the top few.
    quick_sort(all.begin(), all.size(), [](const Suggestion& a, const Suggestion& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.term < b.term;  // deterministic tie-break
    });
    for (size_t i = 0; i < all.size() && i < max_results; ++i)
        out.push_back(all[i]);
    return out;
}

}  // namespace madad
