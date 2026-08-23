#include "trie.hpp"

#include "../core/heap.hpp"
#include "../core/sort.hpp"

namespace madad {

// Binary search over a node's byte-sorted edge list. Edges are kept sorted
// on insertion, so every prefix walk is O(log degree) instead of a scan —
// the <10 ms autocomplete budget stays safe on deep vocabularies.
size_t Trie::edge_lower_bound(const Vec<Edge>& edges, unsigned char byte) {
    size_t lo = 0, hi = edges.size();
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (edges[mid].byte < byte) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

void Trie::insert(const std::string& term, uint32_t count) {
    Node* node = root_;
    for (size_t i = 0; i < term.size(); ++i) {
        unsigned char b = static_cast<unsigned char>(term[i]);
        size_t pos = edge_lower_bound(node->edges, b);
        Node* next = nullptr;
        if (pos < node->edges.size() && node->edges[pos].byte == b)
            next = node->edges[pos].child;
        if (!next) {
            next = new Node();
            ++node_count_;
            Edge edge;
            edge.byte = b;
            edge.child = next;
            node->edges.push_back(Edge());  // grow, then shift into place
            for (size_t e = node->edges.size(); --e > pos;)
                node->edges[e] = node->edges[e - 1];
            node->edges[pos] = edge;
        }
        node = next;
    }
    node->terminal_count += count;
}

const Trie::Node* Trie::walk(const std::string& prefix) const {
    const Node* node = root_;
    for (size_t i = 0; i < prefix.size(); ++i) {
        unsigned char b = static_cast<unsigned char>(prefix[i]);
        size_t pos = edge_lower_bound(node->edges, b);
        if (pos >= node->edges.size() || node->edges[pos].byte != b)
            return nullptr;
        node = node->edges[pos].child;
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

    // Exact top-k by frequency without materializing + sorting the whole
    // subtree: a bounded min-heap (worst suggestion on top) keeps only the
    // best `max_results` candidates alive during the DFS. The heap is also
    // the structure behind BM25 top-K — same tool, second duty.
    struct WorseCount {
        bool operator()(const Suggestion& a, const Suggestion& b) const {
            if (a.count != b.count) return a.count < b.count;
            return a.term > b.term;  // keep lexicographically-smaller ties
        }
    };
    BinaryHeap<Suggestion, WorseCount> best;
    Vec<Suggestion> all;
    std::string buffer = prefix;
    collect(start, buffer, all);
    for (size_t i = 0; i < all.size(); ++i) {
        if (best.size() < max_results) {
            best.push(all[i]);
        } else if (WorseCount()(all[i], best.top())) {
            best.pop();
            best.push(all[i]);
        }
    }
    while (!best.empty()) out.push_back(best.pop());
    // Heap pops worst-first; order best-first with the deterministic
    // frequency-then-term comparison.
    quick_sort(out.begin(), out.size(), [](const Suggestion& a, const Suggestion& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.term < b.term;  // deterministic tie-break
    });
    return out;
}

}  // namespace madad
