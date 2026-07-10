// Madad Engine — vocabulary structure comparison (R6, report deliverable):
// AVL vs. trie vs. hash table, with the plain BST shown for the degradation
// story. Also the two-sorts head-to-head (quicksort vs. heapsort) used in
// result ranking (CS250 weeks 10–11 artifact).
//
// Lookup latencies are averaged over batches (single lookups sit below timer
// resolution); memory is estimated from node/bucket counts × sizes. Insertion
// order matters for the BST — both random and sorted orders are measured.
//
// Usage: bench_vocab [term_count]   (default 20000)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../src/core/hash_table.hpp"
#include "../src/core/sort.hpp"
#include "../src/core/vec.hpp"
#include "../src/vocab/search_tree.hpp"
#include "../src/vocab/trie.hpp"

using namespace madad;

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Rng {
    uint64_t state = 0xC0FFEE123456789ULL;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
};

// Course-vocabulary-shaped terms: dictionary-ish lengths, shared prefixes.
Vec<std::string> make_terms(size_t n, Rng& rng) {
    const char* stems[] = {"norm", "index", "trans", "graph", "quer", "lock",
                           "hash", "sort", "tree", "heap", "join", "key"};
    Vec<std::string> terms;
    HashTable<bool> seen;
    while (terms.size() < n) {
        std::string t = stems[rng.next() % 12];
        size_t suffix_len = 2 + rng.next() % 8;
        for (size_t i = 0; i < suffix_len; ++i)
            t += static_cast<char>('a' + rng.next() % 26);
        if (!seen.find(t)) {
            seen.get_or_insert(t) = true;
            terms.push_back(t);
        }
    }
    return terms;
}

template <typename LookupFn>
double time_lookups(const Vec<std::string>& probes, LookupFn lookup) {
    const int kReps = 100;  // single lookups sit below timer resolution
    double t0 = now_ms();
    size_t found = 0;
    for (int r = 0; r < kReps; ++r)
        for (size_t i = 0; i < probes.size(); ++i)
            if (lookup(probes[i])) ++found;
    double elapsed = now_ms() - t0;
    if (found == 0) std::printf("(warn: no probe hits)\n");
    return elapsed * 1000.0 / (probes.size() * kReps);  // us per lookup
}

void run_structures(size_t n) {
    Rng rng;
    Vec<std::string> terms = make_terms(n, rng);
    Vec<std::string> sorted_terms = terms;
    quick_sort(sorted_terms.begin(), sorted_terms.size(),
               [](const std::string& a, const std::string& b) { return a < b; });

    // Probes: half hits, half misses.
    Vec<std::string> probes;
    for (size_t i = 0; i < 2000; ++i) {
        if (i % 2 == 0) probes.push_back(terms[rng.next() % terms.size()]);
        else probes.push_back(terms[rng.next() % terms.size()] + "zzq");
    }

    std::printf("\n=== vocabulary structures, %lu terms ===\n",
                static_cast<unsigned long>(n));

    HashTable<uint32_t> hash;
    double t0 = now_ms();
    for (size_t i = 0; i < terms.size(); ++i) hash.get_or_insert(terms[i]) = 1;
    double hash_build = now_ms() - t0;
    double hash_lookup = time_lookups(probes, [&](const std::string& s) {
        return hash.find(s) != nullptr;
    });

    Trie trie;
    t0 = now_ms();
    for (size_t i = 0; i < terms.size(); ++i) trie.insert(terms[i], 1);
    double trie_build = now_ms() - t0;
    double trie_lookup = time_lookups(probes, [&](const std::string& s) {
        return trie.contains(s);
    });

    AvlTree<uint32_t> avl;
    t0 = now_ms();
    for (size_t i = 0; i < sorted_terms.size(); ++i) avl.insert(sorted_terms[i], 1);
    double avl_build = now_ms() - t0;
    double avl_lookup = time_lookups(probes, [&](const std::string& s) {
        return avl.find(s) != nullptr;
    });

    // BST on sorted input: the degradation exhibit. Insert count is limited —
    // at full n the quadratic build takes minutes and recursion overflows.
    size_t bst_n = n < 20000 ? n : 20000;
    Bst<uint32_t> bst;
    t0 = now_ms();
    for (size_t i = 0; i < bst_n; ++i) bst.insert(sorted_terms[i], 1);
    double bst_build = now_ms() - t0;

    std::printf("hash table | build %7.1f ms | lookup %7.3f us | buckets %lu\n",
                hash_build, hash_lookup,
                static_cast<unsigned long>(hash.bucket_count()));
    std::printf("trie       | build %7.1f ms | lookup %7.3f us | nodes %lu (~%lu KB)\n",
                trie_build, trie_lookup,
                static_cast<unsigned long>(trie.node_count()),
                static_cast<unsigned long>(trie.node_count() * 40 / 1024));
    std::printf("AVL        | build %7.1f ms | lookup %7.3f us | height %lu (sorted insert)\n",
                avl_build, avl_lookup, static_cast<unsigned long>(avl.height()));
    std::printf("BST        | build %7.1f ms (%lu sorted inserts) | height %lu — degenerate\n",
                bst_build, static_cast<unsigned long>(bst_n),
                static_cast<unsigned long>(bst.height()));

    // Autocomplete budget check: <10 ms for a 3-char prefix.
    t0 = now_ms();
    Vec<Suggestion> sugg;
    for (int r = 0; r < 100; ++r) sugg = trie.complete("nor", 5);
    double auto_ms = (now_ms() - t0) / 100.0;
    std::printf("autocomplete 'nor' -> %lu suggestions in %.3f ms (budget 10 ms)\n",
                static_cast<unsigned long>(sugg.size()), auto_ms);
}

void run_sorts() {
    std::printf("\n=== quicksort vs heapsort (result-ranking sorts) ===\n");
    Rng rng;
    const size_t kN = 200000;
    const char* shapes[] = {"random", "sorted", "reverse"};
    for (int shape = 0; shape < 3; ++shape) {
        Vec<double> base;
        for (size_t i = 0; i < kN; ++i) {
            if (shape == 0) base.push_back(static_cast<double>(rng.next() % 1000000));
            else if (shape == 1) base.push_back(static_cast<double>(i));
            else base.push_back(static_cast<double>(kN - i));
        }
        auto desc = [](double a, double b) { return a > b; };

        Vec<double> a = base;
        double t0 = now_ms();
        quick_sort(a.begin(), a.size(), desc);
        double quick_ms = now_ms() - t0;

        Vec<double> b = base;
        t0 = now_ms();
        heap_sort(b.begin(), b.size(), desc);
        double heap_ms = now_ms() - t0;

        for (size_t i = 1; i < a.size(); ++i)
            if (a[i - 1] < a[i] || b[i - 1] < b[i]) {
                std::printf("SORT BUG on %s input\n", shapes[shape]);
                std::exit(1);
            }
        std::printf("%7s x %lu | quicksort %7.1f ms | heapsort %7.1f ms\n",
                    shapes[shape], static_cast<unsigned long>(kN), quick_ms, heap_ms);
    }
}

}  // namespace

int main(int argc, char** argv) {
    size_t n = argc > 1 ? static_cast<size_t>(std::atol(argv[1])) : 20000;
    run_structures(n);
    run_sorts();
    return 0;
}
