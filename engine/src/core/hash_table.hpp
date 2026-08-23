// Madad Engine — from-scratch hash table (CS250 week 14, graded).
//
// String keys, separate chaining with the custom SinglyList (the PRD-decided
// collision strategy, which also exercises the linked-list requirement).
// FNV-1a hashing; rehash at load factor 1.0 by relinking existing nodes —
// entries are never copied during growth.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "list.hpp"

namespace madad {

template <typename V>
class HashTable {
public:
    struct Entry {
        std::string key;
        V value;
    };

    explicit HashTable(size_t initial_buckets = 16)
        : buckets_(new SinglyList<Entry>[initial_buckets]),
          nbuckets_(initial_buckets), size_(0) {}

    ~HashTable() { delete[] buckets_; }

    HashTable(const HashTable&) = delete;
    HashTable& operator=(const HashTable&) = delete;

    V* find(const std::string& key) {
        Entry* e = chain(fnv1a(key)).find_if([&](const Entry& x) { return x.key == key; });
        return e ? &e->value : nullptr;
    }
    const V* find(const std::string& key) const {
        return const_cast<HashTable*>(this)->find(key);
    }

    // Existing value, or a default-constructed one inserted for `key`.
    // One FNV-1a pass per call: the hash computed for the lookup is reused
    // for insertion (build used to hash every miss twice).
    V& get_or_insert(const std::string& key) {
        uint64_t h = fnv1a(key);
        SinglyList<Entry>* bucket = &chain(h);
        for (typename SinglyList<Entry>::Node* n = bucket->head(); n; n = n->next)
            if (n->value.key == key) return n->value.value;
        if (size_ + 1 > nbuckets_) {
            rehash(nbuckets_ * 2);
            bucket = &chain(h);  // rehash moved the chains
        }
        typename SinglyList<Entry>::Node* n = bucket->emplace_front();
        n->value.key = key;
        ++size_;
        return n->value.value;
    }

    void clear() {
        for (size_t b = 0; b < nbuckets_; ++b) buckets_[b].clear();
        size_ = 0;
    }

    bool erase(const std::string& key) {
        bool removed = chain(fnv1a(key)).remove_first(
            [&](const Entry& x) { return x.key == key; });
        if (removed) --size_;
        return removed;
    }

    template <typename Fn>
    void for_each(Fn fn) const {
        for (size_t b = 0; b < nbuckets_; ++b)
            for (typename SinglyList<Entry>::Node* n = buckets_[b].head(); n; n = n->next)
                fn(n->value.key, n->value.value);
    }

    size_t size() const { return size_; }
    size_t bucket_count() const { return nbuckets_; }

private:
    static uint64_t fnv1a(const std::string& s) {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < s.size(); ++i) {
            h ^= static_cast<unsigned char>(s[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    SinglyList<Entry>& chain(uint64_t hash) {
        return buckets_[hash % nbuckets_];
    }

    void rehash(size_t new_buckets) {
        SinglyList<Entry>* fresh = new SinglyList<Entry>[new_buckets];
        for (size_t b = 0; b < nbuckets_; ++b) {
            while (typename SinglyList<Entry>::Node* n = buckets_[b].pop_node()) {
                fresh[fnv1a(n->value.key) % new_buckets].adopt(n);
            }
        }
        delete[] buckets_;
        buckets_ = fresh;
        nbuckets_ = new_buckets;
    }

    SinglyList<Entry>* buckets_;
    size_t nbuckets_;
    size_t size_;
};

}  // namespace madad
