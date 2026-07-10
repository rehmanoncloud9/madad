// Madad Engine — from-scratch binary heap (CS250 week 8, graded).
//
// Array-backed. The comparator defines priority: higher(a, b) returns true
// when `a` outranks `b`, and the top is always the highest-priority element.
// Max-heap and min-heap are the same structure with opposite comparators
// (top-K result ranking uses a min-heap of size K; weakness ranking will use
// the same type in P1).
#pragma once

#include <cstddef>
#include <utility>

#include "vec.hpp"

namespace madad {

template <typename T, typename Higher>
class BinaryHeap {
public:
    explicit BinaryHeap(Higher higher = Higher()) : higher_(higher) {}

    void push(const T& value) {
        items_.push_back(value);
        sift_up(items_.size() - 1);
    }

    // Remove and return the top (highest-priority) element.
    T pop() {
        T out = std::move(items_[0]);
        items_[0] = std::move(items_.back());
        items_.remove_last();
        if (!items_.empty()) sift_down(0);
        return out;
    }

    const T& top() const { return items_[0]; }
    size_t size() const { return items_.size(); }
    bool empty() const { return items_.empty(); }

private:
    void sift_up(size_t i) {
        while (i > 0) {
            size_t parent = (i - 1) / 2;
            if (!higher_(items_[i], items_[parent])) break;
            std::swap(items_[i], items_[parent]);
            i = parent;
        }
    }

    void sift_down(size_t i) {
        size_t n = items_.size();
        for (;;) {
            size_t left = 2 * i + 1, right = left + 1, best = i;
            if (left < n && higher_(items_[left], items_[best])) best = left;
            if (right < n && higher_(items_[right], items_[best])) best = right;
            if (best == i) break;
            std::swap(items_[i], items_[best]);
            i = best;
        }
    }

    Vec<T> items_;
    Higher higher_;
};

}  // namespace madad
