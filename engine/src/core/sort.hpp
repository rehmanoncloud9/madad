// Madad Engine — from-scratch sorting (CS250 weeks 10–11, graded).
//
// Two algorithms, both used in result ranking and benchmarked against each
// other (report artifact): quicksort (median-of-three, insertion sort for
// small runs) and heapsort (in-place sift-down). `higher(a, b)` == "a sorts
// before b", matching the heap's comparator convention.
#pragma once

#include <cstddef>
#include <utility>

namespace madad {

template <typename T, typename Higher>
void insertion_sort(T* a, size_t n, Higher higher) {
    for (size_t i = 1; i < n; ++i) {
        T key = std::move(a[i]);
        size_t j = i;
        while (j > 0 && higher(key, a[j - 1])) {
            a[j] = std::move(a[j - 1]);
            --j;
        }
        a[j] = std::move(key);
    }
}

namespace detail {

template <typename T, typename Higher>
void quick_sort_impl(T* a, size_t lo, size_t hi, Higher higher) {
    while (hi - lo > 16) {
        // Median-of-three pivot guards against sorted/reversed inputs.
        size_t mid = lo + (hi - lo) / 2;
        if (higher(a[mid], a[lo])) std::swap(a[mid], a[lo]);
        if (higher(a[hi - 1], a[lo])) std::swap(a[hi - 1], a[lo]);
        if (higher(a[hi - 1], a[mid])) std::swap(a[hi - 1], a[mid]);
        T pivot = a[mid];

        size_t i = lo, j = hi - 1;
        for (;;) {
            while (higher(a[i], pivot)) ++i;
            while (higher(pivot, a[j])) --j;
            if (i >= j) break;
            std::swap(a[i], a[j]);
            ++i;
            --j;
        }
        // Recurse into the smaller half; loop on the larger (bounded stack).
        if (j + 1 - lo < hi - (j + 1)) {
            quick_sort_impl(a, lo, j + 1, higher);
            lo = j + 1;
        } else {
            quick_sort_impl(a, j + 1, hi, higher);
            hi = j + 1;
        }
    }
    insertion_sort(a + lo, hi - lo, higher);
}

template <typename T, typename Higher>
void sift_down_range(T* a, size_t i, size_t n, Higher higher) {
    for (;;) {
        size_t left = 2 * i + 1, right = left + 1, best = i;
        if (left < n && higher(a[best], a[left])) best = left;   // min at [i]…
        if (right < n && higher(a[best], a[right])) best = right;
        if (best == i) break;
        std::swap(a[i], a[best]);
        i = best;
    }
}

}  // namespace detail

template <typename T, typename Higher>
void quick_sort(T* a, size_t n, Higher higher) {
    if (n > 1) detail::quick_sort_impl(a, 0, n, higher);
}

template <typename T, typename Higher>
void heap_sort(T* a, size_t n, Higher higher) {
    if (n < 2) return;
    // Build a heap with the *lowest*-priority element at the root, so popping
    // to the back fills the array in `higher`-first order.
    for (size_t i = n / 2; i-- > 0;)
        detail::sift_down_range(a, i, n, higher);
    for (size_t end = n - 1; end > 0; --end) {
        std::swap(a[0], a[end]);
        detail::sift_down_range(a, 0, end, higher);
    }
}

}  // namespace madad
