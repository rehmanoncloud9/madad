// Madad Engine — minimal growable array.
//
// The working STL policy (pending instructor confirmation) permits STL for
// strings and I/O only, so even plumbing avoids std::vector. This is a plain
// dynamic array (CS250 "arrays" syllabus row); graded structures build on it
// or on their own nodes, never on STL containers.
#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>
#include <utility>

namespace madad {

namespace vec_detail {

// Relocation during growth. Trivially-copyable elements (floats, ints,
// Posting, ScoredDoc, ...) move as a single block copy — this is where
// Vec<float> embedding-matrix growth and postings deserialization used to
// pay an element-wise move loop. Non-trivial types keep element moves.
template <typename T>
typename std::enable_if<std::is_trivially_copyable<T>::value>::type
relocate(T* src, T* dst, size_t n) {
    if (n) std::memcpy(dst, src, n * sizeof(T));
}
template <typename T>
typename std::enable_if<!std::is_trivially_copyable<T>::value>::type
relocate(T* src, T* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = std::move(src[i]);
}

}  // namespace vec_detail

template <typename T>
class Vec {
public:
    Vec() : data_(nullptr), size_(0), cap_(0) {}
    ~Vec() { delete[] data_; }

    Vec(const Vec& other) : data_(nullptr), size_(0), cap_(0) {
        reserve(other.size_);
        for (size_t i = 0; i < other.size_; ++i) data_[i] = other.data_[i];
        size_ = other.size_;
    }
    Vec& operator=(const Vec& other) {
        if (this != &other) {
            Vec tmp(other);
            swap(tmp);
        }
        return *this;
    }
    Vec(Vec&& other) : data_(other.data_), size_(other.size_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.size_ = other.cap_ = 0;
    }
    Vec& operator=(Vec&& other) {
        if (this != &other) {
            delete[] data_;
            data_ = other.data_; size_ = other.size_; cap_ = other.cap_;
            other.data_ = nullptr; other.size_ = other.cap_ = 0;
        }
        return *this;
    }

    void push_back(const T& value) {
        ensure(size_ + 1);
        data_[size_++] = value;
    }
    void push_back(T&& value) {
        ensure(size_ + 1);
        data_[size_++] = std::move(value);
    }

    void reserve(size_t n) { if (n > cap_) grow(n); }
    void clear() { size_ = 0; }
    void remove_last() { if (size_) --size_; }
    void remove_last_n(size_t n) {
        size_ = (n >= size_) ? 0 : size_ - n;
    }
    void resize(size_t n) {
        reserve(n);
        for (size_t i = size_; i < n; ++i) data_[i] = T();
        size_ = n;
    }

    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }
    T& back() { return data_[size_ - 1]; }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

    T* begin() { return data_; }
    T* end() { return data_ + size_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + size_; }

    void swap(Vec& other) {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(cap_, other.cap_);
    }

private:
    void ensure(size_t need) {
        if (need > cap_) grow(cap_ == 0 ? 8 : cap_ * 2 >= need ? cap_ * 2 : need);
    }
    void grow(size_t new_cap) {
        T* fresh = new T[new_cap];
        vec_detail::relocate(data_, fresh, size_);
        delete[] data_;
        data_ = fresh;
        cap_ = new_cap;
    }

    T* data_;
    size_t size_;
    size_t cap_;
};

}  // namespace madad
