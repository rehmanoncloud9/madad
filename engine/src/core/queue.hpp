// Madad Engine — from-scratch FIFO queue (CS250 week 4, graded), backed by
// the custom doubly linked list. Used as the BFS frontier in the concept
// graph; the priority queue counterpart is BinaryHeap (heap.hpp).
#pragma once

#include "list.hpp"

namespace madad {

template <typename T>
class Queue {
public:
    void push(const T& value) { items_.push_back(value); }

    T pop() {
        T out = items_.head()->value;
        items_.pop_front();
        return out;
    }

    const T& front() const { return items_.head()->value; }
    bool empty() const { return items_.empty(); }
    size_t size() const { return items_.size(); }

private:
    DoublyList<T> items_;
};

}  // namespace madad
