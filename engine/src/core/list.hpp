// Madad Engine — from-scratch linked lists (CS250 weeks 2–3, graded).
//
// SinglyList backs the hash table's separate-chaining collision chains;
// DoublyList backs the CLI query history. Node relinking (pop_node/adopt)
// exists so the hash table can rehash without reallocating entries.
#pragma once

#include <cstddef>

namespace madad {

template <typename T>
class SinglyList {
public:
    struct Node {
        T value;
        Node* next;
    };

    SinglyList() : head_(nullptr), size_(0) {}
    ~SinglyList() { clear(); }

    SinglyList(const SinglyList&) = delete;
    SinglyList& operator=(const SinglyList&) = delete;

    void clear() {
        while (head_) {
            Node* next = head_->next;
            delete head_;
            head_ = next;
        }
        size_ = 0;
    }

    // Insert at head; returns the new node (O(1)).
    Node* push_front(const T& value) {
        Node* n = new Node{value, head_};
        head_ = n;
        ++size_;
        return n;
    }

    // Construct a default value at head (for insert-then-fill patterns).
    Node* emplace_front() {
        Node* n = new Node{T(), head_};
        head_ = n;
        ++size_;
        return n;
    }

    template <typename Pred>
    T* find_if(Pred pred) {
        for (Node* n = head_; n; n = n->next)
            if (pred(n->value)) return &n->value;
        return nullptr;
    }

    template <typename Pred>
    bool remove_first(Pred pred) {
        Node** link = &head_;
        while (*link) {
            if (pred((*link)->value)) {
                Node* dead = *link;
                *link = dead->next;
                delete dead;
                --size_;
                return true;
            }
            link = &(*link)->next;
        }
        return false;
    }

    // Detach the head node without deleting it (rehash support).
    Node* pop_node() {
        if (!head_) return nullptr;
        Node* n = head_;
        head_ = n->next;
        --size_;
        n->next = nullptr;
        return n;
    }

    // Take ownership of an existing node, linking it at head (rehash support).
    void adopt(Node* n) {
        n->next = head_;
        head_ = n;
        ++size_;
    }

    Node* head() const { return head_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

private:
    Node* head_;
    size_t size_;
};

template <typename T>
class DoublyList {
public:
    struct Node {
        T value;
        Node* prev;
        Node* next;
    };

    DoublyList() : head_(nullptr), tail_(nullptr), size_(0) {}
    ~DoublyList() { clear(); }

    DoublyList(const DoublyList&) = delete;
    DoublyList& operator=(const DoublyList&) = delete;

    void clear() {
        while (head_) {
            Node* next = head_->next;
            delete head_;
            head_ = next;
        }
        tail_ = nullptr;
        size_ = 0;
    }

    void push_back(const T& value) {
        Node* n = new Node{value, tail_, nullptr};
        if (tail_) tail_->next = n;
        else head_ = n;
        tail_ = n;
        ++size_;
    }

    void push_front(const T& value) {
        Node* n = new Node{value, nullptr, head_};
        if (head_) head_->prev = n;
        else tail_ = n;
        head_ = n;
        ++size_;
    }

    void pop_front() {
        if (!head_) return;
        Node* dead = head_;
        head_ = head_->next;
        if (head_) head_->prev = nullptr;
        else tail_ = nullptr;
        delete dead;
        --size_;
    }

    Node* head() const { return head_; }
    Node* tail() const { return tail_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

private:
    Node* head_;
    Node* tail_;
    size_t size_;
};

}  // namespace madad
