// Madad Engine — from-scratch BST and AVL tree (CS250 weeks 5–7, graded).
//
// Bst is the deliberately plain baseline that precedes the AVL module; it
// degenerates to a linked list under sorted insertion — that degradation vs.
// AVL's enforced balance is a headline row in the comparison study. AvlTree
// adds heights and rotations on the same interface (insert, find, erase).
// Both map string keys to a value (vocabulary term → frequency).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace madad {

template <typename V>
class Bst {
public:
    Bst() : root_(nullptr), size_(0) {}
    ~Bst() { destroy(root_); }
    Bst(const Bst&) = delete;
    Bst& operator=(const Bst&) = delete;

    void insert(const std::string& key, const V& value) {
        root_ = insert_node(root_, key, value);
    }

    V* find(const std::string& key) {
        Node* n = root_;
        while (n) {
            if (key == n->key) return &n->value;
            n = key < n->key ? n->left : n->right;
        }
        return nullptr;
    }

    bool erase(const std::string& key) {
        bool removed = false;
        root_ = erase_node(root_, key, removed);
        if (removed) --size_;
        return removed;
    }

    size_t size() const { return size_; }
    size_t height() const { return height_of(root_); }
    size_t node_count() const { return size_; }  // memory metric

protected:
    struct Node {
        std::string key;
        V value;
        Node* left = nullptr;
        Node* right = nullptr;
    };

    Node* insert_node(Node* n, const std::string& key, const V& value) {
        if (!n) {
            ++size_;
            Node* fresh = new Node();
            fresh->key = key;
            fresh->value = value;
            return fresh;
        }
        if (key == n->key) n->value = value;
        else if (key < n->key) n->left = insert_node(n->left, key, value);
        else n->right = insert_node(n->right, key, value);
        return n;
    }

    Node* erase_node(Node* n, const std::string& key, bool& removed) {
        if (!n) return nullptr;
        if (key < n->key) {
            n->left = erase_node(n->left, key, removed);
        } else if (key > n->key) {
            n->right = erase_node(n->right, key, removed);
        } else {
            removed = true;
            if (!n->left || !n->right) {
                Node* child = n->left ? n->left : n->right;
                delete n;
                return child;
            }
            // Two children: replace with the in-order successor.
            Node* successor = n->right;
            while (successor->left) successor = successor->left;
            n->key = successor->key;
            n->value = successor->value;
            bool dummy = false;
            n->right = erase_node(n->right, successor->key, dummy);
        }
        return n;
    }

    static size_t height_of(const Node* n) {
        if (!n) return 0;
        size_t l = height_of(n->left), r = height_of(n->right);
        return 1 + (l > r ? l : r);
    }

    static void destroy(Node* n) {
        if (!n) return;
        destroy(n->left);
        destroy(n->right);
        delete n;
    }

    Node* root_;
    size_t size_;
};

template <typename V>
class AvlTree {
public:
    AvlTree() : root_(nullptr), size_(0) {}
    ~AvlTree() { destroy(root_); }
    AvlTree(const AvlTree&) = delete;
    AvlTree& operator=(const AvlTree&) = delete;

    void insert(const std::string& key, const V& value) {
        root_ = insert_node(root_, key, value);
    }

    V* find(const std::string& key) {
        Node* n = root_;
        while (n) {
            if (key == n->key) return &n->value;
            n = key < n->key ? n->left : n->right;
        }
        return nullptr;
    }

    bool erase(const std::string& key) {
        bool removed = false;
        root_ = erase_node(root_, key, removed);
        if (removed) --size_;
        return removed;
    }

    size_t size() const { return size_; }
    size_t height() const { return root_ ? static_cast<size_t>(root_->height) : 0; }
    size_t node_count() const { return size_; }

    // Test hook: true iff every node's balance factor is in {-1, 0, +1}.
    bool is_balanced() const { return check_balance(root_); }

private:
    struct Node {
        std::string key;
        V value;
        Node* left = nullptr;
        Node* right = nullptr;
        int height = 1;
    };

    static int height_of(const Node* n) { return n ? n->height : 0; }

    static void update(Node* n) {
        int l = height_of(n->left), r = height_of(n->right);
        n->height = 1 + (l > r ? l : r);
    }

    static int balance_of(const Node* n) {
        return n ? height_of(n->left) - height_of(n->right) : 0;
    }

    static Node* rotate_right(Node* y) {
        Node* x = y->left;
        y->left = x->right;
        x->right = y;
        update(y);
        update(x);
        return x;
    }

    static Node* rotate_left(Node* x) {
        Node* y = x->right;
        x->right = y->left;
        y->left = x;
        update(x);
        update(y);
        return y;
    }

    static Node* rebalance(Node* n) {
        update(n);
        int balance = balance_of(n);
        if (balance > 1) {
            if (balance_of(n->left) < 0) n->left = rotate_left(n->left);   // LR
            return rotate_right(n);                                        // LL
        }
        if (balance < -1) {
            if (balance_of(n->right) > 0) n->right = rotate_right(n->right);  // RL
            return rotate_left(n);                                            // RR
        }
        return n;
    }

    Node* insert_node(Node* n, const std::string& key, const V& value) {
        if (!n) {
            ++size_;
            Node* fresh = new Node();
            fresh->key = key;
            fresh->value = value;
            return fresh;
        }
        if (key == n->key) {
            n->value = value;
            return n;
        }
        if (key < n->key) n->left = insert_node(n->left, key, value);
        else n->right = insert_node(n->right, key, value);
        return rebalance(n);
    }

    Node* erase_node(Node* n, const std::string& key, bool& removed) {
        if (!n) return nullptr;
        if (key < n->key) {
            n->left = erase_node(n->left, key, removed);
        } else if (key > n->key) {
            n->right = erase_node(n->right, key, removed);
        } else {
            removed = true;
            if (!n->left || !n->right) {
                Node* child = n->left ? n->left : n->right;
                delete n;
                return child ? rebalance(child) : nullptr;
            }
            Node* successor = n->right;
            while (successor->left) successor = successor->left;
            n->key = successor->key;
            n->value = successor->value;
            bool dummy = false;
            n->right = erase_node(n->right, successor->key, dummy);
        }
        return rebalance(n);
    }

    static bool check_balance(const Node* n) {
        if (!n) return true;
        int b = balance_of(n);
        if (b < -1 || b > 1) return false;
        return check_balance(n->left) && check_balance(n->right);
    }

    static void destroy(Node* n) {
        if (!n) return;
        destroy(n->left);
        destroy(n->right);
        delete n;
    }

    Node* root_;
    size_t size_;
};

}  // namespace madad
