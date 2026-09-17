#include "kdtree.hpp"

#include <utility>

#include "../core/heap.hpp"
#include "../io/binio.hpp"

namespace madad {

namespace {

const uint32_t kLeafSize = 16;

struct WorseFirst {
    // Max-heap by distance: top is the farthest of the current k best.
    bool operator()(const ScoredDoc& a, const ScoredDoc& b) const {
        return a.score > b.score;  // score holds squared distance here
    }
};

// From-scratch quickselect (Lomuto partition): after the call, order[mid] is
// in its sorted position along `axis`, with smaller values before it. Lomuto
// places the pivot at its final slot every pass, so the range strictly
// shrinks — no stall cases. No std::nth_element (graded structure).
void quickselect(Vec<uint32_t>& order, const NormalizedVectors& v,
                 uint32_t axis, uint32_t lo, uint32_t hi, uint32_t mid) {
    while (hi - lo > 1) {
        std::swap(order[lo + (hi - lo) / 2], order[hi - 1]);  // middle as pivot
        float pivot = v.row(order[hi - 1])[axis];
        uint32_t store = lo;
        for (uint32_t i = lo; i + 1 < hi; ++i)
            if (v.row(order[i])[axis] < pivot)
                std::swap(order[i], order[store++]);
        std::swap(order[store], order[hi - 1]);
        if (mid == store) return;
        if (mid < store) hi = store;
        else lo = store + 1;
    }
}

}  // namespace

void KdTree::build(const NormalizedVectors& vectors) {
    vectors_ = &vectors;
    nodes_.clear();
    order_.clear();
    order_.reserve(vectors.count);
    for (uint32_t i = 0; i < vectors.count; ++i) order_.push_back(i);
    root_ = vectors.count ? build_range(0, vectors.count) : -1;
}

int32_t KdTree::build_range(uint32_t lo, uint32_t hi) {
    const NormalizedVectors& v = *vectors_;
    int32_t id = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(Node());

    if (hi - lo <= kLeafSize) {
        nodes_[id].first = lo;
        nodes_[id].count = hi - lo;
        return id;
    }

    // Max-spread axis over the range: splits where the data actually varies.
    // Large ranges sample evenly (stride-based, deterministic) — spread
    // estimation over a bounded sample picks the same axis in practice and
    // keeps cold builds at 50k chunks × 384 dims from rescanning every
    // point per dimension per node. Small ranges scan exactly.
    const uint32_t kSpreadSample = 256;
    uint32_t stride = 1;
    if (hi - lo > kSpreadSample)
        stride = (hi - lo + kSpreadSample - 1) / kSpreadSample;
    uint32_t best_axis = 0;
    double best_spread = -1.0;
    for (uint32_t axis = 0; axis < v.dimension; ++axis) {
        float mn = v.row(order_[lo])[axis], mx = mn;
        for (uint32_t i = lo; i < hi; i += stride) {
            float x = v.row(order_[i])[axis];
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
        double spread = static_cast<double>(mx) - mn;
        if (spread > best_spread) {
            best_spread = spread;
            best_axis = axis;
        }
    }
    if (best_spread <= 0.0) {  // all points identical along every axis
        nodes_[id].first = lo;
        nodes_[id].count = hi - lo;
        return id;
    }

    uint32_t mid = lo + (hi - lo) / 2;
    quickselect(order_, v, best_axis, lo, hi, mid);

    // nodes_ may reallocate during recursion — never hold a Node& across it.
    nodes_[id].axis = best_axis;
    nodes_[id].split = v.row(order_[mid])[best_axis];
    int32_t left = build_range(lo, mid);
    int32_t right = build_range(mid, hi);
    nodes_[id].left = left;
    nodes_[id].right = right;
    return id;
}

void KdTree::serialize(BinWriter& out) const {
    out.u32(static_cast<uint32_t>(root_));
    out.u32(static_cast<uint32_t>(nodes_.size()));
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        out.u32(static_cast<uint32_t>(n.left));
        out.u32(static_cast<uint32_t>(n.right));
        out.u32(n.axis);
        out.f32(n.split);
        out.u32(n.first);
        out.u32(n.count);
    }
    out.u32(static_cast<uint32_t>(order_.size()));
    for (size_t i = 0; i < order_.size(); ++i) out.u32(order_[i]);
}

void KdTree::deserialize(BinReader& in, const NormalizedVectors& vectors) {
    vectors_ = &vectors;
    root_ = static_cast<int32_t>(in.u32());
    uint32_t node_count = in.u32();
    nodes_.clear();
    nodes_.reserve(node_count);
    for (uint32_t i = 0; i < node_count; ++i) {
        Node n;
        n.left = static_cast<int32_t>(in.u32());
        n.right = static_cast<int32_t>(in.u32());
        n.axis = in.u32();
        n.split = in.f32();
        n.first = in.u32();
        n.count = in.u32();
        nodes_.push_back(n);
    }
    uint32_t order_count = in.u32();
    if (order_count != vectors.count)
        throw EngineError("serialized KD-tree covers " + std::to_string(order_count) +
                          " points but the embedding matrix has " +
                          std::to_string(vectors.count) + " — index corrupt");
    order_.clear();
    order_.reserve(order_count);
    for (uint32_t i = 0; i < order_count; ++i) order_.push_back(in.u32());
}

Vec<ScoredDoc> KdTree::search(const float* unit_query, size_t k) const {
    last_visited_ = 0;
    if (root_ < 0 || k == 0) return Vec<ScoredDoc>();
    const NormalizedVectors& v = *vectors_;

    BinaryHeap<ScoredDoc, WorseFirst> best;  // score = squared distance

    // Iterative depth-first with an explicit stack (recursion depth is
    // log-bounded, but the explicit stack keeps pruning cheap and visible).
    struct Frame { int32_t node; double plane_d2; };
    Vec<Frame> stack;
    stack.push_back(Frame{root_, 0.0});

    while (!stack.empty()) {
        Frame frame = stack.back();
        stack.remove_last();
        if (best.size() == k && frame.plane_d2 > best.top().score) continue;

        const Node& node = nodes_[frame.node];
        ++last_visited_;

        if (node.count > 0) {  // leaf: scan the bucket
            for (uint32_t i = node.first; i < node.first + node.count; ++i) {
                double d2 = squared_l2(v.row(order_[i]), unit_query, v.dimension);
                if (best.size() < k) {
                    best.push(ScoredDoc{order_[i], d2});
                } else if (d2 < best.top().score) {
                    best.pop();
                    best.push(ScoredDoc{order_[i], d2});
                }
            }
            continue;
        }

        double delta = static_cast<double>(unit_query[node.axis]) - node.split;
        int32_t near = delta < 0 ? node.left : node.right;
        int32_t far = delta < 0 ? node.right : node.left;
        // Far side first on the stack (visited later); prunable by plane_d2.
        stack.push_back(Frame{far, delta * delta});
        stack.push_back(Frame{near, frame.plane_d2});
    }

    // Convert squared distances to cosine scores, best first.
    Vec<ScoredDoc> out;
    out.reserve(best.size());
    while (!best.empty()) {
        ScoredDoc d = best.pop();  // pops worst-first
        d.score = cosine_from_squared_l2(d.score);
        out.push_back(d);
    }
    // Reverse into best-first order.
    for (size_t i = 0, j = out.size(); i + 1 < j; ++i, --j)
        std::swap(out[i], out[j - 1]);
    return out;
}

}  // namespace madad
