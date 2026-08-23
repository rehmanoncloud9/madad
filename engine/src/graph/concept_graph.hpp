// Madad Engine — concept graph (R7, graded): topics as nodes, understanding
// what to learn first.
//
// From-scratch adjacency lists. Edges come from two places: co-occurrence of
// topic tags within chunks (weight = number of chunks sharing both topics,
// derived Engine-side), and manual prerequisite edges merged from the
// concept graph file (contract §6 / A.5), provenance recorded. Undirected
// in v1. BFS (from-scratch queue) powers related-topic expansion for
// revision packs; Dijkstra (binary heap) finds the "learning path" between
// two topics with edge cost 1/weight — strongly related topics are closer.
#pragma once

#include <cstdint>
#include <string>

#include "../core/vec.hpp"
#include "../core/hash_table.hpp"
#include "../io/loaders.hpp"

namespace madad {

enum class EdgeProvenance : uint8_t { CoOccurrence = 0, Manual = 1 };

struct GraphEdge {
    uint32_t to = 0;
    double weight = 0.0;
    EdgeProvenance provenance = EdgeProvenance::CoOccurrence;
};

// Directed prerequisite edge from → to ("learn `from` before `to`"),
// DESIGN_V2 F5. Kept in a graph separate from the undirected relatedness one.
struct PrereqEdge {
    uint32_t to = 0;
    double confidence = 1.0;   // (0, 1]
    bool manual = false;       // manual authorship wins over inferred
};

struct BfsVisit {
    std::string topic;
    uint32_t depth = 0;
};

struct LearningPath {
    Vec<std::string> topics;  // from → … → to; empty when unreachable
    double cost = 0.0;
};

// One edge of the maximum-weight spanning tree (course-map backbone, F5).
struct MstEdge {
    std::string a;
    std::string b;
    double weight = 0.0;
};

// Topological order over the prerequisite DAG (F5). A prerequisite graph must
// be acyclic; any cycle is broken by dropping its lowest-confidence edge, and
// each drop is reported so the inference can be corrected.
struct TopoOrder {
    Vec<std::string> order;     // every topic, prerequisites before dependents
    Vec<std::string> dropped;   // "from -> to" edges removed to break cycles
    bool had_cycle = false;
};

class ConceptGraph {
public:
    // Co-occurrence edges from chunk topic tags (idempotent full rebuild).
    void build_from_chunks(const Vec<ChunkRecord>& chunks);

    // Merge manual/explicit edges from a concept graph file (contract A.5).
    // Missing file is fine (returns false); a corrupt one throws EngineError.
    bool merge_graph_file(const std::string& path);

    bool has_topic(const std::string& topic) const;
    size_t topic_count() const { return topics_.size(); }
    size_t edge_count() const { return edge_count_; }

    const Vec<std::string>& topics() const { return topics_; }
    const Vec<GraphEdge>& neighbors(const std::string& topic) const;

    // Breadth-first expansion from `topic` up to `max_depth` hops, in visit
    // order (excludes the start). Throws on unknown topics.
    Vec<BfsVisit> bfs(const std::string& topic, uint32_t max_depth) const;

    // Depth-first visit order from `topic` (excludes the start).
    Vec<std::string> dfs(const std::string& topic) const;

    // Cheapest path with edge cost 1/weight. Empty path when unreachable.
    LearningPath dijkstra(const std::string& from, const std::string& to) const;

    // --- Prerequisite graph (directed, DESIGN_V2 F5) ---

    size_t prerequisite_count() const { return prereq_count_; }

    // Directed prerequisites of `topic` (what to learn before it).
    Vec<std::string> prerequisites_of(const std::string& topic) const;

    // Kahn's topological order over the prerequisite DAG; cycles are broken by
    // dropping the lowest-confidence edge on the tangle, each drop reported.
    TopoOrder topological_order() const;

    // Maximum-weight spanning tree/forest of the undirected relatedness graph
    // (Kruskal + union-find): the readable course-map backbone.
    Vec<MstEdge> mst_backbone() const;

    // Weighted PageRank (power iteration, damping 0.85) over the undirected
    // relatedness graph — topic importance for F6 scheduling. Parallel to
    // topics(): index i is topics()[i]'s score. Scores sum to ~1.0.
    // Dangling (zero-degree) nodes redistribute their mass uniformly, same
    // as standard PageRank.
    Vec<double> pagerank(double damping = 0.85, int iterations = 50) const;

private:
    uint32_t intern(const std::string& topic);
    uint32_t require(const std::string& topic) const;
    void add_edge(uint32_t a, uint32_t b, double weight, EdgeProvenance prov);
    void add_prerequisite(uint32_t from, uint32_t to, double confidence,
                          bool manual);

    Vec<std::string> topics_;
    HashTable<uint32_t> topic_ids_;
    Vec<Vec<GraphEdge>> adjacency_;
    Vec<Vec<PrereqEdge>> prereq_adjacency_;  // directed, parallel to topics_
    size_t edge_count_ = 0;
    size_t prereq_count_ = 0;

    // Lazy reverse prerequisite index (edges pointing INTO each topic),
    // rebuilt after any mutation and reused by prerequisites_of. Without it
    // every query scans all adjacency lists; the scheduler asks once per
    // topic, which turned O(V+E) into O(V·(V+E)) per plan.
    mutable Vec<Vec<uint32_t>> prereq_reverse_;
    mutable bool prereq_reverse_dirty_ = true;
    void ensure_prereq_reverse() const;

    // PageRank scratch: ping-pong buffer reused across power iterations.
    mutable Vec<double> pagerank_scratch_;
};

}  // namespace madad
