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

struct BfsVisit {
    std::string topic;
    uint32_t depth = 0;
};

struct LearningPath {
    Vec<std::string> topics;  // from → … → to; empty when unreachable
    double cost = 0.0;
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

private:
    uint32_t intern(const std::string& topic);
    uint32_t require(const std::string& topic) const;
    void add_edge(uint32_t a, uint32_t b, double weight, EdgeProvenance prov);

    Vec<std::string> topics_;
    HashTable<uint32_t> topic_ids_;
    Vec<Vec<GraphEdge>> adjacency_;
    size_t edge_count_ = 0;
};

}  // namespace madad
