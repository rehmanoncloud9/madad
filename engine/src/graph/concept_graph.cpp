#include "concept_graph.hpp"

#include "../core/heap.hpp"
#include "../core/json.hpp"
#include "../core/queue.hpp"

namespace madad {

namespace {

// Highest concept-graph file version this Engine understands.
const int kConceptGraphVersion = 1;

}  // namespace

uint32_t ConceptGraph::intern(const std::string& topic) {
    if (uint32_t* id = topic_ids_.find(topic)) return *id;
    uint32_t id = static_cast<uint32_t>(topics_.size());
    topic_ids_.get_or_insert(topic) = id;
    topics_.push_back(topic);
    adjacency_.push_back(Vec<GraphEdge>());
    return id;
}

uint32_t ConceptGraph::require(const std::string& topic) const {
    const uint32_t* id = topic_ids_.find(topic);
    if (!id)
        throw EngineError("unknown topic '" + topic + "' — 'topics' lists them");
    return *id;
}

void ConceptGraph::add_edge(uint32_t a, uint32_t b, double weight,
                            EdgeProvenance prov) {
    if (a == b || weight <= 0.0) return;
    // Update in place when the pair exists (co-occurrence counting and
    // manual overrides both land here).
    for (size_t i = 0; i < adjacency_[a].size(); ++i) {
        if (adjacency_[a][i].to == b) {
            adjacency_[a][i].weight = weight;
            adjacency_[a][i].provenance = prov;
            for (size_t j = 0; j < adjacency_[b].size(); ++j)
                if (adjacency_[b][j].to == a) {
                    adjacency_[b][j].weight = weight;
                    adjacency_[b][j].provenance = prov;
                }
            return;
        }
    }
    GraphEdge ab;
    ab.to = b;
    ab.weight = weight;
    ab.provenance = prov;
    GraphEdge ba = ab;
    ba.to = a;
    adjacency_[a].push_back(ab);
    adjacency_[b].push_back(ba);
    ++edge_count_;
}

void ConceptGraph::build_from_chunks(const Vec<ChunkRecord>& chunks) {
    topics_.clear();
    topic_ids_.clear();
    adjacency_.clear();
    edge_count_ = 0;

    // Pass 1: count co-occurring pairs per chunk into a pair-keyed table.
    HashTable<uint32_t> pair_counts;
    for (size_t c = 0; c < chunks.size(); ++c) {
        const Vec<std::string>& tags = chunks[c].topic_tags;
        for (size_t i = 0; i < tags.size(); ++i) intern(tags[i]);
        for (size_t i = 0; i < tags.size(); ++i)
            for (size_t j = i + 1; j < tags.size(); ++j) {
                if (tags[i] == tags[j]) continue;
                const std::string& lo = tags[i] < tags[j] ? tags[i] : tags[j];
                const std::string& hi = tags[i] < tags[j] ? tags[j] : tags[i];
                pair_counts.get_or_insert(lo + "\x1f" + hi) += 1;
            }
    }
    // Pass 2: materialize edges with the final counts as weights.
    pair_counts.for_each([&](const std::string& key, const uint32_t& count) {
        size_t sep = key.find('\x1f');
        uint32_t a = *topic_ids_.find(key.substr(0, sep));
        uint32_t b = *topic_ids_.find(key.substr(sep + 1));
        add_edge(a, b, static_cast<double>(count), EdgeProvenance::CoOccurrence);
    });
}

bool ConceptGraph::merge_graph_file(const std::string& path) {
    std::string payload;
    try {
        payload = read_json_family_payload(path, kConceptGraphVersion);
    } catch (const EngineError& e) {
        // Only "not found" means "no manual edges"; anything else is a real
        // corrupt-file failure that must stay loud.
        if (std::string(e.what()).find("not found") != std::string::npos)
            return false;
        throw;
    }
    std::string error;
    JsonValue* doc = json_parse(payload, error);
    if (!doc)
        throw EngineError(path + ": unreadable concept graph payload: " + error);

    const JsonValue* nodes = doc->get("nodes");
    if (nodes && nodes->type() == JsonValue::Array)
        for (size_t i = 0; i < nodes->items().size(); ++i)
            if (nodes->items()[i]->type() == JsonValue::String)
                intern(nodes->items()[i]->asString());

    const JsonValue* edges = doc->get("edges");
    if (edges && edges->type() == JsonValue::Array) {
        for (size_t i = 0; i < edges->items().size(); ++i) {
            const JsonValue* e = edges->items()[i];
            std::string a = e->getString("a"), b = e->getString("b");
            double weight = e->getNumber("weight", 1.0);
            if (a.empty() || b.empty()) {
                delete doc;
                throw EngineError(path + ": edge " + std::to_string(i) +
                                  " is missing 'a' or 'b'");
            }
            EdgeProvenance prov = e->getString("provenance") == "co-occurrence"
                                      ? EdgeProvenance::CoOccurrence
                                      : EdgeProvenance::Manual;
            add_edge(intern(a), intern(b), weight, prov);
        }
    }
    delete doc;
    return true;
}

bool ConceptGraph::has_topic(const std::string& topic) const {
    return topic_ids_.find(topic) != nullptr;
}

const Vec<GraphEdge>& ConceptGraph::neighbors(const std::string& topic) const {
    return adjacency_[require(topic)];
}

Vec<BfsVisit> ConceptGraph::bfs(const std::string& topic, uint32_t max_depth) const {
    uint32_t start = require(topic);
    Vec<bool> seen;
    seen.resize(topics_.size());
    seen[start] = true;

    struct Frontier { uint32_t node; uint32_t depth; };
    Queue<Frontier> frontier;  // from-scratch queue: the BFS requirement
    frontier.push(Frontier{start, 0});

    Vec<BfsVisit> visits;
    while (!frontier.empty()) {
        Frontier cur = frontier.pop();
        if (cur.depth >= max_depth) continue;
        const Vec<GraphEdge>& out = adjacency_[cur.node];
        for (size_t i = 0; i < out.size(); ++i) {
            if (seen[out[i].to]) continue;
            seen[out[i].to] = true;
            BfsVisit v;
            v.topic = topics_[out[i].to];
            v.depth = cur.depth + 1;
            visits.push_back(v);
            frontier.push(Frontier{out[i].to, cur.depth + 1});
        }
    }
    return visits;
}

Vec<std::string> ConceptGraph::dfs(const std::string& topic) const {
    uint32_t start = require(topic);
    Vec<bool> seen;
    seen.resize(topics_.size());
    seen[start] = true;

    Vec<uint32_t> stack;  // explicit stack (syllabus: stacks back DFS)
    stack.push_back(start);
    Vec<std::string> order;
    while (!stack.empty()) {
        uint32_t node = stack.back();
        stack.remove_last();
        if (node != start) order.push_back(topics_[node]);
        const Vec<GraphEdge>& out = adjacency_[node];
        // Push in reverse so lower-indexed neighbors are visited first.
        for (size_t i = out.size(); i-- > 0;) {
            if (!seen[out[i].to]) {
                seen[out[i].to] = true;
                stack.push_back(out[i].to);
            }
        }
    }
    return order;
}

LearningPath ConceptGraph::dijkstra(const std::string& from,
                                    const std::string& to) const {
    uint32_t src = require(from), dst = require(to);
    const double kInf = 1e300;
    Vec<double> dist;
    Vec<uint32_t> prev;
    Vec<bool> done;
    for (size_t i = 0; i < topics_.size(); ++i) {
        dist.push_back(kInf);
        prev.push_back(static_cast<uint32_t>(topics_.size()));
        done.push_back(false);
    }
    dist[src] = 0.0;

    struct HeapItem { uint32_t node; double dist; };
    struct Nearest {
        bool operator()(const HeapItem& a, const HeapItem& b) const {
            return a.dist < b.dist;  // min-heap priority queue
        }
    };
    BinaryHeap<HeapItem, Nearest> heap;
    heap.push(HeapItem{src, 0.0});

    while (!heap.empty()) {
        HeapItem cur = heap.pop();
        if (done[cur.node]) continue;  // lazy deletion of stale entries
        done[cur.node] = true;
        if (cur.node == dst) break;
        const Vec<GraphEdge>& out = adjacency_[cur.node];
        for (size_t i = 0; i < out.size(); ++i) {
            double cost = 1.0 / out[i].weight;  // strong relation = short hop
            if (dist[cur.node] + cost < dist[out[i].to]) {
                dist[out[i].to] = dist[cur.node] + cost;
                prev[out[i].to] = cur.node;
                heap.push(HeapItem{out[i].to, dist[out[i].to]});
            }
        }
    }

    LearningPath path;
    if (dist[dst] >= kInf) return path;  // unreachable: empty path
    path.cost = dist[dst];
    Vec<std::string> reversed;
    for (uint32_t node = dst;; node = prev[node]) {
        reversed.push_back(topics_[node]);
        if (node == src) break;
    }
    for (size_t i = reversed.size(); i-- > 0;) path.topics.push_back(reversed[i]);
    return path;
}

}  // namespace madad
