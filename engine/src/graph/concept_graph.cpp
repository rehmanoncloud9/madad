#include "concept_graph.hpp"

#include "../core/heap.hpp"
#include "../core/json.hpp"
#include "../core/queue.hpp"
#include "../core/sort.hpp"
#include "../core/union_find.hpp"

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
    prereq_adjacency_.push_back(Vec<PrereqEdge>());
    prereq_reverse_dirty_ = true;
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

void ConceptGraph::add_prerequisite(uint32_t from, uint32_t to,
                                    double confidence, bool manual) {
    if (from == to || confidence <= 0.0) return;
    // Update in place if the directed pair exists; manual wins over inferred.
    for (size_t i = 0; i < prereq_adjacency_[from].size(); ++i) {
        if (prereq_adjacency_[from][i].to == to) {
            if (manual || !prereq_adjacency_[from][i].manual) {
                prereq_adjacency_[from][i].confidence = confidence;
                prereq_adjacency_[from][i].manual =
                    manual || prereq_adjacency_[from][i].manual;
            }
            return;
        }
    }
    PrereqEdge e;
    e.to = to;
    e.confidence = confidence;
    e.manual = manual;
    prereq_adjacency_[from].push_back(e);
    ++prereq_count_;
    prereq_reverse_dirty_ = true;
}

void ConceptGraph::build_from_chunks(const Vec<ChunkRecord>& chunks) {
    topics_.clear();
    topic_ids_.clear();
    adjacency_.clear();
    prereq_adjacency_.clear();
    edge_count_ = 0;
    prereq_count_ = 0;
    prereq_reverse_dirty_ = true;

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

    // Directed prerequisite edges (contract A.5 v2, additive).
    const JsonValue* prereqs = doc->get("prerequisites");
    if (prereqs && prereqs->type() == JsonValue::Array) {
        for (size_t i = 0; i < prereqs->items().size(); ++i) {
            const JsonValue* p = prereqs->items()[i];
            std::string from = p->getString("from"), to = p->getString("to");
            if (from.empty() || to.empty()) {
                delete doc;
                throw EngineError(path + ": prerequisite " + std::to_string(i) +
                                  " is missing 'from' or 'to'");
            }
            double confidence = p->getNumber("confidence", 1.0);
            bool manual = p->getString("provenance") == "manual";
            add_prerequisite(intern(from), intern(to), confidence, manual);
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

void ConceptGraph::ensure_prereq_reverse() const {
    if (!prereq_reverse_dirty_) return;
    prereq_reverse_.clear();
    prereq_reverse_.resize(prereq_adjacency_.size());
    for (size_t from = 0; from < prereq_adjacency_.size(); ++from)
        for (size_t i = 0; i < prereq_adjacency_[from].size(); ++i)
            prereq_reverse_[prereq_adjacency_[from][i].to].push_back(
                static_cast<uint32_t>(from));
    prereq_reverse_dirty_ = false;
}

Vec<std::string> ConceptGraph::prerequisites_of(const std::string& topic) const {
    require(topic);  // validate; reverse index holds edges pointing INTO it
    ensure_prereq_reverse();
    uint32_t target = *topic_ids_.find(topic);
    Vec<std::string> out;
    for (size_t i = 0; i < prereq_reverse_[target].size(); ++i)
        out.push_back(topics_[prereq_reverse_[target][i]]);
    return out;
}

TopoOrder ConceptGraph::topological_order() const {
    const size_t n = topics_.size();
    TopoOrder result;

    // Work on a mutable copy so cycle-breaking can drop edges (a "live" flag
    // per edge, rather than mutating structure).
    Vec<Vec<PrereqEdge>> adj = prereq_adjacency_;
    Vec<Vec<bool>> live;
    live.resize(n);
    for (size_t u = 0; u < n; ++u) {
        live[u].resize(adj[u].size());
        for (size_t i = 0; i < adj[u].size(); ++i) live[u][i] = true;
    }

    for (;;) {
        Vec<uint32_t> indeg;
        indeg.resize(n);
        for (size_t u = 0; u < n; ++u)
            for (size_t i = 0; i < adj[u].size(); ++i)
                if (live[u][i]) ++indeg[adj[u][i].to];

        Queue<uint32_t> ready;  // Kahn's frontier on the from-scratch queue
        for (uint32_t u = 0; u < n; ++u)
            if (indeg[u] == 0) ready.push(u);

        Vec<std::string> order;
        Vec<bool> emitted;
        emitted.resize(n);
        while (!ready.empty()) {
            uint32_t u = ready.pop();
            order.push_back(topics_[u]);
            emitted[u] = true;
            for (size_t i = 0; i < adj[u].size(); ++i)
                if (live[u][i] && --indeg[adj[u][i].to] == 0)
                    ready.push(adj[u][i].to);
        }

        if (order.size() == n) {  // acyclic: done
            result.order = order;
            return result;
        }

        // A cycle remains among the un-emitted nodes. Drop the lowest-
        // confidence live edge whose endpoints are both un-emitted (it lies in
        // the tangled region), then retry — each drop makes progress.
        result.had_cycle = true;
        size_t best_u = n, best_i = 0;
        double best_conf = 1e300;
        for (size_t u = 0; u < n; ++u) {
            if (emitted[u]) continue;
            for (size_t i = 0; i < adj[u].size(); ++i)
                if (live[u][i] && !emitted[adj[u][i].to] &&
                    adj[u][i].confidence < best_conf) {
                    best_conf = adj[u][i].confidence;
                    best_u = u;
                    best_i = i;
                }
        }
        if (best_u == n) {  // no droppable edge (shouldn't happen) — bail out
            result.order = order;
            return result;
        }
        live[best_u][best_i] = false;
        result.dropped.push_back(topics_[best_u] + " -> " +
                                 topics_[adj[best_u][best_i].to]);
    }
}

Vec<double> ConceptGraph::pagerank(double damping, int iterations) const {
    const size_t n = topics_.size();
    Vec<double> rank;
    if (n == 0) return rank;
    rank.resize(n);
    for (size_t i = 0; i < n; ++i) rank[i] = 1.0 / static_cast<double>(n);

    Vec<double> out_weight;
    out_weight.resize(n);
    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t k = 0; k < adjacency_[i].size(); ++k)
            sum += adjacency_[i][k].weight;
        out_weight[i] = sum;
    }

    for (int it = 0; it < iterations; ++it) {
        // Dangling (zero-degree) nodes have nowhere to send their mass;
        // redistribute it uniformly, the standard PageRank correction that
        // keeps the total rank at 1.0 instead of leaking away.
        double dangling_mass = 0.0;
        for (size_t i = 0; i < n; ++i)
            if (out_weight[i] <= 0.0) dangling_mass += rank[i];

        // Ping-pong between two buffers instead of allocating a fresh one
        // every iteration (50 allocations per call at the default budget).
        Vec<double>& next = pagerank_scratch_;
        next.resize(n);
        double base = (1.0 - damping) / static_cast<double>(n) +
                      damping * dangling_mass / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) next[i] = base;

        for (size_t j = 0; j < n; ++j) {
            if (out_weight[j] <= 0.0) continue;
            double share = damping * rank[j] / out_weight[j];
            for (size_t k = 0; k < adjacency_[j].size(); ++k)
                next[adjacency_[j][k].to] += share * adjacency_[j][k].weight;
        }
        rank.swap(next);
    }
    return rank;
}

Vec<MstEdge> ConceptGraph::mst_backbone() const {
    // Collect each undirected edge once (adjacency stores both directions).
    Vec<MstEdge> edges;
    for (uint32_t a = 0; a < topics_.size(); ++a)
        for (size_t i = 0; i < adjacency_[a].size(); ++i)
            if (a < adjacency_[a][i].to)
                edges.push_back(MstEdge{topics_[a],
                                        topics_[adjacency_[a][i].to],
                                        adjacency_[a][i].weight});

    // Maximum spanning tree: strongest relations first (Kruskal). Ties break
    // by endpoint names for deterministic output.
    quick_sort(edges.begin(), edges.size(),
               [](const MstEdge& x, const MstEdge& y) {
                   if (x.weight != y.weight) return x.weight > y.weight;
                   if (x.a != y.a) return x.a < y.a;
                   return x.b < y.b;
               });

    UnionFind uf(topics_.size());
    Vec<MstEdge> tree;
    for (size_t i = 0; i < edges.size(); ++i) {
        uint32_t a = *topic_ids_.find(edges[i].a);
        uint32_t b = *topic_ids_.find(edges[i].b);
        if (uf.unite(a, b)) tree.push_back(edges[i]);  // no cycle → keep
    }
    return tree;
}

}  // namespace madad
