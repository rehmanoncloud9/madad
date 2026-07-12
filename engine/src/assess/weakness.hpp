// Madad Engine — weakness tracking and revision packs (R14/R15, P1).
//
// Deliberately simple by design: per-topic AVERAGES of assessment score
// ratios in the from-scratch hash map, weakest-K through the from-scratch
// min-heap, upcoming assessments through the same binary heap as a priority
// queue over dates. The revision pack composes existing machinery only —
// weak topics + BFS expansion (concept graph) + keyword retrieval for slides
// + doc-type-filtered past questions. No new retrieval, no recommendations.
#pragma once

#include <string>

#include "../core/vec.hpp"
#include "../graph/concept_graph.hpp"
#include "../io/loaders.hpp"
#include "../retrieval/keyword.hpp"

namespace madad {

struct TopicScore {
    std::string topic;
    double average = 0.0;  // mean of marks_obtained/marks_total ratios
    uint32_t samples = 0;  // how many assessments touched this topic
};

// A topic's score list is fed by every marked assessment whose question
// chunks carry that topic tag; ratio = marks_obtained / marks_total.
Vec<TopicScore> topic_scores(const Vec<ChunkRecord>& chunks,
                             const Vec<Assessment>& assessments);

// K lowest averages, weakest first (from-scratch min-heap).
Vec<TopicScore> weakest_topics(const Vec<TopicScore>& scores, size_t k);

// Registered assessments without marks, soonest date first (priority queue).
Vec<Assessment> upcoming_assessments(const Vec<Assessment>& assessments);

struct RevisionChunk {
    uint32_t chunk_index = 0;
    std::string topic;  // which weak topic pulled this chunk in
};

struct RevisionPack {
    Vec<Assessment> upcoming;         // what this pack prepares for
    Vec<TopicScore> weak_topics;
    Vec<std::string> related_topics;  // BFS depth-1 expansion of weak topics
    Vec<RevisionChunk> slides;        // lecture material to revise
    Vec<RevisionChunk> questions;     // past quiz/past-paper questions
};

RevisionPack build_revision_pack(const Vec<ChunkRecord>& chunks,
                                 const Vec<Assessment>& assessments,
                                 const ConceptGraph& graph,
                                 const InvertedIndex& keyword,
                                 size_t weak_k = 3, size_t per_topic = 3);

}  // namespace madad
