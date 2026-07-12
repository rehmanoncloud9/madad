#include "weakness.hpp"

#include "../core/hash_table.hpp"
#include "../core/heap.hpp"
#include "../core/sort.hpp"

namespace madad {

namespace {

struct ScoreAccumulator {
    double total = 0.0;
    uint32_t samples = 0;
};

struct WeakerFirst {
    bool operator()(const TopicScore& a, const TopicScore& b) const {
        if (a.average != b.average) return a.average < b.average;
        return a.topic < b.topic;  // deterministic ties
    }
};

struct SoonerFirst {
    bool operator()(const Assessment& a, const Assessment& b) const {
        // ISO dates compare correctly as strings.
        if (a.date != b.date) return a.date < b.date;
        return a.assessment_id < b.assessment_id;
    }
};

}  // namespace

Vec<TopicScore> topic_scores(const Vec<ChunkRecord>& chunks,
                             const Vec<Assessment>& assessments) {
    // chunk_id → its topic tags (hash map keyed by contract chunk IDs).
    HashTable<const ChunkRecord*> by_id;
    for (size_t i = 0; i < chunks.size(); ++i)
        by_id.get_or_insert(chunks[i].chunk_id) = &chunks[i];

    HashTable<ScoreAccumulator> accumulator;
    for (size_t a = 0; a < assessments.size(); ++a) {
        const Assessment& assessment = assessments[a];
        if (!assessment.has_marks || assessment.marks_total <= 0) continue;
        double ratio = assessment.marks_obtained / assessment.marks_total;

        // Each topic touched by this assessment's questions gets the ratio
        // once (a topic asked five times in one quiz still counts once).
        HashTable<bool> seen;
        for (size_t q = 0; q < assessment.question_chunk_ids.size(); ++q) {
            const ChunkRecord* const* chunk =
                by_id.find(assessment.question_chunk_ids[q]);
            if (!chunk) continue;  // stale id after re-ingest; skip, not fatal
            for (size_t t = 0; t < (*chunk)->topic_tags.size(); ++t) {
                const std::string& topic = (*chunk)->topic_tags[t];
                if (seen.find(topic)) continue;
                seen.get_or_insert(topic) = true;
                ScoreAccumulator& acc = accumulator.get_or_insert(topic);
                acc.total += ratio;
                acc.samples += 1;
            }
        }
    }

    Vec<TopicScore> out;
    accumulator.for_each([&](const std::string& topic, const ScoreAccumulator& acc) {
        TopicScore score;
        score.topic = topic;
        score.average = acc.total / acc.samples;
        score.samples = acc.samples;
        out.push_back(score);
    });
    quick_sort(out.begin(), out.size(), WeakerFirst());
    return out;
}

Vec<TopicScore> weakest_topics(const Vec<TopicScore>& scores, size_t k) {
    BinaryHeap<TopicScore, WeakerFirst> weakest;  // min-heap: weakest on top
    for (size_t i = 0; i < scores.size(); ++i) weakest.push(scores[i]);
    Vec<TopicScore> out;
    while (!weakest.empty() && out.size() < k) out.push_back(weakest.pop());
    return out;
}

Vec<Assessment> upcoming_assessments(const Vec<Assessment>& assessments) {
    BinaryHeap<Assessment, SoonerFirst> queue;  // priority queue by date
    for (size_t i = 0; i < assessments.size(); ++i)
        if (!assessments[i].has_marks) queue.push(assessments[i]);
    Vec<Assessment> out;
    while (!queue.empty()) out.push_back(queue.pop());
    return out;
}

RevisionPack build_revision_pack(const Vec<ChunkRecord>& chunks,
                                 const Vec<Assessment>& assessments,
                                 const ConceptGraph& graph,
                                 const InvertedIndex& keyword,
                                 size_t weak_k, size_t per_topic) {
    RevisionPack pack;
    pack.upcoming = upcoming_assessments(assessments);
    pack.weak_topics = weakest_topics(topic_scores(chunks, assessments), weak_k);

    // Related topics: BFS depth 1 from each weak topic (revision context).
    HashTable<bool> in_pack;
    for (size_t i = 0; i < pack.weak_topics.size(); ++i)
        in_pack.get_or_insert(pack.weak_topics[i].topic) = true;
    for (size_t i = 0; i < pack.weak_topics.size(); ++i) {
        if (!graph.has_topic(pack.weak_topics[i].topic)) continue;
        Vec<BfsVisit> visits = graph.bfs(pack.weak_topics[i].topic, 1);
        for (size_t v = 0; v < visits.size(); ++v) {
            if (in_pack.find(visits[v].topic)) continue;
            in_pack.get_or_insert(visits[v].topic) = true;
            pack.related_topics.push_back(visits[v].topic);
        }
    }

    // Slides: existing keyword retrieval, topic name as the query, lectures
    // only. Questions: past quiz/past-paper chunks tagged with a weak topic.
    HashTable<bool> chunk_used;
    for (size_t i = 0; i < pack.weak_topics.size(); ++i) {
        const std::string& topic = pack.weak_topics[i].topic;
        Vec<ScoredDoc> hits = keyword.search(topic, per_topic * 4 + 8);
        size_t added = 0;
        for (size_t h = 0; h < hits.size() && added < per_topic; ++h) {
            const ChunkRecord& c = chunks[hits[h].chunk_index];
            if (c.doc_type != "lecture" && c.doc_type != "notes") continue;
            if (chunk_used.find(c.chunk_id)) continue;
            chunk_used.get_or_insert(c.chunk_id) = true;
            RevisionChunk rc;
            rc.chunk_index = hits[h].chunk_index;
            rc.topic = topic;
            pack.slides.push_back(rc);
            ++added;
        }

        size_t q_added = 0;
        for (size_t c = 0; c < chunks.size() && q_added < per_topic; ++c) {
            if (chunks[c].doc_type != "quiz" && chunks[c].doc_type != "past_paper")
                continue;
            bool tagged = false;
            for (size_t t = 0; t < chunks[c].topic_tags.size(); ++t)
                if (chunks[c].topic_tags[t] == topic) tagged = true;
            if (!tagged || chunk_used.find(chunks[c].chunk_id)) continue;
            chunk_used.get_or_insert(chunks[c].chunk_id) = true;
            RevisionChunk rc;
            rc.chunk_index = static_cast<uint32_t>(c);
            rc.topic = topic;
            pack.questions.push_back(rc);
            ++q_added;
        }
    }
    return pack;
}

}  // namespace madad
