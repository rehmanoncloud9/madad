// Madad Engine CLI â€” the primary graded interface (CS250).
//
// Two modes:
//   interactive (default): query loop with course/mode switching and history.
//   --json: reads ONE JSON request from stdin per contract Â§7
//           {mode, course, k, query_text, query_embedding?} and writes JSON
//           results to stdout. stdout carries only JSON; logs go to stderr
//           and the query log file.
//
// Keyword search is live (inverted index + BM25). Semantic/hybrid/graph
// dispatch lands with the KD-tree/LSH and concept-graph modules.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>

#include "../assess/weakness.hpp"
#include "../core/list.hpp"
#include "../core/sort.hpp"
#include "../graph/concept_graph.hpp"
#include "../io/course_cache.hpp"
#include "../io/loaders.hpp"
#include "../retrieval/hybrid.hpp"
#include "../retrieval/keyword.hpp"
#include "../retrieval/sample.hpp"
#include "../retrieval/rerank.hpp"
#include "../retrieval/tokenizer.hpp"
#include "../vector/hnsw.hpp"
#include "../vector/kdtree.hpp"
#include "../vector/lsh.hpp"
#include "../vocab/vocabulary.hpp"

using madad::ChunkRecord;
using madad::CourseEntry;
using madad::CourseIndex;
using madad::EngineError;
using madad::InvertedIndex;
using madad::JsonValue;
using madad::ScoredDoc;
using madad::Vec;

namespace {

const char* kEngineVersion = "0.5.0";

struct Options {
    std::string data_dir = "data";
    bool json_mode = false;
};

std::string registry_path(const Options& opt) {
    return opt.data_dir + "/registry.json";
}

// Success-metric requirement: every query logged with latency and mode.
// Logging failure must never break a query; it degrades to a stderr note.
void log_query(const Options& opt, const std::string& mode, const std::string& course,
               double latency_ms, size_t results, const std::string& query) {
    static bool warned = false;
    std::ofstream log((opt.data_dir + "/engine_query.log").c_str(), std::ios::app);
    if (!log) {
        if (!warned) {
            std::fprintf(stderr, "[engine] warning: cannot write query log in %s\n",
                         opt.data_dir.c_str());
            warned = true;
        }
        return;
    }
    char stamp[32];
    std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    log << stamp << "\t" << mode << "\t" << course << "\t" << latency_ms << "ms\t"
        << results << " results\t" << query << "\n";
}

struct LoadedCourse {
    CourseIndex index;
    InvertedIndex keyword;
    madad::NormalizedVectors vectors;
    madad::KdTree kdtree;
    madad::Lsh lsh;
    madad::Hnsw hnsw;
    madad::Vocabulary vocab;
    madad::ConceptGraph graph;
    Vec<madad::Assessment> quizzes;
    bool ready = false;
    bool from_cache = false;   // last load came from the serialized index
    bool has_manual_graph = false;
    std::string cache_note;    // why the cache was not used (empty if it was)

    void load(const Options& opt, const std::string& course,
              bool force_rebuild = false) {
        Vec<CourseEntry> entries = madad::load_registry(registry_path(opt));
        const CourseEntry* found = nullptr;
        for (size_t i = 0; i < entries.size(); ++i)
            if (entries[i].course_id == course) { found = &entries[i]; break; }
        if (!found) {
            std::string known;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i) known += ", ";
                known += entries[i].course_id;
            }
            throw EngineError("course '" + course + "' not in registry (known: " +
                              (known.empty() ? "none" : known) + ")");
        }

        index.course_id = course;
        index.embeddings = madad::load_embeddings(found->embeddings_path);
        vectors.build(index.embeddings.data, index.embeddings.count,
                      index.embeddings.dimension);

        uint32_t source = madad::source_checksum(found->chunks_path,
                                                 found->embeddings_path);
        size_t slash = found->chunks_path.find_last_of("/\\");
        std::string course_dir = slash == std::string::npos
                                     ? std::string()
                                     : found->chunks_path.substr(0, slash + 1);
        std::string cache_path = course_dir + "engine_index.bin";

        from_cache = false;
        cache_note.clear();
        if (force_rebuild) cache_note = "rebuild forced";
        if (!force_rebuild &&
            madad::load_course_cache(cache_path, source, vectors, index.chunks,
                                     keyword, kdtree, lsh, hnsw,
                                     cache_note)) {
            from_cache = true;
        } else {
            index.chunks = madad::load_chunks(found->chunks_path);
            if (index.embeddings.count != index.chunks.size())
                throw EngineError(
                    "course '" + course + "': embedding count does not match "
                    "chunk count â€” index is corrupt; re-ingest");
            keyword.build(index.chunks);
            kdtree.build(vectors);
            lsh.build(vectors);
            hnsw.build(vectors);
            madad::save_course_cache(cache_path, index.chunks, keyword, kdtree,
                                     lsh, hnsw, source);
        }
        vocab.build(keyword);
        // Rebuilt every load (cheap tag scan): co-occurrence from chunk tags
        // plus manual prerequisite edges when the course ships them.
        graph.build_from_chunks(index.chunks);
        has_manual_graph = graph.merge_graph_file(course_dir + "concept_graph.json");
        quizzes = madad::load_quizzes(course_dir + "quizzes.json");
        ready = true;
    }

    // Keep only chunks of `doc_type` ("" keeps everything), truncated to k.
    Vec<ScoredDoc> filter_doc_type(const Vec<ScoredDoc>& hits,
                                   const std::string& doc_type, size_t k) const {
        Vec<ScoredDoc> out;
        for (size_t i = 0; i < hits.size() && out.size() < k; ++i)
            if (doc_type.empty() ||
                index.chunks[hits[i].chunk_index].doc_type == doc_type)
                out.push_back(hits[i]);
        return out;
    }

    // "Did you mean": nearby vocabulary terms for query terms with no hits.
    Vec<madad::Suggestion> zero_result_suggestions(const std::string& query) const {
        Vec<std::string> terms;
        madad::tokenize(query, terms);
        Vec<madad::Suggestion> out;
        for (size_t t = 0; t < terms.size() && out.size() < 5; ++t) {
            if (vocab.contains(terms[t])) continue;
            Vec<madad::Suggestion> near = vocab.nearby(terms[t], 2);
            for (size_t i = 0; i < near.size() && out.size() < 5; ++i)
                out.push_back(near[i]);
        }
        return out;
    }

    // Semantic top-k, filtered for flagged chunks (post-filter keeps the
    // vector structures unaware of ranking policy). `lsh_probes` feeds the
    // multi-probe LSH budget; `hnsw_ef` the HNSW beam width (0 = defaults).
    Vec<ScoredDoc> semantic(const float* unit_query, size_t k, bool use_lsh,
                            bool use_hnsw, bool include_flagged,
                            uint32_t lsh_probes = 0,
                            uint32_t hnsw_ef = 0) const {
        size_t want = include_flagged ? k : k * 4 + 8;  // headroom for filtering
        Vec<ScoredDoc> raw =
            use_lsh
                ? lsh.search(unit_query, want, lsh_probes)
                : (use_hnsw ? hnsw.search(unit_query, want, hnsw_ef)
                            : kdtree.search(unit_query, want));
        Vec<ScoredDoc> out;
        for (size_t i = 0; i < raw.size() && out.size() < k; ++i)
            if (include_flagged || !index.chunks[raw[i].chunk_index].low_confidence)
                out.push_back(raw[i]);
        return out;
    }
};

struct QueryTimer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start).count();
    }
};

// --- JSON mode ------------------------------------------------------------

void emit_json_error(const std::string& code, const std::string& message) {
    std::cout << "{\"ok\":false,\"error\":{\"code\":\"" << madad::json_escape(code)
              << "\",\"message\":\"" << madad::json_escape(message) << "\"}}"
              << std::endl;
}

void append_result_json(std::string& out, const ChunkRecord& chunk,
                        double score, const std::string& snippet,
                        const madad::RerankFeatures* features = nullptr,
                        const Vec<madad::TermContribution>* bm25_terms = nullptr,
                        const Vec<madad::NeighborRef>* neighbors = nullptr) {
    char num[32];
    std::snprintf(num, sizeof(num), "%.4f", score);
    out += "{\"chunk_id\":\"" + madad::json_escape(chunk.chunk_id) + "\"";
    out += ",\"course\":\"" + madad::json_escape(chunk.course_id) + "\"";
    out += ",\"source_file\":\"" + madad::json_escape(chunk.source_file) + "\"";
    out += ",\"page_or_slide\":\"" + madad::json_escape(chunk.page_or_slide) + "\"";
    out += ",\"doc_type\":\"" + madad::json_escape(chunk.doc_type) + "\"";
    out += ",\"snippet\":\"" + madad::json_escape(snippet) + "\"";
    out += ",\"score\":";
    out += num;
    if (features) {
        // Contract A.4: explain_features exposes the per-feature values so
        // weight fitting can re-score candidates offline.
        char buf[224];
        std::snprintf(buf, sizeof(buf),
                      ",\"features\":{\"bm25\":%.4f,\"semantic\":%.4f,"
                      "\"topic_match\":%.4f,\"type_prior\":%.4f,"
                      "\"ocr_conf\":%.4f,\"weakness\":%.4f,"
                      "\"quality_prior\":%.4f}",
                      features->bm25, features->semantic, features->topic_match,
                      features->type_prior, features->ocr_conf,
                      features->weakness, features->quality_prior);
        out += buf;
    }
    if (bm25_terms && bm25_terms->size()) {
        // Contract A.4b explain_terms: per-term BM25 contribution breakdown.
        out += ",\"bm25_terms\":[";
        for (size_t i = 0; i < bm25_terms->size(); ++i) {
            if (i) out += ",";
            char c[32];
            std::snprintf(c, sizeof(c), "%.4f", (*bm25_terms)[i].score);
            out += "{\"term\":\"" + madad::json_escape((*bm25_terms)[i].term) +
                   "\",\"score\":";
            out += c;
            out += "}";
        }
        out += "]";
    }
    if (neighbors && neighbors->size()) {
        // Contract A.4b expand: same-file reading-order context.
        out += ",\"neighbors\":[";
        for (size_t i = 0; i < neighbors->size(); ++i) {
            if (i) out += ",";
            out += "{\"position\":" + std::to_string((*neighbors)[i].position);
            out += ",\"chunk_id\":\"" + madad::json_escape((*neighbors)[i].chunk_id) + "\"";
            out += ",\"page_or_slide\":\"" +
                   madad::json_escape((*neighbors)[i].page_or_slide) + "\"}";
        }
        out += "]";
    }
    out += "}";
}



inline bool isdigit_char(char c) {
    return c >= '0' && c <= '9';
}

// --- A.4d helpers -----------------------------------------------------------


// Reading-order page comparison: digits inside page labels compare
// numerically ("page 9" < "page 10"), everything else byte-wise.
int natural_cmp(const std::string& a, const std::string& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (isdigit_char(a[i]) && isdigit_char(b[j])) {
            unsigned long long va = 0, vb = 0;
            while (i < a.size() && isdigit_char(a[i])) { va = va * 10 + (a[i]-'0'); ++i; }
            while (j < b.size() && isdigit_char(b[j])) { vb = vb * 10 + (b[j]-'0'); ++j; }
            if (va != vb) return va < vb ? -1 : 1;
            continue;
        }
        if (a[i] != b[j]) return static_cast<unsigned char>(a[i]) <
                                 static_cast<unsigned char>(b[j]) ? -1 : 1;
        ++i; ++j;
    }
    if (a.size() - i != b.size() - j)
        return a.size() - i < b.size() - j ? -1 : 1;
    return 0;
}

// --- Batch course cache -----------------------------------------------------
//
// The JSON protocol is one process per request by default (the contract's
// subprocess model). For callers that issue many requests in one run
// (NDJSON batch mode below), reloading the whole course per request wastes
// the index-load budget: this cache pins the LoadedCourse per course for the
// process lifetime and also carries the per-query fusion scratch buffers.
class CourseCache {
public:
    explicit CourseCache(const Options& opt) : opt_(opt) {}
    ~CourseCache() { delete loaded_; }
    CourseCache(const CourseCache&) = delete;
    CourseCache& operator=(const CourseCache&) = delete;

    LoadedCourse& get(const std::string& course) {
        if (!loaded_ || course != course_) {
            delete loaded_;
            loaded_ = new LoadedCourse();
            loaded_->load(opt_, course);
            course_ = course;
        }
        return *loaded_;
    }

    madad::FusionScratch fusion_scratch;

private:
    Options opt_;
    LoadedCourse* loaded_ = nullptr;
    std::string course_;
};

bool handle_json_request(const std::string& input, const Options& opt,
                         CourseCache& cache) {
    std::string error;
    JsonValue* req = madad::json_parse(input, error);
    if (!req) {
        emit_json_error("bad_request", "request is not valid JSON: " + error);
        return false;
    }

    std::string mode = req->getString("mode");
    std::string course = req->getString("course");
    int k = static_cast<int>(req->getNumber("k", 5));
    std::string query_text = req->getString("query_text");

    // Optional fields (contract A.4).
    std::string ann = req->getString("ann", "kdtree");
    std::string graph_from = req->getString("from");
    std::string graph_to = req->getString("to");
    std::string graph_op = req->getString("op");  // order | mst | prereqs
    std::string doc_type = req->getString("doc_type");
    bool include_flagged = false;
    if (const JsonValue* f = req->get("include_flagged"))
        include_flagged = f->asBool();
    madad::FusionWeights weights;
    if (const JsonValue* f = req->get("fusion")) {
        weights.keyword = f->getNumber("keyword", weights.keyword);
        weights.semantic = f->getNumber("semantic", weights.semantic);
        // Additive v2 field: fusion.method selects the fusion algorithm.
        std::string method = f->getString("method", "weighted");
        if (method == "rrf") {
            weights.method = madad::FusionMethod::ReciprocalRank;
        } else if (method == "weighted") {
            weights.method = madad::FusionMethod::WeightedSum;
        } else {
            delete req;
            emit_json_error("bad_request",
                            "fusion.method must be 'weighted' or 'rrf', got '" +
                                method + "'");
            return false;
        }
        weights.rrf_k = f->getNumber("rrf_k", weights.rrf_k);
        if (weights.rrf_k <= 0.0) {
            delete req;
            emit_json_error("bad_request", "fusion.rrf_k must be positive");
            return false;
        }
    }
    // Additive v2 field: LSH multi-probe budget per table (Lv et al., VLDB
    // 2007). 0 keeps the Engine default; 1 reproduces classic single-probe.
    uint32_t ann_probes =
        static_cast<uint32_t>(req->getNumber("ann_probes", 0));
    if (ann_probes > 64) {
        delete req;
        emit_json_error("bad_request", "ann_probes must be at most 64");
        return false;
    }
    // A.4d: HNSW beam width (the paper's ef).
    uint32_t hnsw_ef = static_cast<uint32_t>(req->getNumber("hnsw_ef", 64));
    if (hnsw_ef < 1 || hnsw_ef > 512) {
        delete req;
        emit_json_error("bad_request", "hnsw_ef must be between 1 and 512");
        return false;
    }
    // A.4d: Maximal Marginal Relevance diversification strength.
    double diversify_lambda = req->getNumber("diversify", 0.0);
    if (diversify_lambda < 0.0 || diversify_lambda > 1.0) {
        delete req;
        emit_json_error("bad_request", "diversify must be between 0 and 1");
        return false;
    }
    // A.4d: result ordering.
    std::string sort_mode = req->getString("sort", "score");
    if (sort_mode != "score" && sort_mode != "source") {
        delete req;
        emit_json_error("bad_request",
                        "sort must be 'score' or 'source', got '" + sort_mode +
                            "'");
        return false;
    }

    // --- A.4b/A.4c additive search-refinement fields -------------------------
    int offset = static_cast<int>(req->getNumber("offset", 0));
    double min_score = req->getNumber("min_score", 0.0);
    uint32_t expand = static_cast<uint32_t>(req->getNumber("expand", 0));
    bool want_counts = false, want_explain_terms = false,
         want_highlight = false, fuzzy_autocomplete = false;
    if (const JsonValue* f = req->get("counts")) want_counts = f->asBool();
    if (const JsonValue* f = req->get("explain_terms"))
        want_explain_terms = f->asBool();
    if (const JsonValue* f = req->get("highlight")) want_highlight = f->asBool();
    if (const JsonValue* f = req->get("fuzzy"))
        fuzzy_autocomplete = f->asBool();
    std::string target_chunk_id = req->getString("chunk_id");
    std::string random_topic = req->getString("topic");
    double dup_threshold = req->getNumber("threshold", 0.98);
    uint64_t sample_seed = static_cast<uint64_t>(req->getNumber("seed", 42));

    Vec<std::string> phrases;
    if (const JsonValue* ph = req->get("phrases")) {
        if (ph->type() != JsonValue::Array) {
            delete req;
            emit_json_error("bad_request",
                            "phrases must be an array of strings");
            return false;
        }
        for (size_t i = 0; i < ph->items().size(); ++i) {
            if (ph->items()[i]->type() != JsonValue::String) {
                delete req;
                emit_json_error("bad_request",
                                "phrases must contain only strings");
                return false;
            }
            phrases.push_back(ph->items()[i]->asString());
        }
    }

    if (offset < 0) {
        delete req;
        emit_json_error("bad_request", "offset must be >= 0");
        return false;
    }
    if (min_score < 0.0) {
        delete req;
        emit_json_error("bad_request", "min_score must be >= 0");
        return false;
    }
    if (expand > 3) {
        delete req;
        emit_json_error("bad_request", "expand must be between 0 and 3");
        return false;
    }
    if (mode == "more" && target_chunk_id.empty()) {
        delete req;
        emit_json_error("bad_request", "mode 'more' requires 'chunk_id'");
        return false;
    }
    if (dup_threshold <= 0.0 || dup_threshold > 1.0) {
        delete req;
        emit_json_error("bad_request",
                        "threshold must be in (0, 1] â€” cosine similarity scale");
        return false;
    }
    // Optional rerank object (contract A.4, DESIGN_V2 F7); replaces fusion.
    bool use_rerank = false, explain_features = false;
    madad::RerankWeights rerank_weights;
    Vec<std::string> query_topics;
    Vec<std::string> quality_ids;
    Vec<double> quality_values;
    if (const JsonValue* r = req->get("rerank")) {
        use_rerank = true;
        if (const JsonValue* w = r->get("weights")) {
            rerank_weights.bm25 = w->getNumber("bm25", rerank_weights.bm25);
            rerank_weights.semantic =
                w->getNumber("semantic", rerank_weights.semantic);
            rerank_weights.topic_match =
                w->getNumber("topic_match", rerank_weights.topic_match);
            rerank_weights.type_prior =
                w->getNumber("type_prior", rerank_weights.type_prior);
            rerank_weights.ocr_conf =
                w->getNumber("ocr_conf", rerank_weights.ocr_conf);
            rerank_weights.weakness =
                w->getNumber("weakness", rerank_weights.weakness);
            rerank_weights.quality_prior =
                w->getNumber("quality_prior", rerank_weights.quality_prior);
        }
        // Personal feedback aggregate (contract A.4 quality_priors): a
        // chunk_id â†’ [0,1] object, parsed into parallel vectors.
        if (const JsonValue* qp = r->get("quality_priors")) {
            if (qp->type() != JsonValue::Object) {
                delete req;
                emit_json_error("bad_request",
                                "rerank.quality_priors must be an object");
                return false;
            }
            for (size_t i = 0; i < qp->members().size(); ++i) {
                quality_ids.push_back(qp->members()[i].key);
                quality_values.push_back(qp->members()[i].value->asNumber());
            }
        }
        if (const JsonValue* qt = r->get("query_topics")) {
            if (qt->type() != JsonValue::Array) {
                delete req;
                emit_json_error("bad_request",
                                "rerank.query_topics must be an array of strings");
                return false;
            }
            for (size_t i = 0; i < qt->items().size(); ++i) {
                if (qt->items()[i]->type() != JsonValue::String) {
                    delete req;
                    emit_json_error(
                        "bad_request",
                        "rerank.query_topics must contain only strings");
                    return false;
                }
                query_topics.push_back(qt->items()[i]->asString());
            }
        }
        if (const JsonValue* ef = r->get("explain_features"))
            explain_features = ef->asBool();
    }

    Vec<float> embedding;
    bool has_embedding = false;
    if (const JsonValue* e = req->get("query_embedding")) {
        if (e->type() != JsonValue::Array) {
            delete req;
            emit_json_error("bad_request", "query_embedding must be an array of numbers");
            return false;
        }
        embedding.reserve(e->items().size());
        for (size_t i = 0; i < e->items().size(); ++i) {
            if (e->items()[i]->type() != JsonValue::Number) {
                delete req;
                emit_json_error("bad_request",
                                "query_embedding must contain only numbers");
                return false;
            }
            embedding.push_back(static_cast<float>(e->items()[i]->asNumber()));
        }
        has_embedding = true;
    }
    delete req;

    if (mode != "keyword" && mode != "semantic" && mode != "hybrid" &&
        mode != "graph" && mode != "autocomplete" && mode != "weakness" &&
        mode != "revision" && mode != "more" && mode != "stats" &&
        mode != "duplicates" && mode != "random") {
        emit_json_error("bad_request",
                        "mode must be keyword|semantic|hybrid|graph|autocomplete|"
                        "weakness|revision|more|stats|duplicates|random, got '" +
                            mode + "'");
        return false;
    }
    if ((mode == "semantic" || mode == "hybrid") && !has_embedding) {
        // The Engine never embeds text (hard boundary); callers must send the vector.
        emit_json_error("bad_request",
                        "query_embedding is required for mode '" + mode + "'");
        return false;
    }
    if (course.empty()) {
        emit_json_error("bad_request", "course is required");
        return false;
    }
    if (k <= 0) {
        emit_json_error("bad_request", "k must be a positive integer");
        return false;
    }
    if (want_counts && course == "*") {
        // Document frequencies are per-corpus; a global count would mix
        // vocabularies. Fail loud rather than emit misleading numbers.
        emit_json_error("bad_request",
                        "counts is not supported with the global '*' scope");
        return false;
    }

    if (ann != "kdtree" && ann != "lsh" && ann != "hnsw") {
        emit_json_error("bad_request",
                        "ann must be 'kdtree', 'lsh' or 'hnsw', got '" + ann +
                            "'");
        return false;
    }
    if (use_rerank && mode != "hybrid") {
        emit_json_error("bad_request",
                        "rerank is only valid with mode 'hybrid', got '" +
                            mode + "'");
        return false;
    }
    if (!graph_op.empty() && graph_op != "order" && graph_op != "mst" &&
        graph_op != "prereqs" && graph_op != "importance" &&
        graph_op != "neighbors") {
        emit_json_error("bad_request",
                        "op must be order|mst|prereqs|importance|neighbors, "
                        "got '" + graph_op + "'");
        return false;
    }
    if ((graph_op == "prereqs" || graph_op == "neighbors") &&
        graph_from.empty()) {
        emit_json_error("bad_request", "op '" + graph_op + "' requires 'from'");
        return false;
    }

    // A.4b query syntax: strip negations before any tokenization happens.
    madad::ParsedQuery parsed_query = madad::parse_query_syntax(query_text);

    // A.4d: wildcards need a per-course vocabulary, so they are rejected
    // under the global scope rather than silently ignored there.
    if (course == "*" && parsed_query.text.find('*') != std::string::npos) {
        emit_json_error("bad_request",
                        "wildcard terms are not supported with the global "
                        "'*' scope");
        return false;
    }
    if (!sort_mode.empty() && sort_mode == "source" && course == "*") {
        emit_json_error("bad_request",
                        "sort 'source' applies within one course; use the "
                        "default score ordering for the '*' scope");
        return false;
    }

    try {
        LoadedCourse& loaded = cache.get(course);

        if (mode == "graph") {
            QueryTimer timer;
            std::string out = "{\"ok\":true,\"mode\":\"graph\"";
            try {
                if (graph_op == "order") {
                    // Topological study order over the prerequisite DAG (F5).
                    madad::TopoOrder topo = loaded.graph.topological_order();
                    out += ",\"had_cycle\":";
                    out += topo.had_cycle ? "true" : "false";
                    out += ",\"order\":[";
                    for (size_t i = 0; i < topo.order.size(); ++i) {
                        if (i) out += ",";
                        out += "\"" + madad::json_escape(topo.order[i]) + "\"";
                    }
                    out += "],\"dropped\":[";
                    for (size_t i = 0; i < topo.dropped.size(); ++i) {
                        if (i) out += ",";
                        out += "\"" + madad::json_escape(topo.dropped[i]) + "\"";
                    }
                    out += "]";
                } else if (graph_op == "mst") {
                    // Course-map backbone: maximum spanning tree (F5).
                    Vec<madad::MstEdge> mst = loaded.graph.mst_backbone();
                    out += ",\"backbone\":[";
                    for (size_t i = 0; i < mst.size(); ++i) {
                        if (i) out += ",";
                        char w[32];
                        std::snprintf(w, sizeof(w), "%.4f", mst[i].weight);
                        out += "{\"a\":\"" + madad::json_escape(mst[i].a) +
                               "\",\"b\":\"" + madad::json_escape(mst[i].b) +
                               "\",\"weight\":" + w + "}";
                    }
                    out += "]";
                } else if (graph_op == "prereqs") {
                    Vec<std::string> before =
                        loaded.graph.prerequisites_of(graph_from);
                    out += ",\"topic\":\"" + madad::json_escape(graph_from) +
                           "\",\"prerequisites\":[";
                    for (size_t i = 0; i < before.size(); ++i) {
                        if (i) out += ",";
                        out += "\"" + madad::json_escape(before[i]) + "\"";
                    }
                    out += "]";
                } else if (graph_op == "importance") {
                    // Weighted PageRank over the relatedness graph (F6).
                    Vec<double> rank = loaded.graph.pagerank();
                    const Vec<std::string>& topics = loaded.graph.topics();
                    Vec<uint32_t> order;
                    for (uint32_t i = 0; i < topics.size(); ++i)
                        order.push_back(i);
                    madad::quick_sort(order.begin(), order.size(),
                                      [&](uint32_t a, uint32_t b) {
                                          return rank[a] > rank[b];
                                      });
                    out += ",\"importance\":[";
                    for (size_t i = 0; i < order.size(); ++i) {
                        if (i) out += ",";
                        char score[32];
                        std::snprintf(score, sizeof(score), "%.6f",
                                     rank[order[i]]);
                        out += "{\"topic\":\"" +
                               madad::json_escape(topics[order[i]]) +
                               "\",\"score\":" + score + "}";
                    }
                    out += "]";
                } else if (graph_op == "neighbors") {
                    // Full weighted adjacency of one topic (F6 propagation
                    // needs edge weights, which plain BFS depth doesn't give).
                    const Vec<madad::GraphEdge>& out_edges =
                        loaded.graph.neighbors(graph_from);
                    out += ",\"topic\":\"" + madad::json_escape(graph_from) +
                           "\",\"neighbors\":[";
                    for (size_t i = 0; i < out_edges.size(); ++i) {
                        if (i) out += ",";
                        char w[32];
                        std::snprintf(w, sizeof(w), "%.4f",
                                     out_edges[i].weight);
                        out += "{\"topic\":\"" +
                               madad::json_escape(
                                   loaded.graph.topics()[out_edges[i].to]) +
                               "\",\"weight\":" + w + ",\"provenance\":\"" +
                               (out_edges[i].provenance ==
                                        madad::EdgeProvenance::Manual
                                    ? "manual"
                                    : "co-occurrence") +
                               "\"}";
                    }
                    out += "]";
                } else if (!graph_from.empty() && !graph_to.empty()) {
                    madad::LearningPath path =
                        loaded.graph.dijkstra(graph_from, graph_to);
                    char cost[32];
                    std::snprintf(cost, sizeof(cost), "%.4f", path.cost);
                    out += ",\"path\":[";
                    for (size_t i = 0; i < path.topics.size(); ++i) {
                        if (i) out += ",";
                        out += "\"" + madad::json_escape(path.topics[i]) + "\"";
                    }
                    out += "],\"cost\":";
                    out += path.topics.empty() ? "null" : cost;
                } else if (!graph_from.empty()) {
                    Vec<madad::BfsVisit> visits = loaded.graph.bfs(
                        graph_from, k > 0 ? static_cast<uint32_t>(k) : 2);
                    out += ",\"related\":[";
                    for (size_t i = 0; i < visits.size(); ++i) {
                        if (i) out += ",";
                        out += "{\"topic\":\"" + madad::json_escape(visits[i].topic) +
                               "\",\"depth\":" + std::to_string(visits[i].depth) + "}";
                    }
                    out += "]";
                } else {
                    out += ",\"topic_count\":" +
                           std::to_string(loaded.graph.topic_count()) +
                           ",\"edge_count\":" +
                           std::to_string(loaded.graph.edge_count()) + ",\"topics\":[";
                    const Vec<std::string>& topics = loaded.graph.topics();
                    for (size_t i = 0; i < topics.size(); ++i) {
                        if (i) out += ",";
                        out += "\"" + madad::json_escape(topics[i]) + "\"";
                    }
                    out += "]";
                }
            } catch (const EngineError& e) {
                emit_json_error("bad_request", e.what());
                return false;
            }
            out += "}";
            log_query(opt, mode, course, timer.elapsed_ms(), 0,
                      graph_from + (graph_to.empty() ? "" : " -> " + graph_to));
            std::cout << out << std::endl;
            return true;
        }
        if (mode == "weakness") {
            Vec<madad::TopicScore> scores =
                madad::topic_scores(loaded.index.chunks, loaded.quizzes);
            Vec<madad::TopicScore> weakest =
                madad::weakest_topics(scores, static_cast<size_t>(k));
            std::string out = "{\"ok\":true,\"mode\":\"weakness\",\"topics\":[";
            for (size_t i = 0; i < scores.size(); ++i) {
                if (i) out += ",";
                char avg[32];
                std::snprintf(avg, sizeof(avg), "%.3f", scores[i].average);
                out += "{\"topic\":\"" + madad::json_escape(scores[i].topic) +
                       "\",\"average\":" + avg + ",\"samples\":" +
                       std::to_string(scores[i].samples) + "}";
            }
            out += "],\"weakest\":[";
            for (size_t i = 0; i < weakest.size(); ++i) {
                if (i) out += ",";
                out += "\"" + madad::json_escape(weakest[i].topic) + "\"";
            }
            out += "]}";
            std::cout << out << std::endl;
            return true;
        }
        if (mode == "revision") {
            madad::RevisionPack pack = madad::build_revision_pack(
                loaded.index.chunks, loaded.quizzes, loaded.graph, loaded.keyword);
            std::string out = "{\"ok\":true,\"mode\":\"revision\",\"upcoming\":[";
            for (size_t i = 0; i < pack.upcoming.size(); ++i) {
                if (i) out += ",";
                const madad::Assessment& a = pack.upcoming[i];
                out += "{\"assessment_id\":\"" + madad::json_escape(a.assessment_id) +
                       "\",\"title\":\"" + madad::json_escape(a.title) +
                       "\",\"type\":\"" + madad::json_escape(a.type) +
                       "\",\"date\":\"" + madad::json_escape(a.date) + "\"}";
            }
            out += "],\"weak_topics\":[";
            for (size_t i = 0; i < pack.weak_topics.size(); ++i) {
                if (i) out += ",";
                char avg[32];
                std::snprintf(avg, sizeof(avg), "%.3f", pack.weak_topics[i].average);
                out += "{\"topic\":\"" + madad::json_escape(pack.weak_topics[i].topic) +
                       "\",\"average\":" + avg + "}";
            }
            out += "],\"related_topics\":[";
            for (size_t i = 0; i < pack.related_topics.size(); ++i) {
                if (i) out += ",";
                out += "\"" + madad::json_escape(pack.related_topics[i]) + "\"";
            }
            auto append_chunks = [&](const Vec<madad::RevisionChunk>& list) {
                for (size_t i = 0; i < list.size(); ++i) {
                    if (i) out += ",";
                    const ChunkRecord& c = loaded.index.chunks[list[i].chunk_index];
                    Vec<std::string> terms;
                    madad::tokenize(list[i].topic, terms);
                    out += "{\"topic\":\"" + madad::json_escape(list[i].topic) + "\",";
                    std::string entry;
                    append_result_json(entry, c, 0.0,
                                       madad::make_snippet(c.text, terms));
                    out += entry.substr(1);  // merge into the same object
                }
            };
            out += "],\"slides\":[";
            append_chunks(pack.slides);
            out += "],\"questions\":[";
            append_chunks(pack.questions);
            out += "]}";
            std::cout << out << std::endl;
            return true;
        }
        if (mode == "autocomplete") {
            QueryTimer timer;
            Vec<madad::Suggestion> sugg =
                loaded.vocab.autocomplete(query_text, static_cast<size_t>(k));
            // A.4b fuzzy: top up with 1-edit vocabulary neighbors when the
            // prefix alone comes back short (typo-tolerant completion).
            if (fuzzy_autocomplete) {
                Vec<madad::Suggestion> near = loaded.vocab.nearby(query_text, 1);
                for (size_t i = 0;
                     i < near.size() && sugg.size() < static_cast<size_t>(k); ++i) {
                    bool dup = false;
                    for (size_t s = 0; s < sugg.size(); ++s)
                        if (sugg[s].term == near[i].term) { dup = true; break; }
                    if (!dup) sugg.push_back(near[i]);
                }
            }
            double ms = timer.elapsed_ms();
            log_query(opt, mode, course, ms, sugg.size(), query_text);
            std::string out = "{\"ok\":true,\"mode\":\"autocomplete\",\"suggestions\":[";
            for (size_t i = 0; i < sugg.size(); ++i) {
                if (i) out += ",";
                out += "{\"term\":\"" + madad::json_escape(sugg[i].term) +
                       "\",\"count\":" + std::to_string(sugg[i].count) + "}";
            }
            out += "]}";
            std::cout << out << std::endl;
            return true;
        }
        if (mode == "stats") {
            // A.4c read-only introspection for dashboards and brain doctor.
            uint32_t flagged = 0;
            for (size_t i = 0; i < loaded.index.chunks.size(); ++i)
                if (loaded.index.chunks[i].low_confidence) ++flagged;
            std::string out = "{\"ok\":true,\"mode\":\"stats\"";
            out += ",\"chunks\":" + std::to_string(loaded.index.chunks.size());
            out += ",\"terms\":" +
                   std::to_string(loaded.keyword.vocabulary_size());
            char avg[32];
            std::snprintf(avg, sizeof(avg), "%.2f",
                          loaded.keyword.average_document_length());
            out += ",\"avg_doc_len\":";
            out += avg;
            out += ",\"flagged\":" + std::to_string(flagged);
            out += ",\"embedding_dim\":" +
                   std::to_string(loaded.index.embeddings.dimension);
            out += ",\"topics\":" +
                   std::to_string(loaded.graph.topic_count());
            out += ",\"edges\":" + std::to_string(loaded.graph.edge_count());
            out += ",\"prerequisites\":" +
                   std::to_string(loaded.graph.prerequisite_count());
            out += ",\"quizzes\":" + std::to_string(loaded.quizzes.size());
            out += ",\"from_cache\":";
            out += loaded.from_cache ? "true" : "false";
            out += "}";
            std::cout << out << std::endl;
            return true;
        }
        if (mode == "duplicates") {
            // A.4c near-duplicate detection: LSH collisions -> exact cosine.
            Vec<madad::DuplicatePair> pairs = madad::duplicate_pairs(
                loaded.lsh, loaded.vectors, dup_threshold,
                static_cast<size_t>(k));
            std::string out =
                "{\"ok\":true,\"mode\":\"duplicates\",\"pairs\":[";
            for (size_t i = 0; i < pairs.size(); ++i) {
                if (i) out += ",";
                char s[32];
                std::snprintf(s, sizeof(s), "%.4f", pairs[i].score);
                const ChunkRecord& a =
                    loaded.index.chunks[pairs[i].a];
                const ChunkRecord& b =
                    loaded.index.chunks[pairs[i].b];
                out += "{\"a\":\"" + madad::json_escape(a.chunk_id) + "\"";
                out += ",\"b\":\"" + madad::json_escape(b.chunk_id) + "\"";
                out += ",\"course\":\"" + madad::json_escape(a.course_id) + "\"";
                out += ",\"score\":";
                out += s;
                out += "}";
            }
            out += "]}";
            std::cout << out << std::endl;
            return true;
        }

        if (has_embedding &&
            embedding.size() != loaded.index.embeddings.dimension) {
            char msg[128];
            std::snprintf(msg, sizeof(msg),
                          "query_embedding has dimension %lu but the index has %u",
                          static_cast<unsigned long>(embedding.size()),
                          loaded.index.embeddings.dimension);
            emit_json_error("bad_request", msg);
            return false;
        }
        if (has_embedding)
            madad::normalize(embedding.begin(), static_cast<uint32_t>(embedding.size()));

        QueryTimer timer;
        // A.4b refinements run BEFORE the final cut so k counts survivors
        // only; pools are fetched with headroom to make that possible.
        const size_t k_want = static_cast<size_t>(k) + static_cast<size_t>(offset);
        const size_t pool = k_want * 4 + 8;
        Vec<std::string> qterms;         // positive terms: snippets + explain
        Vec<ScoredDoc> hits;
        Vec<LoadedCourse*> hit_courses;  // parallel: course backing each hit
        Vec<Vec<madad::RerankedDoc>> rerank_parts;
        Vec<LoadedCourse*> rerank_part_course;  // parallel to rerank_parts
        size_t total_hits = 0;                  // A.4d: post-filter count

        auto min_score_cut = [&](Vec<ScoredDoc>& h) {
            if (min_score <= 0.0) return;
            Vec<ScoredDoc> kept;
            kept.reserve(h.size());
            for (size_t i = 0; i < h.size(); ++i)
                if (h[i].score >= min_score) kept.push_back(h[i]);
            h.swap(kept);
        };

        // One course's ranked pool with refinements applied. `lc` must
        // outlive the returned hits (indexes reference its chunk table).
        auto per_course_hits = [&](LoadedCourse& lc,
                                   Vec<madad::RerankedDoc>& rr_out) {
            Vec<ScoredDoc> h;
            const bool lexical_mode = (mode == "keyword" || mode == "hybrid");
            std::string search_text = query_text;
            if (lexical_mode)
                search_text = lc.vocab.expand_wildcards(parsed_query.text);
            if (mode == "keyword") {
                h = lc.keyword.search(search_text, pool * 2, include_flagged);
                if (!parsed_query.negations.empty())
                    h = madad::apply_negations(h, lc.keyword,
                                               parsed_query.negations,
                                               h.size() + 1);
            } else if (mode == "semantic") {
                h = lc.semantic(embedding.begin(), pool, ann == "lsh",
                                ann == "hnsw", include_flagged, ann_probes,
                                hnsw_ef);
            } else {  // hybrid
                size_t deep_pool = pool * 2 + 8;
                Vec<ScoredDoc> kw =
                    lc.keyword.search(search_text, deep_pool, include_flagged);
                if (!parsed_query.negations.empty())
                    kw = madad::apply_negations(kw, lc.keyword,
                                                parsed_query.negations,
                                                kw.size() + 1);
                Vec<ScoredDoc> sem =
                    lc.semantic(embedding.begin(), deep_pool, ann == "lsh",
                                ann == "hnsw", include_flagged, ann_probes,
                                hnsw_ef);
                if (use_rerank) {
                    Vec<madad::TopicScore> tscores;
                    if (rerank_weights.weakness != 0.0)
                        tscores = madad::topic_scores(lc.index.chunks,
                                                      lc.quizzes);
                    rr_out = madad::rerank(kw, sem, lc.index.chunks, tscores,
                                           query_topics, rerank_weights,
                                           k_want, quality_ids, quality_values);
                    for (size_t i = 0; i < rr_out.size(); ++i)
                        h.push_back(ScoredDoc{rr_out[i].chunk_index,
                                              rr_out[i].score});
                } else if (weights.method ==
                           madad::FusionMethod::ReciprocalRank) {
                    h = madad::fuse_rrf(
                        kw, sem, weights, k_want,
                        static_cast<uint32_t>(lc.index.chunks.size()),
                        &cache.fusion_scratch);
                } else {
                    h = madad::fuse(
                        kw, sem, weights, k_want,
                        static_cast<uint32_t>(lc.index.chunks.size()),
                        &cache.fusion_scratch);
                }
            }
            // A.4d MMR: diversify the fused/reranked pool before hard
            // filters so diversity shapes candidates and filters enforce
            // the caller's constraints on top.
            if (diversify_lambda > 0.0 && mode != "keyword")
                h = madad::mmr_diversify(h, lc.vectors, diversify_lambda,
                                         k_want * 2 + 8);
            if (!phrases.empty())
                h = madad::apply_phrases(h, lc.index.chunks, phrases);
            min_score_cut(h);
            if (sort_mode == "source") {
                // Reading order: source file, then natural page order.
                const Vec<ChunkRecord>& chunks = lc.index.chunks;
                quick_sort(h.begin(), h.size(),
                           [&](const ScoredDoc& x, const ScoredDoc& y) {
                               int c = chunks[x.chunk_index].source_file.compare(
                                   chunks[y.chunk_index].source_file);
                               if (c != 0) return c < 0;
                               return natural_cmp(
                                          chunks[x.chunk_index].page_or_slide,
                                          chunks[y.chunk_index].page_or_slide) <
                                      0;
                           });
            }
            h = lc.filter_doc_type(h, doc_type, h.size());
            return h;
        };

        auto page_slice = [&](Vec<ScoredDoc>& h) {
            Vec<ScoredDoc> page;
            for (size_t i = static_cast<size_t>(offset);
                 i < h.size() && page.size() < static_cast<size_t>(k); ++i)
                page.push_back(h[i]);
            h.swap(page);
        };

        if (mode == "more") {
            int64_t idx = madad::chunk_index_of(loaded.index.chunks,
                                                target_chunk_id);
            if (idx < 0) {
                emit_json_error("bad_request",
                                "chunk_id '" + target_chunk_id +
                                    "' not found in course '" + course + "'");
                return false;
            }
            // Seed the vector search with the chunk's OWN embedding.
            const float* self_row =
                loaded.vectors.row(static_cast<uint32_t>(idx));
            Vec<ScoredDoc> raw = loaded.semantic(
                self_row, k_want + 1, ann == "lsh", ann == "hnsw",
                include_flagged, ann_probes, hnsw_ef);
            for (size_t i = 0;
                 i < raw.size() && hits.size() < k_want; ++i) {
                if (raw[i].chunk_index == static_cast<uint32_t>(idx))
                    continue;  // the seed itself never comes back
                hits.push_back(raw[i]);
                hit_courses.push_back(&loaded);
            }
        } else if (mode == "random") {
            // Deterministic practice sampler (A.4c): seeded partial
            // Fisher-Yates over chunks matching the topic/doc-type filters.
            Vec<uint32_t> candidates;
            for (size_t i = 0; i < loaded.index.chunks.size(); ++i) {
                const ChunkRecord& c = loaded.index.chunks[i];
                if (!doc_type.empty() && c.doc_type != doc_type) continue;
                if (!random_topic.empty()) {
                    bool tagged = false;
                    for (size_t t = 0; t < c.topic_tags.size(); ++t)
                        if (c.topic_tags[t] == random_topic) {
                            tagged = true;
                            break;
                        }
                    if (!tagged) continue;
                }
                candidates.push_back(static_cast<uint32_t>(i));
            }
            Vec<uint32_t> picked =
                madad::pick_k(candidates, static_cast<size_t>(k), sample_seed);
            for (size_t i = 0; i < picked.size(); ++i) {
                hits.push_back(ScoredDoc{picked[i], 1.0});
                hit_courses.push_back(&loaded);
            }
        } else if (course == "*") {
            // Global scope (A.4b): every registered course, merged by score.
            Vec<madad::CourseEntry> entries =
                madad::load_registry(registry_path(opt));
            struct Part {
                LoadedCourse* lc;
                Vec<ScoredDoc> hits;
            };
            Vec<Part> parts;
            for (size_t e = 0; e < entries.size(); ++e) {
                LoadedCourse& lc = cache.get(entries[e].course_id);
                if (has_embedding &&
                    embedding.size() != lc.index.embeddings.dimension) {
                    // Fail loud: mixing embedding spaces would silently
                    // corrupt a merged ranking.
                    throw EngineError(
                        "global scope: course '" + entries[e].course_id +
                        "' has embedding dimension " +
                        std::to_string(lc.index.embeddings.dimension) +
                        " but the query has " +
                        std::to_string(embedding.size()));
                }
                Vec<madad::RerankedDoc> rr;
                Vec<ScoredDoc> h = per_course_hits(lc, rr);
                rerank_parts.push_back(rr);
                rerank_part_course.push_back(&lc);
                parts.push_back(Part{&lc, std::move(h)});
            }
            struct Merged {
                double score;
                uint32_t part;
                ScoredDoc doc;
            };
            Vec<Merged> merged;
            for (uint32_t p = 0; p < parts.size(); ++p)
                for (size_t i = 0; i < parts[p].hits.size(); ++i)
                    merged.push_back(
                        Merged{parts[p].hits[i].score, p, parts[p].hits[i]});
            madad::quick_sort(merged.begin(), merged.size(),
                              [](const Merged& x, const Merged& y) {
                                  return x.score > y.score;
                              });
            for (size_t i = static_cast<size_t>(offset);
                 i < merged.size() && hits.size() < k_want; ++i) {
                hits.push_back(merged[i].doc);
                hit_courses.push_back(parts[merged[i].part].lc);
            }
            total_hits = merged.size();
        } else {
            Vec<madad::RerankedDoc> rr;
            hits = per_course_hits(loaded, rr);
            rerank_parts.push_back(rr);
            rerank_part_course.push_back(&loaded);
            total_hits = hits.size();  // A.4d: post-filter candidate count
            page_slice(hits);
            for (size_t i = 0; i < hits.size(); ++i)
                hit_courses.push_back(&loaded);
        }

        double ms = timer.elapsed_ms();
        log_query(opt, mode, course, ms, hits.size(), query_text);

        madad::tokenize(parsed_query.text, qterms);

        char latency[32];
        std::snprintf(latency, sizeof(latency), "%.2f", ms);
        std::string out = "{\"ok\":true,\"engine_version\":\"";
        out += kEngineVersion;
        out += "\",\"mode\":\"" + madad::json_escape(mode) + "\"";
        out += ",\"course\":\"" + madad::json_escape(course) + "\"";
        out += ",\"latency_ms\":";
        out += latency;
        out += ",\"total_hits\":";
        out += std::to_string(total_hits);

        if (want_counts && (mode == "keyword")) {
            // A.4b counts: corpus document frequency per positive term.
            out += ",\"term_counts\":[";
            for (size_t i = 0; i < qterms.size(); ++i) {
                if (i) out += ",";
                out += "{\"term\":\"" + madad::json_escape(qterms[i]) +
                       "\",\"df\":" +
                       std::to_string(
                           loaded.keyword.document_frequency(qterms[i])) +
                       "}";
            }
            out += "]";
        }

        out += ",\"results\":[";
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i) out += ",";
            LoadedCourse* src = hit_courses[i];
            const ChunkRecord& chunk =
                src->index.chunks[hits[i].chunk_index];
            const madad::RerankFeatures* features = nullptr;
            if (use_rerank && explain_features)
                for (size_t p = 0; p < rerank_parts.size() && !features; ++p) {
                    if (rerank_part_course[p] != hit_courses[i]) continue;
                    for (size_t r = 0; r < rerank_parts[p].size(); ++r)
                        if (rerank_parts[p][r].chunk_index ==
                            hits[i].chunk_index) {
                            features = &rerank_parts[p][r].features;
                            break;
                        }
                }
            Vec<madad::TermContribution> contributions;
            if (want_explain_terms &&
                (mode == "keyword" || mode == "hybrid"))
                contributions = src->keyword.explain_doc(
                    hits[i].chunk_index, qterms);
            Vec<madad::NeighborRef> neighbors;
            if (expand > 0)
                neighbors = madad::chunk_neighbors(src->index.chunks,
                                                   hits[i].chunk_index,
                                                   expand);
            std::string snippet =
                want_highlight
                    ? madad::make_snippet_highlighted(chunk.text, qterms)
                    : madad::make_snippet(chunk.text, qterms);
            append_result_json(out, chunk, hits[i].score, snippet, features,
                               contributions.size() ? &contributions : nullptr,
                               neighbors.size() ? &neighbors : nullptr);
        }
        out += "]";
        if (hits.empty() && mode != "semantic" && mode != "random" &&
            course != "*") {
            // Dead ends still move the user forward (user story 17).
            Vec<madad::Suggestion> sugg = loaded.zero_result_suggestions(query_text);
            out += ",\"suggestions\":[";
            for (size_t i = 0; i < sugg.size(); ++i) {
                if (i) out += ",";
                out += "\"" + madad::json_escape(sugg[i].term) + "\"";
            }
            out += "]";
        }
        out += "}";
        std::cout << out << std::endl;
        return true;
    } catch (const EngineError& e) {
        emit_json_error("load_failed", e.what());
        return false;
    } catch (const std::exception& e) {
        emit_json_error("internal_error", e.what());
        return false;
    } catch (...) {
        emit_json_error("unknown_error", "unhandled non-standard exception");
        return false;
    }
}

// --- JSON mode entry --------------------------------------------------------
//
// Two input shapes, fully backward compatible:
//
//   1. Single request (the contract's subprocess model): one JSON object on
//      stdin â€” pretty-printing and embedded newlines are fine. Parsed whole,
//      answered once, process exits.
//
//   2. NDJSON batch (additive, v2): when the FIRST line already parses as a
//      complete JSON object, every non-empty line is treated as one request
//      and answered with exactly one response line each. Courses stay cached
//      across requests, so an N-question evaluation run pays the index load
//      once instead of N times.
int run_json_mode(const Options& opt) {
    std::string all, line;
    bool batch = false, has_input = false, any_failure = false;
    CourseCache* cache = nullptr;
    auto serve = [&](const std::string& request) {
        if (!batch) return;
        if (request.find_first_not_of(" \t\r\n") == std::string::npos) return;
        try {
            if (!handle_json_request(request, opt, *cache)) any_failure = true;
        } catch (const EngineError& e) {
            emit_json_error("load_failed", e.what());
            any_failure = true;
        } catch (const std::exception& e) {
            emit_json_error("internal_error", e.what());
            any_failure = true;
        } catch (...) {
            emit_json_error("unknown_error", "unhandled non-standard exception");
            any_failure = true;
        }
        std::cout.flush();
    };
    while (std::getline(std::cin, line)) {
        has_input = true;
        if (!batch) {
            // Probe batch mode: does line 1 already parse as one request?
            std::string probe_error;
            JsonValue* probe = madad::json_parse(line, probe_error);
            if (probe) {
                delete probe;
                batch = true;
                cache = new CourseCache(opt);
            }
        }
        if (batch) serve(line);
        else {
            all += line;
            all += '\n';
        }
    }
    if (!batch && has_input) {  // legacy path: whole stdin is one request
        std::string error;
        JsonValue* req = madad::json_parse(all, error);
        if (!req) {
            emit_json_error("bad_request",
                            "request is not valid JSON: " + error);
            return 1;
        }
        delete req;
        CourseCache legacy_cache(opt);
        try {
            return handle_json_request(all, opt, legacy_cache) ? 0 : 1;
        } catch (const EngineError& e) {
            emit_json_error("load_failed", e.what());
            return 1;
        } catch (const std::exception& e) {
            emit_json_error("internal_error", e.what());
            return 1;
        } catch (...) {
            emit_json_error("unknown_error", "unhandled non-standard exception");
            return 1;
        }
    }
    delete cache;
    return any_failure ? 1 : 0;
}

// --- Interactive mode -------------------------------------------------------

void print_help() {
    std::cout <<
        "commands:\n"
        "  courses            list registered courses\n"
        "  use <course>       load a course (serialized index when fresh)\n"
        "  reindex            force-rebuild the current course's index\n"
        "  mode <m>           keyword | semantic | hybrid | graph\n"
        "  k <n>              number of results\n"
        "  suggest <prefix>   autocomplete a 3+ character prefix\n"
        "  quizzes            list recorded assessments with marks\n"
        "  weakness           per-topic averages and weakest topics\n"
        "  upcoming           registered assessments, soonest first\n"
        "  revision           revision pack for the weakest topics\n"
        "  filter <type|off>  restrict results to one doc type\n"
        "  ingest <folder> <course>  run Brain ingestion, then load the course\n"
        "  topics             list the course's concept-graph topics\n"
        "  graph [topic]      graph summary, or a topic's neighbors\n"
        "  path <from> <to>   Dijkstra learning path between two topics\n"
        "  order              topological study order (prerequisite DAG)\n"
        "  mst                course-map backbone (maximum spanning tree)\n"
        "  prereqs <topic>    directed prerequisites of a topic\n"
        "  importance         topic importance (weighted PageRank)\n"
        "  neighbors <topic>  full weighted adjacency of a topic\n"
        "  history            recent queries (newest last)\n"
        "  <query text>       run a query in the current mode\n"
        "  help               this text\n"
        "  quit               exit\n";
}

int run_interactive(const Options& opt) {
    std::cout << "Madad Engine " << kEngineVersion
              << " â€” offline semantic study search (interactive; 'help' for commands)\n";

    LoadedCourse loaded;
    std::string course_id;
    std::string mode = "keyword";
    std::string doc_filter;  // empty = all doc types
    int k = 5;
    madad::DoublyList<std::string> history;  // doubly linked: browse both ways
    const size_t kHistoryCap = 50;

    std::string line;
    std::cout << "> " << std::flush;
    while (std::getline(std::cin, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        size_t b = line.find_last_not_of(" \t\r\n");
        line = (a == std::string::npos) ? "" : line.substr(a, b - a + 1);

        if (line.empty()) {
            std::cout << "> " << std::flush;
            continue;
        }
        if (line == "quit" || line == "exit") break;
        if (line == "help") {
            print_help();
        } else if (line == "courses") {
            try {
                Vec<CourseEntry> entries = madad::load_registry(registry_path(opt));
                if (entries.empty())
                    std::cout << "no courses registered â€” ingest one with the Brain first\n";
                for (size_t i = 0; i < entries.size(); ++i)
                    std::cout << "  " << entries[i].course_id << " (semester "
                              << entries[i].semester << ", " << entries[i].chunk_count
                              << " chunks)\n";
            } catch (const EngineError& e) {
                std::cout << "error: " << e.what() << "\n";
            }
        } else if (line.compare(0, 4, "use ") == 0 || line == "reindex") {
            bool force = line == "reindex";
            std::string course = force ? course_id : line.substr(4);
            if (force && course.empty()) {
                std::cout << "no course loaded â€” 'use <course>' first\n";
                std::cout << "> " << std::flush;
                continue;
            }
            try {
                QueryTimer timer;
                loaded.load(opt, course, force);
                course_id = course;
                std::cout << (loaded.from_cache
                                  ? "loaded serialized index for "
                                  : "built index for ")
                          << course_id << ": " << loaded.index.chunks.size()
                          << " chunks, " << loaded.keyword.vocabulary_size()
                          << " terms, dim " << loaded.index.embeddings.dimension
                          << " (" << static_cast<int>(timer.elapsed_ms()) << " ms)\n";
                if (!loaded.from_cache)
                    std::cout << "note: " << loaded.cache_note
                              << " â€” serialized for next time\n";
                size_t flagged = 0;
                for (size_t i = 0; i < loaded.index.chunks.size(); ++i)
                    if (loaded.index.chunks[i].low_confidence) ++flagged;
                if (flagged)
                    std::cout << "note: " << flagged << " low-confidence OCR chunk(s) "
                              << "excluded from ranking by default\n";
            } catch (const EngineError& e) {
                std::cout << "error: " << e.what() << "\n";
            }
        } else if (line.compare(0, 5, "mode ") == 0) {
            std::string m = line.substr(5);
            if (m == "keyword" || m == "semantic" || m == "hybrid" || m == "graph") {
                mode = m;
                std::cout << "mode: " << mode << "\n";
            } else {
                std::cout << "unknown mode '" << m << "' (keyword|semantic|hybrid|graph)\n";
            }
        } else if (line.compare(0, 2, "k ") == 0) {
            int n = std::atoi(line.c_str() + 2);
            if (n > 0) { k = n; std::cout << "k: " << k << "\n"; }
            else std::cout << "k must be a positive integer\n";
        } else if (line.compare(0, 8, "suggest ") == 0) {
            if (!loaded.ready) {
                std::cout << "no course loaded â€” 'use <course>' first\n";
            } else {
                std::string prefix = line.substr(8);
                Vec<madad::Suggestion> sugg = loaded.vocab.autocomplete(prefix, 5);
                if (prefix.size() < madad::Trie::kMinPrefix)
                    std::cout << "prefix must be at least 3 characters\n";
                else if (sugg.empty())
                    std::cout << "no completions for '" << prefix << "'\n";
                for (size_t i = 0; i < sugg.size(); ++i)
                    std::cout << "  " << sugg[i].term << " (" << sugg[i].count << ")\n";
            }
        } else if (line == "quizzes") {
            if (!loaded.ready) {
                std::cout << "no course loaded â€” 'use <course>' first\n";
            } else if (loaded.quizzes.empty()) {
                std::cout << "no assessments recorded â€” add marks with "
                          << "`python -m brain add-quiz`\n";
            } else {
                for (size_t i = 0; i < loaded.quizzes.size(); ++i) {
                    const madad::Assessment& a = loaded.quizzes[i];
                    std::cout << "  " << a.date << "  " << a.type << "  "
                              << a.marks_obtained << "/" << a.marks_total << "  "
                              << a.source_file << " ("
                              << a.question_chunk_ids.size() << " questions)\n";
                }
            }
        } else if (line == "weakness" || line == "upcoming" || line == "revision") {
            if (!loaded.ready) {
                std::cout << "no course loaded â€” 'use <course>' first\n";
            } else if (line == "weakness") {
                Vec<madad::TopicScore> scores =
                    madad::topic_scores(loaded.index.chunks, loaded.quizzes);
                if (scores.empty())
                    std::cout << "no scored topics yet â€” record marks with "
                              << "`python -m brain add-quiz` (questions must be "
                              << "topic-tagged)\n";
                for (size_t i = 0; i < scores.size(); ++i)
                    std::printf("  %-24s %.0f%%  (%u assessment%s)\n",
                                scores[i].topic.c_str(), scores[i].average * 100,
                                scores[i].samples,
                                scores[i].samples == 1 ? "" : "s");
            } else if (line == "upcoming") {
                Vec<madad::Assessment> next =
                    madad::upcoming_assessments(loaded.quizzes);
                if (next.empty())
                    std::cout << "nothing registered â€” "
                              << "`python -m brain register-assessment`\n";
                for (size_t i = 0; i < next.size(); ++i)
                    std::cout << "  " << next[i].date << "  " << next[i].type
                              << "  " << (next[i].title.empty()
                                              ? next[i].assessment_id
                                              : next[i].title) << "\n";
            } else {
                madad::RevisionPack pack = madad::build_revision_pack(
                    loaded.index.chunks, loaded.quizzes, loaded.graph,
                    loaded.keyword);
                if (pack.weak_topics.empty()) {
                    std::cout << "no weak topics yet â€” revision packs need "
                              << "marked assessments with tagged questions\n";
                } else {
                    if (!pack.upcoming.empty())
                        std::cout << "preparing for: " << pack.upcoming[0].date
                                  << " " << (pack.upcoming[0].title.empty()
                                                 ? pack.upcoming[0].type
                                                 : pack.upcoming[0].title) << "\n";
                    std::cout << "weakest topics:\n";
                    for (size_t i = 0; i < pack.weak_topics.size(); ++i)
                        std::printf("  %-24s %.0f%%\n",
                                    pack.weak_topics[i].topic.c_str(),
                                    pack.weak_topics[i].average * 100);
                    if (!pack.related_topics.empty()) {
                        std::cout << "related topics:";
                        for (size_t i = 0; i < pack.related_topics.size(); ++i)
                            std::cout << (i ? ", " : " ") << pack.related_topics[i];
                        std::cout << "\n";
                    }
                    std::cout << "revise these:\n";
                    for (size_t i = 0; i < pack.slides.size(); ++i) {
                        const ChunkRecord& c =
                            loaded.index.chunks[pack.slides[i].chunk_index];
                        std::cout << "  [" << pack.slides[i].topic << "] "
                                  << c.source_file << " (" << c.page_or_slide
                                  << ")\n";
                    }
                    std::cout << "past questions to retry:\n";
                    if (pack.questions.empty()) std::cout << "  (none tagged yet)\n";
                    for (size_t i = 0; i < pack.questions.size(); ++i) {
                        const ChunkRecord& c =
                            loaded.index.chunks[pack.questions[i].chunk_index];
                        std::cout << "  [" << pack.questions[i].topic << "] "
                                  << c.source_file << " (" << c.page_or_slide
                                  << ")\n";
                    }
                }
            }
        } else if (line.compare(0, 7, "filter ") == 0) {
            std::string t = line.substr(7);
            if (t == "off" || t == "all") {
                doc_filter.clear();
                std::cout << "filter: off\n";
            } else if (t == "lecture" || t == "quiz" || t == "notes" ||
                       t == "past_paper" || t == "handout_image") {
                doc_filter = t;
                std::cout << "filter: " << doc_filter << "\n";
            } else {
                std::cout << "unknown doc type '" << t
                          << "' (lecture|quiz|notes|past_paper|handout_image|off)\n";
            }
        } else if (line.compare(0, 7, "ingest ") == 0) {
            // Ingest trigger (R13): the Engine never parses â€” it shells out to
            // the Brain, the only component allowed to.
            std::string rest = line.substr(7);
            size_t space = rest.rfind(' ');
            if (space == std::string::npos) {
                std::cout << "usage: ingest <folder> <course>\n";
            } else {
                std::string folder = rest.substr(0, space);
                std::string course = rest.substr(space + 1);
                std::string cmd = "python -m brain ingest \"" + folder +
                                  "\" --course \"" + course + "\" --data-dir \"" +
                                  opt.data_dir + "\"";
                std::cout << "running: " << cmd << "\n";
                int rc = std::system(cmd.c_str());
                if (rc != 0) {
                    std::cout << "ingestion failed (exit " << rc
                              << ") â€” is the Brain installed? (pip install -r "
                              << "requirements.txt)\n";
                } else {
                    try {
                        loaded.load(opt, course, /*force_rebuild=*/true);
                        course_id = course;
                        std::cout << "loaded " << course << ": "
                                  << loaded.index.chunks.size() << " chunks\n";
                    } catch (const EngineError& e) {
                        std::cout << "error: " << e.what() << "\n";
                    }
                }
            }
        } else if (line == "topics" || line == "graph" ||
                   line.compare(0, 6, "graph ") == 0 ||
                   line.compare(0, 5, "path ") == 0 ||
                   line == "order" || line == "mst" || line == "importance" ||
                   line.compare(0, 8, "prereqs ") == 0 ||
                   line.compare(0, 10, "neighbors ") == 0) {
            if (!loaded.ready) {
                std::cout << "no course loaded â€” 'use <course>' first\n";
            } else if (loaded.graph.topic_count() == 0) {
                std::cout << "no topics yet â€” tags arrive with the Brain's "
                          << "classifier, or add concept_graph.json manually\n";
            } else if (line == "order") {
                // F5 topological study order over the prerequisite DAG.
                madad::TopoOrder topo = loaded.graph.topological_order();
                if (loaded.graph.prerequisite_count() == 0) {
                    std::cout << "no prerequisite edges â€” add a "
                              << "'prerequisites' array to concept_graph.json\n";
                } else {
                    std::cout << "study order:";
                    for (size_t i = 0; i < topo.order.size(); ++i)
                        std::cout << (i ? " -> " : " ") << topo.order[i];
                    std::cout << "\n";
                    for (size_t i = 0; i < topo.dropped.size(); ++i)
                        std::cout << "  broke cycle: dropped " << topo.dropped[i]
                                  << "\n";
                }
            } else if (line == "mst") {
                // F5 course-map backbone: maximum spanning tree.
                Vec<madad::MstEdge> mst = loaded.graph.mst_backbone();
                if (mst.empty()) std::cout << "no edges to span\n";
                for (size_t i = 0; i < mst.size(); ++i)
                    std::cout << "  " << mst[i].a << " -- " << mst[i].b
                              << " (" << mst[i].weight << ")\n";
            } else if (line.compare(0, 8, "prereqs ") == 0) {
                std::string topic = line.substr(8);
                try {
                    Vec<std::string> before = loaded.graph.prerequisites_of(topic);
                    if (before.empty())
                        std::cout << topic << " has no prerequisites\n";
                    for (size_t i = 0; i < before.size(); ++i)
                        std::cout << "  learn first: " << before[i] << "\n";
                } catch (const EngineError& e) {
                    std::cout << "error: " << e.what() << "\n";
                }
            } else if (line == "importance") {
                // F6 topic importance: weighted PageRank.
                Vec<double> rank = loaded.graph.pagerank();
                const Vec<std::string>& topics = loaded.graph.topics();
                Vec<uint32_t> order;
                for (uint32_t i = 0; i < topics.size(); ++i) order.push_back(i);
                madad::quick_sort(order.begin(), order.size(),
                                  [&](uint32_t a, uint32_t b) {
                                      return rank[a] > rank[b];
                                  });
                for (size_t i = 0; i < order.size(); ++i)
                    std::printf("  %-24s %.4f\n", topics[order[i]].c_str(),
                               rank[order[i]]);
            } else if (line.compare(0, 10, "neighbors ") == 0) {
                std::string topic = line.substr(10);
                try {
                    const Vec<madad::GraphEdge>& out_edges =
                        loaded.graph.neighbors(topic);
                    if (out_edges.empty())
                        std::cout << topic << " has no neighbors\n";
                    for (size_t i = 0; i < out_edges.size(); ++i)
                        std::cout << "  " << topic << " -- "
                                  << loaded.graph.topics()[out_edges[i].to]
                                  << " (weight " << out_edges[i].weight << ")\n";
                } catch (const EngineError& e) {
                    std::cout << "error: " << e.what() << "\n";
                }
            } else if (line == "topics") {
                const Vec<std::string>& topics = loaded.graph.topics();
                for (size_t i = 0; i < topics.size(); ++i)
                    std::cout << "  " << topics[i] << " ("
                              << loaded.graph.neighbors(topics[i]).size()
                              << " neighbors)\n";
            } else if (line == "graph") {
                std::cout << loaded.graph.topic_count() << " topics, "
                          << loaded.graph.edge_count() << " edges"
                          << (loaded.has_manual_graph ? " (includes manual edges)"
                                                      : "")
                          << "\n";
            } else if (line.compare(0, 6, "graph ") == 0) {
                std::string topic = line.substr(6);
                try {
                    const Vec<madad::GraphEdge>& out = loaded.graph.neighbors(topic);
                    if (out.empty()) std::cout << topic << " has no neighbors\n";
                    for (size_t i = 0; i < out.size(); ++i)
                        std::cout << "  " << topic << " -- "
                                  << loaded.graph.topics()[out[i].to]
                                  << " (weight " << out[i].weight << ", "
                                  << (out[i].provenance ==
                                              madad::EdgeProvenance::Manual
                                          ? "manual" : "co-occurrence")
                                  << ")\n";
                } catch (const EngineError& e) {
                    std::cout << "error: " << e.what() << "\n";
                }
            } else {  // path <from> <to>
                std::string rest = line.substr(5);
                size_t space = rest.rfind(' ');
                if (space == std::string::npos) {
                    std::cout << "usage: path <from> <to>\n";
                } else {
                    try {
                        madad::LearningPath path = loaded.graph.dijkstra(
                            rest.substr(0, space), rest.substr(space + 1));
                        if (path.topics.empty()) {
                            std::cout << "no path â€” the topics are not connected\n";
                        } else {
                            std::cout << "  ";
                            for (size_t i = 0; i < path.topics.size(); ++i)
                                std::cout << (i ? " -> " : "") << path.topics[i];
                            std::cout << " (cost " << path.cost << ")\n";
                        }
                    } catch (const EngineError& e) {
                        std::cout << "error: " << e.what() << "\n";
                    }
                }
            }
        } else if (line == "history") {
            if (history.empty()) std::cout << "no queries yet\n";
            size_t i = 1;
            for (madad::DoublyList<std::string>::Node* n = history.head(); n; n = n->next)
                std::cout << "  " << i++ << ". " << n->value << "\n";
        } else {
            if (!loaded.ready) {
                std::cout << "no course loaded â€” 'use <course>' first ('courses' lists them)\n";
            } else if (mode == "semantic" || mode == "hybrid") {
                // Hard boundary: the Engine never embeds text.
                std::cout << "mode '" << mode << "' needs a query embedding, which "
                          << "only the Brain can produce â€” use the JSON protocol "
                          << "(e.g. `python -m brain query \"...\" --course "
                          << course_id << " --mode " << mode << "`)\n";
            } else if (mode == "graph") {
                std::cout << "use the graph commands directly: 'topics', "
                          << "'graph [topic]', 'path <from> <to>'\n";
            } else {
                history.push_back(line);
                if (history.size() > kHistoryCap) history.pop_front();

                QueryTimer timer;
                size_t want = doc_filter.empty() ? static_cast<size_t>(k)
                                                 : static_cast<size_t>(k) * 4 + 8;
                Vec<ScoredDoc> hits = loaded.keyword.search(line, want);
                hits = loaded.filter_doc_type(hits, doc_filter,
                                              static_cast<size_t>(k));
                double ms = timer.elapsed_ms();
                log_query(opt, mode, course_id, ms, hits.size(), line);

                if (hits.empty()) {
                    std::cout << "no results";
                    Vec<madad::Suggestion> sugg = loaded.zero_result_suggestions(line);
                    if (!sugg.empty()) {
                        std::cout << " â€” did you mean:";
                        for (size_t i = 0; i < sugg.size(); ++i)
                            std::cout << (i ? ", " : " ") << sugg[i].term;
                    }
                    std::cout << "\n";
                } else {
                    Vec<std::string> terms;
                    madad::tokenize(line, terms);
                    char score[32];
                    for (size_t i = 0; i < hits.size(); ++i) {
                        const ChunkRecord& c = loaded.index.chunks[hits[i].chunk_index];
                        std::snprintf(score, sizeof(score), "%.3f", hits[i].score);
                        std::cout << "  " << (i + 1) << ". [" << score << "] "
                                  << c.source_file << " (" << c.page_or_slide << ")\n"
                                  << "     " << madad::make_snippet(c.text, terms) << "\n";
                    }
                    std::printf("  (%lu results in %.2f ms)\n",
                                static_cast<unsigned long>(hits.size()), ms);
                }
            }
        }
        std::cout << "> " << std::flush;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--json") {
            opt.json_mode = true;
        } else if (arg == "--data" && i + 1 < argc) {
            opt.data_dir = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "usage: madad_engine [--data <dir>] [--json]\n"
                         "  --data <dir>  data directory (default: data)\n"
                         "  --json        read one JSON request on stdin, write JSON to stdout\n";
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s (try --help)\n", arg.c_str());
            return 2;
        }
    }
    try {
        return opt.json_mode ? run_json_mode(opt) : run_interactive(opt);
    } catch (const std::exception& e) {
        // Fail loud, never crash: last-resort handler keeps the contract's
        // "clear error" promise even for unexpected failures.
        if (opt.json_mode) emit_json_error("internal", e.what());
        else std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
}
