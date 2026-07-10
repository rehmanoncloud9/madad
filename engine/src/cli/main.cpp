// Madad Engine CLI — the primary graded interface (CS250).
//
// Two modes:
//   interactive (default): query loop with course/mode switching and history.
//   --json: reads ONE JSON request from stdin per contract §7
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

#include "../core/list.hpp"
#include "../io/loaders.hpp"
#include "../retrieval/keyword.hpp"
#include "../retrieval/tokenizer.hpp"

using madad::ChunkRecord;
using madad::CourseEntry;
using madad::CourseIndex;
using madad::EngineError;
using madad::InvertedIndex;
using madad::JsonValue;
using madad::ScoredDoc;
using madad::Vec;

namespace {

const char* kEngineVersion = "0.2.0";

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
    bool ready = false;

    void load(const Options& opt, const std::string& course) {
        index = madad::load_course(registry_path(opt), course);
        keyword.build(index.chunks);
        ready = true;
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
                        double score, const std::string& snippet) {
    char num[32];
    std::snprintf(num, sizeof(num), "%.4f", score);
    out += "{\"chunk_id\":\"" + madad::json_escape(chunk.chunk_id) + "\"";
    out += ",\"source_file\":\"" + madad::json_escape(chunk.source_file) + "\"";
    out += ",\"page_or_slide\":\"" + madad::json_escape(chunk.page_or_slide) + "\"";
    out += ",\"doc_type\":\"" + madad::json_escape(chunk.doc_type) + "\"";
    out += ",\"snippet\":\"" + madad::json_escape(snippet) + "\"";
    out += ",\"score\":";
    out += num;
    out += "}";
}

int run_json_mode(const Options& opt) {
    std::string input, line;
    while (std::getline(std::cin, line)) {
        input += line;
        input += '\n';
    }
    std::string error;
    JsonValue* req = madad::json_parse(input, error);
    if (!req) {
        emit_json_error("bad_request", "request is not valid JSON: " + error);
        return 1;
    }

    std::string mode = req->getString("mode");
    std::string course = req->getString("course");
    int k = static_cast<int>(req->getNumber("k", 5));
    std::string query_text = req->getString("query_text");
    bool has_embedding = req->get("query_embedding") != nullptr;
    delete req;

    if (mode != "keyword" && mode != "semantic" && mode != "hybrid" && mode != "graph") {
        emit_json_error("bad_request",
                        "mode must be keyword|semantic|hybrid|graph, got '" + mode + "'");
        return 1;
    }
    if ((mode == "semantic" || mode == "hybrid") && !has_embedding) {
        // The Engine never embeds text (hard boundary); callers must send the vector.
        emit_json_error("bad_request",
                        "query_embedding is required for mode '" + mode + "'");
        return 1;
    }
    if (course.empty()) {
        emit_json_error("bad_request", "course is required");
        return 1;
    }
    if (k <= 0) {
        emit_json_error("bad_request", "k must be a positive integer");
        return 1;
    }

    try {
        LoadedCourse loaded;
        loaded.load(opt, course);

        if (mode != "keyword") {
            emit_json_error("not_implemented",
                            "mode '" + mode + "' is not implemented yet; "
                            "keyword search is available");
            return 1;
        }

        QueryTimer timer;
        Vec<ScoredDoc> hits = loaded.keyword.search(query_text, static_cast<size_t>(k));
        double ms = timer.elapsed_ms();
        log_query(opt, mode, course, ms, hits.size(), query_text);

        Vec<std::string> terms;
        madad::tokenize(query_text, terms);

        char latency[32];
        std::snprintf(latency, sizeof(latency), "%.2f", ms);
        std::string out = "{\"ok\":true,\"engine_version\":\"";
        out += kEngineVersion;
        out += "\",\"mode\":\"" + madad::json_escape(mode) + "\"";
        out += ",\"course\":\"" + madad::json_escape(course) + "\"";
        out += ",\"latency_ms\":";
        out += latency;
        out += ",\"results\":[";
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i) out += ",";
            const ChunkRecord& chunk = loaded.index.chunks[hits[i].chunk_index];
            append_result_json(out, chunk, hits[i].score,
                               madad::make_snippet(chunk.text, terms));
        }
        out += "]}";
        std::cout << out << std::endl;
        return 0;
    } catch (const EngineError& e) {
        emit_json_error("load_failed", e.what());
        return 1;
    }
}

// --- Interactive mode -------------------------------------------------------

void print_help() {
    std::cout <<
        "commands:\n"
        "  courses            list registered courses\n"
        "  use <course>       load a course\n"
        "  mode <m>           keyword | semantic | hybrid | graph\n"
        "  k <n>              number of results\n"
        "  history            recent queries (newest last)\n"
        "  <query text>       run a query in the current mode\n"
        "  help               this text\n"
        "  quit               exit\n";
}

int run_interactive(const Options& opt) {
    std::cout << "Madad Engine " << kEngineVersion
              << " — offline semantic study search (interactive; 'help' for commands)\n";

    LoadedCourse loaded;
    std::string course_id;
    std::string mode = "keyword";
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
                    std::cout << "no courses registered — ingest one with the Brain first\n";
                for (size_t i = 0; i < entries.size(); ++i)
                    std::cout << "  " << entries[i].course_id << " (semester "
                              << entries[i].semester << ", " << entries[i].chunk_count
                              << " chunks)\n";
            } catch (const EngineError& e) {
                std::cout << "error: " << e.what() << "\n";
            }
        } else if (line.compare(0, 4, "use ") == 0) {
            try {
                QueryTimer timer;
                loaded.load(opt, line.substr(4));
                course_id = line.substr(4);
                std::cout << "loaded " << course_id << ": "
                          << loaded.index.chunks.size() << " chunks, "
                          << loaded.keyword.vocabulary_size() << " terms, dim "
                          << loaded.index.embeddings.dimension << " ("
                          << static_cast<int>(timer.elapsed_ms()) << " ms)\n";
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
        } else if (line == "history") {
            if (history.empty()) std::cout << "no queries yet\n";
            size_t i = 1;
            for (madad::DoublyList<std::string>::Node* n = history.head(); n; n = n->next)
                std::cout << "  " << i++ << ". " << n->value << "\n";
        } else {
            if (!loaded.ready) {
                std::cout << "no course loaded — 'use <course>' first ('courses' lists them)\n";
            } else if (mode != "keyword") {
                std::cout << "mode '" << mode << "' is not implemented yet — "
                          << "keyword search is available\n";
            } else {
                history.push_back(line);
                if (history.size() > kHistoryCap) history.pop_front();

                QueryTimer timer;
                Vec<ScoredDoc> hits = loaded.keyword.search(line, static_cast<size_t>(k));
                double ms = timer.elapsed_ms();
                log_query(opt, mode, course_id, ms, hits.size(), line);

                if (hits.empty()) {
                    std::cout << "no results (vocabulary suggestions arrive with "
                              << "the trie module)\n";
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
