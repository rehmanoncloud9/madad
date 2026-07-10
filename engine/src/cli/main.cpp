// Madad Engine CLI — the primary graded interface (CS250).
//
// Two modes:
//   interactive (default): query loop with course/mode switching.
//   --json: reads ONE JSON request from stdin per contract §7
//           {mode, course, k, query_text, query_embedding?} and writes JSON
//           results to stdout. stdout carries only JSON; logs go to stderr.
//
// Query dispatch is stubbed until Phase 3 (inverted index, BM25, KD-tree);
// loading + validation of interface files is fully functional.

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "../io/loaders.hpp"

using madad::CourseEntry;
using madad::CourseIndex;
using madad::EngineError;
using madad::JsonValue;
using madad::Vec;

namespace {

const char* kEngineVersion = "0.1.0";

struct Options {
    std::string data_dir = "data";
    bool json_mode = false;
};

std::string registry_path(const Options& opt) {
    return opt.data_dir + "/registry.json";
}

// --- JSON mode ------------------------------------------------------------

void emit_json_error(const std::string& code, const std::string& message) {
    std::cout << "{\"ok\":false,\"error\":{\"code\":\"" << madad::json_escape(code)
              << "\",\"message\":\"" << madad::json_escape(message) << "\"}}"
              << std::endl;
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

    try {
        CourseIndex index = madad::load_course(registry_path(opt), course);
        std::fprintf(stderr, "[engine] loaded course %s: %lu chunks, dim %u\n",
                     course.c_str(), static_cast<unsigned long>(index.chunks.size()),
                     index.embeddings.dimension);
        // Stub dispatch: index loads and validates; ranking lands in Phase 3.
        std::cout << "{\"ok\":true,\"engine_version\":\"" << kEngineVersion
                  << "\",\"mode\":\"" << madad::json_escape(mode)
                  << "\",\"course\":\"" << madad::json_escape(course)
                  << "\",\"k\":" << k
                  << ",\"loaded_chunks\":" << index.chunks.size()
                  << ",\"embedding_dimension\":" << index.embeddings.dimension
                  << ",\"results\":[]"
                  << ",\"note\":\"query dispatch not yet implemented (Phase 3); "
                  << "index loaded and validated\"}" << std::endl;
        (void)query_text;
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
        "  <query text>       run a query in the current mode\n"
        "  help               this text\n"
        "  quit               exit\n";
}

int run_interactive(const Options& opt) {
    std::cout << "Madad Engine " << kEngineVersion
              << " — offline semantic study search (interactive; 'help' for commands)\n";

    CourseIndex index;
    bool loaded = false;
    std::string mode = "keyword";
    int k = 5;

    std::string line;
    std::cout << "> " << std::flush;
    while (std::getline(std::cin, line)) {
        // Trim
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
                if (entries.empty()) {
                    std::cout << "no courses registered — ingest one with the Brain first\n";
                }
                for (size_t i = 0; i < entries.size(); ++i)
                    std::cout << "  " << entries[i].course_id << " (semester "
                              << entries[i].semester << ", " << entries[i].chunk_count
                              << " chunks)\n";
            } catch (const EngineError& e) {
                std::cout << "error: " << e.what() << "\n";
            }
        } else if (line.compare(0, 4, "use ") == 0) {
            std::string course = line.substr(4);
            try {
                index = madad::load_course(registry_path(opt), course);
                loaded = true;
                size_t flagged = 0;
                for (size_t i = 0; i < index.chunks.size(); ++i)
                    if (index.chunks[i].low_confidence) ++flagged;
                std::cout << "loaded " << course << ": " << index.chunks.size()
                          << " chunks, embedding dimension "
                          << index.embeddings.dimension << "\n";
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
                std::cout << "unknown mode '" << m
                          << "' (keyword|semantic|hybrid|graph)\n";
            }
        } else if (line.compare(0, 2, "k ") == 0) {
            int n = std::atoi(line.c_str() + 2);
            if (n > 0) { k = n; std::cout << "k: " << k << "\n"; }
            else std::cout << "k must be a positive integer\n";
        } else {
            if (!loaded) {
                std::cout << "no course loaded — 'use <course>' first "
                          << "('courses' lists them)\n";
            } else {
                std::cout << "[" << mode << ", k=" << k << "] would search "
                          << index.chunks.size() << " chunks of " << index.course_id
                          << " for: \"" << line << "\" — ranking lands in Phase 3\n";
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
