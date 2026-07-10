// Madad Engine — minimal handwritten JSON parser/writer.
//
// Plumbing for interface files and the query protocol (contract §7), not a
// graded structure — but it still avoids STL containers under the working
// "STL for strings and I/O only" policy. Numbers are stored as double
// (sufficient for every contract field, including embeddings and versions).
#pragma once

#include <cstdint>
#include <string>

#include "vec.hpp"

namespace madad {

class JsonValue;

struct JsonMember {
    std::string key;
    JsonValue* value = nullptr;
};

class JsonValue {
public:
    enum Type { Null, Bool, Number, String, Array, Object };

    JsonValue() : type_(Null), bool_(false), num_(0) {}
    explicit JsonValue(Type t) : type_(t), bool_(false), num_(0) {}
    ~JsonValue();

    JsonValue(const JsonValue&) = delete;
    JsonValue& operator=(const JsonValue&) = delete;

    Type type() const { return type_; }
    bool isNull() const { return type_ == Null; }

    bool asBool() const { return bool_; }
    double asNumber() const { return num_; }
    int64_t asInt() const { return static_cast<int64_t>(num_); }
    const std::string& asString() const { return str_; }
    const Vec<JsonValue*>& items() const { return arr_; }
    const Vec<JsonMember>& members() const { return obj_; }

    // Object field lookup; nullptr when absent or not an object.
    const JsonValue* get(const std::string& key) const;

    // Typed convenience getters with defaults (missing/mistyped → default).
    std::string getString(const std::string& key, const std::string& dflt = "") const;
    double getNumber(const std::string& key, double dflt = 0) const;

private:
    friend class JsonParser;
    Type type_;
    bool bool_;
    double num_;
    std::string str_;
    Vec<JsonValue*> arr_;
    Vec<JsonMember> obj_;
};

// Parse `text`; returns nullptr and fills `error` (with position) on failure.
// Caller owns and deletes the returned value.
JsonValue* json_parse(const std::string& text, std::string& error);

// Escape a string's contents for embedding inside a JSON string literal.
std::string json_escape(const std::string& s);

}  // namespace madad
