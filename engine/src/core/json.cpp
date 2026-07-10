#include "json.hpp"

#include <cstdio>
#include <cstdlib>

namespace madad {

JsonValue::~JsonValue() {
    for (size_t i = 0; i < arr_.size(); ++i) delete arr_[i];
    for (size_t i = 0; i < obj_.size(); ++i) delete obj_[i].value;
}

const JsonValue* JsonValue::get(const std::string& key) const {
    if (type_ != Object) return nullptr;
    for (size_t i = 0; i < obj_.size(); ++i)
        if (obj_[i].key == key) return obj_[i].value;
    return nullptr;
}

std::string JsonValue::getString(const std::string& key, const std::string& dflt) const {
    const JsonValue* v = get(key);
    return (v && v->type_ == String) ? v->str_ : dflt;
}

double JsonValue::getNumber(const std::string& key, double dflt) const {
    const JsonValue* v = get(key);
    return (v && v->type_ == Number) ? v->num_ : dflt;
}

class JsonParser {
public:
    JsonParser(const std::string& text, std::string& error)
        : text_(text), pos_(0), error_(error) {}

    JsonValue* parse() {
        JsonValue* v = parseValue();
        if (!v) return nullptr;
        skipWs();
        if (pos_ != text_.size()) {
            fail("trailing content after JSON value");
            delete v;
            return nullptr;
        }
        return v;
    }

private:
    void fail(const std::string& what) {
        char buf[64];
        // %lu + cast: MinGW's msvcrt printf lacks %zu
        std::snprintf(buf, sizeof(buf), " at byte %lu", static_cast<unsigned long>(pos_));
        error_ = what + buf;
    }

    void skipWs() {
        while (pos_ < text_.size()) {
            char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    bool consume(char c) {
        skipWs();
        if (pos_ < text_.size() && text_[pos_] == c) { ++pos_; return true; }
        return false;
    }

    bool literal(const char* word) {
        size_t len = 0;
        while (word[len]) ++len;
        if (text_.compare(pos_, len, word) == 0) { pos_ += len; return true; }
        return false;
    }

    JsonValue* parseValue() {
        skipWs();
        if (pos_ >= text_.size()) { fail("unexpected end of input"); return nullptr; }
        char c = text_[pos_];
        if (c == '{') return parseObject();
        if (c == '[') return parseArray();
        if (c == '"') return parseString();
        if (c == 't' || c == 'f') return parseBool();
        if (c == 'n') {
            if (literal("null")) return new JsonValue(JsonValue::Null);
            fail("bad literal");
            return nullptr;
        }
        return parseNumber();
    }

    JsonValue* parseObject() {
        ++pos_;  // '{'
        JsonValue* v = new JsonValue(JsonValue::Object);
        skipWs();
        if (consume('}')) return v;
        for (;;) {
            skipWs();
            if (pos_ >= text_.size() || text_[pos_] != '"') {
                fail("expected object key string");
                delete v;
                return nullptr;
            }
            std::string key;
            if (!parseStringRaw(key)) { delete v; return nullptr; }
            if (!consume(':')) { fail("expected ':'"); delete v; return nullptr; }
            JsonValue* member = parseValue();
            if (!member) { delete v; return nullptr; }
            JsonMember m;
            m.key = key;
            m.value = member;
            v->obj_.push_back(m);
            if (consume(',')) continue;
            if (consume('}')) return v;
            fail("expected ',' or '}'");
            delete v;
            return nullptr;
        }
    }

    JsonValue* parseArray() {
        ++pos_;  // '['
        JsonValue* v = new JsonValue(JsonValue::Array);
        skipWs();
        if (consume(']')) return v;
        for (;;) {
            JsonValue* item = parseValue();
            if (!item) { delete v; return nullptr; }
            v->arr_.push_back(item);
            if (consume(',')) continue;
            if (consume(']')) return v;
            fail("expected ',' or ']'");
            delete v;
            return nullptr;
        }
    }

    JsonValue* parseBool() {
        JsonValue* v = new JsonValue(JsonValue::Bool);
        if (literal("true")) { v->bool_ = true; return v; }
        if (literal("false")) { v->bool_ = false; return v; }
        fail("bad literal");
        delete v;
        return nullptr;
    }

    JsonValue* parseNumber() {
        const char* start = text_.c_str() + pos_;
        char* end = nullptr;
        double num = std::strtod(start, &end);
        if (end == start) { fail("bad number"); return nullptr; }
        pos_ += static_cast<size_t>(end - start);
        JsonValue* v = new JsonValue(JsonValue::Number);
        v->num_ = num;
        return v;
    }

    JsonValue* parseString() {
        std::string out;
        if (!parseStringRaw(out)) return nullptr;
        JsonValue* v = new JsonValue(JsonValue::String);
        v->str_ = out;
        return v;
    }

    void appendUtf8(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    bool parseHex4(unsigned& out) {
        if (pos_ + 4 > text_.size()) { fail("truncated \\u escape"); return false; }
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = text_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<unsigned>(c - 'A' + 10);
            else { fail("bad \\u escape"); return false; }
        }
        return true;
    }

    bool parseStringRaw(std::string& out) {
        ++pos_;  // opening quote
        out.clear();
        while (pos_ < text_.size()) {
            char c = text_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= text_.size()) break;
                char e = text_[pos_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        unsigned cp;
                        if (!parseHex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF &&
                            pos_ + 1 < text_.size() && text_[pos_] == '\\' &&
                            text_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            unsigned lo;
                            if (!parseHex4(lo)) return false;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        appendUtf8(out, cp);
                        break;
                    }
                    default: fail("bad escape"); return false;
                }
            } else {
                out += c;
            }
        }
        fail("unterminated string");
        return false;
    }

    const std::string& text_;
    size_t pos_;
    std::string& error_;
};

JsonValue* json_parse(const std::string& text, std::string& error) {
    JsonParser parser(text, error);
    return parser.parse();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);  // UTF-8 passes through
                }
        }
    }
    return out;
}

}  // namespace madad
