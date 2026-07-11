// Madad Engine — from-scratch binary buffer I/O for custom serialization
// (R8, graded). Little-endian, length-prefixed strings, bounds-checked reads
// that throw EngineError instead of reading garbage — a truncated file must
// fail loud, never crash or silently mis-load.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "../core/vec.hpp"
#include "loaders.hpp"  // EngineError

namespace madad {

class BinWriter {
public:
    void u8(uint8_t v) { buffer_ += static_cast<char>(v); }

    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buffer_ += static_cast<char>((v >> (8 * i)) & 0xFF);
    }

    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buffer_ += static_cast<char>((v >> (8 * i)) & 0xFF);
    }

    void f32(float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        u32(bits);
    }

    void f64(double v) {
        uint64_t bits;
        std::memcpy(&bits, &v, 8);
        u64(bits);
    }

    void str(const std::string& s) {
        u32(static_cast<uint32_t>(s.size()));
        buffer_ += s;
    }

    void raw(const void* data, size_t len) {
        buffer_.append(static_cast<const char*>(data), len);
    }

    const std::string& buffer() const { return buffer_; }

private:
    std::string buffer_;
};

class BinReader {
public:
    BinReader(const char* data, size_t size, const std::string& source)
        : data_(data), size_(size), pos_(0), source_(source) {}

    uint8_t u8() {
        need(1);
        return static_cast<uint8_t>(data_[pos_++]);
    }

    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i)
            v |= static_cast<uint32_t>(static_cast<unsigned char>(data_[pos_ + i])) << (8 * i);
        pos_ += 4;
        return v;
    }

    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i)
            v |= static_cast<uint64_t>(static_cast<unsigned char>(data_[pos_ + i])) << (8 * i);
        pos_ += 8;
        return v;
    }

    float f32() {
        uint32_t bits = u32();
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    }

    double f64() {
        uint64_t bits = u64();
        double v;
        std::memcpy(&v, &bits, 8);
        return v;
    }

    std::string str() {
        uint32_t len = u32();
        need(len);
        std::string s(data_ + pos_, len);
        pos_ += len;
        return s;
    }

    void raw(void* out, size_t len) {
        need(len);
        std::memcpy(out, data_ + pos_, len);
        pos_ += len;
    }

    bool done() const { return pos_ == size_; }
    size_t remaining() const { return size_ - pos_; }

private:
    void need(size_t n) {
        if (pos_ + n > size_)
            throw EngineError(source_ + ": truncated serialized data (needed " +
                              std::to_string(n) + " bytes at offset " +
                              std::to_string(pos_) + ")");
    }

    const char* data_;
    size_t size_;
    size_t pos_;
    std::string source_;
};

}  // namespace madad
