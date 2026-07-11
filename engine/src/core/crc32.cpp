#include "crc32.hpp"

namespace madad {

namespace {

// Slicing-by-8: eight derived tables let the loop consume 8 bytes per
// iteration instead of 1. Same polynomial, same results as the classic
// table CRC — needed because startup verifies checksums over 70+ MB files
// inside the <1 s load budget.
struct Crc32Table {
    uint32_t entries[8][256];
    Crc32Table() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit)
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            entries[0][i] = c;
        }
        for (int t = 1; t < 8; ++t)
            for (uint32_t i = 0; i < 256; ++i)
                entries[t][i] = entries[0][entries[t - 1][i] & 0xFFu] ^
                                (entries[t - 1][i] >> 8);
    }
};

const Crc32Table kTable;

uint32_t load_le32(const unsigned char* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

}  // namespace

uint32_t crc32(const void* data, size_t length) {
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    uint32_t c = 0xFFFFFFFFu;
    while (length >= 8) {
        uint32_t lo = load_le32(bytes) ^ c;
        uint32_t hi = load_le32(bytes + 4);
        c = kTable.entries[7][lo & 0xFFu] ^
            kTable.entries[6][(lo >> 8) & 0xFFu] ^
            kTable.entries[5][(lo >> 16) & 0xFFu] ^
            kTable.entries[4][lo >> 24] ^
            kTable.entries[3][hi & 0xFFu] ^
            kTable.entries[2][(hi >> 8) & 0xFFu] ^
            kTable.entries[1][(hi >> 16) & 0xFFu] ^
            kTable.entries[0][hi >> 24];
        bytes += 8;
        length -= 8;
    }
    while (length--)
        c = kTable.entries[0][(c ^ *bytes++) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

}  // namespace madad
