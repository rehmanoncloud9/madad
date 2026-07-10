// Madad Engine — from-scratch CRC32 (IEEE 802.3, polynomial 0xEDB88320).
// Must match zlib.crc32 on the Brain side; every interface file's checksum
// is verified with this (interface contract, Appendix A).
#pragma once

#include <cstddef>
#include <cstdint>

namespace madad {

uint32_t crc32(const void* data, size_t length);

}  // namespace madad
