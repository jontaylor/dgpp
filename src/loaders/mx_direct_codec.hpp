#pragma once
#include "loaders/mx_packet_codec.hpp"

namespace dgpp::mx_direct {
// Supports the V2 positive 64-aligned geometry with H*I <= INT32_MAX/2.
// Native spans include the complete 4 KiB zero page tail. max_blob_bytes
// includes both directories, worst-case literal scales and all alignment.
uint32_t max_blob_bytes(uint32_t hidden, uint32_t local_intermediate);
void encode(std::span<const uint8_t> native_page, uint32_t hidden, uint32_t local_intermediate,
            std::vector<uint8_t>& blob);
// MXF1 retains each complete native code plane. Its maximum is the aligned
// header plus the native allocation with both scale planes in ordinary form.
uint32_t max_flat_blob_bytes(uint32_t hidden, uint32_t local_intermediate);
void encode_flat(std::span<const uint8_t> native_page, uint32_t hidden, uint32_t local_intermediate,
                 std::vector<uint8_t>& blob);
// Recognizes MXD1 and MXF1. For MXF1 the counting unit is a whole matrix:
// raw_weights counts native code planes, literal_scales counts ordinary scale planes.
mx_packet::PacketCounts decode(std::span<const uint8_t> blob, uint32_t hidden,
                               uint32_t local_intermediate, std::span<uint8_t> native_page);
}  // namespace dgpp::mx_direct
