#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace dgpp::mx_packet {
struct PacketCounts {
  uint64_t packets = 0, raw_weights = 0, literal_scales = 0;
};

// Both native spans include the V2 zero-filled direct-I/O tail. Dimensions
// come from the independently authenticated native image header. Decoder
// checks bounds, model tables, packet boundaries, padding and terminal states.
void encode(std::span<const uint8_t> native, uint32_t hidden, uint32_t intermediate,
            std::vector<uint8_t>& blob);
PacketCounts decode(std::span<const uint8_t> blob, uint32_t hidden, uint32_t intermediate,
                    std::span<uint8_t> native);
uint64_t fnv1a(std::span<const uint8_t> bytes);
}  // namespace dgpp::mx_packet
