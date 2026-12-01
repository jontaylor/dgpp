#pragma once
// Host binding ABI for the TP2 b12x MXF1 specialization.
#include "loaders/mx_direct_format.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace dgpp::mx_direct {
inline bool flat_prebound_requested() {
  // Both physical read validation and every AOT instance use this process ABI.
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_MX_PACKET_FLAT_PREBOUND");
    if (!value || !*value || std::string_view(value) == "0") return false;
    if (std::string_view(value) == "1") return true;
    throw std::invalid_argument("DGPP_MX_PACKET_FLAT_PREBOUND must be 0 or 1");
  }();
  return enabled;
}

// At this exact geometry each combination saves a different number of bytes.
// The read worker compares the entire physical header before making the lease
// ready. A resident binding needs only the immutable index length and live base.
inline constexpr uint32_t kFlatHidden = 5120, kFlatIntermediate = 1152;
inline constexpr Header b12x_flat_header(bool compact13, bool compact2) {
  constexpr uint32_t plane = kFlatHidden * kFlatIntermediate;
  constexpr uint32_t native = plane / 64 * 99;
  Header h{kFlatMagic, kVersion, sizeof(Header), sizeof(Header), kFlatHidden, kFlatIntermediate,
           native, (native + 4095u) & ~4095u, {}};
  for (unsigned side = 0; side != 2; ++side) {
    auto& m = h.matrix[side];
    m.rows = side ? kFlatHidden : 2 * kFlatIntermediate;
    m.cols = side ? kFlatIntermediate : kFlatHidden;
    m.stage_n64 = side ? 4 : 2;
    m.stage_k16 = side ? 4 : 8;
    m.directory = h.blob_bytes;
    m.scale_base = m.directory + m.rows * m.cols / 2;
    m.reserved = side ? compact2 : compact13;
    h.blob_bytes = m.scale_base + m.rows * m.cols / (m.reserved ? 128 : 64);
  }
  return h;
}
inline const Header& b12x_flat_layout(size_t bytes) {
  static constexpr std::array layouts{b12x_flat_header(false, false), b12x_flat_header(false, true),
                                      b12x_flat_header(true, false), b12x_flat_header(true, true)};
  switch (bytes) {
    case layouts[0].blob_bytes: return layouts[0];
    case layouts[1].blob_bytes: return layouts[1];
    case layouts[2].blob_bytes: return layouts[2];
    case layouts[3].blob_bytes: return layouts[3];
    default: throw std::invalid_argument("prebound MXF1: unrecognized exact TP2 record length");
  }
}
inline void validate_b12x_flat_record(std::span<const uint8_t> blob) {
  const auto& expected = b12x_flat_layout(blob.size());
  if (std::memcmp(blob.data(), &expected, sizeof(Header)) != 0)
    throw std::invalid_argument("prebound MXF1: header does not match the indexed projection layout");
}

using FlatBindingPair = std::array<std::array<uint64_t, 3>, 2>;
inline FlatBindingPair b12x_flat_binding(const uint8_t* data, size_t bytes) {
  if (!data && !bytes) return {};
  const auto base = reinterpret_cast<uintptr_t>(data);
  if (!base || base % kAlignment || bytes > std::numeric_limits<uintptr_t>::max() - base)
    throw std::invalid_argument("prebound MXF1: invalid aligned record extent");
  const auto& layout = b12x_flat_layout(bytes);
  FlatBindingPair pair;
  for (unsigned i = 0; i != pair.size(); ++i) {
    const auto& m = layout.matrix[i];
    pair[i] = {base + m.directory, (base + m.scale_base) | m.reserved, 0};
  }
  return pair;
}
}  // namespace dgpp::mx_direct
