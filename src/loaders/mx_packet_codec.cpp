#include "loaders/mx_packet_codec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include "loaders/mx_packet_format.hpp"

namespace dgpp::mx_packet {
namespace {
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
static_assert(std::endian::native == std::endian::little);

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(std::string("MX packet: ") + message);
}
size_t aligned(size_t n, uint32_t alignment = kAlign) {
  return (n + alignment - 1) & ~(size_t(alignment) - 1);
}
bool zeros(View b) {
  return std::all_of(b.begin(), b.end(), [](uint8_t x) { return x == 0; });
}
template <class T>
T load(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
template <class T>
void store(uint8_t* p, const T& v) {
  std::memcpy(p, &v, sizeof(v));
}

struct Matrix {
  uint32_t rows, cols, native_rows, row_base, weight_offset, scale_offset;
  uint32_t tiles() const { return rows / 64 * (cols / 32); }
  uint32_t packets() const { return (tiles() + kPacketTiles - 1) / kPacketTiles; }
  struct Tile {
    uint32_t weight, scale;
  };
  Tile tile(uint32_t t) const {
    const uint32_t kg = t / (rows / 64), block = t % (rows / 64) + row_base / 64;
    return {weight_offset + ((kg * 2) * (native_rows / 64) + block) * 512,
            scale_offset + (kg * (native_rows / 64) + block) * 32};
  }
  uint32_t half_stride() const { return (native_rows / 64) * 512; }
};
struct Geometry {
  std::array<Matrix, 3> matrix;
  uint32_t native_bytes, record_bytes;
  Geometry(uint32_t h, uint32_t i) {
    const uint64_t m64 = uint64_t(h) * i;
    require(h && i && h % 64 == 0 && i % 64 == 0 && m64 <= INT32_MAX / 2, "invalid V2 shape");
    const auto m = static_cast<uint32_t>(m64);
    native_bytes = (m / 64) * 99;
    record_bytes = aligned(native_bytes, kPage);
    matrix = {{{i, h, 2 * i, 0, 0, m},
               {i, h, 2 * i, i, 0, m},
               {h, i, h, 0, m + m / 32, m + m / 32 + m / 2}}};
  }
};
// j is the index of a native permuted scale channel before nibble pairing.
constexpr uint8_t scale_channel(unsigned row) {
  unsigned transposed = (row % 8) * 8 + row / 8;
  return (transposed & ~3u) | ((transposed & 1u) << 1) | ((transposed & 2u) >> 1);
}
constexpr auto kChannels = [] {
  std::array<uint8_t, 64> table{};
  for (unsigned r = 0; r < 64; ++r) table[r] = scale_channel(r);
  return table;
}();
uint8_t native_scale(const uint8_t* p, unsigned j) {
  return (p[j / 8 * 4 + j % 4] >> (j & 4)) & 15;
}
constexpr unsigned first_row(unsigned word) {
  return word % 4 * 16 + word / 16;
}

struct EncSymbol {
  uint32_t limit, reciprocal, shift, start, reverse_freq;
};
using EncTable = std::array<EncSymbol, 16>;
using Lookup = std::array<std::array<uint32_t, kSlots>, kScaleIds>;
struct Model {
  std::array<uint8_t, kScaleIds> palette;
  std::array<uint8_t, 16> ids;
  std::array<EncTable, kScaleIds> encoder;
  Lookup lookup;
};
// Each pair of nibbles within a native byte uses the same physical row's
// exponent. Count pairs in one visit to the native slabs, then marginalize.
Model train(View native, const Matrix& m) {
  std::array<std::array<uint32_t, 256>, 16> pairs{};
  std::array<uint32_t, 16> scale_count{};
  for (uint32_t t = 0; t < m.tiles(); ++t) {
    auto tile = m.tile(t);
    uint8_t row_scale[64];
    for (unsigned r = 0; r < 64; ++r) {
      row_scale[r] = native_scale(native.data() + tile.scale, kChannels[r]);
      ++scale_count[row_scale[r]];
    }
    for (unsigned half = 0; half < 2; ++half) {
      const uint8_t* w = native.data() + tile.weight + half * m.half_stride();
      for (unsigned p = 0; p < 128; ++p, w += 4) {
        unsigned r = first_row(p);
        auto& a = pairs[row_scale[r]];
        auto& b = pairs[row_scale[r + 8]];
        ++a[w[0]];
        ++a[w[2]];
        ++b[w[1]];
        ++b[w[3]];
      }
    }
  }
  std::array<uint8_t, 16> order{};
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return scale_count[a] > scale_count[b]; });
  Model model{};
  std::copy_n(order.begin(), kScaleIds, model.palette.begin());
  std::sort(model.palette.begin(), model.palette.end());
  model.ids.fill(255);
  for (uint32_t id = 0; id < kScaleIds; ++id) {
    auto exp = model.palette[id];
    model.ids[exp] = id;
    std::array<uint32_t, 16> count{};
    for (unsigned p = 0; p < 256; ++p) {
      count[p & 15] += pairs[exp][p];
      count[p >> 4] += pairs[exp][p];
    }
    auto total = std::accumulate(count.begin(), count.end(), uint64_t(0));
    std::array<uint32_t, 16> freq{};
    if (!total)
      freq.fill(kSlots / 16);
    else {
      std::array<uint64_t, 16> rem{};
      std::iota(order.begin(), order.end(), 0);
      uint32_t used = 0;
      for (unsigned s = 0; s < 16; ++s) {
        uint64_t n = uint64_t(count[s]) * (kSlots - 16);
        freq[s] = 1 + n / total;
        used += freq[s];
        rem[s] = n % total;
      }
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rem[a] > rem[b]; });
      for (uint32_t k = 0; k < kSlots - used; ++k) ++freq[order[k]];
    }
    uint32_t start = 0;
    for (unsigned s = 0; s < 16; ++s) {
      uint32_t f = freq[s], shift = 31 + std::bit_width(f - 1);
      // For x < 2^31, ceil(2^shift/f)*x >> shift equals floor(x/f).
      model.encoder[id][s] = {kLower * f, uint32_t(((uint64_t(1) << shift) + f - 1) / f), shift,
                              start, kSlots - f};
      std::fill_n(model.lookup[id].begin() + start, f, s | (start << 8) | (f << 16));
      start += f;
    }
  }
  return model;
}

struct PacketTiles {
  std::array<Matrix::Tile, kPacketTiles> tiles;
  // Native logical channel -> palette ID, so eight symbols reuse a word's two models.
  uint8_t ids[kPacketTiles][64];
};

size_t encode_weights(View native, const Matrix& m, const Model& model, const PacketTiles& pkt,
                      uint32_t n, std::array<uint32_t, kLanes>& states,
                      std::span<uint8_t> scratch) {
  states.fill(kLower);
  uint8_t* end = scratch.data() + scratch.size();
  uint8_t* stream = end;
  for (uint32_t t = n; t-- > 0;) {
    for (uint32_t half = 2; half-- > 0;) {
      auto slab = native.data() + pkt.tiles[t].weight + half * m.half_stride();
      for (uint32_t group = 4; group-- > 0;) {
        uint32_t words[kLanes];
        const EncTable* models[2][kLanes];
        std::memcpy(words, slab + group * 128, sizeof(words));
        for (unsigned l = 0; l < kLanes; ++l) {
          unsigned r = first_row(group * kLanes + l);
          models[0][l] = &model.encoder[pkt.ids[t][r]];
          models[1][l] = &model.encoder[pkt.ids[t][r + 8]];
        }
        for (int slot = 7; slot >= 0; --slot) {
          auto& table = models[(slot & 2) / 2];
          for (int l = kLanes - 1; l >= 0; --l) {
            const auto& c = (*table[l])[(words[l] >> (slot * 4)) & 15];
            uint32_t x = states[l];
            bool emit = x >= c.limit;
            stream[-1] = uint8_t(x);
            stream -= emit;
            if (emit) x >>= 8;
            uint32_t q = (uint64_t(x) * c.reciprocal) >> c.shift;
            states[l] = x + c.start + q * c.reverse_freq;
          }
        }
      }
    }
  }
  return end - stream;
}

void encode_packet(View native, const Matrix& m, const Model& model, uint32_t first, uint32_t n,
                   Bytes& blob) {
  PacketTiles pkt;
  std::array<uint16_t, kPacketTiles * 8> packed;
  bool literal = false;
  for (uint32_t t = 0; t < n; ++t) {
    pkt.tiles[t] = m.tile(first + t);
    auto scales = native.data() + pkt.tiles[t].scale;
    uint8_t id[64];
    for (unsigned g = 0; g < 8; ++g) {
      unsigned bits = 0;
      for (unsigned j = 0; j < 8; ++j) {
        auto v = model.ids[native_scale(scales, 8 * g + j)];
        literal |= v >= kScaleIds;
        id[8 * g + j] = v;
        bits |= unsigned(v) << (2 * j);
      }
      packed[t * 8 + g] = bits;
    }
    for (unsigned r = 0; r < 64; ++r) pkt.ids[t][r] = id[kChannels[r]];
  }
  std::array<uint8_t, kPacketTiles * kTileCodes> scratch;
  std::array<uint32_t, kLanes> states;
  size_t stream = literal ? 0 : encode_weights(native, m, model, pkt, n, states, scratch);
  const uint32_t raw_bytes = n * kTileWeightBytes;
  bool raw = literal || sizeof(states) + stream >= raw_bytes;
  PacketHeader ph{(literal ? kLiteralScales : 0u) | (raw ? kRawWeights : 0u),
                  raw ? raw_bytes : uint32_t(sizeof(states) + stream),
                  {}};
  size_t at = blob.size();
  size_t scale_bytes = n * (literal ? 32 : 16);
  blob.resize(aligned(at + sizeof(ph) + scale_bytes + ph.code_bytes));
  auto dst = blob.data() + at;
  store(dst, ph);
  dst += sizeof(ph);
  if (literal) {
    for (uint32_t t = 0; t < n; ++t)
      std::memcpy(dst + t * 32, native.data() + pkt.tiles[t].scale, 32);
  } else
    std::memcpy(dst, packed.data(), scale_bytes);
  dst += scale_bytes;
  if (raw) {
    for (uint32_t t = 0; t < n; ++t)
      for (uint32_t half = 0; half < 2; ++half)
        std::memcpy(dst + (2 * t + half) * 512,
                    native.data() + pkt.tiles[t].weight + half * m.half_stride(), 512);
  } else {
    std::memcpy(dst, states.data(), sizeof(states));
    std::memcpy(dst + sizeof(states), scratch.data() + scratch.size() - stream, stream);
  }
}

void validate_lookup(const Lookup& table) {
  for (const auto& row : table) {
    unsigned pos = 0;
    for (unsigned symbol = 0; symbol < 16; ++symbol) {
      require(pos < kSlots, "short model");
      unsigned entry = row[pos], freq = entry >> 16;
      require(freq && freq <= kSlots - pos && (entry & 65535) == (symbol | (pos << 8)),
              "invalid model entry");
      require(std::all_of(row.begin() + pos, row.begin() + pos + freq,
                          [=](uint32_t v) { return v == entry; }),
              "inconsistent model interval");
      pos += freq;
    }
    require(pos == kSlots, "incomplete model");
  }
}

// One check per eight rounds on the common path. Its remaining 256 bytes
// bound even the case where every lane renormalizes in every round.
template <bool Bounded>
void decode_words(const std::array<const uint32_t*, kLanes> (&models)[2],
                  uint32_t (&states)[kLanes], const uint8_t*& p, const uint8_t* end, uint8_t* dst) {
  uint32_t words[kLanes]{};
  for (unsigned slot = 0; slot < 8; ++slot) {
    auto& row = models[(slot & 2) / 2];
    for (unsigned l = 0; l < kLanes; ++l) {
      uint32_t x = states[l], key = x & 255;
      uint32_t entry = row[l][key];
      words[l] |= (entry & 15) << (slot * 4);
      x = (entry >> 16) * (x >> 8) + key - ((entry >> 8) & 255);
      if constexpr (Bounded) {
        if (x < kLower) {
          require(p < end, "truncated entropy stream");
          x = (x << 8) | *p++;
        }
      } else {
        bool renorm = x < kLower;
        uint32_t filled = (x << 8) | *p;
        p += renorm;
        if (renorm) x = filled;
      }
      states[l] = x;
    }
  }
  std::memcpy(dst, words, sizeof(words));
}

void decode_packet(View packet, const Matrix& m, const Projection& projection, const Lookup& tables,
                   uint32_t first, uint32_t n, std::span<uint8_t> native, PacketCounts& counts) {
  require(packet.size() >= sizeof(PacketHeader), "truncated packet header");
  auto ph = load<PacketHeader>(packet.data());
  bool raw = ph.flags & kRawWeights, literal = ph.flags & kLiteralScales;
  require((ph.flags == 0 || ph.flags == 1 || ph.flags == 3) && !ph.reserved[0] && !ph.reserved[1],
          "invalid packet flags");
  size_t scale_bytes = n * (literal ? 32 : 16);
  size_t used = sizeof(ph) + scale_bytes + ph.code_bytes;
  require(aligned(used) == packet.size() && zeros(packet.subspan(used)),
          "packet size/padding mismatch");
  uint8_t const* scales = packet.data() + sizeof(ph);
  const uint8_t* p = scales + scale_bytes;
  const uint8_t* end = p + ph.code_bytes;
  uint32_t states[kLanes];
  if (raw)
    require(ph.code_bytes == n * kTileWeightBytes, "literal weight size mismatch");
  else {
    require(ph.code_bytes >= sizeof(states) && ph.code_bytes < n * kTileWeightBytes,
            "entropy stream size mismatch");
    std::memcpy(states, p, sizeof(states));
    p += sizeof(states);
    for (auto x : states) require(x >= kLower && x < kLower * 256u, "invalid initial state");
  }
  ++counts.packets;
  counts.raw_weights += raw;
  counts.literal_scales += literal;
  for (uint32_t t = 0; t < n; ++t) {
    auto tile = m.tile(first + t);
    uint8_t* dst_scale = native.data() + tile.scale;
    uint8_t ids[64];
    if (literal)
      std::memcpy(dst_scale, scales + t * 32, 32);
    else {
      for (unsigned g = 0; g < 8; ++g) {
        uint16_t bits = load<uint16_t>(scales + t * 16 + g * 2);
        for (unsigned j = 0; j < 4; ++j) {
          auto a = (bits >> (2 * j)) & 3, b = (bits >> (8 + 2 * j)) & 3;
          ids[g * 8 + j] = a;
          ids[g * 8 + 4 + j] = b;
          dst_scale[g * 4 + j] = projection.palette[a] | (projection.palette[b] << 4);
        }
      }
    }
    for (unsigned half = 0; half < 2; ++half) {
      uint8_t* slab = native.data() + tile.weight + half * m.half_stride();
      if (raw) {
        std::memcpy(slab, p, 512);
        p += 512;
        continue;
      }
      for (unsigned group = 0; group < 4; ++group) {
        std::array<const uint32_t*, kLanes> models[2];
        for (unsigned l = 0; l < kLanes; ++l) {
          unsigned r = first_row(group * kLanes + l);
          models[0][l] = tables[ids[kChannels[r]]].data();
          models[1][l] = tables[ids[kChannels[r + 8]]].data();
        }
        if (end - p >= 256)
          decode_words<false>(models, states, p, end, slab + group * 128);
        else
          decode_words<true>(models, states, p, end, slab + group * 128);
      }
    }
  }
  require(p == end, "unused entropy bytes");
  if (!raw)
    for (auto x : states) require(x == kLower, "terminal state mismatch");
}
}  // namespace

uint64_t fnv1a(View bytes) {
  uint64_t h = 14695981039346656037ull;
  for (auto b : bytes) h = (h ^ b) * 1099511628211ull;
  return h;
}

void encode(View native, uint32_t h, uint32_t i, Bytes& blob) {
  Geometry g(h, i);
  require(native.size() == g.record_bytes && zeros(native.subspan(g.native_bytes)),
          "invalid V2 page size/padding");
  BlobHeader header{kBlobMagic, kVersion,       sizeof(BlobHeader), 0, h,
                    i,          g.native_bytes, g.record_bytes,     {}};
  blob.clear();
  blob.reserve(g.record_bytes);
  blob.resize(sizeof(header));
  for (unsigned d = 0; d < 3; ++d) {
    auto& m = g.matrix[d];
    auto model = train(native, m);
    auto& pr = header.projection[d];
    std::copy(model.palette.begin(), model.palette.end(), pr.palette);
    pr.tiles = m.tiles();
    pr.packets = m.packets();
    pr.table_offset = blob.size();
    pr.directory_offset = pr.table_offset + sizeof(Lookup);
    blob.resize(aligned(pr.directory_offset + size_t(pr.packets + 1) * 4));
    store(blob.data() + pr.table_offset, model.lookup);
    for (uint32_t k = 0; k < pr.packets; ++k) {
      store(blob.data() + pr.directory_offset + size_t(k) * 4, static_cast<uint32_t>(blob.size()));
      uint32_t first = k * kPacketTiles;
      encode_packet(native, m, model, first, std::min(kPacketTiles, pr.tiles - first), blob);
    }
    store(blob.data() + pr.directory_offset + size_t(pr.packets) * 4,
          static_cast<uint32_t>(blob.size()));
  }
  header.blob_bytes = blob.size();
  store(blob.data(), header);
}

PacketCounts decode(View blob, uint32_t h, uint32_t i, std::span<uint8_t> native) {
  Geometry g(h, i);
  require(blob.size() >= sizeof(BlobHeader), "truncated blob header");
  auto header = load<BlobHeader>(blob.data());
  require(header.magic == kBlobMagic && header.version == kVersion &&
              header.header_bytes == sizeof(header) && header.blob_bytes == blob.size() &&
              header.hidden == h && header.intermediate == i &&
              header.native_bytes == g.native_bytes &&
              header.native_record_bytes == g.record_bytes && native.size() == g.record_bytes,
          "invalid blob header/geometry");
  size_t cursor = sizeof(header);
  PacketCounts counts;
  for (unsigned d = 0; d < 3; ++d) {
    auto& m = g.matrix[d];
    auto& pr = header.projection[d];
    require(pr.tiles == m.tiles() && pr.packets == m.packets() && pr.table_offset == cursor &&
                pr.directory_offset == cursor + sizeof(Lookup) && !pr.reserved[0] &&
                !pr.reserved[1] && !pr.reserved[2],
            "invalid projection");
    for (unsigned j = 0; j < 4; ++j)
      require(pr.palette[j] < 16 && (!j || pr.palette[j - 1] < pr.palette[j]), "invalid palette");
    size_t directory_end = pr.directory_offset + size_t(pr.packets + 1) * 4;
    cursor = aligned(directory_end);
    require(cursor <= blob.size() && zeros(blob.subspan(directory_end, cursor - directory_end)),
            "invalid directory extent/padding");
    auto tables = load<Lookup>(blob.data() + pr.table_offset);
    validate_lookup(tables);
    auto directory = blob.data() + pr.directory_offset;
    require(load<uint32_t>(directory) == cursor, "invalid first packet offset");
    size_t limit = load<uint32_t>(directory + 4 * pr.packets);
    require(limit <= blob.size(), "invalid final packet offset");
    // Deliberately visit independent packets in reverse. No previous packet's
    // rANS state, source weights or output bytes participate in a decode.
    for (uint32_t k = pr.packets; k-- > 0;) {
      size_t start = load<uint32_t>(directory + 4 * k),
             end = load<uint32_t>(directory + 4 * (k + 1));
      require(
          start >= cursor && start < end && end <= limit && !(start % kAlign) && !(end % kAlign),
          "invalid packet offsets");
      uint32_t first = k * kPacketTiles;
      decode_packet(blob.subspan(start, end - start), m, pr, tables, first,
                    std::min(kPacketTiles, pr.tiles - first), native, counts);
    }
    cursor = limit;
  }
  require(cursor == blob.size(), "trailing blob data");
  std::fill(native.begin() + g.native_bytes, native.end(), 0);
  return counts;
}
}  // namespace dgpp::mx_packet
