#include "loaders/mx_direct_codec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#include "loaders/mx_direct_format.hpp"

namespace dgpp::mx_direct {
namespace {
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
using Dictionary = std::array<std::array<uint8_t, 64>, 16>;
static_assert(std::endian::native == std::endian::little && sizeof(Dictionary) == 1024);
constexpr uint32_t kSlab = 512, kTail = 452, kPage = 4096;
constexpr uint64_t align(uint64_t n, uint32_t a = 16) {
  return (n + a - 1) & ~uint64_t(a - 1);
}
void need(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(std::string("MX direct: ") + why);
}
bool zero(View v) {
  return std::all_of(v.begin(), v.end(), [](uint8_t b) { return !b; });
}
template <class T>
T load(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
template <class T>
void put(uint8_t* p, const T& v) {
  std::memcpy(p, &v, sizeof(v));
}

struct Plane {
  uint32_t rows, cols, p, q, weights, scales;
  void set_dimensions(Matrix& m) const {
    m.rows = rows;
    m.cols = cols;
    m.stage_n64 = p;
    m.stage_k16 = q;
  }
  uint32_t slabs() const { return (rows / 64) * (cols / 16); }
  uint32_t units() const { return slabs() / 2; }
  uint32_t group_count() const { return (units() + 31) / 32; }
  struct Tile {
    uint32_t weight, scale, unit;
  };
  Tile tile(uint32_t slab) const {
    const auto group_size = p * q, stage = slab / group_size, local = slab % group_size;
    const auto stages_k = cols / (16 * q);
    const auto nt = stage / stages_k * p + local % p, kt = stage % stages_k * q + local / p;
    return {weights + (kt * (rows / 64) + nt) * 512, scales + ((kt / 2) * (rows / 64) + nt) * 32,
            stage * (group_size / 2) + local / (2 * p) * p + local % p};
  }
  uint32_t first_slab(uint32_t unit) const { return (unit / p) * 2 * p + unit % p; }
};
struct Geometry {
  Plane planes[2];
  uint32_t bytes, page;
  Geometry(uint32_t h, uint32_t i) {
    const auto big = uint64_t(h) * i;
    need(h && i && h % 64 == 0 && i % 64 == 0 && big <= INT32_MAX / 2,
         "expected a complete, positive 64-aligned native V2 shard");
    const uint32_t m = big;
    bytes = (m / 64) * 99;
    page = align(bytes, kPage);
    planes[0] = {i * 2, h, 2, h % 128 == 0 ? 8u : 4u, 0, m};
    planes[1] = {h, i,          h % 256 == 0 ? 4u : (h % 128 == 0 ? 2u : 1u),
                 4, m + m / 32, m + m / 32 + m / 2};
  }
};
constexpr unsigned scale_channel(unsigned r) {
  unsigned n = r % 8 * 8 + r / 8;
  return (n & ~3u) | ((n & 1) << 1) | ((n & 2) >> 1);
}
constexpr auto kChannels = [] {
  std::array<uint8_t, 64> a{};
  for (unsigned i = 0; i < 64; ++i) a[i] = scale_channel(i);
  return a;
}();
unsigned native_scale(const uint8_t* s, unsigned j) {
  return (s[j / 8 * 4 + j % 4] >> (j & 4)) & 15;
}
using RowScales = std::array<uint8_t, 64>;
RowScales row_scales(const uint8_t* s) {
  RowScales result;
  for (unsigned r = 0; r < 64; ++r) result[r] = native_scale(s, kChannels[r]);
  return result;
}
unsigned row0(unsigned w) {
  return w % 4 * 16 + w / 16;
}
unsigned pair(uint8_t b) {
  return (b & 7) | ((b >> 1) & 56);
}
uint8_t magnitude_byte(unsigned m) {
  return (m & 7) | ((m & 56) << 1);
}
struct Model {
  Dictionary decode{}, rank{};
  std::array<uint8_t, 4> palette{};
  std::array<uint8_t, 16> ids{};
};
Model train(View native, const Plane& plane) {
  std::array<std::array<uint32_t, 64>, 16> counts{};
  std::array<uint32_t, 16> scales{};
  for (uint32_t u = 0; u < plane.units(); ++u) {
    const auto tile = plane.tile(plane.first_slab(u));
    const auto by_row = row_scales(native.data() + tile.scale);
    for (auto x : by_row) ++scales[x];
    for (unsigned half = 0; half < 2; ++half) {
      const uint8_t* w = native.data() + tile.weight + half * (plane.rows / 64) * 512;
      for (unsigned j = 0; j < 128; ++j, w += 4) {
        auto r = row0(j);
        auto& a = counts[by_row[r]];
        auto& b = counts[by_row[r + 8]];
        ++a[pair(w[0])];
        ++a[pair(w[2])];
        ++b[pair(w[1])];
        ++b[pair(w[3])];
      }
    }
  }
  Model model;
  std::array<uint8_t, 16> exponents{};
  std::iota(exponents.begin(), exponents.end(), 0);
  std::stable_sort(exponents.begin(), exponents.end(),
                   [&](auto a, auto b) { return scales[a] > scales[b]; });
  std::copy_n(exponents.begin(), 4, model.palette.begin());
  std::sort(model.palette.begin(), model.palette.end());
  model.ids.fill(255);
  for (unsigned i = 0; i < 4; ++i) model.ids[model.palette[i]] = i;
  for (unsigned e = 0; e < 16; ++e) {
    std::array<uint8_t, 64> order;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return counts[e][a] > counts[e][b]; });
    for (unsigned r = 0; r < 64; ++r) {
      model.decode[e][r] = magnitude_byte(order[r]);
      model.rank[e][order[r]] = r;
    }
  }
  return model;
}
void encode_scales(View native, const Plane& p, const Model& model, Matrix& m, Bytes& out) {
  m.scale_base = out.size();
  out.resize(out.size() + p.units() * 16);
  std::vector<ScaleExceptions> groups(p.group_count());
  Bytes literals;
  for (uint32_t u = 0; u < p.units(); ++u) {
    auto tile = p.tile(p.first_slab(u));
    const auto* s = native.data() + tile.scale;
    auto& group = groups[u / 32];
    if (u % 32 == 0) group.first_literal = literals.size() / 32;
    std::array<uint16_t, 8> bits{};
    bool raw = false;
    for (unsigned j = 0; j < 64; ++j) {
      auto id = model.ids[native_scale(s, j)];
      raw |= id >= 4;
      bits[j / 8] |= uint16_t((id & 3) << (2 * (j % 8)));
    }
    if (raw) {
      group.mask |= 1u << (u % 32);
      literals.insert(literals.end(), s, s + 32);
    } else
      put(out.data() + m.scale_base + u * 16, bits);
  }
  m.literal_count = literals.size() / 32;
  if (m.literal_count) {
    m.exception_groups = out.size();
    out.resize(align(out.size() + groups.size() * sizeof(ScaleExceptions)));
    std::memcpy(out.data() + m.exception_groups, groups.data(),
                groups.size() * sizeof(ScaleExceptions));
    m.literals = out.size();
    out.insert(out.end(), literals.begin(), literals.end());
  }
}

// Counts and payload bits for a 16-byte native vector are independent of
// earlier vectors. Prefixes every eight vectors bound scalar random access.
bool encode_slab(const uint8_t* w, const RowScales& by_row, const Dictionary& ranks, Bytes& out) {
  std::array<uint8_t, 592> coded{};
  std::array<uint32_t, 33> tail{};
  unsigned bit = 0;
  uint32_t prefix = 0;
  for (unsigned v = 0; v < 32; ++v) {
    if (v && v % 8 == 0) prefix |= bit << ((v / 8 - 1) * 10);
    uint64_t base = 0;
    uint32_t flags = 0, high_sign = 0, lo = 0, hi = 0, na = 0, nb = 0;
    for (unsigned j = 0; j < 16; ++j) {
      const auto x = w[16 * v + j];
      unsigned r = row0(4 * v + j / 4) + 8 * (j % 2);
      unsigned rank = ranks[by_row[r]][pair(x)];
      unsigned head = rank < 16 ? rank : (rank < 32 ? 16 + (rank - 16) / 2 : 24 + (rank - 32) / 4);
      base |= uint64_t((head & 7) | (x & 8)) << (4 * j);
      flags |= ((head >> 3) & 1) << j;
      flags |= (head >> 4) << (16 + j);
      high_sign |= uint32_t(x >> 7) << j;
      if (rank >= 16) {
        lo |= (rank & 1) << na++;
        if (rank >= 32) hi |= ((rank >> 1) & 1) << nb++;
      }
    }
    put(coded.data() + 8 * v, base);
    put(coded.data() + 256 + 4 * v, flags);
    put(coded.data() + 384 + 2 * v, uint16_t(high_sign));
    if (na + nb) {
      const auto add = uint64_t(lo | (hi << na)) << (bit % 32);
      tail[bit / 32] |= uint32_t(add);
      tail[bit / 32 + 1] |= uint32_t(add >> 32);
      bit += na + nb;
    }
  }
  auto words = (bit + 31) / 32;
  auto length = align(kTail + (words + 1) * 4);
  if (length >= 512) {
    out.insert(out.end(), w, w + 512);
    return true;
  }
  put(coded.data() + 448, prefix);
  std::memcpy(coded.data() + kTail, tail.data(), words * 4);
  out.insert(out.end(), coded.data(), coded.data() + length);
  return false;
}

struct SlabView {
  View data;
  explicit SlabView(View d) : data(d) {
    need(d.size() >= align(kTail + 4) && d.size() < 512, "bad coded slab extent");
    uint32_t bit = 0, prefix = 0;
    for (unsigned v = 0; v < 32; ++v) {
      if (v && v % 8 == 0) prefix |= bit << ((v / 8 - 1) * 10);
      bit += length(v);
    }
    need(load<uint32_t>(d.data() + 448) == prefix, "bad vector prefix");
    uint32_t words = (bit + 31) / 32;
    need(align(kTail + (words + 1) * 4) == d.size() && zero(d.subspan(kTail + words * 4)),
         "bad residual extent or padding");
    if (bit % 32)
      need((load<uint32_t>(d.data() + kTail + (words - 1) * 4) >> (bit % 32)) == 0,
           "nonzero residual tail bits");
  }
  uint32_t length(unsigned v) const {
    auto f = load<uint32_t>(data.data() + 256 + 4 * v), m = f >> 16;
    return std::popcount(m) + std::popcount(m & f);
  }
  void vector(unsigned v, const RowScales& by_row, const Dictionary& dict, uint8_t* out) const {
    const auto* p = data.data();
    unsigned group = v / 8;
    uint32_t bit = group ? (load<uint32_t>(p + 448) >> (10 * (group - 1))) & 1023u : 0;
    for (unsigned i = group * 8; i < v; ++i) bit += length(i);
    auto flags = load<uint32_t>(p + 256 + v * 4), m = flags >> 16;
    uint32_t lo = 0;
    if (m) lo = uint32_t(load<uint64_t>(p + kTail + 4 * (bit / 32)) >> (bit % 32));
    uint32_t hi = lo >> std::popcount(m);
    auto base = load<uint64_t>(p + v * 8);
    auto sign = load<uint16_t>(p + 384 + 2 * v);
    for (unsigned j = 0; j < 16; ++j) {
      unsigned head = (base & 7) | (((flags >> j) & 1) << 3) | (((m >> j) & 1) << 4);
      unsigned rank = head;
      if (head >= 16) {
        if (head < 24)
          rank = 16 + 2 * (head - 16) + (lo & 1);
        else {
          rank = 32 + 4 * (head - 24) + (lo & 1) + ((hi & 1) << 1);
          hi >>= 1;
        }
        lo >>= 1;
      }
      auto r = row0(4 * v + j / 4) + 8 * (j % 2);
      out[j] = dict[by_row[r]][rank] | (base & 8) | (((sign >> j) & 1) << 7);
      base >>= 4;
    }
  }
};
void validate_dictionary(const Dictionary& dict) {
  for (const auto& table : dict) {
    uint64_t seen = 0;
    for (auto v : table) {
      need(!(v & 0x88), "sign bits in magnitude dictionary");
      seen |= uint64_t(1) << pair(v);
    }
    need(seen == UINT64_MAX, "non-bijective magnitude dictionary");
  }
}
size_t check_scale_layout(View blob, const Plane& p, const Matrix& m, size_t pos) {
  need(m.scale_base == pos && m.literal_count <= p.units(), "invalid scale directory");
  pos += size_t(p.units()) * 16;
  need(pos <= blob.size(), "truncated scale base");
  for (unsigned i = 0; i < 4; ++i)
    need(m.palette[i] < 16 && (!i || m.palette[i - 1] < m.palette[i]), "invalid scale palette");
  if (!m.literal_count) {
    need(!m.exception_groups && !m.literals, "unexpected literal directory");
    return pos;
  }
  auto end = pos + p.group_count() * sizeof(ScaleExceptions);
  need(m.exception_groups == pos && m.literals == align(end) && m.literals <= blob.size() &&
           zero(blob.subspan(end, m.literals - end)),
       "bad exception group extent");
  uint32_t count = 0;
  for (unsigned i = 0; i < p.group_count(); ++i) {
    auto g = load<ScaleExceptions>(blob.data() + pos + i * 8);
    need(g.first_literal == count, "bad literal prefix");
    if (i + 1 == p.group_count() && p.units() % 32)
      need(!(g.mask >> (p.units() % 32)), "stray scale exception bits");
    count += std::popcount(g.mask);
  }
  need(count == m.literal_count, "incorrect literal scale count");
  pos = m.literals + size_t(count) * 32;
  need(pos <= blob.size(), "truncated scale literals");
  return pos;
}
bool decode_scales(View blob, const Matrix& m, uint32_t u, uint8_t* dest) {
  auto base = blob.data() + m.scale_base + u * 16;
  if (m.literal_count) {
    auto g = load<ScaleExceptions>(blob.data() + m.exception_groups + (u / 32) * 8);
    const uint32_t flag = 1u << (u % 32);
    if (g.mask & flag) {
      need(zero({base, 16}), "nonzero scale literal placeholder");
      auto idx = g.first_literal + std::popcount(g.mask & (flag - 1));
      std::memcpy(dest, blob.data() + m.literals + idx * 32, 32);
      return true;
    }
  }
  for (unsigned j = 0; j < 8; ++j) {
    auto b = load<uint16_t>(base + 2 * j);
    for (unsigned k = 0; k < 4; ++k)
      dest[4 * j + k] = m.palette[(b >> (2 * k)) & 3] | (m.palette[(b >> (8 + 2 * k)) & 3] << 4);
  }
  return false;
}

void encode_flat_scales(View src, Matrix& m, Bytes& blob) {
  m.scale_base = blob.size();
  blob.resize(blob.size() + src.size() / 2);
  for (size_t i = 0; i < src.size(); i += 4) {
    const auto word = load<uint32_t>(src.data() + i);
    const auto lo = word & 0x0f0f0f0fu, hi = (word >> 4) & 0x0f0f0f0fu;
    if (((lo + 0x09090909u) & 0x1c1c1c1cu) != 0x10101010u ||
        ((hi + 0x09090909u) & 0x1c1c1c1cu) != 0x10101010u) {
      // One outlier selects the native representation for this entire matrix.
      blob.resize(m.scale_base + src.size());
      std::memcpy(blob.data() + m.scale_base, src.data(), src.size());
      return;
    }
    const auto ids = ((lo + 0x01010101u) & 0x03030303u) |
                     (((hi + 0x01010101u) & 0x03030303u) << 4);
    const auto pairs = (ids | (ids >> 6)) & 0x00ff00ffu;
    put(blob.data() + m.scale_base + i / 2, uint16_t(pairs | (pairs >> 8)));
  }
  m.reserved = kFlatCompactScales;
}

size_t decode_flat_matrix(View blob, const Plane& p, const Matrix& m, size_t pos,
                          std::span<uint8_t> native) {
  const size_t weights = p.scales - p.weights, scales = p.units() * 32;
  need(m.directory == pos && m.scale_base == pos + weights &&
           !m.dictionary && !m.exception_groups && !m.literals && !m.literal_count &&
           zero(m.palette) && m.reserved <= kFlatCompactScales,
       "invalid flat matrix offsets, scale mode or reserved fields");
  const bool compact = m.reserved == kFlatCompactScales;
  const size_t end = pos + weights + (compact ? scales / 2 : scales);
  need(end <= blob.size(), "truncated flat matrix");
  std::memcpy(native.data() + p.weights, blob.data() + pos, weights);
  const auto* src = blob.data() + m.scale_base;
  auto* dest = native.data() + p.scales;
  if (compact) {
    for (size_t i = 0; i < scales; i += 4) {
      const uint32_t word = load<uint16_t>(src + i / 2);
      const auto pairs = (word | (word << 8)) & 0x00ff00ffu;
      const auto ids = (pairs & 0x00330033u) | ((pairs << 6) & 0x33003300u);
      put(dest + i, ids + 0x77777777u);
    }
  } else {
    std::memcpy(dest, src, scales);
  }
  return end;
}
}  // namespace

uint32_t max_blob_bytes(uint32_t h, uint32_t i) {
  Geometry g(h, i);
  uint64_t size = sizeof(Header);
  for (const auto& p : g.planes)
    size += sizeof(Dictionary) + align((uint64_t(p.slabs()) + 1) * 4) + uint64_t(p.units()) * 48 +
            align(uint64_t(p.group_count()) * 8) + uint64_t(p.slabs()) * 512;
  need(size <= UINT32_MAX, "direct blob exceeds 32-bit offset range");
  return size;
}
void encode(View native, uint32_t h, uint32_t i, Bytes& blob) {
  Geometry g(h, i);
  need(native.size() == g.page && zero(native.subspan(g.bytes)),
       "invalid native V2 page or nonzero tail");
  blob.clear();
  blob.reserve(max_blob_bytes(h, i));
  blob.resize(sizeof(Header));
  Header header{kMagic, kVersion, sizeof(Header), 0, h, i, g.bytes, g.page, {}};
  for (unsigned d = 0; d < 2; ++d) {
    const auto& p = g.planes[d];
    auto& m = header.matrix[d];
    p.set_dimensions(m);
    auto model = train(native, p);
    std::copy(model.palette.begin(), model.palette.end(), m.palette);
    m.dictionary = blob.size();
    blob.resize(blob.size() + sizeof(Dictionary));
    put(blob.data() + m.dictionary, model.decode);
    m.directory = blob.size();
    blob.resize(align(blob.size() + uint64_t(p.slabs() + 1) * 4));
    encode_scales(native, p, model, m, blob);
    for (uint32_t s = 0; s < p.slabs(); ++s) {
      const auto t = p.tile(s);
      auto offset = uint32_t(blob.size());
      if (encode_slab(native.data() + t.weight, row_scales(native.data() + t.scale), model.rank,
                      blob))
        offset |= kRaw;
      put(blob.data() + m.directory + s * 4, offset);
    }
    put(blob.data() + m.directory + p.slabs() * 4, uint32_t(blob.size()));
  }
  header.blob_bytes = blob.size();
  put(blob.data(), header);
}
uint32_t max_flat_blob_bytes(uint32_t h, uint32_t i) {
  return sizeof(Header) + Geometry(h, i).bytes;
}
void encode_flat(View native, uint32_t h, uint32_t i, Bytes& blob) {
  const Geometry g(h, i);
  need(native.size() == g.page && zero(native.subspan(g.bytes)),
       "invalid native V2 page or nonzero tail");
  Header header{kFlatMagic, kVersion, sizeof(Header), 0, h, i, g.bytes, g.page, {}};
  blob.clear();
  blob.reserve(sizeof(Header) + g.bytes);
  blob.resize(sizeof(Header));
  for (unsigned d = 0; d < 2; ++d) {
    const auto& p = g.planes[d];
    auto& m = header.matrix[d];
    p.set_dimensions(m);
    m.directory = blob.size();
    blob.insert(blob.end(), native.begin() + p.weights, native.begin() + p.scales);
    encode_flat_scales(native.subspan(p.scales, p.units() * 32), m, blob);
  }
  header.blob_bytes = blob.size();
  put(blob.data(), header);
}
mx_packet::PacketCounts decode(View blob, uint32_t h, uint32_t i, std::span<uint8_t> native) {
  Geometry g(h, i);
  need(blob.size() >= sizeof(Header), "invalid direct blob size");
  auto head = load<Header>(blob.data());
  const bool flat = head.magic == kFlatMagic;
  need((flat || head.magic == kMagic) && head.version == kVersion && head.header_bytes == sizeof(Header) &&
           head.blob_bytes == blob.size() && head.hidden == h && head.intermediate == i &&
           head.native_bytes == g.bytes && head.native_record_bytes == g.page &&
           native.size() == g.page,
       "direct header/geometry mismatch");
  need(blob.size() <= (flat ? sizeof(Header) + g.bytes : max_blob_bytes(h, i)),
       "invalid direct blob size");
  size_t pos = sizeof(Header);
  mx_packet::PacketCounts counts;
  for (unsigned d = 0; d < 2; ++d) {
    const auto& m = head.matrix[d];
    const auto& p = g.planes[d];
    need(m.rows == p.rows && m.cols == p.cols && m.stage_n64 == p.p && m.stage_k16 == p.q,
         "direct matrix geometry mismatch");
    if (flat) {
      pos = decode_flat_matrix(blob, p, m, pos, native);
      ++counts.packets;
      ++counts.raw_weights;
      counts.literal_scales += m.reserved == 0;
      continue;
    }
    need(!m.reserved && m.dictionary == pos && m.directory == pos + sizeof(Dictionary),
         "invalid direct matrix");
    auto directory_end = size_t(m.directory) + size_t(p.slabs() + 1) * 4;
    pos = align(directory_end);
    need(pos <= blob.size() && zero(blob.subspan(directory_end, pos - directory_end)),
         "invalid slab directory");
    auto dict = load<Dictionary>(blob.data() + m.dictionary);
    validate_dictionary(dict);
    pos = check_scale_layout(blob, p, m, pos);
    auto dir = blob.data() + m.directory;
    need((load<uint32_t>(dir) & ~15u) == pos, "invalid first slab offset");
    uint32_t limit = load<uint32_t>(dir + p.slabs() * 4);
    need(limit <= blob.size() && !(limit % 16), "invalid final slab offset");
    for (uint32_t u = p.units(); u-- > 0;) {
      auto t = p.tile(p.first_slab(u));
      if (decode_scales(blob, m, u, native.data() + t.scale)) counts.literal_scales += 2;
    }
    for (uint32_t s = p.slabs(); s-- > 0;) {
      auto t = p.tile(s);
      auto entry = load<uint32_t>(dir + s * 4), start = entry & ~15u,
           end = load<uint32_t>(dir + (s + 1) * 4) & ~15u;
      need(!(entry & 14) && start >= pos && start < end && end <= limit,
           "invalid slab boundary or tag");
      auto src = blob.subspan(start, end - start);
      auto* dest = native.data() + t.weight;
      ++counts.packets;
      if (entry & kRaw) {
        need(src.size() == kSlab, "invalid raw slab");
        std::memcpy(dest, src.data(), 512);
        ++counts.raw_weights;
      } else {
        SlabView slab(src);
        auto by_row = row_scales(native.data() + t.scale);
        for (unsigned v = 32; v-- > 0;) slab.vector(v, by_row, dict, dest + v * 16);
      }
    }
    pos = limit;
  }
  need(pos == blob.size(), "trailing direct blob bytes");
  std::fill(native.begin() + g.bytes, native.end(), 0);
  return counts;
}
}  // namespace dgpp::mx_direct
