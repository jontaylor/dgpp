// The input here is packed from independent logical (row,K) coordinates.
// A wrong scale association could survive an encoder/decoder round trip, so
// also check the trained probability of the known symbol for every exponent.
#include "loaders/mx_packet_codec.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "loaders/mx_packet_format.hpp"

namespace {
using namespace dgpp::mx_packet;
using Bytes = std::vector<uint8_t>;
constexpr unsigned H = 320, I = 192, M = H * I;
constexpr unsigned allocation = 99 * M / 64, page = (allocation + 4095) / 4096 * 4096;
constexpr std::array<uint8_t, 4> palette{1, 5, 10, 15};
void check(bool v, const char* why) {
  if (!v) throw std::runtime_error(why);
}
template <class T>
T at(const Bytes& b, size_t off) {
  T v;
  std::memcpy(&v, b.data() + off, sizeof(v));
  return v;
}
void nibble(uint8_t* dst, unsigned shift, uint8_t value) {
  *dst = (*dst & ~(15u << shift)) | (value << shift);
}
unsigned symbol(unsigned projection, unsigned id) {
  return (projection * 7 + id * 3 + 1) % 16;
}

Bytes source() {
  Bytes native(page);
  for (unsigned d = 0; d < 3; ++d) {
    unsigned rows = d == 2 ? H : I, cols = d == 2 ? I : H;
    unsigned stride = d == 2 ? H : 2 * I;
    uint8_t* weights = native.data() + (d == 2 ? M + M / 32 : 0);
    uint8_t* scales = native.data() + (d == 2 ? M + M / 32 + M / 2 : M);
    for (unsigned r = 0; r < rows; ++r) {
      unsigned n = r + (d == 1 ? I : 0);
      for (unsigned k = 0; k < cols; ++k) {
        auto id = ((r >> 3) ^ (r >> 1) ^ r ^ (k / 32)) % 4;
        auto j = n / 64 * 64 + (n % 8) * 8 + (n % 64) / 8;
        auto perm = j % 4 == 1 ? j + 1 : j % 4 == 2 ? j - 1 : j;
        if (k % 32 == 0) {
          auto idx = k / 32 * stride + perm;
          nibble(scales + idx / 8 * 4 + idx % 4, idx & 4, palette[id]);
        }
        unsigned w = ((k / 16) * (stride / 64) + n / 64) * 128 + ((n % 8) * 4 + (k % 8) / 2) * 4 +
                     (n % 64) / 16;
        unsigned concat = ((n % 16) / 8) * 4 + (k % 16) / 8 * 2 + k % 2;
        unsigned slot = (concat % 2) * 4 + concat / 2;
        nibble(weights + 4 * w + slot / 2, (slot % 2) * 4, symbol(d, id));
      }
    }
  }
  return native;
}
void reject(const Bytes& blob) {
  Bytes decoded(page);
  try {
    (void)decode(blob, H, I, decoded);
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("corrupt blob accepted");
}
void test() {
  Bytes native = source(), blob, decoded(page, 0xa5);
  encode(native, H, I, blob);
  auto counts = decode(blob, H, I, decoded);
  check(decoded == native && counts.packets == 6 && !counts.raw_weights,
        "compressed round-trip or tail packet");
  auto header = at<BlobHeader>(blob, 0);
  for (unsigned d = 0; d < 3; ++d) {
    const auto& p = header.projection[d];
    check(p.tiles == 30 && p.packets == 2 && std::equal(palette.begin(), palette.end(), p.palette),
          "geometry/palette");
    for (unsigned id = 0; id < 4; ++id) {
      unsigned count = 0;
      for (unsigned slot = 0; slot < 256; ++slot) {
        auto entry = at<uint32_t>(blob, p.table_offset + 4 * (id * 256 + slot));
        count += (entry & 15) == symbol(d, id);
      }
      check(count == 241, "conditioning differs from logical weights and scales");
    }
  }
  auto p = header.projection[1];
  auto offset = at<uint32_t>(blob, p.directory_offset);
  for (auto addr :
       {size_t(0), size_t(p.table_offset), size_t(p.directory_offset), size_t(offset + 8)}) {
    Bytes corrupt = blob;
    corrupt[addr] ^= 1;
    reject(corrupt);
  }
  Bytes corrupt = blob;
  std::fill_n(corrupt.begin() + offset + sizeof(PacketHeader) + 16 * kPacketTiles, 4, 0);
  reject(corrupt);
  corrupt = blob;
  corrupt.pop_back();
  reject(corrupt);

  // One exponent in the long packet requires a complete native literal. The
  // other five packets retain the indexed representation, including tails.
  native[M] ^= 1;
  encode(native, H, I, blob);
  counts = decode(blob, H, I, decoded);
  check(native == decoded && counts.literal_scales == 1 && counts.raw_weights == 1,
        "rare scale escape");
  native = source();
  std::mt19937 rng(19);
  for (auto range : {std::pair{0u, M}, std::pair{M + M / 32, M / 2}})
    for (unsigned j = 0; j < range.second; ++j) native[range.first + j] = uint8_t(rng());
  encode(native, H, I, blob);
  counts = decode(blob, H, I, decoded);
  check(native == decoded && counts.raw_weights == 6 && !counts.literal_scales,
        "literal weights with indexed scales");
  native.back() = 1;
  try {
    encode(native, H, I, blob);
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("invalid native page tail accepted");
}
}  // namespace
int main() {
  try {
    test();
    std::puts(
        "MX native swizzles, conditioning, packet tails, literals and malformed input passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
