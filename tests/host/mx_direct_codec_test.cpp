#include "loaders/mx_direct_codec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

#include "loaders/mx_direct_format.hpp"

namespace {
using namespace dgpp::mx_direct;
using Bytes = std::vector<uint8_t>;
void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
template <class F>
void reject(F&& f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("invalid direct record accepted");
}
template <class T>
T get(const Bytes& b, size_t off) {
  T x;
  std::memcpy(&x, b.data() + off, sizeof(x));
  return x;
}
void test(unsigned h, unsigned i) {
  const auto m = h * i, n = m / 64 * 99, page = (n + 4095) / 4096 * 4096;
  std::mt19937 rng(7382);
  Bytes native(page), blob, rest(page, 0xaa);
  // Two distinct signed magnitude pairs per byte, including both signed zeros.
  // The many repeated pairs should produce coded slabs with no residual bits.
  for (auto [start, len] : {std::pair{0u, m}, std::pair{m + m / 32, m / 2}})
    for (unsigned k = 0; k < len; ++k)
      native[start + k] = uint8_t(((rng() & 0x88u) | ((k & 1) ? 0x23 : 0x00)));
  encode(native, h, i, blob);
  auto c = decode(blob, h, i, rest);
  check(native == rest && c.raw_weights == 0 && !c.literal_scales, "coded signed pairs");
  auto head = get<Header>(blob, 0);
  check(blob.size() % 16 == 0 && blob.size() <= max_blob_bytes(h, i) && head.header_bytes == 128,
        "charged header");
  for (auto& mat : head.matrix) {
    auto ns = mat.rows * mat.cols / 1024;
    unsigned first = get<uint32_t>(blob, mat.directory) & ~15u;
    auto corrupt = blob;
    corrupt[first + 448] ^= 1;
    reject([&] { decode(corrupt, h, i, rest); });
    corrupt = blob;
    corrupt[mat.directory] |= 2;
    reject([&] { decode(corrupt, h, i, rest); });
    corrupt = blob;
    corrupt[mat.dictionary] |= 8;
    reject([&] { decode(corrupt, h, i, rest); });
    corrupt = blob;
    corrupt[mat.directory + 4 * ns] ^= 16;
    reject([&] { decode(corrupt, h, i, rest); });
  }
  // Preserve all sixteen possible exponent nibbles. Uniform codes force raw
  // slabs in the same archive where an unusually skewed slab can still code.
  for (unsigned k = 0; k < n; ++k) native[k] = uint8_t(rng());
  std::fill_n(native.begin(), 512, 0x88);
  encode(native, h, i, blob);
  c = decode(blob, h, i, rest);
  check(native == rest && c.raw_weights > 0 && c.raw_weights < c.packets && c.literal_scales > 0,
        "mixed raw/encoded/literal-scale round trip");
  auto mixed = get<Header>(blob, 0);
  auto m0 = mixed.matrix[0];
  auto broken = blob;
  broken[m0.exception_groups + 4] ^= 1;
  reject([&] { decode(broken, h, i, rest); });
  if (page > n) {
    native.back() = 45;
    reject([&] { encode(native, h, i, blob); });
  }
}

// Independent scalar inverse of the GPU sidecar order, with source nibble
// positions counted from the least significant nibble of a native LE word.
uint32_t native_scale_word(uint16_t packed) {
  constexpr unsigned nibble[8]{0, 2, 1, 3, 4, 6, 5, 7};
  uint32_t native = 0;
  for (unsigned j = 0; j < 8; ++j)
    native |= uint32_t(7 + ((packed >> (2 * j)) & 3)) << (4 * nibble[j]);
  return native;
}
void test_flat(unsigned h, unsigned i) {
  const auto m = h * i, n = m / 64 * 99, page = (n + 4095) / 4096 * 4096;
  const std::array<unsigned, 2> w{0, m + m / 32}, s{m, w[1] + m / 2}, end{w[1], n};
  Bytes native(page), blob, rest(page);
  for (unsigned d = 0; d < 2; ++d) {
    for (unsigned j = w[d]; j < s[d]; ++j) native[j] = uint8_t(j * 13 + j / 512 + d);
    native[w[d]] = 0x08;
    native[w[d] + 1] = 0x80;
    native[w[d] + 2] = 0x88;
  }
  for (unsigned mask = 0; mask < 4; ++mask) {
    for (unsigned d = 0; d < 2; ++d) {
      for (unsigned pos = s[d]; pos < end[d]; pos += 4) {
        auto word = native_scale_word(uint16_t(0xd827 + (pos - s[d]) / 4));
        std::memcpy(native.data() + pos, &word, 4);
      }
      if (mask & (1u << d)) native[end[d] - 1] = d ? 0x76 : 0xb7;
    }
    encode_flat(native, h, i, blob);
    auto header = get<Header>(blob, 0);
    check(header.magic == kFlatMagic && header.version == 1 && header.header_bytes == 128 &&
              header.hidden == h && header.intermediate == i && header.native_bytes == n &&
              header.native_record_bytes == page && header.blob_bytes == blob.size() &&
              blob.size() <= max_flat_blob_bytes(h, i), "flat header and bound");
    size_t cursor = sizeof(Header);
    for (unsigned d = 0; d < 2; ++d) {
      const auto& mat = header.matrix[d];
      bool compact = !(mask & (1u << d));
      check(mat.rows == (d ? h : 2 * i) && mat.cols == (d ? i : h) &&
                mat.stage_n64 == (d ? std::gcd(h / 64, 4u) : 2) &&
                mat.stage_k16 == (d ? 4 : std::gcd(h / 16, 8u)), "flat stage geometry");
      check(mat.directory == cursor && cursor % 16 == 0 &&
                !std::memcmp(blob.data() + cursor, native.data() + w[d], s[d] - w[d]),
            "flat native weight order and sign bits");
      cursor += s[d] - w[d];
      check(mat.scale_base == cursor && cursor % 16 == 0 && mat.reserved == unsigned(compact) &&
                !mat.dictionary && !mat.exception_groups && !mat.literals && !mat.literal_count &&
                std::all_of(std::begin(mat.palette), std::end(mat.palette), [](auto x){ return !x; }),
            "flat scale plane addressing");
      if (compact) {
        for (unsigned j = 0; j < (end[d] - s[d]) / 4; ++j)
          check(get<uint16_t>(blob, cursor + j * 2) == uint16_t(0xd827 + j),
                "flat GPU scale word order");
      } else {
        check(!std::memcmp(blob.data() + cursor, native.data() + s[d], end[d] - s[d]),
              "flat whole-matrix scale fallback");
      }
      cursor += (end[d] - s[d]) / (compact ? 2 : 1);
    }
    check(cursor == blob.size() && cursor % 16 == 0, "flat trailing extent");
    std::fill(rest.begin(), rest.end(), 0xa5);
    auto counts = decode(blob, h, i, rest);
    check(native == rest && counts.packets == 2 && counts.raw_weights == 2 &&
              counts.literal_scales == unsigned(std::popcount(mask)), "flat exact V2 page");
  }
  check(blob.size() == max_flat_blob_bytes(h, i), "maximum flat frame");
  if (page > n) {
    native.back() = 1;
    reject([&] { encode_flat(native, h, i, blob); });
  }
}
void test_flat_invalid() {
  constexpr unsigned h = 64, i = 64, useful = h * i / 64 * 99;
  Bytes native((useful + 4095) / 4096 * 4096), blob, restored(native.size());
  std::fill_n(native.begin(), useful, 0x99);
  encode_flat(native, h, i, blob);
  auto damage = [&](auto change) {
    auto broken = blob;
    auto head = get<Header>(broken, 0);
    change(head);
    std::memcpy(broken.data(), &head, sizeof(head));
    reject([&] { decode(broken, h, i, restored); });
  };
  for (unsigned d = 0; d < 2; ++d) {
    for (auto member : {&Matrix::rows, &Matrix::cols, &Matrix::stage_n64, &Matrix::stage_k16,
                        &Matrix::dictionary, &Matrix::exception_groups, &Matrix::literals,
                        &Matrix::literal_count, &Matrix::reserved})
      damage([&](Header& x) { x.matrix[d].*member = 17; });
    for (auto member : {&Matrix::directory, &Matrix::scale_base}) {
      for (int diff : {-16, -1, 1, 16})
        damage([&](Header& x) { (x.matrix[d].*member) += diff; });
      damage([&](Header& x) { x.matrix[d].*member = UINT32_MAX; });
    }
    damage([&](Header& x) { x.matrix[d].palette[2] = 7; });
    damage([&](Header& x) { x.matrix[d].reserved = 0; });
  }
  damage([](Header& x) { x.magic = kMagic; });
  damage([](Header& x) { x.magic = 0; });
  damage([](Header& x) { x.blob_bytes += 16; });
  damage([](Header& x) { x.native_bytes--; });
  for (int diff : {-16, -1, 1, 16}) {
    auto broken = blob;
    auto head = get<Header>(broken, 0);
    broken.resize(blob.size() + diff);
    head.blob_bytes = broken.size();
    std::memcpy(broken.data(), &head, sizeof(head));
    reject([&] { decode(broken, h, i, restored); });
  }
  reject([&] { decode(blob, h, i, std::span(restored).first(useful)); });
  reject([&] { decode(std::span(blob).first(127), h, i, restored); });
  // Check the complete allowed nibble range in every position, including a
  // single late exception after the encoder has already packed earlier words.
  const unsigned off = h * i + h * i / 32 - 4;
  for (unsigned j = 0; j < 8; ++j) for (unsigned x = 0; x < 16; ++x) {
    auto word = (0x99999999u & ~(15u << (4*j))) | (x << (4*j));
    std::memcpy(native.data() + off, &word, 4);
    encode_flat(native, h, i, blob);
    const auto head = get<Header>(blob, 0);
    check(head.matrix[0].reserved == unsigned(x >= 7 && x <= 10) &&
              head.matrix[1].reserved == 1, "flat nibble range or projection independence");
    decode(blob, h, i, restored);
    check(restored == native, "flat single outlier round trip");
  }
}
}  // namespace
int main() {
  try {
    test(320, 192);
    test(256, 128);
    check(native_scale_word(0xd827) == 0xa987789a, "flat golden word");
    test_flat(320, 192);
    test_flat(1024, 8192);  // W13 covers every possible packed 16-bit scale word.
    test_flat_invalid();
    reject([] { (void)max_blob_bytes(65, 64); });
    reject([] { (void)max_flat_blob_bytes(64, 63); });
    check(max_blob_bytes(5120, 1152) == 9335568, "production size bound");
    check(max_flat_blob_bytes(5120, 1152) == 9123968, "production flat size bound");
    std::puts(
        "MXD1 exact native signs and scales, both CTA shapes, raw/coded slabs, corrupt frames and "
        "page bound passed");
    std::puts("MXF1 exact raw signs, all 65536 packed scale words, mixed planes, canonical offsets and V2 tail passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
