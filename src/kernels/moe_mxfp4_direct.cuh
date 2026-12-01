#pragma once

#include <cuda_runtime.h>

#include "kernels/moe_fp4_layout.cuh"
#include "loaders/mx_direct_format.hpp"

namespace dgpp::mx4direct {
inline constexpr int kHidden = 5120, kIntermediate = 1152;
inline constexpr size_t kW13Bytes = size_t(kHidden) * kIntermediate;
inline constexpr size_t kNativeBytes = kW13Bytes * 3 * 33 / 64;
inline constexpr size_t kRecordBytes = (kNativeBytes + 4095) & ~size_t(4095);

// Admission authenticates and validates the entire direct record before issuing a
// binding. Also check the physical allocation bounds here, including its exact
// length, so a stale descriptor cannot be treated as an ordinary weight pointer.
__device__ __forceinline__ void require(bool ok) {
  if (!ok) __trap();
}

struct Projection {
  const uint8_t* blob;
  const uint8_t* dictionary;
  const uint32_t* directory;
  const uint16_t* scale_base;
  const mx_direct::ScaleExceptions* exception_groups;
  const uint32_t* literals;
  uint32_t bytes, palette, literal_count;
  bool down;
};

__device__ __forceinline__ const mx_direct::Header& checked_header(const uint8_t* blob, size_t bytes,
                                                                   bool down) {
  require(blob && !(reinterpret_cast<uintptr_t>(blob) & 15) && bytes >= sizeof(mx_direct::Header) &&
          bytes <= UINT32_MAX);
  const auto& h = *reinterpret_cast<const mx_direct::Header*>(blob);
  require(h.version == mx_direct::kVersion &&
          h.header_bytes == sizeof(h) && h.blob_bytes == bytes &&
          h.hidden == kHidden && h.intermediate == kIntermediate &&
          h.native_bytes == kNativeBytes && h.native_record_bytes == kRecordBytes);
  const auto& m = h.matrix[down];
  require(m.rows == (down ? kHidden : 2 * kIntermediate) && m.cols == (down ? kIntermediate : kHidden) &&
          m.stage_n64 == (down ? 4 : 2) && m.stage_k16 == (down ? 4 : 8));
  return h;
}

struct FlatProjection {
  const uint8_t* codes;
  const uint8_t* scales;
  bool compact;
};

__device__ __forceinline__ FlatProjection flat_projection(const uint8_t* blob,
                                                          const mx_direct::Header& h, bool down) {
  const auto& m = h.matrix[down];
  const bool compact = m.reserved == mx_direct::kFlatCompactScales;
  constexpr unsigned w13 = kW13Bytes;
  const unsigned code_bytes = down ? w13 / 2 : w13;
  const bool compact13 = h.matrix[0].reserved == mx_direct::kFlatCompactScales;
  const unsigned start = sizeof(h) + (down ? w13 + ((w13 / 32) >> compact13) : 0);
  const unsigned end = start + code_bytes + ((code_bytes / 32) >> compact);
  require(h.matrix[0].reserved <= mx_direct::kFlatCompactScales &&
          m.reserved <= mx_direct::kFlatCompactScales && m.directory == start &&
          m.scale_base == start + code_bytes && end <= h.blob_bytes &&
          (down ? end == h.blob_bytes : end == h.matrix[1].directory));
  return {blob + m.directory, blob + m.scale_base, compact};
}

// In each compact byte, bits 0:1 and 4:5 belong to one native byte,
// and bits 2:3 and 6:7 belong to the next. Add seven to each native nibble.
__device__ __forceinline__ uint32_t expand_flat_scale(uint16_t packed) {
  const unsigned ids = packed;
  const unsigned spread = (ids | (ids << 8)) & 0x00ff00ff;
  return ((spread & 0x00330033) | ((spread & 0x00cc00cc) << 6)) + 0x77777777;
}

__device__ __forceinline__ uint32_t flat_scale_word(const uint8_t* scales, int rows, int row,
                                                   int k32, int group) {
  const int word = (k32 * rows + row) / 8 + group;
  return expand_flat_scale(reinterpret_cast<const uint16_t*>(scales)[word]);
}

// The first code_bytes / 512 vector owners also copy a full native scale
// vector each. Both source planes and both destination planes are coalesced.
__device__ __forceinline__ void materialize_flat(const FlatProjection& p, unsigned vector,
                                                 unsigned code_bytes, uint8_t* native) {
  reinterpret_cast<uint4*>(native)[vector] = reinterpret_cast<const uint4*>(p.codes)[vector];
  if (vector >= code_bytes / (32 * sizeof(uint4))) return;
  auto* scales = reinterpret_cast<uint4*>(native + code_bytes);
  if (p.compact) {
    const auto ids = reinterpret_cast<const uint64_t*>(p.scales)[vector];
    scales[vector] = {expand_flat_scale(ids), expand_flat_scale(ids >> 16),
                      expand_flat_scale(ids >> 32), expand_flat_scale(ids >> 48)};
  } else {
    scales[vector] = reinterpret_cast<const uint4*>(p.scales)[vector];
  }
}

__device__ __forceinline__ Projection projection(const uint8_t* blob, const mx_direct::Header& h,
                                                 bool down) {
  require(h.magic == mx_direct::kMagic);
  const auto& m = h.matrix[down];
  const unsigned bytes = h.blob_bytes;
  const unsigned slabs = (down ? 1 : 2) * (kHidden / 64) * (kIntermediate / 16);
  auto fits = [&](unsigned offset, uint64_t size) { return uint64_t(offset) + size <= bytes; };
  require(!(m.directory & 3) && !(m.dictionary & 3) && !(m.scale_base & 1) &&
          fits(m.directory, 4 * (slabs + 1)) && fits(m.dictionary, 1024) &&
          fits(m.scale_base, 16 * (slabs / 2)));
  if (m.literal_count)
    require(m.literal_count <= slabs / 2 && !(m.exception_groups & 3) && !(m.literals & 3) &&
            fits(m.exception_groups, sizeof(mx_direct::ScaleExceptions) * ((slabs / 2 + 31) / 32)) &&
            fits(m.literals, 32ULL * m.literal_count));
  return {blob, blob + m.dictionary, reinterpret_cast<const uint32_t*>(blob + m.directory),
          reinterpret_cast<const uint16_t*>(blob + m.scale_base),
          reinterpret_cast<const mx_direct::ScaleExceptions*>(blob + m.exception_groups),
          reinterpret_cast<const uint32_t*>(blob + m.literals), uint32_t(bytes),
          *reinterpret_cast<const uint32_t*>(m.palette), m.literal_count, down};
}

__device__ __forceinline__ Projection projection(const uint8_t* blob, size_t bytes, bool down) {
  return projection(blob, checked_header(blob, bytes, down), down);
}

// Spread four two-bit palette IDs to byte-permutation selectors.
__device__ __forceinline__ unsigned selectors(unsigned ids) {
  ids &= 255;
  unsigned v = (ids | (ids << 4)) & 0x0f0f;
  return (v | (v << 2)) & 0x3333;
}

__device__ __forceinline__ uint32_t scale_word(const Projection& p, int unit, int group) {
  if (p.literal_count) {
    const auto& e = p.exception_groups[unit / 32];
    const unsigned bit = 1u << (unit & 31);
    if (e.mask & bit) {
      const uint64_t index = uint64_t(e.first_literal) + __popc(e.mask & (bit - 1));
      require(index < p.literal_count);
      return p.literals[index * 8 + group];
    }
  }
  const unsigned ids = p.scale_base[unit * 8 + group];
  return __byte_perm(p.palette, 0, selectors(ids)) |
         (__byte_perm(p.palette, 0, selectors(ids >> 8)) << 4);
}

// One full warp owns the slab. Only lengths participate in this eight-lane
// prefix; no lane waits for another lane's decoded symbols.
__device__ __forceinline__ unsigned suffix_bits(const uint8_t* record, unsigned extent,
                                               unsigned flags, int lane) {
  const unsigned more = flags >> 16;
  const unsigned length = __popc(more) + __popc(more & flags);
  unsigned sum = length;
#pragma unroll
  for (int distance = 1; distance < 8; distance *= 2) {
    const unsigned previous = __shfl_up_sync(0xffffffff, sum, distance, 8);
    if ((lane & 7) >= distance) sum += previous;
  }
  const unsigned prefixes = *reinterpret_cast<const uint32_t*>(record + 448);
  const unsigned group = lane / 8;
  const unsigned start = group ? (prefixes >> (10 * (group - 1))) & 1023 : 0;
  const unsigned bit = start + sum - length;
  if (!length) return 0;
  const unsigned offset = 452 + (bit / 32) * 4;
  require(offset + 8 <= extent);
  const auto* words = reinterpret_cast<const uint32_t*>(record + offset);
  return __funnelshift_r(words[0], words[1], bit & 31);
}

__device__ __forceinline__ uint4 decode_vector(const uint8_t* record, unsigned extent, int lane,
                                              uint32_t scales, const uint8_t* dictionary) {
  const uint64_t base = reinterpret_cast<const uint64_t*>(record)[lane];
  const unsigned flags = reinterpret_cast<const uint32_t*>(record + 256)[lane];
  const unsigned signs = reinterpret_cast<const uint16_t*>(record + 384)[lane];
  const unsigned more = flags >> 16, longest = more & flags;
  const unsigned suffix = suffix_bits(record, extent, flags, lane);
  const unsigned high_suffix = suffix >> __popc(more);
  uint4 result;
#pragma unroll
  for (int word = 0; word < 4; ++word) {
    uint32_t packed = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int j = 4 * word + b;
      const unsigned nibble = (base >> (4 * j)) & 15;
      const unsigned bit = 1u << j;
      unsigned rank = (nibble & 7) | (((flags >> j) & 1) << 3);
      if (more & bit) {
        const unsigned lo = (suffix >> __popc(more & (bit - 1))) & 1;
        const unsigned hi = (high_suffix >> __popc(longest & (bit - 1))) & 1;
        rank = (flags & bit) ? 32 + 4 * (nibble & 7) + lo + 2 * hi : 16 + 2 * (nibble & 7) + lo;
      }
      // The four contiguous native words belong to row groups 0,16,32,48
      // within this slab. Odd bytes add eight rows. The lane's group of
      // eight permuted scale channels is already in the single scales word.
      const int pn = fp4_layout::swap_scale_pair(2 * word + (b & 1));
      const unsigned scale = (scales >> (8 * (pn & 3) + (pn & 4))) & 15;
      const unsigned value = dictionary[scale * 64 + rank] | (nibble & 8) | (((signs >> j) & 1) << 7);
      packed |= value << (b * 8);
    }
    reinterpret_cast<uint32_t*>(&result)[word] = packed;
  }
  return result;
}

// n64 and k16 are absolute coordinates in the prepared W13 or W2 matrix.
// The even K16 warp alone publishes its N64/K32 scale unit.
__device__ __forceinline__ int stage_index(bool down, int n64, int k16) {
  return down ? (n64 / 4) * (kIntermediate / 64) + k16 / 4
              : (n64 / 2) * (kHidden / 128) + k16 / 8;
}

template <bool Down>
__device__ __forceinline__ void prefetch_slab(const Projection& p, int n64, int k16, int lane) {
  const int stage = stage_index(Down, n64, k16);
  const int local = Down ? (k16 % 4) * 4 + n64 % 4 : (k16 % 8) * 2 + n64 % 2;
  const unsigned offset = (p.directory[stage * 16 + local] & ~15u) + lane * 16;
  if (offset < p.bytes) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.blob + offset));
}

template <bool ToShared = false, bool Down = false>
__device__ __forceinline__ void decode_slab(const Projection& p, int n64, int k16, int lane,
                                            uint4* dst, uint8_t* scale_dst,
                                            const uint8_t* shared_dictionary = nullptr) {
  const bool down = ToShared ? Down : p.down;
  const int stage = stage_index(down, n64, k16);
  const int local_n = down ? n64 % 4 : n64 % 2;
  const int local_k = down ? k16 % 4 : k16 % 8;
  const int width = down ? 4 : 2;
  const int slab = stage * 16 + local_k * width + local_n;
  const int unit = stage * 8 + (local_k / 2) * width + local_n;
  const auto* dir = p.directory;
  const unsigned entry = dir[slab], start = entry & ~15u, end = dir[slab + 1] & ~15u;
  const bool raw = entry & mx_direct::kRaw;
  require((entry & 15) == unsigned(raw) && end <= p.bytes && end > start &&
          (raw ? end - start == 512 : (end - start >= 464 && end - start < 512)));
  const auto* record = p.blob + start;
  if (raw) {
    const auto* src = reinterpret_cast<const uint4*>(record) + lane;
    if constexpr (ToShared) {
      const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src));
    } else {
      *dst = *src;
    }
    if ((k16 & 1) || (lane & 3)) return;
  }
  const unsigned scales = scale_word(p, unit, lane / 4);
  if (!(k16 & 1) && !(lane & 3))
    reinterpret_cast<uint32_t*>(scale_dst)[lane / 4] = scales;
  if (!raw) *dst = decode_vector(record, end - start, lane, scales,
                                 ToShared ? shared_dictionary : p.dictionary);
}

}  // namespace dgpp::mx4direct
