#include "kernels/moe_mx_packet.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "loaders/mx_packet_format.hpp"

namespace dgpp {
namespace {
namespace mx = mx_packet;
constexpr int kWarps = 4, kThreads = 32 * kWarps, kBatch = 32;
constexpr unsigned kWarpMask = 0xffffffffu;
static_assert(mx::kLanes == 32 && mx::kPacketTiles == 16 && mx::kSlots == 256 && mx::kScaleIds == 4);

struct Batch { MxPacketDecode record[kBatch]; };

__device__ __forceinline__ void fail(uint32_t* error) {
  if ((threadIdx.x & 31) == 0) {
    if (error) atomicExch(error, 1u);
    else __trap();
  }
}

__device__ __forceinline__ bool contains(uint32_t offset, uint32_t count, uint32_t size) {
  return offset <= size && count <= size - offset;
}

struct NativeTile {
  uint32_t* weights;
  uint8_t* scales;
};

struct NativeProjection {
  uint32_t* weights;
  uint8_t* scales;
  unsigned tile_rows, native_tile_rows, row_base;

  __device__ __forceinline__ NativeTile tile(unsigned index) const {
    const unsigned kg = index / tile_rows;
    const unsigned nt = index % tile_rows + row_base;
    return {weights + (2 * kg * native_tile_rows + nt) * 128,
            scales + (kg * native_tile_rows + nt) * 32};
  }
};

// Turn four two-bit IDs into the byte selectors for a register palette lookup.
__device__ __forceinline__ unsigned selectors(unsigned ids) {
  ids &= 255;
  ids = (ids | (ids << 4)) & 0x0f0f;
  return (ids | (ids << 2)) & 0x3333;
}

__device__ __forceinline__ uint32_t scale_word(unsigned ids, uint32_t palette) {
  const unsigned lo = __byte_perm(palette, 0, selectors(ids));
  const unsigned hi = __byte_perm(palette, 0, selectors(ids >> 8));
  return lo | (hi << 4);
}

// One warp holds all indexed scales of its packet in two registers per lane.
// Each four lanes restore the 32 contiguous native scale bytes of a tile.
__device__ __forceinline__ unsigned indexed_scales(unsigned index, unsigned tiles, unsigned first_tile,
    const uint32_t* input, const NativeProjection& native, uint32_t palette) {
  if (index >= tiles * 4) return 0;
  const unsigned ids = input[index];
  const auto out = native.tile(first_tile + index / 4);
  reinterpret_cast<uint2*>(out.scales)[index % 4] =
      make_uint2(scale_word(ids, palette), scale_word(ids >> 16, palette));
  return ids;
}

__device__ __forceinline__ void raw_weights(unsigned lane, unsigned tiles, unsigned first_tile,
    const uint8_t* codes, const uint8_t* literal_scales, const NativeProjection& native) {
  for (unsigned t = 0; t < tiles; ++t) {
    const auto out = native.tile(first_tile + t);
    const auto* in = reinterpret_cast<const uint4*>(codes + t * mx::kTileWeightBytes);
    reinterpret_cast<uint4*>(out.weights)[lane] = in[lane];
    reinterpret_cast<uint4*>(out.weights + native.native_tile_rows * 128)[lane] = in[32 + lane];
    if (literal_scales && lane < 8)
      reinterpret_cast<uint32_t*>(out.scales)[lane] =
          reinterpret_cast<const uint32_t*>(literal_scales)[t * 8 + lane];
  }
}

// A warp fetches 512 bytes in one vector load per lane. Packet padding makes
// the last 16-byte load safe. The decoder can consume up to 256 bytes per
// output word (8 rounds). Keeping the following page ready removes global
// loads from the state/ballot/byte dependency chain.
__device__ __forceinline__ void stage_page(uint4* window, const uint8_t* stream, unsigned bytes,
                                            unsigned page, unsigned lane) {
  const unsigned pos = page * 512 + lane * 16;
  const uint4 value = pos < bytes ? *reinterpret_cast<const uint4*>(stream + pos) : make_uint4(0, 0, 0, 0);
  __syncwarp();  // The previous round's consuming lanes have finished reading this ring page.
  window[(page % 2) * 32 + lane] = value;
  __syncwarp();
}

template<bool RegisterRefill>
__device__ __forceinline__ bool decode_weights(unsigned lane, unsigned tiles, unsigned first_tile,
    const uint8_t* codes, unsigned code_bytes, unsigned scales_lo, unsigned scales_hi,
    const NativeProjection& native, const uint32_t* table, uint4* window) {
  unsigned state = reinterpret_cast<const uint32_t*>(codes)[lane];
  if (__any_sync(kWarpMask, state < mx::kLower || state >= (mx::kLower << 8))) return false;
  const uint8_t* stream = codes + 32 * sizeof(uint32_t);
  const unsigned bytes = code_bytes - 32 * sizeof(uint32_t);
  const unsigned lower_lanes = (1u << lane) - 1;
  unsigned cursor = 0, last_page = 0;
  stage_page(window, stream, bytes, 0, lane);
  for (unsigned t = 0; t < tiles; ++t) {
    const auto out = native.tile(first_tile + t);
    const unsigned scale_bank = t < 8 ? scales_lo : scales_hi;
    for (unsigned half = 0; half < 2; ++half) {
      uint32_t* slab = out.weights + half * native.native_tile_rows * 128;
      for (unsigned group = 0; group < 4; ++group) {
        if (cursor / 512 == last_page) stage_page(window, stream, bytes, ++last_page, lane);
        const unsigned pair = __shfl_sync(kWarpMask, scale_bank, 4 * (t % 8) + group);
        // Native word = group*32+lane. Its two logical rows differ by 8.
        // In the permuted scale ID word their indices differ by 2.
        const unsigned shift = (lane >> 4) * 16 + ((lane & 2) * 4 + (lane & 1) * 2);
        const unsigned ids = pair >> shift;
        const unsigned model0 = (ids & 3) * mx::kSlots;
        const unsigned model1 = ((ids >> 4) & 3) * mx::kSlots;
        unsigned word = 0;
        unsigned word_base = 0, reservoir = 0;
#pragma unroll
        for (unsigned slot = 0; slot < 8; ++slot) {
          if constexpr (RegisterRefill) {
            // The next three rounds consume at most 96 bytes. A warp's 32
            // aligned words cover at least 125 from the current byte. Fetch
            // before the table lookup, then extract by rank after the ballot.
            if (slot == 0 || slot == 3 || slot == 6) {
              word_base = cursor >> 2;
              reservoir = reinterpret_cast<const uint32_t*>(window)[(word_base + lane) % 256];
            }
          }
          const unsigned low = state & (mx::kSlots - 1);
          const unsigned entry = table[((slot & 2) ? model1 : model0) + low];
          word |= (entry & 15) << (slot * 4);
          state = (entry >> 16) * (state >> mx::kPrecision) + low - ((entry >> 8) & 255);
          const bool refill = state < mx::kLower;
          const unsigned mask = __ballot_sync(kWarpMask, refill);
          // Precision is eight. Every normalized input needs at most one
          // byte, in increasing lane order in the joint renormalization stream.
          if constexpr (RegisterRefill) {
            const unsigned pos = cursor + __popc(mask & lower_lanes);
            const unsigned source_word = __shfl_sync(kWarpMask, reservoir, (pos >> 2) - word_base);
            const unsigned byte = (source_word >> (8 * (pos % 4))) & 255;
            if (refill) state = (state << 8) | byte;
          } else if (refill) {
            const unsigned pos = cursor + __popc(mask & lower_lanes);
            state = (state << 8) | reinterpret_cast<const uint8_t*>(window)[pos % 1024];
          }
          cursor += __popc(mask);
        }
        slab[group * 32 + lane] = word;
      }
    }
  }
  return __all_sync(kWarpMask, state == mx::kLower) && cursor == bytes;
}

__device__ __forceinline__ bool invalid_entry(uint32_t e, unsigned slot) {
  const unsigned start = (e >> 8) & 255, freq = e >> 16;
  return (e & 255) > 15 || start > slot || freq > mx::kSlots - start || slot - start >= freq;
}

template<bool RegisterRefill>
__global__ void decode(const __grid_constant__ Batch batch, unsigned hidden, unsigned intermediate,
                       unsigned tiles, unsigned packets, uint32_t* error) {
  dgpp_pdl_wait();
  __shared__ __align__(16) uint32_t table[mx::kScaleIds * mx::kSlots];
  __shared__ uint4 windows[kWarps][64];
  const auto rec = batch.record[blockIdx.z];
  const auto& hdr = *reinterpret_cast<const mx::BlobHeader*>(rec.source);
  const unsigned projection = blockIdx.y;
  const auto& p = hdr.projection[projection];
  const unsigned matrix = hidden * intermediate;
  const unsigned native_bytes = matrix + matrix / 32 + matrix / 2 + matrix / 64;
  if (hdr.magic != mx::kBlobMagic || hdr.version != mx::kVersion ||
      hdr.header_bytes != sizeof(hdr) || hdr.blob_bytes != rec.source_bytes ||
      hdr.hidden != hidden || hdr.intermediate != intermediate || hdr.native_bytes != native_bytes ||
      hdr.native_record_bytes != ((native_bytes + mx::kPage - 1) & ~(mx::kPage - 1)) ||
      p.tiles != tiles || p.packets != packets || p.reserved[0] || p.reserved[1] || p.reserved[2] ||
      (p.table_offset & 15) || p.table_offset < sizeof(hdr) || !contains(p.table_offset, sizeof(table), hdr.blob_bytes) ||
      p.directory_offset != p.table_offset + sizeof(table) ||
      !contains(p.directory_offset, (packets + 1) * 4, hdr.blob_bytes)) {
    fail(error);
    return;
  }

  const auto* lut = reinterpret_cast<const uint4*>(rec.source + p.table_offset);
  bool bad_table = false;
  for (unsigned i = threadIdx.x; i < sizeof(table) / sizeof(uint4); i += kThreads) {
    const uint4 v = lut[i];
    reinterpret_cast<uint4*>(table)[i] = v;
    const unsigned slot = i * 4 % mx::kSlots;
    bad_table |= invalid_entry(v.x, slot) || invalid_entry(v.y, slot + 1) ||
                 invalid_entry(v.z, slot + 2) || invalid_entry(v.w, slot + 3);
  }
  if (__syncthreads_or(bad_table)) {
    fail(error);
    return;
  }

  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned packet = blockIdx.x * kWarps + warp;
  if (packet >= packets) return;
  const unsigned first_tile = packet * mx::kPacketTiles;
  const unsigned count = min(mx::kPacketTiles, tiles - first_tile);
  const auto* dir = reinterpret_cast<const uint32_t*>(rec.source + p.directory_offset);
  const unsigned start = dir[packet], end = dir[packet + 1];
  const unsigned directory_end = p.directory_offset + (packets + 1) * 4;
  const unsigned projection_end = projection == 2 ? hdr.blob_bytes : hdr.projection[projection + 1].table_offset;
  if (((start | end) & 15) || start < directory_end || end > hdr.blob_bytes || end > projection_end ||
      (packet == 0 && start - directory_end >= 16) ||
      (packet + 1 == packets && end != projection_end) || !contains(start, sizeof(mx::PacketHeader), end)) {
    fail(error);
    return;
  }
  const auto& packet_header = *reinterpret_cast<const mx::PacketHeader*>(rec.source + start);
  const unsigned flags = packet_header.flags;
  const bool literal = (flags & mx::kLiteralScales) != 0, raw = (flags & mx::kRawWeights) != 0;
  const unsigned code_bytes = packet_header.code_bytes, raw_bytes = count * mx::kTileWeightBytes;
  const unsigned prefix = sizeof(mx::PacketHeader) + count * (literal ? 32 : 16);
  if (packet_header.reserved[0] || packet_header.reserved[1] ||
      (flags != 0 && flags != mx::kRawWeights && flags != (mx::kRawWeights | mx::kLiteralScales)) ||
      (raw ? code_bytes != raw_bytes : (code_bytes < 32 * sizeof(uint32_t) || code_bytes > raw_bytes)) ||
      ((prefix + code_bytes + 15) & ~15u) != end - start) {
    fail(error);
    return;
  }
  const uint8_t* scales = rec.source + start + sizeof(mx::PacketHeader);
  const uint8_t* codes = rec.source + start + prefix;
  const bool down = projection == 2;
  const unsigned w2 = matrix + matrix / 32;
  const NativeProjection native{reinterpret_cast<uint32_t*>(rec.destination + (down ? w2 : 0)),
      rec.destination + (down ? w2 + matrix / 2 : matrix), (down ? hidden : intermediate) / 64,
      (down ? hidden : 2 * intermediate) / 64, projection == 1 ? intermediate / 64 : 0};
  unsigned scale_lo = 0, scale_hi = 0;
  if (!literal) {
    const uint32_t palette = *reinterpret_cast<const uint32_t*>(p.palette);
    if (palette & 0xf0f0f0f0u) { fail(error); return; }
    const auto* packed_ids = reinterpret_cast<const uint32_t*>(scales);
    scale_lo = indexed_scales(lane, count, first_tile, packed_ids, native, palette);
    scale_hi = indexed_scales(lane + 32, count, first_tile, packed_ids, native, palette);
  }
  if (raw) raw_weights(lane, count, first_tile, codes, literal ? scales : nullptr, native);
  else if (!decode_weights<RegisterRefill>(lane, count, first_tile, codes, code_bytes, scale_lo, scale_hi,
                                          native, table, windows[warp])) fail(error);
}
template<bool RegisterRefill>
void launch(std::span<const MxPacketDecode> records, int hidden, int intermediate,
            cudaStream_t stream, uint32_t* error) {
  if (records.empty()) return;
  const int64_t matrix = int64_t(hidden) * intermediate;
  if (hidden <= 0 || intermediate <= 0 || (hidden | intermediate) % 64 || matrix > INT_MAX / 2 ||
      (reinterpret_cast<uintptr_t>(error) & 3))
    throw std::invalid_argument("MX packet decode: invalid shard geometry or error flag alignment");
  for (const auto& r : records) {
    if (!r.source || !r.destination || r.source_bytes < sizeof(mx::BlobHeader) || r.source_bytes > UINT32_MAX ||
        ((reinterpret_cast<uintptr_t>(r.source) | reinterpret_cast<uintptr_t>(r.destination)) & 15))
      throw std::invalid_argument("MX packet decode: invalid record pointers or blob length");
  }
  const unsigned tiles = matrix / mx::kTileCodes;
  const unsigned packets = (tiles + mx::kPacketTiles - 1) / mx::kPacketTiles;
  while (!records.empty()) {
    const size_t count = std::min(records.size(), size_t(kBatch));
    Batch batch{};
    std::copy_n(records.begin(), count, batch.record);
    decode<RegisterRefill><<<dim3((packets + kWarps - 1) / kWarps, 3, count), kThreads, 0, stream>>>(
        batch, hidden, intermediate, tiles, packets, error);
    DGPP_CUDA_OK(cudaGetLastError());
    records = records.subspan(count);
  }
}
}  // namespace

void prepare_moe_mx_packet_decode() {
  cudaFuncAttributes attributes;
  DGPP_CUDA_OK(cudaFuncGetAttributes(&attributes, decode<false>));
}

void launch_moe_mx_packet_decode(std::span<const MxPacketDecode> records, int hidden, int intermediate,
                                 cudaStream_t stream, uint32_t* error) {
  launch<false>(records, hidden, intermediate, stream, error);
}

void launch_moe_mx_packet_register_refill_bench(std::span<const MxPacketDecode> records,
                                                int hidden, int intermediate, cudaStream_t stream, uint32_t* error) {
  launch<true>(records, hidden, intermediate, stream, error);
}

}  // namespace dgpp
