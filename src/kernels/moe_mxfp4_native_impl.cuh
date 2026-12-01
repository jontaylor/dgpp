#pragma once

// Shared implementation for native MXFP4 expert prefill and kernel diagnostics.
#include <stdexcept>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/moe_fp4_layout.cuh"
#include "kernels/moe_mxfp4_direct.cuh"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/pdl.cuh"

namespace dgpp::mx4native {
// Benchmark ablations; every combination preserves native accumulators.
enum ScheduleBits {
  kSingleBarrier = 1,
  kSkipEmptyRows = 2,
  kWeightReuse = 4,
  kPrefetchWeights = 8,
  kOnePrefetchLine = 16,
};
namespace {
constexpr int kThreads = 128, kStages = 3;

template <int BM, int BN, bool WideWarps = false>
struct Tile {
  static constexpr int warps = BM == 16 ? (BN < 16 ? 1 : BN / 16) : (WideWarps ? 8 : 4);
  static constexpr int threads = warps * 32;
  static constexpr int bk = BM == 16 && BN == 8 ? 512 : BM == 16 && BN == 16 ? 256 : 64;
  static constexpr int stride = bk + 16;
};

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
               "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void commit() {
  asm volatile("cp.async.commit_group;");
}
template <int Count>
__device__ __forceinline__ void wait_pending() {
  asm volatile("cp.async.wait_group %0;" ::"n"(Count));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                    uint32_t as, uint32_t bs) {
  // PTX/CUTLASS SM120 scale layout: A scale row = lane/4 + 8*(lane%2),
  // B scale row = lane/4; the byte/thread selectors are both zero.
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
      "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(as),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)), "r"(bs),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ float swiglu_bf16(float gate, float up, float limit) {
  const float g = gate > limit ? limit : gate;
  const float clamped = fminf(fmaxf(up, -limit), limit);
  const uint16_t silu = float_to_bf16_bits(g * (1.f / (1.f + expf(-g))));
  return bf16_bits_to_float(float_to_bf16_bits(bf16_bits_to_float(silu) * clamped));
}

// Eight adjacent lanes quantize one row's 32-element scale group.
__device__ __forceinline__ void quantize_four(const float (&values)[4], uint8_t* codes,
                                              uint8_t* scale) {
  float maximum =
      fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])), fmaxf(fabsf(values[2]), fabsf(values[3])));
  const unsigned active = __activemask();
#pragma unroll
  for (int offset = 4; offset; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, offset, 8));

  // Exactly ceil(log2(amax / 448)) from IEEE bits, without log2 rounding
  // at the exponent boundary. Zero groups use scale byte zero and zero codes.
  const int biased = static_cast<int>((__float_as_uint(maximum) >> 23) & 255);
  const float threshold = __uint_as_float((static_cast<unsigned>(biased) << 23) | 0x600000u);
  const int exponent = max(-127, biased - 135 + (maximum > threshold));
  const float inverse = __uint_as_float(static_cast<unsigned>(127 - exponent) << 23);
  const uint16_t lo = __nv_cvt_float2_to_fp8x2(
      make_float2(values[0] * inverse, values[1] * inverse), __NV_SATFINITE, __NV_E4M3);
  const uint16_t hi = __nv_cvt_float2_to_fp8x2(
      make_float2(values[2] * inverse, values[3] * inverse), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint32_t*>(codes) =
      static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  if ((threadIdx.x & 7) == 0) *scale = static_cast<uint8_t>(exponent + 127);
}

template <typename Out, int BM, int BN, bool PackedPipeline = false, bool MatrixLoads = false,
          bool WideWarps = false, int Stages = 3, bool StageScales = false,
          bool ColumnScales = false, int Schedule = 0, bool SupportsViews = false,
          bool Paired = false, bool Verify = false, bool Direct = false>
__global__ __launch_bounds__((Tile<BM, BN, WideWarps>::threads), (Direct && BM == 128 ? 2 : 0))
void mxfp8_gemm_kernel(
    const uint8_t* a, const uint8_t* a_scales, const uint8_t* w, const uint8_t* w_scales, Out* out,
    int m, int n, int k, size_t out_stride, const MoeSegment* segs, const MoeExpertView* views,
    int which, const int32_t* act_rows = nullptr, const MoeTile* tiles = nullptr,
    const int32_t* tile_count = nullptr, int tile_capacity = 0, uint8_t* output_scales = nullptr,
    float limit = 0.f, const int32_t* packet = nullptr, const uint64_t* bindings = nullptr) {
  dgpp_pdl_wait();
  if constexpr (Direct) {
    constexpr bool down = std::is_same_v<Out, float>;
    n = down ? mx4direct::kHidden : mx4direct::kIntermediate;
    k = down ? mx4direct::kIntermediate : mx4direct::kHidden;
    if constexpr (Paired) out_stride = n;
  }
  constexpr int kStages = Stages;
  constexpr int threads = Tile<BM, BN, WideWarps>::threads;
  constexpr int BK = Tile<BM, BN, WideWarps>::bk, stride = Tile<BM, BN, WideWarps>::stride;
  constexpr int warp_m = BM == 16 || (Schedule & kWeightReuse) ? 1 : 2,
                warp_n = Tile<BM, BN, WideWarps>::warps / warp_m;
  constexpr int MT = BM / warp_m / 16, NT = BN / warp_n / 8;
  static_assert(!StageScales || BK == 64, "staged scales require two K32 groups");
  static_assert(!ColumnScales || StageScales, "column scales require staged loads");
  constexpr int wstride = PackedPipeline ? BK / 2 + 16 : stride;
  constexpr int data_bytes = BM * stride + BN * wstride;
  constexpr int slot_bytes = data_bytes + (StageScales ? (BM + BN) * 4 : 0);
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int m_tiles = (m + BM - 1) / BM;
  // A paired CTA computes 64 gate and 64 up columns for the same rows.
  constexpr int output_cols = Paired ? BN / 2 : BN;
  static_assert(!Paired || (BN == 128 && SupportsViews && StageScales && PackedPipeline));
  static_assert(!Direct || (!Verify && BN == 128 && BK == 64 && StageScales && PackedPipeline));
  const int nt = (n + output_cols - 1) / output_cols;
  MoeSegment seg{};
  MoeExpertView view{};
  bool mxd1 = false, compact_scales = false;
  // Prepared slabs use only the first BN*BK/2 bytes of the padded B stage.
  // Put the immutable per-CTA lookup data in the remaining shared memory.
  uint8_t* dictionary = smem + BM * stride + BN * BK / 2;
  auto* direct = reinterpret_cast<mx4direct::Projection*>(dictionary + 1024);
  static_assert(!Direct || BN * wstride - BN * BK / 2 >= 1024 + sizeof(*direct));
  int m0, n0;
  if constexpr (Verify) {
    // Same eight-slot packet for captured hits and host-prepared miss waves.
    // A masked block may have a live fallback binding but no live route.
    constexpr int capacity = 64 * 6, block_slots = 8, experts = 384;
    const int tile = blockIdx.y;
    const auto* expert_ids = packet + capacity * block_slots;
    if (tile * block_slots >= expert_ids[capacity]) return;
    const int expert = expert_ids[tile];
    act_rows = packet + tile * block_slots;
    if (expert < 0 || act_rows[0] >= m * 6) return;
    const bool live = lane < block_slots && act_rows[lane] < m * 6;
    seg.rows = __popc(__ballot_sync(0xffffffff, live));
    const auto* binding = bindings + ((Paired ? 0 : experts) + expert) * 3;
    view.payload = reinterpret_cast<const uint8_t*>(binding[0]);
    view.fp4_scales = reinterpret_cast<const uint8_t*>(binding[1]);
    view.fp4_packed_rows = Paired ? 2 * n : n;
    view.fp4_mx_nibbles = true;
    m0 = 0;
    n0 = blockIdx.x * output_cols;
  } else {
    const int work = tiles ? int(blockIdx.x) / nt : 0;
    if (tiles && work >= *tile_count) return;
    seg = segs[tiles ? tiles[work].seg : blockIdx.y];
    const int segment_tiles = (seg.rows + BM - 1) / BM;
    const int local = tiles ? (tiles[work].m0 / BM) * nt + int(blockIdx.x) % nt : 0;
    m0 = (tiles ? local % segment_tiles : int(blockIdx.x) % m_tiles) * BM;
    n0 = (tiles ? local / segment_tiles : int(blockIdx.x) / m_tiles) * output_cols;
    if (m0 >= seg.rows) return;
    if constexpr (Direct) {
      const auto* binding = bindings + seg.expert * 3;
      constexpr bool down = std::is_same_v<Out, float>;
      view.fp4_packed_rows = down ? n : 2 * n;
      view.fp4_packed_row0 = !Paired && !down && which == 1 ? n : 0;
      if (binding[2] == 0) {
        view.payload = reinterpret_cast<const uint8_t*>(binding[0]);
        view.fp4_scales = reinterpret_cast<const uint8_t*>(binding[1]);
        view.fp4_mx_nibbles = true;
      } else {
        mx4direct::require(binding[2] == 1);
        const auto* blob = reinterpret_cast<const uint8_t*>(binding[0]);
        const auto& h = mx4direct::checked_header(blob, binding[1], down);
        if (h.magic == mx_direct::kFlatMagic) {
          const auto p = mx4direct::flat_projection(blob, h, down);
          view.payload = p.codes;
          view.fp4_scales = p.scales;
          compact_scales = p.compact;
        } else {
          const auto p = mx4direct::projection(blob, h, down);
          for (int i = tid; i < 256; i += threads)
            reinterpret_cast<uint32_t*>(dictionary)[i] = reinterpret_cast<const uint32_t*>(p.dictionary)[i];
          if (tid == 0) *direct = p;
          mxd1 = true;
          __syncthreads();
        }
      }
    } else {
      view = views[seg.expert * 3 + which];
    }
  }
  m = seg.rows;
  auto input_row = [&](int row) {
    const int index = act_rows ? act_rows[seg.row0 + row] : seg.row0 + row;
    if constexpr (Verify && Paired) return index / 6;
    return index;
  };
  w = view.payload;
  w_scales = view.fp4_scales;
  const bool prepared = Direct || Verify || Paired || (SupportsViews && view.fp4_packed_rows);
  // A resident pair uses the single prepared W13 slab and scale table.
  auto physical_row = [&](int tile_row) {
    return n0 + (Paired ? tile_row % output_cols + tile_row / output_cols * n : tile_row);
  };
  auto weight_ptr = [&](int row, int code) -> const uint8_t* {
    if constexpr (SupportsViews) {
      if (view.fp4_chunks) {
        const int width = view.fp4_chunk_width;
        const int chunk = view.fp4_chunk_columns ? code / width : row / width;
        return view.fp4_chunks[chunk] + view.fp4_chunk_payload +
               (view.fp4_chunk_columns ? size_t(row) * (width / 2) + (code % width) / 2
                                       : size_t(row % width) * (k / 2) + code / 2);
      }
    }
    return w + size_t(row) * (k / 2) + code / 2;
  };
  auto weight_scale = [&](int row, int code) -> uint8_t {
    if constexpr (SupportsViews) {
      if (view.fp4_chunks) {
        const int width = view.fp4_chunk_width;
        const int chunk = view.fp4_chunk_columns ? code / width : row / width;
        const auto* scales = view.fp4_chunks[chunk] + view.fp4_chunk_scales;
        return scales[view.fp4_chunk_columns ? size_t(row) * (width / 32) + code % width / 32
                                             : size_t(row % width) * (k / 32) + code / 32];
      }
    }
    return w_scales[size_t(row) * (k / 32) + code / 32];
  };
  out += size_t(seg.row0) * out_stride;
  const int row_base = (warp / warp_n) * (BM / warp_m);
  const int col_base = (warp % warp_n) * (BN / warp_n);
  const int group = lane / 4, part = lane % 4;
  const int steps = (k + BK - 1) / BK, scale_stride = k / 32;
  auto issue = [&](int step, int slot) {
    if constexpr (Verify || Direct) {
      static_assert(StageScales && BK == 64 && BN == 128);
      // Each 64-channel slab has 32 packed scale bytes per K32 group.
      // Copy both K groups alongside the weights, then decode just the
      // scale nibble that each MMA lane consumes.
      constexpr int slabs = BN / 64;
      if (compact_scales) {
        // One warp restores the four native N64/K32 scale units in this
        // slot. Each lane owns the eight nibbles of one physical native word.
        if (tid < 2 * slabs * 8) {
          const int slab = (tid / 8) % slabs, kc = tid / (8 * slabs);
          const int row = physical_row(slab * 64) + view.fp4_packed_row0;
          auto* dst = smem + slot * slot_bytes + data_bytes + BM * 4;
          reinterpret_cast<uint32_t*>(dst)[tid] = mx4direct::flat_scale_word(
              w_scales, view.fp4_packed_rows, row, 2 * step + kc, tid % 8);
        }
      } else if (tid < 4 * slabs && !mxd1) {
        const int slab = (tid / 2) % slabs, kc = tid / (2 * slabs);
        const auto* src = w_scales + size_t(2 * step + kc) * (view.fp4_packed_rows / 2)
                          + (physical_row(slab * 64) + view.fp4_packed_row0) / 2 + (tid % 2) * 16;
        copy16(smem + slot * slot_bytes + data_bytes + BM * 4 + tid * 16, src, true);
      }
    }
    if constexpr (StageScales) {
      for (int r = tid; r < (Verify || Direct ? BM : BM + BN); r += threads) {
        const bool is_a = r < BM;
        const int gr = is_a ? m0 + r : physical_row(r - BM);
        uint16_t pair = 0x7f7f;
        if (gr < (is_a ? m : (Paired ? 2 * n : n))) {
          const int sr = is_a ? input_row(gr) : gr;
          const uint8_t* src =
              (is_a ? a_scales : w_scales) + size_t(sr) * scale_stride + step * (BK / 32);
          if (SupportsViews && !is_a) {
            if (prepared) {
              const unsigned pn = fp4_layout::swap_scale_pair(
                  fp4_layout::transpose_scale_block(sr + view.fp4_packed_row0));
              const unsigned rows = view.fp4_packed_rows;
              if (view.fp4_mx_nibbles) {
                // Both K32 groups have the same permuted channel and nibble.
                const auto* first = w_scales + step * rows + (pn / 8) * 4 + (pn & 3);
                const unsigned packed_pair = first[0] | (unsigned(first[rows / 2]) << 8);
                pair = 0x7070 | ((packed_pair >> (pn & 4)) & 0x0f0f);
              } else {
                const auto* first = w_scales + (step * 2) * rows + pn;
                pair = first[0] | (uint16_t(first[rows]) << 8);
              }
            } else {
              pair = uint16_t(weight_scale(sr, step * BK)) |
                     (uint16_t(weight_scale(sr, step * BK + 32)) << 8);
            }
          } else if constexpr (ColumnScales) {
            if (!is_a)
              pair = uint16_t(w_scales[size_t(step * 2) * n + sr]) |
                     (uint16_t(w_scales[size_t(step * 2 + 1) * n + sr]) << 8);
            else
              pair = *reinterpret_cast<const uint16_t*>(src);
          } else {
            pair = *reinterpret_cast<const uint16_t*>(src);
          }
        }
        *reinterpret_cast<uint16_t*>(smem + slot * slot_bytes + data_bytes + r * 4) = pair;
      }
    }
    if constexpr (PackedPipeline) {
      // Both operands travel through cp.async. B remains packed in shared
      // memory; expand only the register fragments consumed by MMA.
      constexpr int ac = BM * (BK / 16), bc = BN * (BK / 32);
      for (int chunk = tid; chunk < ac + bc; chunk += threads) {
        const bool is_a = chunk < ac;
        const int at = is_a ? chunk : chunk - ac;
        if (prepared && !is_a) {
          // Each warp copies a contiguous N64/K16 slab, preserving its packed layout.
          const int slab = at / 32, nc = slab % (BN / 64), kc = slab / (BN / 64);
          const int pn = physical_row(nc * 64) + view.fp4_packed_row0;
          const int pk = step * BK + kc * 16;
          const bool valid = Paired || (n0 + nc * 64 < n && pk < k);
          auto* dst = smem + slot * slot_bytes + BM * stride + at * 16;
          if constexpr (Direct) {
            if (mxd1) {
              // Paired gate/up slabs can be in different encoded CTA stages.
              // Decode one N64/K16 slab into its native position in this ring.
              auto* scale_plane = smem + slot * slot_bytes + data_bytes + BM * 4;
              auto* scale_unit = scale_plane + ((kc / 2) * (BN / 64) + nc) * 32;
              if constexpr (Schedule & kPrefetchWeights) {
                const int next_k = pk + BK * (Stages + 1);
                if (!(lane & 7) && next_k < k)
                  mx4direct::prefetch_slab<std::is_same_v<Out, float>>(*direct, pn / 64, next_k / 16, lane);
              }
              mx4direct::decode_slab<true, std::is_same_v<Out, float>>(
                  *direct, pn / 64, pk / 16, lane, reinterpret_cast<uint4*>(dst), scale_unit, dictionary);
              continue;
            }
          }
          const size_t word =
              (size_t(pk / 16) * (view.fp4_packed_rows / 64) + pn / 64) * 128 + (at % 32) * 4;
          if constexpr (Verify) {
            // Verification uses whole N64/K16 slabs. Let a consumed weight
            // line yield L2 space to the reused activation and scale data.
            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
                         "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, p; }"
                         :: "r"(address), "l"(w + word * 4));
          } else {
            copy16(dst, valid ? w + word * 4 : w, valid);
          }
          if constexpr (Schedule & kPrefetchWeights) {
            const int next_k = pk + BK * (Stages + 1);
            if (valid && at % 8 == 0 && next_k < k) {
              const auto* next =
                  w + ((size_t(next_k / 16) * (view.fp4_packed_rows / 64) + pn / 64) * 128 +
                       (at % 32) * 4) *
                          4;
              asm volatile("prefetch.global.L2 [%0];" ::"l"(next));
            }
          }
          continue;
        }
        const int row = at / (is_a ? BK / 16 : BK / 32);
        const int col = at % (is_a ? BK / 16 : BK / 32) * 16;
        const int global_row = is_a ? m0 + row : n0 + row;
        const bool valid = global_row < (is_a ? m : n) && step * BK + col * (is_a ? 1 : 2) < k;
        uint8_t* dst =
            smem + slot * slot_bytes + (is_a ? row * stride : BM * stride + row * wstride) + col;
        const int ar = valid && is_a
                           ? input_row(global_row)
                           : 0;
        const uint8_t* src = is_a ? a + size_t(ar) * k + step * BK + col
                                  : weight_ptr(valid ? global_row : 0, step * BK + col * 2);
        if constexpr (Paired && !Verify && BM == 128 && Stages == 2) {
          // All paired gate/up column tiles reuse the same gathered activation.
          // Protect one 128-byte line across the two adjacent K64 steps.
          if (is_a && valid && col == 0 && !(step & 1))
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(src));
        }
        copy16(dst, valid ? src : (is_a ? a : w), valid);
        if constexpr (Schedule & kPrefetchWeights) {
          if (!is_a && col == 0 && valid && step % 4 == 0) {
#pragma unroll
            for (int ahead = 1; ahead <= ((Schedule & kOnePrefetchLine) ? 1 : 2); ++ahead) {
              const int next_k = (step + 4 * ahead) * BK;
              if (next_k < k) {
                const uint8_t* next = weight_ptr(global_row, next_k);
                asm volatile("prefetch.global.L2 [%0];" ::"l"(next));
              }
            }
          }
        }
      }
    } else {

#pragma unroll
      for (int chunk = tid; chunk < (BM + BN) * (BK / 16); chunk += threads) {
        const int row = chunk / (BK / 16), column = (chunk % (BK / 16)) * 16;
        const bool is_a = row < BM;
        const int global_row = is_a ? m0 + row : n0 + row - BM;
        const bool valid = global_row < (is_a ? m : n) && step * BK + column < k;
        auto* dst = smem + slot * slot_bytes + row * stride + column;
        if (is_a) {
          const int ar =
              valid ? input_row(global_row) : 0;
          const uint8_t* src = a + size_t(ar) * k;
          copy16(dst, valid ? src + step * BK + column : src, valid);
        } else {
          // The native mixed instruction expects E2M1 in bits 2..5 of each byte.
          // Keep global weights packed at four bits; expand only in shared memory.
          uint64_t bits = valid ? *reinterpret_cast<const uint64_t*>(
                                      w + size_t(global_row) * (k / 2) + (step * BK + column) / 2)
                                : 0;
          uint4 v{};
          auto* words = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            uint32_t word = 0;
#pragma unroll
            for (int t = 0; t < 4; t++)
              word |= uint32_t((bits >> (4 * (q * 4 + t))) & 15) << (8 * t + 2);
            words[q] = word;
          }
          *reinterpret_cast<uint4*>(dst) = v;
        }
      }
    }
  };
  float accum[MT][NT][4] = {};
#pragma unroll
  for (int stage = 0; stage < kStages - 1; ++stage) {
    if (stage < steps) issue(stage, stage);
    commit();
  }
  for (int step = 0; step < steps; ++step) {
    wait_pending<kStages - 2>();
    __syncthreads();
    if (step + kStages - 1 < steps) issue(step + kStages - 1, (step + kStages - 1) % kStages);
    commit();
    const uint8_t* sa = smem + (step % kStages) * slot_bytes;
    const uint8_t* sw = sa + BM * stride;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 32) {
      if constexpr (BK > 64)
        if (step * BK + kk >= k) break;
      uint32_t af[MT][4], bf[NT][2], as[MT], bs[NT];
      const int scale_column = (step * BK + kk) / 32;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        if constexpr (Schedule & kSkipEmptyRows)
          if (m0 + row_base + i * 16 >= m) break;
        const int row = row_base + i * 16 + group;
        const uint8_t* p = sa + row * stride + kk + part * 4;
        if constexpr (MatrixLoads) {
          const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
              sa + (row_base + i * 16 + lane % 16) * stride + kk + (lane / 16) * 16));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(af[i][0]), "=r"(af[i][1]), "=r"(af[i][2]), "=r"(af[i][3])
                       : "r"(address));
        } else {
          af[i][0] = *reinterpret_cast<const uint32_t*>(p);
          af[i][1] = *reinterpret_cast<const uint32_t*>(p + 8 * stride);
          af[i][2] = *reinterpret_cast<const uint32_t*>(p + 16);
          af[i][3] = *reinterpret_cast<const uint32_t*>(p + 8 * stride + 16);
        }
        const int scale_row = m0 + row + (lane & 1) * 8;
        if constexpr (StageScales)
          as[i] = smem[(step % kStages) * slot_bytes + data_bytes + (row + (lane & 1) * 8) * 4 +
                       kk / 32];
        else {
          as[i] = scale_row < m
                      ? a_scales[static_cast<size_t>(act_rows ? act_rows[seg.row0 + scale_row]
                                                              : seg.row0 + scale_row) *
                                     scale_stride +
                                 scale_column]
                      : 127;
        }
      }
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int row = col_base + j * 8 + group;
        if constexpr (PackedPipeline) {
          if (prepared) {
            const int code = kk + part * 4;
            const int index = fp4_layout::packed_word(row, code, BN);
            const int shift = fp4_layout::packed_slot(row, code) * 4;
            const auto* words = reinterpret_cast<const uint32_t*>(sw);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const int at = index + half * (BN / 64) * 128;
              const uint32_t x = words[at] >> shift, y = words[at + 4] >> shift;
              bf[j][half] =
                  ((x & 15) | ((x >> 8) & 0x0f00) | ((y & 15) << 16) | ((y << 8) & 0x0f000000))
                  << 2;
            }
          } else {
            const uint8_t* p = sw + row * wstride + kk / 2 + part * 2;
            const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
            const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 8);
            bf[j][0] = (__byte_perm(lo, lo >> 4, 0x5140) & 0x0f0f0f0fU) << 2;
            bf[j][1] = (__byte_perm(hi, hi >> 4, 0x5140) & 0x0f0f0f0fU) << 2;
          }
        } else {
          const uint8_t* p = sw + row * stride + kk + part * 4;
          bf[j][0] = *reinterpret_cast<const uint32_t*>(p);
          bf[j][1] = *reinterpret_cast<const uint32_t*>(p + 16);
        }
        const int scale_row = n0 + row;
        if constexpr (Verify || Direct) {
          const int pn = fp4_layout::swap_scale_pair(fp4_layout::transpose_scale_block(row));
          const auto* packed = sa + data_bytes + BM * 4 + (kk / 32) * (BN / 2);
          bs[j] = fp4_layout::mx_scale(packed, pn, true);
        } else if constexpr (StageScales)
          bs[j] = smem[(step % kStages) * slot_bytes + data_bytes + (BM + row) * 4 + kk / 32];
        else {
          bs[j] = scale_row < n
                      ? w_scales[static_cast<size_t>(scale_row) * scale_stride + scale_column]
                      : 127;
        }
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        if constexpr (Schedule & kSkipEmptyRows)
          if (m0 + row_base + i * 16 >= m) break;
#pragma unroll
        for (int j = 0; j < NT; ++j) mma(accum[i][j], af[i], bf[j][0], bf[j][1], as[i], bs[j]);
      }
    }
    // The next iteration's initial barrier also protects ring reuse.
    if constexpr (!(Schedule & kSingleBarrier)) __syncthreads();
  }
  if constexpr (Paired) {
    // The MMA fragments distribute each row across warps. Reuse the spent
    // pipeline storage to join both halves and quantize complete K32 groups.
    __syncthreads();
    // Eight padding elements stagger MMA fragment rows across shared banks.
    constexpr int pair_stride = BN + 8;
    auto* pairs = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int v = 0; v < 4; v += 2) {
          const int row = row_base + i * 16 + group + (v / 2) * 8;
          const int col = col_base + j * 8 + part * 2;
          *reinterpret_cast<__nv_bfloat162*>(pairs + row * pair_stride + col) =
              __floats2bfloat162_rn(accum[i][j][v], accum[i][j][v + 1]);
        }
    __syncthreads();
    const int rows = min(BM, m - m0);
    for (int at = tid * 4; at < rows * output_cols; at += threads * 4) {
      const int row = at / output_cols, col = at % output_cols;
      const auto* g = pairs + row * pair_stride + col;
      const int output_row = Verify ? act_rows[row] : m0 + row;
      const size_t dest = size_t(output_row) * n + n0 + col;
      float values[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        values[j] =
            swiglu_bf16(bf16_bits_to_float(g[j]), bf16_bits_to_float(g[output_cols + j]), limit);
      quantize_four(values, out + dest, output_scales + size_t(seg.row0) * (n / 32) + dest / 32);
    }
  } else {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int value = 0; value < 4; ++value) {
          const int row = m0 + row_base + i * 16 + group + (value / 2) * 8;
          const int column = n0 + col_base + j * 8 + part * 2 + value % 2;
          if (row < m && column < n) {
            if constexpr (Verify) {
              const int slot = act_rows[row];
              out[size_t(slot + slot / 6) * out_stride + column] = accum[i][j][value];
            } else if constexpr (std::is_same_v<Out, float>)
              out[static_cast<size_t>(row) * out_stride + column] = accum[i][j][value];
            else
              out[static_cast<size_t>(row) * out_stride + column] =
                  __bfloat16_as_ushort(__float2bfloat16_rn(accum[i][j][value]));
          }
        }
  }
}

template <class Out, int BM, int BN, bool PackedPipeline = false, bool MatrixLoads = false,
          bool WideWarps = false, int Stages = 3, bool StageScales = false,
          bool ColumnScales = false, int Schedule = 0, bool SupportsViews = false,
          bool Paired = false, bool Verify = false, bool Direct = false>
void run(const uint8_t* a, const uint8_t* as, Out* out, int maxrows, int experts, int n, int k,
         cudaStream_t stream, const MoeSegment* segs, const MoeExpertView* views, int which,
         const int32_t* act_rows = nullptr, const MoeTile* tiles = nullptr,
         const int32_t* tile_count = nullptr, int tile_capacity = 0, size_t output_stride = 0,
         uint8_t* output_scales = nullptr, float limit = 0.f, const int32_t* packet = nullptr, const uint64_t* bindings = nullptr) {
  constexpr int smem = Stages * (BM * Tile<BM, BN, WideWarps>::stride +
                                 BN * (PackedPipeline ? Tile<BM, BN, WideWarps>::bk / 2 + 16
                                                      : Tile<BM, BN, WideWarps>::stride) +
                                 (StageScales ? (BM + BN) * 4 : 0));
  static_assert(!Paired || smem >= BM * (BN + 8) * sizeof(uint16_t));
  if constexpr (smem > 48 * 1024) {
    static const bool opted = [] {
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          mxfp8_gemm_kernel<Out, BM, BN, PackedPipeline, MatrixLoads, WideWarps, Stages,
                            StageScales, ColumnScales, Schedule, SupportsViews, Paired, Verify, Direct>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      return true;
    }();
    (void)opted;
  }
  constexpr int output_cols = Paired ? BN / 2 : BN;
  dim3 grid(unsigned((tiles ? tile_capacity : (maxrows + BM - 1) / BM) *
                     ((n + output_cols - 1) / output_cols)),
            tiles ? 1u : unsigned(experts));
  mxfp8_gemm_kernel<Out, BM, BN, PackedPipeline, MatrixLoads, WideWarps, Stages, StageScales,
                    ColumnScales, Schedule, SupportsViews, Paired, Verify, Direct>
      <<<grid, Tile<BM, BN, WideWarps>::threads, smem, stream>>>(
          a, as, nullptr, nullptr, out, maxrows, n, k, output_stride ? output_stride : size_t(n),
          segs, views, which, act_rows, tiles, tile_count, tile_capacity, output_scales, limit, packet, bindings);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace
}  // namespace dgpp::mx4native
