#include "kernels/qwen_native_moe.hpp"

#include <cuda_fp8.h>

#include <limits>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

// Keep the diagnostic and both serving shapes on the same weight arithmetic.
__device__ float scalesweep_effective_scale(uint8_t code, float global) {
  // All finite E4M3 values (including subnormals) convert exactly to FP16.
  return __fmul_rn(__half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3))), global);
}

__device__ uint16_t scalesweep_operand(uint8_t code, float effective_scale) {
  return float_to_bf16_bits(__fmul_rn(fp4_e2m1_bits_to_float(code), effective_scale));
}

__device__ uint32_t scalesweep_pair(uint8_t packed, float effective_scale) {
  return static_cast<uint32_t>(scalesweep_operand(packed & 15, effective_scale)) |
         (static_cast<uint32_t>(scalesweep_operand(packed >> 4, effective_scale)) << 16);
}

__global__ void unpack_scalesweep(const uint8_t* values, const uint8_t* scales,
                                  const float* multiplier, uint16_t* out, int64_t elements) {
  dgpp_pdl_wait();
  const int64_t element = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= elements) return;
  const auto code = static_cast<uint8_t>((values[element / 2] >> (4 * (element % 2))) & 15);
  const float effective = scalesweep_effective_scale(scales[element / 16], *multiplier);
  out[element] = scalesweep_operand(code, effective);
}

}  // namespace

void qwen_scalesweep_unpack_bf16(const QwenNativeDeviceMatrix& m, uint16_t* unpacked,
                                cudaStream_t stream) {
  if (!m.values || !m.scales || !m.multiplier || !unpacked || m.rows <= 0 || m.columns <= 0 || m.columns % 16)
    throw std::invalid_argument("Qwen ScaleSweep unpack has invalid resident matrix");
  constexpr int threads = 256;
  const int64_t elements = static_cast<int64_t>(m.rows) * m.columns;
  const int64_t blocks = (elements + threads - 1) / threads;
  if (blocks > std::numeric_limits<int>::max())
    throw std::invalid_argument("Qwen ScaleSweep unpack grid too large");
  unpack_scalesweep<<<static_cast<int>(blocks), threads, 0, stream>>>(m.values, m.scales, m.multiplier,
                                                                     unpacked, elements);
  DGPP_CUDA_OK(cudaGetLastError());
}

void qwen_native_expert_enqueue(const QwenNativeDeviceExpert& w, IGemm& gemm,
                                const uint16_t* hidden, int tokens, uint16_t* gate,
                                uint16_t* up, uint16_t* activated, uint16_t* output,
                                uint16_t* unpacked, size_t unpacked_elements,
                                void* workspace, size_t workspace_bytes, cudaStream_t stream) {
  if (tokens <= 0 || !hidden || !gate || !up || !activated || !output)
    throw std::invalid_argument("Qwen native expert has invalid input or scratch");
  const int inter = w[0].rows, hidden_width = w[0].columns;
  if (inter <= 0 || hidden_width <= 0 || w[1].rows != inter || w[1].columns != hidden_width
      || w[2].rows != hidden_width || w[2].columns != inter)
    throw std::invalid_argument("Qwen native expert has mismatched projection shapes");
  const bool packed = w[0].scales != nullptr;
  for (const auto& matrix : w) {
    if (!matrix.values || (matrix.scales != nullptr) != packed || (matrix.multiplier != nullptr) != packed)
      throw std::invalid_argument("Qwen native expert mixes resident formats");
  }
  if (packed && (!unpacked || unpacked_elements < static_cast<size_t>(inter) * hidden_width))
    throw std::invalid_argument("Qwen native expert has insufficient BF16 unpack scratch");

  auto project = [&](const QwenNativeDeviceMatrix& matrix, const uint16_t* input, uint16_t* result) {
    const void* operand = matrix.values;
    if (packed) {
      qwen_scalesweep_unpack_bf16(matrix, unpacked, stream);
      operand = unpacked;
    }
    gemm.matmul(input, operand, result, tokens, matrix.rows, matrix.columns, DType::BF16,
                GemmOut::BF16, static_cast<size_t>(matrix.columns), workspace, workspace_bytes, stream);
  };
  project(w[0], hidden, gate);
  project(w[1], hidden, up);
  launch_moe_swiglu_clamp(gate, up, activated, static_cast<int64_t>(tokens) * inter,
                         std::numeric_limits<float>::infinity(), stream);
  project(w[2], activated, output);
}

namespace {

constexpr int kNativeWarps = 8;
constexpr int kNativeThreads = 32 * kNativeWarps;

// Both n and k are rank-local and aligned to 16. k0 names an even operand,
// and the two packed operands always occupy the same 16-code group.
template <bool Packed>
__device__ uint32_t weight_pair(const QwenNativeDeviceMatrix& plane, int expert,
                                 int row, int k0, float global) {
  const size_t i = (static_cast<size_t>(expert) * plane.rows + row) * plane.columns + k0;
  if constexpr (Packed) {
    const float effective = scalesweep_effective_scale(plane.scales[i / 16], global);
    return scalesweep_pair(plane.values[i / 2], effective);
  } else {
    return reinterpret_cast<const uint32_t*>(plane.values)[i / 2];
  }
}

struct WeightFragment {
  uint32_t low;
  uint32_t high;
};

template <bool Packed>
__device__ WeightFragment weight_fragment(const QwenNativeDeviceMatrix& plane,
                                          int expert, int row, int k0, int c, float global) {
  if (row >= plane.rows) return {};
  if constexpr (Packed) {
    const size_t i = (static_cast<size_t>(expert) * plane.rows + row) * plane.columns + k0 + c;
    const float effective = scalesweep_effective_scale(plane.scales[i / 16], global);
    return {scalesweep_pair(plane.values[i / 2], effective),
            scalesweep_pair(plane.values[i / 2 + 4], effective)};
  } else {
    return {weight_pair<false>(plane, expert, row, k0 + c, global),
            weight_pair<false>(plane, expert, row, k0 + c + 8, global)};
  }
}

__device__ uint32_t activation_pair(const uint16_t* x, int stride, int row, int k0) {
  return reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(row) * stride)[k0 / 2];
}

template <bool Packed, typename Out>
__global__ void native_grouped_projection(QwenNativeDeviceMatrix plane,
    const uint16_t* x, const int32_t* rows, const MoeSegment* segments,
    const MoeTile* tiles, const int32_t* tile_count, Out* output) {
  dgpp_pdl_wait();
  const int n = plane.rows, k = plane.columns;
  const int n_tiles = (n + 8 * kNativeWarps - 1) / (8 * kNativeWarps);
  const int tile_id = blockIdx.x / n_tiles;
  if (tile_id >= *tile_count) return;

  const MoeTile tile = tiles[tile_id];
  const MoeSegment seg = segments[tile.seg];
  const int m = min(kQwenNativePrefillTileRows, seg.rows - tile.m0);
  const int lane = threadIdx.x % 32;
  const int r = lane / 4, c = (lane % 4) * 2;
  const int n0 = (blockIdx.x % n_tiles) * 8 * kNativeWarps + (threadIdx.x / 32) * 8;
  constexpr int slabs = kQwenNativePrefillTileRows / 16;
  const float global = Packed ? plane.multiplier[seg.expert] : 1.0f;
  float accum[slabs][4] = {};
  // The BF16 fragment math is shared by the two formats. Each warp reuses its
  // eight weight rows across all the query rows in this expert tile.
  int low[slabs], high[slabs];
  const int base = seg.row0 + tile.m0;
  auto input_row = [=](int row) {
    if (row >= m) return -1;
    return rows ? rows[base + row] : base + row;
  };
#pragma unroll
  for (int slab = 0; slab < slabs; ++slab) {
    low[slab] = input_row(slab * 16 + r);
    high[slab] = input_row(slab * 16 + r + 8);
  }
  for (int k0 = 0; k0 < k; k0 += 16) {
    const auto b = weight_fragment<Packed>(plane, seg.expert, n0 + r, k0, c, global);
#pragma unroll
    for (int slab = 0; slab < slabs; ++slab) {
      if (slab * 16 >= m) break;
      const uint32_t a0 = low[slab] >= 0 ? activation_pair(x, k, low[slab], k0 + c) : 0;
      const uint32_t a1 = high[slab] >= 0 ? activation_pair(x, k, high[slab], k0 + c) : 0;
      const uint32_t a2 = low[slab] >= 0 ? activation_pair(x, k, low[slab], k0 + c + 8) : 0;
      const uint32_t a3 = high[slab] >= 0 ? activation_pair(x, k, high[slab], k0 + c + 8) : 0;
      auto& acc = accum[slab];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.low), "r"(b.high));
    }
  }
#pragma unroll
  for (int slab = 0; slab < slabs; ++slab) {
    const int first = slab * 16 + r;
    for (int i = 0; i < 4; ++i) {
      const int row = first + (i / 2) * 8;
      const int col = n0 + c + i % 2;
      if (row >= m || col >= n) continue;
      const size_t dst = static_cast<size_t>(seg.row0 + tile.m0 + row) * n + col;
      if constexpr (sizeof(Out) == sizeof(uint16_t))
        output[dst] = float_to_bf16_bits(accum[slab][i]);
      else
        output[dst] = accum[slab][i];
    }
  }
}

__device__ float dot_pair(uint32_t a, uint32_t b, float sum) {
  sum = __fmaf_rn(bf16_bits_to_float(static_cast<uint16_t>(a)),
                  bf16_bits_to_float(static_cast<uint16_t>(b)), sum);
  return __fmaf_rn(bf16_bits_to_float(static_cast<uint16_t>(a >> 16)),
                   bf16_bits_to_float(static_cast<uint16_t>(b >> 16)), sum);
}

__device__ float reduce_dot(float sum) {
  for (int delta = 16; delta > 0; delta /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
  return sum;
}

// Each CTA owns one routed slot and eight output channels, not the entire
// expert inventory. The full slots layout leaves one unused shared-expert
// row for the established Qwen shared-tail/reducer interface.
template <bool Packed>
__global__ void native_slot_gate_up(QwenNativeDeviceMatrix gate, QwenNativeDeviceMatrix up,
    const uint16_t* hidden, const int32_t* ids, const int64_t* positions,
    int top_k, uint16_t* activated) {
  dgpp_pdl_wait();
  const int slot = blockIdx.y, token = slot / top_k;
  if (positions && positions[token] < 0) return;
  const int expert = ids[slot];
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * kNativeWarps + threadIdx.x / 32;
  if (row >= gate.rows) return;
  const float gg = Packed ? gate.multiplier[expert] : 1.0f;
  const float ug = Packed ? up.multiplier[expert] : 1.0f;
  float g = 0, u = 0;
  for (int base = 0; base < gate.columns; base += 64) {
    const int k0 = base + 2 * lane;
    if (k0 < gate.columns) {
      const uint32_t a = activation_pair(hidden, gate.columns, token, k0);
      g = dot_pair(a, weight_pair<Packed>(gate, expert, row, k0, gg), g);
      u = dot_pair(a, weight_pair<Packed>(up, expert, row, k0, ug), u);
    }
  }
  g = reduce_dot(g);
  u = reduce_dot(u);
  if (lane == 0) {
    g = bf16_bits_to_float(float_to_bf16_bits(g));
    u = bf16_bits_to_float(float_to_bf16_bits(u));
    const float silu = bf16_bits_to_float(float_to_bf16_bits(g * (1.0f / (1.0f + expf(-g)))));
    activated[static_cast<size_t>(slot) * gate.rows + row] = float_to_bf16_bits(silu * u);
  }
}

template <bool Packed>
__global__ void native_slot_down(QwenNativeDeviceMatrix down, const uint16_t* activated,
    const int32_t* ids, const int64_t* positions, int top_k, float* output) {
  dgpp_pdl_wait();
  const int slot = blockIdx.y, token = slot / top_k;
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * kNativeWarps + threadIdx.x / 32;
  if (row >= down.rows) return;
  const size_t dst = (static_cast<size_t>(token) * (top_k + 1) + slot % top_k) * down.rows + row;
  if (positions && positions[token] < 0) {
    if (lane == 0) output[dst] = 0.0f;
    return;
  }
  const int expert = ids[slot];
  const float global = Packed ? down.multiplier[expert] : 1.0f;
  float sum = 0;
  for (int base = 0; base < down.columns; base += 64) {
    const int k0 = base + 2 * lane;
    if (k0 < down.columns) {
      const uint32_t a = activation_pair(activated, down.columns, slot, k0);
      sum = dot_pair(a, weight_pair<Packed>(down, expert, row, k0, global), sum);
    }
  }
  sum = reduce_dot(sum);
  if (lane == 0) output[dst] = sum;
}

template <typename Out>
void grouped_projection(const QwenNativeDeviceMatrix& plane, const uint16_t* x,
    const int32_t* rows, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* tile_count, int tile_capacity, Out* output, cudaStream_t stream) {
  const int n_tiles = (plane.rows + 8 * kNativeWarps - 1) / (8 * kNativeWarps);
  const int blocks = tile_capacity * n_tiles;
  if (plane.scales)
    native_grouped_projection<true><<<blocks, kNativeThreads, 0, stream>>>(
        plane, x, rows, segments, tiles, tile_count, output);
  else
    native_grouped_projection<false><<<blocks, kNativeThreads, 0, stream>>>(
        plane, x, rows, segments, tiles, tile_count, output);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

void qwen_native_grouped(const QwenNativeDeviceExpert& planes, const uint16_t* hidden,
                         int inter, const int32_t* rows,
                         const MoeSegment* segments, const MoeTile* tiles, const int32_t* tile_count,
                         int tile_capacity, int routed_rows, uint16_t* gate, uint16_t* up,
                         uint16_t* activated, float* down, cudaStream_t stream) {
  grouped_projection(planes[0], hidden, rows, segments, tiles, tile_count, tile_capacity, gate, stream);
  grouped_projection(planes[1], hidden, rows, segments, tiles, tile_count, tile_capacity, up, stream);
  launch_moe_swiglu_clamp(gate, up, activated, static_cast<int64_t>(routed_rows) * inter,
                         std::numeric_limits<float>::infinity(), stream);
  grouped_projection(planes[2], activated, nullptr, segments, tiles, tile_count, tile_capacity, down, stream);
}

void qwen_native_slots(const QwenNativeDeviceExpert& planes, const uint16_t* hidden,
                       int hidden_width, int inter, const int32_t* ids, const int64_t* positions,
                       int tokens, int top_k, uint16_t* activated, float* down,
                       cudaStream_t stream) {
  const dim3 gate_grid((inter + kNativeWarps - 1) / kNativeWarps, tokens * top_k);
  const dim3 down_grid((hidden_width + kNativeWarps - 1) / kNativeWarps, tokens * top_k);
  if (planes[0].scales) {
    native_slot_gate_up<true><<<gate_grid, kNativeThreads, 0, stream>>>(
        planes[0], planes[1], hidden, ids, positions, top_k, activated);
    DGPP_CUDA_OK(cudaGetLastError());
    native_slot_down<true><<<down_grid, kNativeThreads, 0, stream>>>(
        planes[2], activated, ids, positions, top_k, down);
  } else {
    native_slot_gate_up<false><<<gate_grid, kNativeThreads, 0, stream>>>(
        planes[0], planes[1], hidden, ids, positions, top_k, activated);
    DGPP_CUDA_OK(cudaGetLastError());
    native_slot_down<false><<<down_grid, kNativeThreads, 0, stream>>>(
        planes[2], activated, ids, positions, top_k, down);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
__global__ void native_fold(float* output, const float* down, const int32_t* slot_rows,
                            const float* weights, int64_t elements, int hidden, int top_k) {
  dgpp_pdl_wait();
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int64_t first = (index / hidden) * top_k;
  const int column = index % hidden;
  float accumulator = 0.0f;
  for (int slot = 0; slot < top_k; ++slot) {
    const int64_t route = first + slot;
    const int64_t row = slot_rows[route];
    accumulator = __fmaf_rn(weights[route], down[row * hidden + column], accumulator);
  }
  output[index] = accumulator;
}
}  // namespace

void qwen_native_fold(float* output, const float* down, const int32_t* slot_rows,
                      const float* weights, int tokens, int hidden, int top_k, cudaStream_t stream) {
  constexpr int threads = 256;
  const int64_t elements = static_cast<int64_t>(tokens) * hidden;
  native_fold<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
      output, down, slot_rows, weights, elements, hidden, top_k);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
