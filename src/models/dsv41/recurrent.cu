#include <algorithm>

#include <cuda_bf16.h>

#include "common/cuda_check.hpp"
#include "models/dsv41/recurrent.hpp"

#include <cub/block/block_reduce.cuh>

namespace dgpp {
namespace {
constexpr int tile = 256;
constexpr int batch = 32;
using Bf = __nv_bfloat16;

// Each block produces a tile of sixteen rank coordinates. Adjacent
// lanes read adjacent entries from the released row-major A matrix.
template <int Rank, bool Entry>
__global__ void first(const Bf* x, int xs, const Bf* anchor, const float* norms, const float* a,
                      int inputs, float* partial) {
  const int row = blockIdx.y, part = blockIdx.x, r = blockIdx.z * 16 + threadIdx.x % 16;
  const int lane = threadIdx.x / 16;
  __shared__ float sums[16][16];
  float sum = 0;
  for (int i = part * tile + lane; i < min((part + 1) * tile, inputs); i += 16) {
    float v;
    if constexpr (Entry) {
      const int h = inputs / 2;
      v = i < h ? float(x[row * xs + i]) / norms[3 * row]
                : float(anchor[row * xs + i - h]) / norms[3 * row + 1];
    } else {
      v = float(x[row * xs + i]);
    }
    sum = fmaf(v, a[i * Rank + r], sum);
  }
  sums[lane][threadIdx.x % 16] = sum;
  __syncthreads();
  if (!lane) {
    sum = 0;
    for (int j = 0; j < 16; ++j) sum += sums[j][threadIdx.x % 16];
    partial[(row * gridDim.x + part) * Rank + r] = sum;
  }
}

template <int Rank, bool Entry>
__global__ void second(const float* partial, int parts, const float* b, Bf* y, int ys, int outputs,
                       float scale, const Bf* anchor, const float* gs, const float* gm,
                       const float* norms, int row_base, int streams) {
  const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ float z[Rank];
  if (threadIdx.x < Rank) {
    float sum = 0;
    for (int p = 0; p < parts; ++p) sum += partial[(row * parts + p) * Rank + threadIdx.x];
    z[threadIdx.x] = sum;
  }
  __syncthreads();
  if (col >= outputs) return;
  float delta = 0;
  for (int r = 0; r < Rank; ++r) delta = fmaf(z[r], b[r * outputs + col], delta);
  Bf& dest = y[row * ys + col];
  if constexpr (Entry) {
    const int idx = ((row_base + row) % streams) * outputs + col;
    const float av = float(anchor[row * ys + col]);
    const float match = (float(dest) / norms[row * 3]) * (norms[row * 3 + 1] / norms[row * 3 + 2]);
    dest = __float2bfloat16(av + tanhf(gs[idx]) * (match - av) + gm[idx] * delta);
  } else {
    dest = __float2bfloat16(float(dest) + float(__float2bfloat16(delta * scale)));
  }
}

using Reduce = cub::BlockReduce<float, 256>;
__global__ void rms(const Bf* a, const Bf* s, int h, float* out) {
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float rs;
  int row = blockIdx.x;
  float av = 0, sv = 0;
  for (int i = threadIdx.x; i < h; i += blockDim.x) {
    float x = float(a[row * h + i]), y = float(s[row * h + i]);
    av += x * x;
    sv += y * y;
  }
  sv = Reduce(temp).Sum(sv);
  if (!threadIdx.x) out[row * 3] = rs = sqrtf(sv / h + 1.e-6f);
  __syncthreads();
  av = Reduce(temp).Sum(av);
  if (!threadIdx.x) out[row * 3 + 1] = sqrtf(av / h + 1.e-6f);
  __syncthreads();
  float normalized = 0;
  for (int i = threadIdx.x; i < h; i += blockDim.x) {
    float v = float(s[row * h + i]) / rs;
    normalized += v * v;
  }
  normalized = Reduce(temp).Sum(normalized);
  if (!threadIdx.x) out[row * 3 + 2] = sqrtf(normalized / h + 1.e-6f);
}
__global__ void contrast_kernel(Bf* s, const Bf* prev, int h, float omega) {
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float original, ratio;
  s += blockIdx.x * h;
  prev += blockIdx.x * h;
  float av = 0, bv = 0;
  for (int i = threadIdx.x; i < h; i += blockDim.x) {
    float x = float(s[i]), y = x + omega * (x - float(prev[i]));
    av += x * x;
    bv += y * y;
  }
  av = Reduce(temp).Sum(av);
  if (!threadIdx.x) original = sqrtf(av / h + 1.e-6f);
  __syncthreads();
  bv = Reduce(temp).Sum(bv);
  if (!threadIdx.x) ratio = original / sqrtf(bv / h + 1.e-6f);
  __syncthreads();
  for (int i = threadIdx.x; i < h; i += blockDim.x) {
    float x = float(s[i]);
    s[i] = __float2bfloat16((x + omega * (x - float(prev[i]))) * ratio);
  }
}
__global__ void combine_kernel(const float* r, const Bf* sh, Bf* out, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(r[i] + float(sh[i]));
}
}  // namespace

size_t loop_partial_floats(int hidden, int max_input) {
  return batch *
         std::max(128 * ((2 * hidden + tile - 1) / tile), 16 * ((max_input + tile - 1) / tile));
}
void loop_lora(const LoopFactor& w, const uint16_t* x, int xs, uint16_t* y, int ys, int rows,
               float scale, LoopWorkspace work, cudaStream_t stream) {
  const int parts = (w.input + tile - 1) / tile;
  for (int start = 0; start < rows; start += batch) {
    const int n = std::min(batch, rows - start);
    first<16, false>
        <<<dim3(parts, n), 256, 0, stream>>>(reinterpret_cast<const Bf*>(x + size_t(start) * xs),
                                             xs, nullptr, nullptr, w.a, w.input, work.partial);
    second<16, false><<<dim3((w.output + 255) / 256, n), 256, 0, stream>>>(
        work.partial, parts, w.b, reinterpret_cast<Bf*>(y + size_t(start) * ys), ys, w.output,
        scale, nullptr, nullptr, nullptr, nullptr, 0, 0);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}
void loop_enter(const LoopEntry& w, const uint16_t* anchor, uint16_t* state, int rows, int streams,
                int h, LoopWorkspace work, cudaStream_t stream) {
  const int parts = (2 * h + tile - 1) / tile;
  for (int start = 0; start < rows * streams; start += batch) {
    const int n = std::min(batch, rows * streams - start);
    const auto* a = reinterpret_cast<const Bf*>(anchor + size_t(start) * h);
    auto* s = reinterpret_cast<Bf*>(state + size_t(start) * h);
    rms<<<n, 256, 0, stream>>>(a, s, h, work.norms);
    first<128, true>
        <<<dim3(parts, n, 8), 256, 0, stream>>>(s, h, a, work.norms, w.a, 2 * h, work.partial);
    second<128, true><<<dim3((h + 255) / 256, n), 256, 0, stream>>>(
        work.partial, parts, w.b, s, h, h, 1, a, w.gs, w.gm, work.norms, start, streams);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}
void loop_contrast(uint16_t* state, const uint16_t* prev, int rows, int h, float omega,
                   cudaStream_t stream) {
  contrast_kernel<<<rows, 256, 0, stream>>>(reinterpret_cast<Bf*>(state),
                                            reinterpret_cast<const Bf*>(prev), h, omega);
  DGPP_CUDA_OK(cudaGetLastError());
}
void loop_combine(const float* routed, const uint16_t* shared, uint16_t* out, size_t n,
                  cudaStream_t stream) {
  combine_kernel<<<(n + 255) / 256, 256, 0, stream>>>(routed, reinterpret_cast<const Bf*>(shared),
                                                      reinterpret_cast<Bf*>(out), n);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp
