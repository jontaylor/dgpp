#include "kernels/dsv41_dspark.hpp"
#include "common/spec_limits.hpp"
#include "kernels/pdl.cuh"

#include <cub/block/block_reduce.cuh>
#include <climits>
#include <cstdlib>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"

namespace dgpp {
namespace {

struct MaxCandidate {
  __device__ sample::Candidate operator()(sample::Candidate a, sample::Candidate b) const {
    return b.logit > a.logit || (b.logit == a.logit && b.id < a.id) ? b : a;
  }
};

__global__ void gather_sparse_logits_kernel(const float* row, Dsv41SparseLogits selection, float* out) {
  dgpp_pdl_wait();
  if (threadIdx.x < selection.count) out[threadIdx.x] = row[selection.offsets[threadIdx.x]];
}

__global__ void verify_tile_max_kernel(const float* logits, int count, int begin, sample::Candidate* maxima) {
  dgpp_pdl_wait();
  constexpr int threads = 128;
  using Reduce = cub::BlockReduce<sample::Candidate, threads>;
  __shared__ typename Reduce::TempStorage temp;
  const int offset = blockIdx.x * kVerifyLogitTile;
  const float* row = logits + size_t(blockIdx.y) * count;
  sample::Candidate best{INT_MAX, -INFINITY};
  const int live = min(count - offset, kVerifyLogitTile);
  for (int i = threadIdx.x; i < live; i += threads)
    best = MaxCandidate{}(best, {begin + offset + i, row[offset + i]});
  best = Reduce(temp).Reduce(best, MaxCandidate{});
  if (threadIdx.x == 0) {
    // local_max initializes the host scan with the row's first logit.
    if (offset == 0 && isnan(row[0])) best = {begin, row[0]};
    maxima[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = best;
  }
}

__global__ void verify_rescore_tiles_kernel(const float* approximate, const uint16_t* hidden_rows,
                                            const uint16_t* head, int hidden, int count, int begin,
                                            const sample::Candidate* tiles, sample::Candidate* maxima) {
  dgpp_pdl_wait();
  constexpr int threads = 128;
  constexpr int warps = threads / 32;
  const int tile = blockIdx.x, row = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const auto* row_tiles = tiles + size_t(row) * gridDim.x;
  __shared__ float cutoff;
  __shared__ int warp_ids[warps];
  __shared__ float warp_scores[warps];
  if (warp == 0) {
    float peak = -INFINITY;
    for (int t = lane; t < gridDim.x; t += 32) peak = fmaxf(peak, row_tiles[t].logit);
    for (int step = 16; step; step /= 2) peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, step));
    if (lane == 0) cutoff = peak - 4.f;
  }
  __syncthreads();
  const int start = tile * kVerifyLogitTile;
  const int end = min(start + kVerifyLogitTile, count);
  sample::Candidate best{begin + start, -INFINITY};
  if (row_tiles[tile].logit >= cutoff) {
    const uint16_t* h = hidden_rows + size_t(row) * hidden;
    for (int base = start + warp * 32; base < end; base += threads) {
      const int offset = base + lane;
      unsigned selected = __ballot_sync(0xffffffffu, offset < end &&
          approximate[size_t(row) * count + offset] >= cutoff);
      while (selected) {
        const int token = base + __ffs(selected) - 1;
        selected &= selected - 1;
        const uint16_t* weights = head + size_t(token) * hidden;
        float sum = 0.f;
        for (int i = lane * 8; i < hidden; i += 32 * 8) {
          const uint4 hv = *reinterpret_cast<const uint4*>(h + i);
          const uint4 wv = *reinterpret_cast<const uint4*>(weights + i);
          const unsigned a[4] = {hv.x, hv.y, hv.z, hv.w}, b[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sum = fmaf(bf16_bits_to_float(uint16_t(a[j])), bf16_bits_to_float(uint16_t(b[j])), sum);
            sum = fmaf(bf16_bits_to_float(uint16_t(a[j] >> 16)), bf16_bits_to_float(uint16_t(b[j] >> 16)), sum);
          }
        }
        for (int step = 16; step; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (lane == 0) best = MaxCandidate{}(best, {begin + token, sum});
      }
    }
  }
  if (lane == 0) {
    warp_ids[warp] = best.id;
    warp_scores[warp] = best.logit;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < warps; ++w) best = MaxCandidate{}(best, {warp_ids[w], warp_scores[w]});
    if (tile == 0 && isnan(row_tiles[0].logit)) best = row_tiles[0];
    maxima[size_t(row) * gridDim.x + tile] = best;
  }
}

__global__ void stream_mean_kernel(const uint16_t* __restrict__ streams, int hc_mult, int hidden, int rows,
                                   uint16_t* __restrict__ out, int64_t out_stride) {
  dgpp_pdl_wait();
  const int t = blockIdx.x;
  if (t >= rows) return;
  const uint16_t* x = streams + static_cast<size_t>(t) * static_cast<size_t>(hc_mult) * hidden;
  const float inv = 1.0f / static_cast<float>(hc_mult);
  for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
    float s = 0.f;
    for (int j = 0; j < hc_mult; ++j) s += bf16_bits_to_float(x[static_cast<size_t>(j) * hidden + d]);
    out[static_cast<size_t>(t) * out_stride + d] = float_to_bf16_bits(s * inv);
  }
}

__global__ void block_rows_kernel(const int64_t* __restrict__ step_pos, const int64_t* __restrict__ tokens,
                                  const int32_t* __restrict__ req_ids, int groups, int rows_per_group, int block,
                                  int64_t noise_id, int64_t* __restrict__ pos_out, int64_t* __restrict__ tok_out,
                                  int32_t* __restrict__ req_out, int32_t* __restrict__ spans_out) {
  dgpp_pdl_wait();
  const int g = blockIdx.x;
  if (g >= groups) return;
  // Thread zero selects the last accepted input independently of the neural block width.
  __shared__ int64_t s_p;
  __shared__ int64_t s_next;
  if (threadIdx.x == 0) {
    int64_t best = -1;
    int64_t next = noise_id;
    for (int r = 0; r < rows_per_group; ++r) {
      const int64_t p = step_pos[g * rows_per_group + r];
      if (p > best) {
        best = p;
        next = tokens[g * rows_per_group + r];
      }
    }
    s_p = best < 0 ? -1 : best + 1;
    s_next = next;
    spans_out[g] = g * block;
    if (g == 0) spans_out[groups] = groups * block;
  }
  __syncthreads();
  for (int k = threadIdx.x; k < block; k += blockDim.x) {
    const int row = g * block + k;
    pos_out[row] = s_p < 0 ? -1 : s_p + k;
    tok_out[row] = k == 0 ? s_next : noise_id;
    req_out[row] = req_ids[g * rows_per_group];
  }
}

constexpr int kMaxRank = 512;

__global__ void markov_bias_kernel(const float* __restrict__ base, int64_t base_group_stride, int block_row,
                                   const uint16_t* __restrict__ markov_embed, const uint16_t* __restrict__ markov_head,
                                   int rank, int vocab_begin, int count, const int64_t* __restrict__ tok,
                                   int tok_stride, float* __restrict__ out, int64_t out_group_stride, int rows_out,
                                   float* __restrict__ block_max) {
  dgpp_pdl_wait();
  const int g = blockIdx.y;
  __shared__ float e[kMaxRank];
  __shared__ float s_max[8];
  // A padding group's token (-1: a closed slot) biases nothing.
  const int64_t t = tok[static_cast<size_t>(g) * tok_stride];
  for (int r = threadIdx.x; r < rank; r += blockDim.x)
    e[r] = t < 0 ? 0.f : bf16_bits_to_float(markov_embed[static_cast<size_t>(t) * rank + r]);
  __syncthreads();
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = v < count;
  if (!live && block_max == nullptr) return;
  const uint16_t* h = markov_head + static_cast<size_t>(vocab_begin + (live ? v : 0)) * rank;
  float acc = 0.f;
  if (t >= 0 && live) {
    // The row's chain in r order, its loads as 16-byte vectors with a whole
    // 64-element span in flight (until 2026-10-01 one bf16 load at a time:
    // 100 us a launch for a 16.5 MB slice the second and third chain rows
    // read from L2). The same FMAs in the same order: bitwise.
    int r = 0;
    if ((rank % 8) == 0 && (reinterpret_cast<uintptr_t>(h) & 15u) == 0) {
      const uint4* hv = reinterpret_cast<const uint4*>(h);
      constexpr int kVecs = 8;
      for (; r + 8 * kVecs <= rank; r += 8 * kVecs) {
        uint4 w[kVecs];
#pragma unroll
        for (int b = 0; b < kVecs; ++b) w[b] = hv[r / 8 + b];
#pragma unroll
        for (int b = 0; b < kVecs; ++b) {
          const uint32_t q[4] = {w[b].x, w[b].y, w[b].z, w[b].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc = fmaf(e[r + 8 * b + 2 * i], bf16_bits_to_float(static_cast<uint16_t>(q[i] & 0xFFFFu)), acc);
            acc = fmaf(e[r + 8 * b + 2 * i + 1], bf16_bits_to_float(static_cast<uint16_t>(q[i] >> 16)), acc);
          }
        }
      }
    }
    for (; r < rank; ++r) acc = fmaf(e[r], bf16_bits_to_float(h[r]), acc);
  }
  float val = -INFINITY;
  if (live) {
    const float b = base[static_cast<size_t>(g) * base_group_stride + static_cast<size_t>(block_row) * count + v];
    val = b + acc;
    float* o = out + static_cast<size_t>(g) * out_group_stride + v;
    for (int j = 0; j < rows_out; ++j) o[static_cast<size_t>(j) * count] = val;
  }
  if (block_max != nullptr) {
    float m = val;
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
      float bm = s_max[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_max[w]);
      block_max[static_cast<size_t>(g) * gridDim.x + blockIdx.x] = bm;
    }
  }
}

// The bias at the DRAM rate (2026-10-20): the kernel above gives each
// thread a vocab row (512 bytes at rank 256) and reads it in 16-byte
// vectors, so a warp's load touches 32 lines for 16 bytes each — 134 GB/s
// cold whatever the depth in flight (the whole row in flight measured the
// same). This form keeps the row's chain (one thread, the same fmaf
// sequence in r order: bitwise the kernel above) and changes the loads: a
// warp owns 128 of the block's 256 rows in batches of 32 (16 above rank
// 256), lane l loading unit l (+ 32) of every row of the batch — one
// 512-byte row per warp instruction — into registers, the next batch
// requested while this one is walked from shared memory, lane j walking
// row j. 77 us cold (214 GB/s) and 17 hot against 123 and 21. The
// block's 256 entries and its maximum are the rescore kernel's layout.
constexpr int kMarkovWarps = 2;
constexpr int kMarkovRowsPerWarp = 128;
constexpr int kMarkovStageBytes = 32 * (256 * 2 + 16);  // 32 rows of rank 256 (16 of 512) at a 16-byte row pad
static_assert(16 * (kMaxRank * 2 + 16) <= kMarkovStageBytes, "the stage holds a batch of the widest rank");
__device__ __forceinline__ void write_markov_max(float m, float* shared, float* block_max, int group, int tile) {
  if (!block_max) return;
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x / 32] = m;
  __syncthreads();
  if (threadIdx.x == 0) block_max[size_t(group) * gridDim.x + tile] = fmaxf(shared[0], shared[1]);
}

template <int kUnitsPerLane, bool Cache, bool SkipInactive, bool ConfidenceGate>
__global__ void __launch_bounds__(kMarkovWarps * 32) markov_bias_coalesced_kernel(
    const float* __restrict__ base, int64_t base_group_stride, int block_row, const uint16_t* __restrict__ markov_embed,
    const uint16_t* __restrict__ markov_head, int rank, int vocab_begin, int count, const int64_t* __restrict__ tok,
    int tok_stride, float* __restrict__ out, int64_t out_group_stride, int rows_out, float* __restrict__ block_max, bool reverse, DsparkMarkovCache cache,
    DsparkMarkovScoreGate gate) {
  dgpp_pdl_wait();
  constexpr int kBatchRows = 32 / kUnitsPerLane;
  constexpr int kBatches = kMarkovRowsPerWarp / kBatchRows;
  const int g = blockIdx.y;
  const int tile = reverse ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  __shared__ float e[kMaxRank];
  __shared__ __align__(16) uint8_t stage[kMarkovWarps][kMarkovStageBytes];
  __shared__ float s_max[kMarkovWarps];
  const int64_t t = tok[static_cast<size_t>(g) * tok_stride];
  if constexpr (SkipInactive) {
    // An ended draft still has a base row, but its padding token has zero
    // bias. Copy the base logits without streaming the Markov coefficients.
    bool rejected = false;
    if constexpr (ConfidenceGate)
      rejected = gate.confidence[size_t(g) * gate.stride] <= gate.rejected_logit[g];
    if (t < 0 || rejected) {
      const float* b = base + size_t(g) * base_group_stride + size_t(block_row) * count;
      float* o = out + size_t(g) * out_group_stride;
      float maximum = -INFINITY;
      for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const int v = tile * 256 + i;
        if (v < count) {
          const float value = b[v] + 0.f;
          for (int j = 0; j < rows_out; ++j) o[size_t(j) * count + v] = value;
          maximum = fmaxf(maximum, value);
        }
      }
      write_markov_max(maximum, s_max, block_max, g, tile);
      return;
    }
  }
  float* bias_row = nullptr;
  if constexpr (Cache) {
    if (t >= 0) {
      const int slot = static_cast<uint32_t>(t) % cache.slots;
      int32_t* key = cache.keys + size_t(slot) * gridDim.x + tile;
      bias_row = cache.biases + size_t(slot) * count;
      // All threads finish the tag read before the miss path replaces it.
      if (__syncthreads_and(*key == t)) {
        float maximum = -INFINITY;
        for (int i = threadIdx.x; i < 256; i += kMarkovWarps * 32) {
          const int v = tile * 256 + i;
          if (v < count) {
            const float value = base[size_t(block_row) * count + v] + bias_row[v];
            for (int j = 0; j < rows_out; ++j) out[size_t(j) * count + v] = value;
            maximum = fmaxf(maximum, value);
          }
        }
        write_markov_max(maximum, s_max, block_max, 0, tile);
        return;
      }
      if (threadIdx.x == 0) *key = static_cast<int32_t>(t);
    }
  }
  for (int r = threadIdx.x; r < rank; r += blockDim.x)
    e[r] = t < 0 ? 0.f : bf16_bits_to_float(markov_embed[static_cast<size_t>(t) * rank + r]);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int units = rank / 8;                 // 16-byte units per row
  const int row_stride = rank * 2 + 16;       // the staged row's pitch
  const int vbase = tile * 256 + warp * kMarkovRowsPerWarp;
  const uint8_t* hb = reinterpret_cast<const uint8_t*>(markov_head + static_cast<size_t>(vocab_begin) * rank);
  uint4 w[kBatchRows][kUnitsPerLane];
  auto load = [&](int b) {
#pragma unroll
    for (int j = 0; j < kBatchRows; ++j) {
      const int v = vbase + b * kBatchRows + j;
#pragma unroll
      for (int u = 0; u < kUnitsPerLane; ++u) {
        const int unit = lane + 32 * u;
        w[j][u] = (v < count && unit < units)
                      ? *reinterpret_cast<const uint4*>(hb + static_cast<size_t>(v) * rank * 2 + static_cast<size_t>(unit) * 16)
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  load(0);
  __syncthreads();  // e[] staged
  float running = -INFINITY;
  for (int b = 0; b < kBatches; ++b) {
#pragma unroll
    for (int j = 0; j < kBatchRows; ++j)
#pragma unroll
      for (int u = 0; u < kUnitsPerLane; ++u) {
        const int unit = lane + 32 * u;
        if (unit < units)
          *reinterpret_cast<uint4*>(&stage[warp][static_cast<size_t>(j) * row_stride + static_cast<size_t>(unit) * 16]) = w[j][u];
      }
    if (b + 1 < kBatches) load(b + 1);
    __syncwarp();
    const int v = vbase + b * kBatchRows + lane;
    const bool live = lane < kBatchRows && v < count;
    float val = -INFINITY;
    if (live) {
      float acc = 0.f;
      if (t >= 0) {
        const uint4* hv = reinterpret_cast<const uint4*>(&stage[warp][static_cast<size_t>(lane) * row_stride]);
        for (int u = 0; u < units; ++u) {
          const uint4 q4 = hv[u];
          const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc = fmaf(e[8 * u + 2 * i], bf16_bits_to_float(static_cast<uint16_t>(q[i] & 0xFFFFu)), acc);
            acc = fmaf(e[8 * u + 2 * i + 1], bf16_bits_to_float(static_cast<uint16_t>(q[i] >> 16)), acc);
          }
        }
      }
      if constexpr (Cache) { if (bias_row) bias_row[v] = acc; }
      const float bv = base[static_cast<size_t>(g) * base_group_stride + static_cast<size_t>(block_row) * count + v];
      val = bv + acc;
      float* o = out + static_cast<size_t>(g) * out_group_stride + v;
      for (int j = 0; j < rows_out; ++j) o[static_cast<size_t>(j) * count] = val;
    }
    running = fmaxf(running, val);
    __syncwarp();
  }
  write_markov_max(running, s_max, block_max, g, tile);
}

__global__ void pack_markov_kernel(const uint4* input, uint4* packed, int count, int units) {
  dgpp_pdl_wait();
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = index / (32 * units);
  if (tile >= (count + 31) / 32) return;
  const int row = tile * 32 + index % 32;
  const int unit = (index / 32) % units;
  packed[index] = row < count ? input[size_t(row) * units + unit] : make_uint4(0, 0, 0, 0);
}

template <int FixedUnits, int GroupTile = 1>
__global__ void __launch_bounds__(256) markov_bias_packed_kernel(
    const float* base, int64_t base_stride, int block_row, const uint16_t* embed, const uint4* packed,
    int rank, int count, const int64_t* tokens, int token_stride, float* out, int64_t out_stride,
    int groups, int rows_out, float* block_max, bool reverse) {
  dgpp_pdl_wait();
  __shared__ float e[GroupTile][kMaxRank];
  __shared__ float maxima[GroupTile][8];
  const int units = FixedUnits ? FixedUnits : rank / 8;
  const int first_group = blockIdx.y * GroupTile;
  const int tile = reverse ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  const int tid = threadIdx.x, v = tile * 256 + tid;
  int64_t token[GroupTile];
  bool any_token = false;
#pragma unroll
  for (int g = 0; g < GroupTile; ++g) {
    const int group = first_group + g;
    token[g] = group < groups ? tokens[size_t(group) * token_stride] : -1;
    any_token |= token[g] >= 0;
    for (int r = tid; r < rank; r += 256)
      e[g][r] = token[g] < 0 ? 0.f : bf16_bits_to_float(embed[size_t(token[g]) * rank + r]);
  }
  __syncthreads();
  float val[GroupTile];
#pragma unroll
  for (int g = 0; g < GroupTile; ++g) val[g] = -INFINITY;
  if (v < count) {
    float acc[GroupTile]{};
    if (any_token) {
      const uint4* row = packed + size_t(v / 32) * 32 * units + v % 32;
      for (int first = 0; first < units; first += 4) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (first + i < units) w[i] = row[(first + i) * 32];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (first + i >= units) break;
          const uint32_t pair[] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = (first + i) * 8 + j * 2;
            const float lo = bf16_bits_to_float(static_cast<uint16_t>(pair[j]));
            const float hi = bf16_bits_to_float(static_cast<uint16_t>(pair[j] >> 16));
#pragma unroll
            for (int g = 0; g < GroupTile; ++g) {
              acc[g] = fmaf(e[g][r], lo, acc[g]);
              acc[g] = fmaf(e[g][r + 1], hi, acc[g]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < GroupTile; ++g) {
      const int group = first_group + g;
      if (group >= groups) break;
      val[g] = base[size_t(group) * base_stride + size_t(block_row) * count + v] + (token[g] >= 0 ? acc[g] : 0.f);
      for (int r = 0; r < rows_out; ++r) out[size_t(group) * out_stride + size_t(r) * count + v] = val[g];
    }
  }
  if (block_max) {
#pragma unroll
    for (int g = 0; g < GroupTile; ++g) {
      for (int offset = 16; offset; offset >>= 1)
        val[g] = fmaxf(val[g], __shfl_xor_sync(0xffffffffu, val[g], offset));
      if (!(tid % 32)) maxima[g][tid / 32] = val[g];
    }
    __syncthreads();
    if (!tid) {
#pragma unroll
      for (int g = 0; g < GroupTile; ++g) {
        const int group = first_group + g;
        if (group >= groups) break;
        float m = maxima[g][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, maxima[g][w]);
        block_max[size_t(group) * gridDim.x + tile] = m;
      }
    }
  }
}

// Block (x, y): entries [256 x, 256 x + 256) of group y's biased row. The
// row maximum from the per-block maxima; the entries within delta of it,
// compacted in id order (ballots and prefix counts: the same list every
// run), each recomputed by the whole block — thread t owns elements
// [8 t + 2048 j, ...) of the dot, the partials folded in a fixed order.
__global__ void rescore_kernel(float* __restrict__ biased, int64_t out_group_stride, int rows_out,
                               const float* __restrict__ base, int64_t base_group_stride, int block_row, int count,
                               const uint16_t* __restrict__ h, int64_t h_group_stride, int hidden,
                               const uint16_t* __restrict__ head, const float* __restrict__ block_max, float delta) {
  dgpp_pdl_wait();
  __shared__ int s_cnt[8];
  __shared__ int s_list[kDsparkRescoreCap];
  __shared__ float s_red[8];
  __shared__ float s_val[256];
  const int g = blockIdx.y;
  const int v = blockIdx.x * 256 + threadIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < static_cast<int>(gridDim.x); i += 256)
    m = fmaxf(m, block_max[static_cast<size_t>(g) * gridDim.x + i]);
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if (lane == 0) s_red[warp] = m;
  __syncthreads();
  float row_max = s_red[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) row_max = fmaxf(row_max, s_red[w]);
  float* brow = biased + static_cast<size_t>(g) * out_group_stride;
  const float val = v < count ? brow[v] : -INFINITY;
  const bool hit = v < count && val >= row_max - delta;
  const unsigned mask = __ballot_sync(0xffffffffu, hit);
  __syncthreads();  // every thread has read s_red
  if (lane == 0) s_cnt[warp] = __popc(mask);
  s_val[threadIdx.x] = hit ? val : -INFINITY;
  __syncthreads();
  int before = 0, total = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    before += w < warp ? s_cnt[w] : 0;
    total += s_cnt[w];
  }
  if (total == 0) return;
  if (hit) {
    // The tile's candidates in id order; a flat row with more of them than
    // the cap keeps the HIGHEST ones (rank by value, ties to the lower id),
    // so the row's maximum is always among the recomputed.
    int i = before + __popc(mask & ((1u << lane) - 1u));
    if (total > kDsparkRescoreCap) {
      i = 0;
      for (int j = 0; j < 256; ++j) {
        const float o = s_val[j];
        i += (o > val || (o == val && j < static_cast<int>(threadIdx.x))) ? 1 : 0;
      }
    }
    if (i < kDsparkRescoreCap) s_list[i] = v;
  }
  __syncthreads();
  const int n = total < kDsparkRescoreCap ? total : kDsparkRescoreCap;
  const uint16_t* hr = h + static_cast<size_t>(g) * h_group_stride + static_cast<size_t>(block_row) * hidden;
  const float* base_row = base + static_cast<size_t>(g) * base_group_stride + static_cast<size_t>(block_row) * count;
  for (int i = 0; i < n; ++i) {
    const int tok = s_list[i];
    const uint16_t* w = head + static_cast<size_t>(tok) * hidden;
    float acc = 0.f;
    for (int e = threadIdx.x * 8; e < hidden; e += 256 * 8) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w + e);
      const uint4 hv = *reinterpret_cast<const uint4*>(hr + e);
      const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
      const uint32_t hq[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(hq[q] & 0xFFFFu)),
                   bf16_bits_to_float(static_cast<uint16_t>(wq[q] & 0xFFFFu)), acc);
        acc = fmaf(bf16_bits_to_float(static_cast<uint16_t>(hq[q] >> 16)),
                   bf16_bits_to_float(static_cast<uint16_t>(wq[q] >> 16)), acc);
      }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
      float exact = 0.f;
#pragma unroll
      for (int w2 = 0; w2 < 8; ++w2) exact += s_red[w2];
      const float fixed = brow[tok] - base_row[tok] + exact;
      for (int j = 0; j < rows_out; ++j) brow[static_cast<size_t>(j) * count + tok] = fixed;
    }
    __syncthreads();
  }
}

__global__ void confidence_kernel(const uint16_t* __restrict__ x, int64_t x_group_stride, int block_row, int hidden,
                                  const uint16_t* __restrict__ markov_embed, int rank, const int64_t* __restrict__ tok,
                                  int tok_stride, const float* __restrict__ w, float* __restrict__ conf_out,
                                  int conf_stride, const int32_t* __restrict__ scalar_request) {
  dgpp_pdl_wait();
  const int g = blockIdx.x;
  const uint16_t* xr = x + static_cast<size_t>(g) * x_group_stride + static_cast<size_t>(block_row) * hidden;
  const int64_t t = tok[static_cast<size_t>(g) * tok_stride];
  const uint16_t* e = markov_embed + static_cast<size_t>(t < 0 ? 0 : t) * rank;
  float acc = 0.f;
  if (t >= 0) {
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) acc = fmaf(w[d], bf16_bits_to_float(xr[d]), acc);
    for (int r = threadIdx.x; r < rank; r += blockDim.x) acc = fmaf(w[hidden + r], bf16_bits_to_float(e[r]), acc);
  }
  __shared__ float red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int output_group = scalar_request ? *scalar_request : g;
    conf_out[static_cast<size_t>(output_group) * conf_stride] = red[0];
  }
}

}  // namespace

void dsv41_gather_sparse_logits(const float* row, Dsv41SparseLogits selection, float* host_mapped,
                                cudaStream_t stream) {
  gather_sparse_logits_kernel<<<1, Dsv41SparseLogits::capacity, 0, stream>>>(row, selection, host_mapped);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_verify_tile_max(const float* logits, int rows, int vocab_count, int vocab_begin,
                           sample::Candidate* maxima, cudaStream_t stream) {
  if (!logits || !maxima || rows <= 0 || vocab_count <= 0 || vocab_begin < 0 || vocab_begin > INT_MAX - vocab_count)
    throw std::invalid_argument("dsv41_verify_tile_max: invalid logit slice");
  verify_tile_max_kernel<<<dim3(dsv41_verify_tiles(vocab_count), rows), 128, 0, stream>>>(
      logits, vocab_count, vocab_begin, maxima);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_stream_mean_bf16(const uint16_t* streams, int hc_mult, int hidden, int rows, uint16_t* out,
                            int64_t out_stride, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!streams || !out || hc_mult <= 0 || hidden <= 0 || out_stride < hidden)
    throw std::invalid_argument("dsv41_stream_mean_bf16: arguments");
  stream_mean_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(streams, hc_mult, hidden, rows, out, out_stride);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_dspark_block_rows(const int64_t* step_pos, const int64_t* tokens, const int32_t* req_ids, int groups,
                             int rows_per_group, int block, int64_t noise_id, int64_t* pos_out, int64_t* tok_out,
                             int32_t* req_out, int32_t* spans_out, cudaStream_t stream) {
  if (!step_pos || !tokens || !req_ids || !pos_out || !tok_out || !req_out || !spans_out)
    throw std::invalid_argument("dsv41_dspark_block_rows: null buffer");
  if (groups <= 0 || rows_per_group <= 0 || rows_per_group > kMaxEagerVerifyRows || block <= 0 || block > 32)
    throw std::invalid_argument("dsv41_dspark_block_rows: shape");
  block_rows_kernel<<<static_cast<unsigned>(groups), 32, 0, stream>>>(step_pos, tokens, req_ids, groups, rows_per_group,
                                                                       block, noise_id, pos_out, tok_out, req_out,
                                                                       spans_out);
  DGPP_CUDA_OK(cudaGetLastError());
}

size_t dsv41_markov_packed_bytes(int count, int rank) {
  if (count < 1 || rank < 8 || rank > kMaxRank || rank % 8)
    throw std::invalid_argument("packed Markov head requires a positive slice and a multiple of eight coefficients");
  return ((size_t(count) + 31) / 32) * 32 * rank * sizeof(uint16_t);
}

void dsv41_pack_markov_head(const uint16_t* local_head, uint16_t* packed, int count, int rank, cudaStream_t stream) {
  const size_t vectors = dsv41_markov_packed_bytes(count, rank) / sizeof(uint4);
  if (!local_head || !packed || (reinterpret_cast<uintptr_t>(local_head) | reinterpret_cast<uintptr_t>(packed)) % 16)
    throw std::invalid_argument("packed Markov head requires aligned weights");
  pack_markov_kernel<<<(vectors + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(local_head), reinterpret_cast<uint4*>(packed), count, rank / 8);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_dspark_markov_bias(const float* base, int64_t base_group_stride, int block_row, const uint16_t* markov_embed,
                              const uint16_t* markov_head, int rank, int vocab_begin, int count, const int64_t* tok,
                              int tok_stride, int groups, float* out, int64_t out_group_stride, int rows_out,
                              cudaStream_t stream, float* block_max, DsparkMarkovOrder order, DsparkMarkovCache cache,
                              DsparkMarkovScoreGate gate) {
  if (!base || !markov_embed || !markov_head || !tok || !out) throw std::invalid_argument("dsv41_dspark_markov_bias: null buffer");
  if (rank <= 0 || rank > kMaxRank || count <= 0 || groups <= 0 || rows_out <= 0 || block_row < 0 || tok_stride <= 0)
    throw std::invalid_argument("dsv41_dspark_markov_bias: shape");
  const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(groups));
  // The coalesced form for whole 16-byte units (rank a multiple of 8, the
  // slice 16-byte aligned); the per-thread kernel otherwise.
  const bool aligned = (rank % 8) == 0 && (reinterpret_cast<uintptr_t>(markov_head) & 15u) == 0 &&
                       ((static_cast<size_t>(vocab_begin) * rank * 2) % 16) == 0;
  const bool reverse = (order == DsparkMarkovOrder::ReverseOdd || order == DsparkMarkovOrder::PackedReverseOdd) && block_row % 2;
  if (order == DsparkMarkovOrder::Packed || order == DsparkMarkovOrder::PackedReverseOdd) {
    if (rank % 8 || (reinterpret_cast<uintptr_t>(markov_head) & 15))
      throw std::invalid_argument("misaligned packed Markov head");
    static const bool reuse_head = [] {
      const char* value = std::getenv("DGPP_DSV41_MARKOV_BATCH");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    auto launch = [&]<int Units, int Groups>() {
      const dim3 packed_grid(grid.x, (groups + Groups - 1) / Groups);
      markov_bias_packed_kernel<Units, Groups><<<packed_grid, 256, 0, stream>>>(base, base_group_stride, block_row, markov_embed,
          reinterpret_cast<const uint4*>(markov_head), rank, count, tok, tok_stride, out, out_group_stride,
          groups, rows_out, block_max, reverse);
    };
    if (reuse_head && groups >= 2) {
      if (rank == 256) launch.template operator()<32, 2>();
      else if (rank == 128) launch.template operator()<16, 2>();
      else launch.template operator()<0, 2>();
    } else {
      if (rank == 256) launch.template operator()<32, 1>();
      else if (rank == 128) launch.template operator()<16, 1>();
      else launch.template operator()<0, 1>();
    }
  } else if (aligned) {
    static const bool skip_inactive = [] {
      const char* value = std::getenv("DGPP_DSV41_MARKOV_SKIP_INACTIVE");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    auto launch = [&]<int Units, bool Cache, bool SkipInactive = false, bool ConfidenceGate = false>() {
      markov_bias_coalesced_kernel<Units, Cache, SkipInactive, ConfidenceGate><<<grid, kMarkovWarps * 32, 0, stream>>>(
          base, base_group_stride, block_row, markov_embed, markov_head, rank, vocab_begin, count, tok, tok_stride,
          out, out_group_stride, rows_out, block_max, reverse, cache, gate);
    };
    if (groups == 1 && cache.slots > 0) {
      if (!cache.keys || !cache.biases) throw std::invalid_argument("DSpark Markov cache requires keys and bias rows");
      if (rank <= 256) launch.template operator()<1, true>();
      else launch.template operator()<2, true>();
    } else if (gate.confidence && groups > 1 && groups <= gate.capacity && gate.stride > 0) {
      if (rank <= 256) launch.template operator()<1, false, true, true>();
      else launch.template operator()<2, false, true, true>();
    } else if (groups > 1 && skip_inactive) {
      if (rank <= 256) launch.template operator()<1, false, true>();
      else launch.template operator()<2, false, true>();
    } else if (rank <= 256) launch.template operator()<1, false>();
    else launch.template operator()<2, false>();
  } else {
    markov_bias_kernel<<<grid, 256, 0, stream>>>(base, base_group_stride, block_row, markov_embed, markov_head, rank,
                                                 vocab_begin, count, tok, tok_stride, out, out_group_stride, rows_out,
                                                 block_max);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_rescore_verify_tiles(const float* approximate, const uint16_t* hidden_rows,
                                const uint16_t* head, int hidden, int rows, int count, int begin,
                                sample::Candidate* scratch, sample::Candidate* maxima, cudaStream_t stream) {
  if (!head || !hidden_rows || !maxima || hidden <= 0 || hidden % 8 != 0)
    throw std::invalid_argument("invalid verification head rescore geometry");
  dsv41_verify_tile_max(approximate, rows, count, begin, scratch, stream);
  verify_rescore_tiles_kernel<<<dim3(dsv41_verify_tiles(count), rows), 128, 0, stream>>>(
      approximate, hidden_rows, head, hidden, count, begin, scratch, maxima);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_dspark_rescore(float* biased, int64_t out_group_stride, int rows_out, const float* base,
                          int64_t base_group_stride, int block_row, int count, const uint16_t* h,
                          int64_t h_group_stride, int hidden, const uint16_t* head, const float* block_max,
                          float delta, int groups, cudaStream_t stream) {
  if (groups <= 0) return;
  if (!biased || !base || !h || !head || !block_max) throw std::invalid_argument("dsv41_dspark_rescore: null buffer");
  if (count <= 0 || rows_out <= 0 || block_row < 0 || hidden <= 0 || hidden % 8 != 0 || h_group_stride % 8 != 0 ||
      !(delta >= 0.f) || (reinterpret_cast<uintptr_t>(h) & 15u) != 0 || (reinterpret_cast<uintptr_t>(head) & 15u) != 0)
    throw std::invalid_argument("dsv41_dspark_rescore: aligned rows of a multiple of 8 elements");
  const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(groups));
  rescore_kernel<<<grid, 256, 0, stream>>>(biased, out_group_stride, rows_out, base, base_group_stride, block_row, count,
                                           h, h_group_stride, hidden, head, block_max, delta);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_dspark_confidence(const uint16_t* x, int64_t x_group_stride, int block_row, int hidden,
                             const uint16_t* markov_embed, int rank, const int64_t* tok, int tok_stride,
                             const float* w, int groups, float* conf_out, int conf_stride, cudaStream_t stream,
                             const int32_t* scalar_request) {
  if (!x || !markov_embed || !tok || !w || !conf_out) throw std::invalid_argument("dsv41_dspark_confidence: null buffer");
  if (hidden <= 0 || rank <= 0 || groups <= 0 || block_row < 0 || tok_stride <= 0 || conf_stride <= 0 ||
      (scalar_request && groups != 1))
    throw std::invalid_argument("dsv41_dspark_confidence: shape");
  confidence_kernel<<<static_cast<unsigned>(groups), 256, 0, stream>>>(x, x_group_stride, block_row, hidden, markov_embed,
                                                                        rank, tok, tok_stride, w, conf_out, conf_stride,
                                                                        scalar_request);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
