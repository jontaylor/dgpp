#include "kernels/dspark_experts.hpp"

#include <climits>
#include <cstdlib>
#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/pdl.cuh"
#include "models/glm/moe.hpp"

namespace dgpp {
namespace {
constexpr int kTokens = 5, kTopK = 3, kSlots = 4;
constexpr int kAssignments = kTokens * kTopK;
constexpr int kHidden = 5120, kInter = 1152;

// One warp emits a job per distinct expert, in first-use order. The mask
// records every original (token, route) so both projections can scatter.
__global__ void draft_expert_groups(const int32_t* ids, int32_t* groups) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x;
  const int expert = lane < kAssignments ? ids[lane] : INT_MAX;
  const unsigned peers = __match_any_sync(0xffffffff, expert);
  const bool leader = lane < kAssignments && lane == __ffs(peers) - 1;
  const unsigned leaders = __ballot_sync(0xffffffff, leader);
  if (leader) groups[__popc(leaders & ((1u << lane) - 1))] = (expert << kAssignments) | peers;
  if (lane >= __popc(leaders) && lane < kAssignments) groups[lane] = -1;
}

// Convert both e2m1 nibbles to signed BF16 using their magnitude as
// byte-permute indices. E8M0 scaling stays in registers.
__device__ __forceinline__ unsigned scale_pair(unsigned byte) {
  const unsigned scale = byte == 0 ? 0x0040 : byte == 255 ? 0x7fc0 : byte << 7;
  return scale | (scale << 16);
}
__device__ __forceinline__ unsigned scaled_pair(unsigned byte, unsigned scale) {
  const unsigned indices = byte & 0x77;
  const unsigned lo = __byte_perm(0xc0800000, 0xc0804000, indices);
  const unsigned hi = __byte_perm(0x3f3f3f00, 0x40404040, indices);
  const unsigned codes = __byte_perm(lo, hi, 0x5140) | ((byte & 8) << 12) | ((byte & 128) << 24);
  unsigned result;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(codes), "r"(scale));
  return result;
}

// Each warp stages a contiguous slice of 16 output channels. The tensor
// core multiplies those weights by up to five token rows at once. Gate and
// up use sibling warps so SwiGLU consumes their BF16 results in this block.
template<bool Gate, int Splits, int Width, int Pitch, bool AsyncDown = false>
__global__ void draft_expert_projection(const uint16_t* input, const MoeExpertView* views,
    const int32_t* groups, uint16_t* act, float* down, float limit) {
  dgpp_pdl_wait();
  constexpr int K = Gate ? kHidden : kInter, N = Gate ? kInter : kHidden;
  constexpr int warps = Gate ? 2 * Splits : Splits;
  static_assert(K % Width == 0 && Width % 128 == 0);
  static_assert(!AsyncDown || (!Gate && Width == 128));
  const int job = groups[blockIdx.y];
  if (job < 0) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row8 = lane / 4, part = lane % 4;
  const int mask = job & ((1 << kAssignments) - 1);
  const int column = blockIdx.x * 16, row = column + row8;
  const auto& v = views[(job >> kAssignments) * 3 + (Gate ? warp / Splits : 2)];
  const int routes = (mask >> (kTopK * row8)) & 7;
  // Inactive MMA columns read a valid row. Only selected columns store.
  const int source = routes ? (Gate ? row8 : row8 * kSlots + __ffs(routes) - 1) : 0;
  const uint16_t* x = input + source * K;
  __shared__ __align__(16) uint8_t tile[AsyncDown ? 2 : 1][warps][16][Width / 2 + 16];
  const auto stage_down = [&](int page, int base) {
#pragma unroll
    for (int r = 0; r < 16; r += 8) {
      const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&tile[page][warp][row8 + r][part * 16]));
      const auto* src = v.payload + ((row + r) * K + base) / 2 + part * 16;
      asm volatile("{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
                   "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, p; }"
                   :: "r"(dst), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int page = 0;
  float acc[4]{};
  if constexpr (AsyncDown) stage_down(page, (warp % Splits) * Width);
  for (int base = (warp % Splits) * Width; base < K; base += Splits * Width) {
    const int next = base + Splits * Width;
    if constexpr (AsyncDown) {
      if (next < K) {
        stage_down(page ^ 1, next);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
      }
    } else {
      if (next < K && part == 0) {
#pragma unroll
        for (int off = 0; off < Width / 2; off += 128) {
          asm volatile("prefetch.global.L2 [%0];" :: "l"(v.payload + (row * K + next) / 2 + off));
          asm volatile("prefetch.global.L2 [%0];" :: "l"(v.payload + ((row + 8) * K + next) / 2 + off));
        }
      }
#pragma unroll
      for (int off = 0; off < Width / 2; off += 64) {
#pragma unroll
        for (int r = 0; r < 16; r += 8)
          *reinterpret_cast<uint4*>(&tile[0][warp][row8 + r][off + part * 16]) =
              *reinterpret_cast<const uint4*>(v.payload + ((row + r) * K + base) / 2 + off + part * 16);
      }
    }
    const unsigned scales0 = *reinterpret_cast<const unsigned*>(v.fp4_scales + (row * K + base) / 32);
    const unsigned scales1 = *reinterpret_cast<const unsigned*>(v.fp4_scales + ((row + 8) * K + base) / 32);
    static_assert(Width == 128);
    __syncwarp();
#pragma unroll
    for (int j = 0; j < Width / 32; ++j) {
      const unsigned s0 = scale_pair((scales0 >> (j * 8)) & 255);
      const unsigned s1 = scale_pair((scales1 >> (j * 8)) & 255);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int at = j * 16 + h * 8;
        const auto* w0 = &tile[page][warp][row8][at];
        const auto* w1 = &tile[page][warp][row8 + 8][at];
        unsigned p0, p1, p2, p3;
        if constexpr (AsyncDown) {
          const uint2 lo = *reinterpret_cast<const uint2*>(w0);
          const uint2 hi = *reinterpret_cast<const uint2*>(w1);
          p0 = lo.x >> (part * 8); p1 = hi.x >> (part * 8);
          p2 = lo.y >> (part * 8); p3 = hi.y >> (part * 8);
        } else {
          p0 = w0[part]; p1 = w1[part];
          p2 = w0[part + 4]; p3 = w1[part + 4];
        }
        const unsigned a0 = scaled_pair(p0, s0), a1 = scaled_pair(p1, s1);
        const unsigned a2 = scaled_pair(p2, s0), a3 = scaled_pair(p3, s1);
        const auto* token = x + base + j * 32 + h * 16 + part * 2;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(token);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(token + 8);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncwarp();
    if constexpr (AsyncDown) page ^= 1;
  }
  __shared__ float partial[warps][8][Pitch];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    partial[warp][2 * part + (j % 2)][row8 + 8 * (j / 2)] = acc[j];
  __syncthreads();
  for (int cell = threadIdx.x; cell < kTokens * 16; cell += warps * 32) {
    const int token = cell / 16, c = cell % 16;
    const int selection = (mask >> (kTopK * token)) & 7;
    if (!selection) continue;
    const int slot = token * kSlots + __ffs(selection) - 1;
    float sum = 0;
#pragma unroll
    for (int p = 0; p < Splits; ++p) sum += partial[p][token][c];
    if constexpr (Gate) {
      float up = 0;
#pragma unroll
      for (int p = Splits; p < 2 * Splits; ++p) up += partial[p][token][c];
      float gate = bf16_bits_to_float(float_to_bf16_bits(sum));
      if (gate > limit) gate = limit;
      up = fminf(limit, fmaxf(-limit, bf16_bits_to_float(float_to_bf16_bits(up))));
      const auto silu = float_to_bf16_bits(gate * (1.f / (1.f + expf(-gate))));
      act[slot * N + column + c] = float_to_bf16_bits(bf16_bits_to_float(silu) * up);
    } else {
      down[slot * N + column + c] = sum;
    }
  }
}
template<int Pitch>
void project_groups(const uint16_t* hidden, const MoeExpertView* views, int32_t* groups,
                    uint16_t* act, float* down, float limit, cudaStream_t stream) {
  draft_expert_projection<true, 4, 128, Pitch><<<dim3(kInter / 16, kAssignments), 256, 0, stream>>>(
      hidden, views, groups, act, nullptr, limit);
  static const bool async_down = [] {
    const char* value = std::getenv("DGPP_DSPARK_ASYNC_DOWN");
    return value && value[0] == '1';
  }();
  if (async_down)
    draft_expert_projection<false, 4, 128, Pitch, true><<<dim3(kHidden / 16, kAssignments), 128, 0, stream>>>(
        act, views, groups, nullptr, down, limit);
  else
    draft_expert_projection<false, 4, 128, Pitch><<<dim3(kHidden / 16, kAssignments), 128, 0, stream>>>(
        act, views, groups, nullptr, down, limit);
}
}  // namespace

void launch_dspark_mx_experts(const uint16_t* hidden, const int32_t* ids, const MoeExpertView* views,
                              int32_t* groups, uint16_t* act, float* down, float limit, cudaStream_t stream) {
  static const bool padded = [] {
    const char* value = std::getenv("DGPP_DSPARK_PAD_PARTIALS");
    return value && value[0] == '1';
  }();
  draft_expert_groups<<<1, 32, 0, stream>>>(ids, groups);
  if (padded) project_groups<20>(hidden, views, groups, act, down, limit, stream);
  else project_groups<16>(hidden, views, groups, act, down, limit, stream);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp
