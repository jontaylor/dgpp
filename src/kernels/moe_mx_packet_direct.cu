#include <algorithm>
#include <climits>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/moe_mx_packet_direct.hpp"
#include "kernels/pdl.cuh"
#include "loaders/mx_packet_format.hpp"

namespace dgpp {
namespace {
namespace mx = mx_packet;
constexpr unsigned K = 6, B = 8, W = 4, threads = W * 32, full = 0xffffffffu;
static_assert(mx::kPrecision == 8 && mx::kLanes == 32 && mx::kPacketTiles == 16);
struct Group {
  int expert, routes[B];
};
struct Schedule {
  unsigned count;
  Group groups[8 * K];
};

// Compact the leaders of distinct (expert, eight assignments) groups. IDs
// and masks may change on every graph replay. Only route metadata is written.
__global__ void group_routes(const int* ids, unsigned slots, int experts, Schedule* schedule) {
  dgpp_pdl_wait();
  __shared__ int id[64];
  __shared__ unsigned counts[2];
  const unsigned i = threadIdx.x;
  const int e = i < slots ? ids[i] : -1;
  if (e < -1 || e >= experts) __trap();
  id[i] = e;
  __syncthreads();
  unsigned previous = 0;
  if (e >= 0)
    for (unsigned j = 0; j < i; ++j) previous += id[j] == e;
  const bool leader = e >= 0 && previous % B == 0;
  const auto mask = __ballot_sync(full, leader);
  if (i % 32 == 0) counts[i / 32] = __popc(mask);
  __syncthreads();
  if (i == 0) schedule->count = counts[0] + counts[1];
  if (!leader) return;
  const unsigned index = (i < 32 ? 0 : counts[0]) + __popc(mask & ((1u << (i % 32)) - 1));
  auto& g = schedule->groups[index];
  g.expert = e;
  unsigned n = 0;
  for (unsigned j = i; j < slots && n < B; ++j)
    if (id[j] == e) g.routes[n++] = j;
  for (; n < B; ++n) g.routes[n] = -1;
}

// Same E2M1 pair construction and BF16 multiply as mxfp4_verify.cu. Native
// E8M0 exponents are 112..127. Signed zeros survive the BF16 widening.
__device__ __forceinline__ unsigned pair(unsigned word, unsigned shift, unsigned scale) {
  const unsigned c = word >> shift;
  const unsigned indices = (c & 7) | ((c >> 12) & 0x70);
  const unsigned lo = __byte_perm(0xc0800000, 0xc0804000, indices);
  const unsigned hi = __byte_perm(0x3f3f3f00, 0x40404040, indices);
  const unsigned bits = __byte_perm(lo, hi, 0x5140) | ((c & 0x00080008) << 12);
  const unsigned exponent = (112 + scale) << 7;
  unsigned result;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(bits), "r"(exponent | (exponent << 16)));
  return result;
}

struct WarpStorage {
  uint4 window[64];
  uint32_t slab[128];
};

__device__ __forceinline__ void fetch(WarpStorage& sm, const uint8_t* bytes, unsigned size,
                                      unsigned page, unsigned lane) {
  const unsigned offset = page * 512 + lane * 16;
  // The encoded stream begins at a 16-byte boundary and has physical pad to 16.
  const uint4 word =
      offset < size ? *reinterpret_cast<const uint4*>(bytes + offset) : make_uint4(0, 0, 0, 0);
  __syncwarp();
  sm.window[(page & 1) * 32 + lane] = word;
  __syncwarp();
}

struct Coder {
  unsigned state, cursor, page;
  const uint8_t* bytes;
  unsigned size;
};

__device__ __forceinline__ uint4 unpack_half(Coder& c, WarpStorage& sm, const uint32_t* lut,
                                             unsigned ids, unsigned lane) {
  for (unsigned g = 0; g < 4; ++g) {
    if (c.cursor / 512 == c.page) fetch(sm, c.bytes, c.size, ++c.page, lane);
    const unsigned id_word = __shfl_sync(full, ids, 4 * (2 * g + lane / 16));
    const unsigned fields = id_word >> ((lane & 2) * 4 + (lane & 1) * 2);
    const unsigned m0 = (fields & 3) * 256, m1 = ((fields >> 4) & 3) * 256;
    unsigned word = 0;
#pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
      const unsigned low = c.state & 255;
      const unsigned q = lut[((s & 2) ? m1 : m0) + low];
      word |= (q & 15) << (4 * s);
      c.state = (q >> 16) * (c.state >> 8) + low - ((q >> 8) & 255);
      const bool refill = c.state < mx::kLower;
      const unsigned mask = __ballot_sync(full, refill);
      if (refill) {
        const unsigned off = c.cursor + __popc(mask & ((1u << lane) - 1));
        c.state = (c.state << 8) | reinterpret_cast<const uint8_t*>(sm.window)[off & 1023];
      }
      c.cursor += __popc(mask);
    }
    sm.slab[g * 32 + lane] = word;
  }
  __syncwarp();
  const uint4 fragment = reinterpret_cast<const uint4*>(sm.slab)[lane];
  __syncwarp();
  return fragment;
}

__device__ __forceinline__ void check(bool ok) {
  if (!ok) __trap();
}
__device__ __forceinline__ bool fits(unsigned begin, unsigned n, unsigned end) {
  return begin <= end && n <= end - begin;
}

// One warp owns an entire independent packet. Its temporary K16 slab lives
// only in warp-private CTA shared memory. The only global store in this
// function is an FP32 dot over K32 for an active (route,output channel).
template <bool Down>
__device__ __forceinline__ void dot_packet(const uint8_t* blob, unsigned bytes,
                                           const mx::Projection& p, unsigned packet,
                                           unsigned packets, unsigned tiles, unsigned proj_end,
                                           unsigned n, unsigned k, const uint16_t* input,
                                           const Group& group, const uint32_t* lut, WarpStorage& sm,
                                           float* partial) {
  const unsigned lane = threadIdx.x % 32;
  const auto* dir = reinterpret_cast<const uint32_t*>(blob + p.directory_offset);
  const unsigned start = dir[packet], end = dir[packet + 1];
  check(!((start | end) & 15) && start >= p.directory_offset + (packets + 1) * 4 && end <= bytes &&
        end <= proj_end && fits(start, sizeof(mx::PacketHeader), end));
  const auto& ph = *reinterpret_cast<const mx::PacketHeader*>(blob + start);
  const bool raw = ph.flags & mx::kRawWeights, literal = ph.flags & mx::kLiteralScales;
  const unsigned first = packet * 16, count = min(16u, tiles - first);
  const unsigned prefix = sizeof(ph) + count * (literal ? 32 : 16);
  check((ph.flags == 0 || ph.flags == 1 || ph.flags == 3) && !ph.reserved[0] && !ph.reserved[1] &&
        (raw ? ph.code_bytes == 1024 * count
             : ph.code_bytes >= 128 && ph.code_bytes <= 1024 * count) &&
        ((prefix + ph.code_bytes + 15) & ~15u) == end - start);
  const auto* scales = blob + start + sizeof(ph);
  const auto* codes = blob + start + prefix;
  Coder c{};
  if (!raw) {
    c.state = reinterpret_cast<const uint32_t*>(codes)[lane];
    check(__all_sync(full, c.state >= mx::kLower && c.state < (mx::kLower << 8)));
    c.bytes = codes + 128;
    c.size = ph.code_bytes - 128;
    fetch(sm, c.bytes, c.size, 0, lane);
  }
  const unsigned palette = *reinterpret_cast<const uint32_t*>(p.palette);
  check(!(palette & 0xf0f0f0f0));
  const int src = group.routes[lane / 4];
  const uint16_t* x =
      src < 0 ? nullptr : input + size_t(Down ? unsigned(src) : unsigned(src) / K) * k;
  const int dst0 = group.routes[2 * (lane % 4)], dst1 = group.routes[2 * (lane % 4) + 1];
  const size_t stride = size_t(n) * (k / 32);
  for (unsigned t = 0; t < count; ++t) {
    const unsigned tile = first + t, kg = tile / (n / 64), nt = tile % (n / 64);
    unsigned ids = 0, sc;
    if (literal)
      sc = scales[32 * t + lane];
    else {
      ids = reinterpret_cast<const uint16_t*>(scales)[8 * t + lane / 4];
      const unsigned a = ids >> (2 * (lane % 4));
      sc = ((palette >> (8 * (a & 3))) & 15) | (((palette >> (8 * ((a >> 8) & 3))) & 15) << 4);
    }
    float acc[4][4] = {};
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
      const uint4 frag = raw ? reinterpret_cast<const uint4*>(codes + 1024 * t + 512 * half)[lane]
                             : unpack_half(c, sm, lut, ids, lane);
      const unsigned words[4] = {frag.x, frag.y, frag.z, frag.w};
      const unsigned kk = kg * 32 + half * 16 + (lane % 4) * 2;
      const unsigned b0 = x ? *reinterpret_cast<const unsigned*>(x + kk) : 0;
      const unsigned b1 = x ? *reinterpret_cast<const unsigned*>(x + kk + 8) : 0;
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const unsigned u = 4 * (lane / 4) + (j & 1);
        const unsigned s0 = (__shfl_sync(full, sc, u) >> ((j & 2) * 2)) & 15;
        const unsigned s1 = (__shfl_sync(full, sc, u + 2) >> ((j & 2) * 2)) & 15;
        const unsigned a0 = pair(words[j], 0, s0), a1 = pair(words[j], 8, s1);
        const unsigned a2 = pair(words[j], 4, s0), a3 = pair(words[j], 12, s1);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned offset = kg * n + nt * 64 + 16 * j + lane / 4;
      if (dst0 >= 0) {
        float* out = partial + dst0 * stride + offset;
        out[0] = acc[j][0];
        out[8] = acc[j][2];
      }
      if (dst1 >= 0) {
        float* out = partial + dst1 * stride + offset;
        out[0] = acc[j][1];
        out[8] = acc[j][3];
      }
    }
  }
  if (!raw) check(__all_sync(full, c.state == mx::kLower) && c.cursor == c.size);
}

template <bool Down>
__global__ void project(const uint16_t* input, const uint64_t* bindings, const Schedule* schedule,
                        float* partial, unsigned h, unsigned i, unsigned slots, unsigned blocks) {
  dgpp_pdl_wait();
  __shared__ __align__(16) uint32_t lut[4 * 256];
  __shared__ WarpStorage storage[W];
  const unsigned n = Down ? h : i, k = Down ? i : h, matrix = h * i;
  const unsigned tiles = matrix / mx::kTileCodes, packets = (tiles + 15) / 16;
  const unsigned tasks = schedule->count * (Down ? 1 : 2) * blocks;
  for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x) {
    const unsigned plane = task / blocks, proj = Down ? 2 : plane % 2;
    const auto& group = schedule->groups[Down ? plane : plane / 2];
    const auto* binding = bindings + size_t(group.expert) * 3;
    const uint64_t length = binding[1];
    check(binding[0] && !(binding[0] & 15) && length >= sizeof(mx::BlobHeader) &&
          length <= UINT32_MAX);
    const auto* blob = reinterpret_cast<const uint8_t*>(binding[0]);
    const auto& hdr = *reinterpret_cast<const mx::BlobHeader*>(blob);
    const auto& p = hdr.projection[proj];
    check(hdr.magic == mx::kBlobMagic && hdr.version == mx::kVersion &&
          hdr.header_bytes == sizeof(hdr) && hdr.blob_bytes == length && hdr.hidden == h &&
          hdr.intermediate == i && hdr.native_bytes == (matrix / 64) * 99 && p.tiles == tiles &&
          p.packets == packets && !(p.table_offset & 15) && p.table_offset >= sizeof(hdr) &&
          fits(p.table_offset, sizeof(lut), hdr.blob_bytes) &&
          p.directory_offset == p.table_offset + sizeof(lut) &&
          fits(p.directory_offset, (packets + 1) * 4, hdr.blob_bytes));
    const auto* table = reinterpret_cast<const uint4*>(blob + p.table_offset);
    for (unsigned j = threadIdx.x; j < sizeof(lut) / sizeof(uint4); j += threads)
      reinterpret_cast<uint4*>(lut)[j] = table[j];
    __syncthreads();
    const unsigned warp = threadIdx.x / 32, packet = (task % blocks) * W + warp;
    const unsigned proj_end = proj == 2 ? hdr.blob_bytes : hdr.projection[proj + 1].table_offset;
    if (packet < packets)
      dot_packet<Down>(blob, hdr.blob_bytes, p, packet, packets, tiles, proj_end, n, k, input,
                       group, lut, storage[warp],
                       partial + (Down ? 0 : size_t(proj) * slots * (matrix / 32)));
    __syncthreads();
  }
}

__global__ void gate_reduce(const float* partial, const int* ids, uint16_t* act, unsigned h,
                            unsigned i, unsigned routes) {
  dgpp_pdl_wait();
  const unsigned r = blockIdx.y, n = blockIdx.x * blockDim.x + threadIdx.x;
  if (ids[r] < 0 || n >= i) return;
  const size_t stride = size_t(h / 32) * i;
  const float* gate = partial + r * stride + n;
  const float* up = gate + routes * stride;
  float g = 0.f, u = 0.f;
  for (unsigned kg = 0; kg < h / 32; ++kg) {
    g = __fadd_rn(g, gate[kg * i]);
    u = __fadd_rn(u, up[kg * i]);
  }
  g = fminf(10.f, bf16_bits_to_float(float_to_bf16_bits(g)));
  u = fminf(10.f, fmaxf(-10.f, bf16_bits_to_float(float_to_bf16_bits(u))));
  const auto silu = float_to_bf16_bits(g * (1.f / (1.f + expf(-g))));
  act[r * i + n] = float_to_bf16_bits(bf16_bits_to_float(silu) * u);
}

__global__ void down_reduce(const float* partial, const int* ids, float* output, unsigned h,
                            unsigned i) {
  dgpp_pdl_wait();
  const unsigned r = blockIdx.y, n = blockIdx.x * blockDim.x + threadIdx.x;
  if (ids[r] < 0 || n >= h) return;
  const float* values = partial + size_t(r) * (i / 32) * h + n;
  float sum = 0.f;
  for (unsigned kg = 0; kg < i / 32; ++kg) sum = __fadd_rn(sum, values[kg * h]);
  output[size_t(r + r / K) * h + n] = sum;
}

constexpr size_t schedule_bytes = (sizeof(Schedule) + 15) & ~size_t(15);
}  // namespace

size_t moe_mx_packet_direct_workspace_bytes(int rows, int h, int i) {
  const int64_t m = int64_t(h) * i;
  if (rows < 1 || rows > 8 || h <= 0 || i <= 0 || (h | i) % 64 || m > INT_MAX / 2)
    throw std::invalid_argument("MX direct: invalid rows or shard geometry");
  return size_t(rows) * K * (size_t(i) * 2 + size_t(m / 32) * 2 * sizeof(float)) + schedule_bytes;
}

void prepare_moe_mx_packet_direct() {
  cudaFuncAttributes a;
  DGPP_CUDA_OK(cudaFuncGetAttributes(&a, group_routes));
  DGPP_CUDA_OK(cudaFuncGetAttributes(&a, project<false>));
  DGPP_CUDA_OK(cudaFuncGetAttributes(&a, gate_reduce));
  DGPP_CUDA_OK(cudaFuncGetAttributes(&a, project<true>));
  DGPP_CUDA_OK(cudaFuncGetAttributes(&a, down_reduce));
}

void launch_moe_mx_packet_direct(const uint16_t* input, const int32_t* ids,
                                 const uint64_t* bindings, float* slots, int rows, int h, int i,
                                 int experts, void* workspace, size_t bytes, cudaStream_t stream,
                                 const cudaEvent_t* events) {
  const size_t need = moe_mx_packet_direct_workspace_bytes(rows, h, i);
  if (bytes < need || !workspace || !input || !ids || !bindings || !slots || experts < 1 ||
      (reinterpret_cast<uintptr_t>(workspace) & 15) || (reinterpret_cast<uintptr_t>(input) & 3) ||
      (reinterpret_cast<uintptr_t>(ids) & 3) || (reinterpret_cast<uintptr_t>(bindings) & 7) ||
      (reinterpret_cast<uintptr_t>(slots) & 3))
    throw std::invalid_argument("MX direct: invalid buffers, sizes or alignment");
  const unsigned routes = rows * K, packets = (h * i / mx::kTileCodes + 15) / 16;
  const unsigned blocks = (packets + W - 1) / W;
  auto* act = static_cast<uint16_t*>(workspace);
  auto* schedule = reinterpret_cast<Schedule*>(act + size_t(routes) * i);
  auto* partial = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(schedule) + schedule_bytes);
  auto stamp = [&](int n) {
    if (events) DGPP_CUDA_OK(cudaEventRecord(events[n], stream));
  };
  stamp(0);
  group_routes<<<1, 64, 0, stream>>>(ids, routes, experts, schedule);
  DGPP_CUDA_OK(cudaGetLastError());
  stamp(1);
  project<false><<<std::min(2 * routes * blocks, 768u), threads, 0, stream>>>(
      input, bindings, schedule, partial, h, i, routes, blocks);
  DGPP_CUDA_OK(cudaGetLastError());
  stamp(2);
  gate_reduce<<<dim3((i + 127) / 128, routes), 128, 0, stream>>>(partial, ids, act, h, i, routes);
  DGPP_CUDA_OK(cudaGetLastError());
  stamp(3);
  project<true><<<std::min(routes * blocks, 768u), threads, 0, stream>>>(
      act, bindings, schedule, partial, h, i, routes, blocks);
  DGPP_CUDA_OK(cudaGetLastError());
  stamp(4);
  down_reduce<<<dim3((h + 127) / 128, routes), 128, 0, stream>>>(partial, ids, slots, h, i);
  DGPP_CUDA_OK(cudaGetLastError());
  stamp(5);
}
}  // namespace dgpp
