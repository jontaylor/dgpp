#include "kernels/sm12x_moe.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "common/cuda_check.hpp"
#include "kernels/moe_fp4_pack.hpp"
#include "kernels/expert_demand.hpp"
#include "kernels/mxfp4_verify.hpp"
#include "kernels/moe_mxfp4_native.hpp"
#include "kernels/moe_mx_packet_direct.hpp"
#include "kernels/mxfp8_gemm.hpp"
#ifdef DGPP_HAVE_B12X_AOT
#define CUTE_DSL_CUDA_ERROR_CHECK(err) DGPP_CUDA_OK(err)
#include "dgpp_b12x_raw_fp32.h"
#include "dgpp_b12x_mxfp4_fp32.h"
#ifdef DGPP_HAVE_B12X_MX_NIBBLES
#include "dgpp_b12x_mxfp4_nibble_fp32.h"
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
#include "dgpp_b12x_mxfp4_flat_fp32.h"
#endif
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
#include "dgpp_b12x_mxfp4_flat_fp32_paired.h"
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES
#include "dgpp_b12x_mxfp4_direct_codes_fp32.h"
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
#include "dgpp_b12x_mxfp4_direct_codes_fp32_paired.h"
#endif
#ifdef DGPP_HAVE_B12X_PAIRED
#include "dgpp_b12x_mxfp4_nibble_fp32_paired.h"
#endif
#ifdef DGPP_HAVE_B12X_DIRECT
#include "dgpp_b12x_mxfp4_nibble_fp32_direct.h"
#endif
#ifdef DGPP_HAVE_B12X_PROJECTIONS
#include "dgpp_b12x_mxfp4_nibble_fp32_projection.h"
#endif
#endif
static_assert(DGPP_B12X_CAPACITY == dgpp::Sm12xMoe::kCapacity, "regenerate the b12x AOT backend");
#endif

namespace dgpp {
namespace {
bool verify_split_enabled() {
  const char* value = std::getenv("DGPP_MX_VERIFY_SINGLETONS");
  return value && value[0] == '1';
}
constexpr int H = 5120, I = 1152, E = 384, K = 6, M = Sm12xMoe::kCapacity, B = 8;
constexpr size_t kTemp = 4 * 256 * B * 256;
constexpr size_t kPacket = E * 6 * sizeof(uint64_t) + M * K * (B + 1) * sizeof(int32_t) + sizeof(int32_t);
}
int sm12x_projection_mode() {
  static const int mode = [] {
    const char* s = std::getenv("DGPP_EXPERT_PROJECTION_SPLIT");
    if (!s || std::string(s) == "0") return 0;
#ifdef DGPP_HAVE_B12X_PROJECTIONS
    if (std::string(s) == "1") return 1;
    if (std::string(s) == "2") return 2;
#endif
    throw std::invalid_argument("DGPP_EXPERT_PROJECTION_SPLIT requires mode 1 or 2 and the projection AOT");
  }();
  return mode;
}
bool sm12x_moe_enabled(int hidden, int intermediate, int experts, int top_k) {
  const char* option = std::getenv("DGPP_MOE_B12X");
  if (!option || option[0] != '1') return false;
#ifndef DGPP_HAVE_B12X_AOT
  throw std::runtime_error("DGPP_MOE_B12X requires a build with DGPP_B12X_AOT_DIR");
#endif
  return hidden == H && intermediate == I && experts == E && top_k == K;
}
size_t Sm12xMoe::device_bytes(expert::PacketDirect direct) {
  return M * K * 3 * I * sizeof(uint16_t) + 2 * kTemp * sizeof(float) +
      (4 * 256 + 2) * sizeof(int32_t) + kPacket + (verify_split_enabled() ? (M*K*(B+1)+1)*sizeof(int32_t) : 0) +
      (direct != expert::PacketDirect::kOff ? E*6*sizeof(uint64_t) : 0) +
      (direct == expert::PacketDirect::kV1 ? moe_mx_packet_direct_workspace_bytes(8, H, I) : 0);
}
size_t Sm12xMoe::pinned_bytes() { return kPacket; }
#ifdef DGPP_HAVE_B12X_AOT
struct NvBackend {
  dgpp_b12x_raw_fp32_Kernel_Module_t module{};
  using Fc1 = dgpp_b12x_raw_fp32_Tensor_fc1_bf16_flat_t;
  using Act = dgpp_b12x_raw_fp32_Tensor_activated_bf16_flat_t;
  using Fc2 = dgpp_b12x_raw_fp32_Tensor_fc2_bf16_flat_t;
  using Routes = dgpp_b12x_raw_fp32_Tensor_packed_route_indices_t;
  using Experts = dgpp_b12x_raw_fp32_Tensor_block_expert_ids_t;
  using Count = dgpp_b12x_raw_fp32_Tensor_packed_route_count_t;
  using Amax = dgpp_b12x_raw_fp32_Tensor_activation_amax_flat_t;
  using Tmp1 = dgpp_b12x_raw_fp32_Tensor_fc1_c_tmp_f32_flat_t;
  using Tmp2 = dgpp_b12x_raw_fp32_Tensor_fc2_c_tmp_f32_flat_t;
  using Locks = dgpp_b12x_raw_fp32_Tensor_locks_i32_flat_t;
  static constexpr auto launch = cute_dsl_dgpp_b12x_raw_fp32_wrapper;
  void load() { dgpp_b12x_raw_fp32_Kernel_Module_Load(&module); }
};
struct MxBackend {
  dgpp_b12x_mxfp4_fp32_Kernel_Module_t module{};
  using Fc1 = dgpp_b12x_mxfp4_fp32_Tensor_fc1_bf16_flat_t;
  using Act = dgpp_b12x_mxfp4_fp32_Tensor_activated_bf16_flat_t;
  using Fc2 = dgpp_b12x_mxfp4_fp32_Tensor_fc2_bf16_flat_t;
  using Routes = dgpp_b12x_mxfp4_fp32_Tensor_packed_route_indices_t;
  using Experts = dgpp_b12x_mxfp4_fp32_Tensor_block_expert_ids_t;
  using Count = dgpp_b12x_mxfp4_fp32_Tensor_packed_route_count_t;
  using Amax = dgpp_b12x_mxfp4_fp32_Tensor_activation_amax_flat_t;
  using Tmp1 = dgpp_b12x_mxfp4_fp32_Tensor_fc1_c_tmp_f32_flat_t;
  using Tmp2 = dgpp_b12x_mxfp4_fp32_Tensor_fc2_c_tmp_f32_flat_t;
  using Locks = dgpp_b12x_mxfp4_fp32_Tensor_locks_i32_flat_t;
  static constexpr auto launch = cute_dsl_dgpp_b12x_mxfp4_fp32_wrapper;
  void load() { dgpp_b12x_mxfp4_fp32_Kernel_Module_Load(&module); }
};
#ifdef DGPP_HAVE_B12X_MX_NIBBLES
#define DGPP_MX_BACKEND(Name, Symbol) \
struct Name { \
  Symbol##_Kernel_Module_t module{}; \
  using Fc1 = Symbol##_Tensor_fc1_bf16_flat_t; \
  using Act = Symbol##_Tensor_activated_bf16_flat_t; \
  using Fc2 = Symbol##_Tensor_fc2_bf16_flat_t; \
  using Routes = Symbol##_Tensor_packed_route_indices_t; \
  using Experts = Symbol##_Tensor_block_expert_ids_t; \
  using Count = Symbol##_Tensor_packed_route_count_t; \
  using Amax = Symbol##_Tensor_activation_amax_flat_t; \
  using Tmp1 = Symbol##_Tensor_fc1_c_tmp_f32_flat_t; \
  using Tmp2 = Symbol##_Tensor_fc2_c_tmp_f32_flat_t; \
  using Locks = Symbol##_Tensor_locks_i32_flat_t; \
  static constexpr auto launch = cute_dsl_##Symbol##_wrapper; \
  void load() { Symbol##_Kernel_Module_Load(&module); } \
};
DGPP_MX_BACKEND(MxNibbleBackend, dgpp_b12x_mxfp4_nibble_fp32)
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
DGPP_MX_BACKEND(MxFlatBackend, dgpp_b12x_mxfp4_flat_fp32)
#endif
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
DGPP_MX_BACKEND(MxFlatPairedBackend, dgpp_b12x_mxfp4_flat_fp32_paired)
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES
DGPP_MX_BACKEND(MxPacketBackend, dgpp_b12x_mxfp4_direct_codes_fp32)
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
DGPP_MX_BACKEND(MxPacketPairedBackend, dgpp_b12x_mxfp4_direct_codes_fp32_paired)
#endif
#ifdef DGPP_HAVE_B12X_PAIRED
DGPP_MX_BACKEND(MxPairedBackend, dgpp_b12x_mxfp4_nibble_fp32_paired)
#endif
#ifdef DGPP_HAVE_B12X_DIRECT
DGPP_MX_BACKEND(MxDirectBackend, dgpp_b12x_mxfp4_nibble_fp32_direct)
#endif
#undef DGPP_MX_BACKEND
#ifdef DGPP_HAVE_B12X_PROJECTIONS
struct MxProjectionBackend {
  dgpp_b12x_mxfp4_nibble_fp32_projection_Kernel_Module_t module{};
  using Fc1 = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_fc1_bf16_flat_t;
  using Act = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_activated_bf16_flat_t;
  using Fc2 = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_fc2_bf16_flat_t;
  using Routes = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_packed_route_indices_t;
  using Experts = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_block_expert_ids_t;
  using Count = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_packed_route_count_t;
  using Amax = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_activation_amax_flat_t;
  using Tmp1 = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_fc1_c_tmp_f32_flat_t;
  using Tmp2 = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_fc2_c_tmp_f32_flat_t;
  using Locks = dgpp_b12x_mxfp4_nibble_fp32_projection_Tensor_locks_i32_flat_t;
  static constexpr auto launch = cute_dsl_dgpp_b12x_mxfp4_nibble_fp32_projection_wrapper;
  void load() { dgpp_b12x_mxfp4_nibble_fp32_projection_Kernel_Module_Load(&module); }
};
#endif
#endif
struct Sm12xMoe::Impl {
  int32_t* reused = nullptr;
  NvBackend nv;
  MxBackend mx;
#ifdef DGPP_HAVE_B12X_MX_NIBBLES
  MxNibbleBackend nibble;
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
  MxFlatBackend flat;
#endif
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
  MxFlatPairedBackend flat_paired;
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES
  MxPacketBackend packet_codes;
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
  MxPacketPairedBackend packet_paired;
#endif
#ifdef DGPP_HAVE_B12X_PAIRED
  MxPairedBackend paired;
#endif
#ifdef DGPP_HAVE_B12X_DIRECT
  MxDirectBackend direct;
#endif
#ifdef DGPP_HAVE_B12X_PROJECTIONS
  MxProjectionBackend projection;
#endif
#endif
  int group;
  bool mx_nibbles;
  int six_row_blocks = 32;
  bool native_verify = false;
  bool direct_small = false;
  bool pair_wide = false;
  expert::PacketDirect packet_mode;
  bool flat_prebound;
  uint64_t* miss_table = nullptr;
  uint8_t* partials = nullptr;
  size_t partial_bytes = 0;
  bool direct_rows(int rows) const { return direct_small && rows <= 6; }
  Impl(int scale_group, bool compact, expert::PacketDirect direct)
      : group(scale_group), mx_nibbles(compact), packet_mode(direct),
        flat_prebound(direct == expert::PacketDirect::kB12x && mx_direct::flat_prebound_requested()) {
    if (compact) {
      const char* policy = std::getenv("DGPP_MX_ROUTE_TILES");
      const std::string_view mode = policy ? policy : "grouped";
      direct_small = mode == "direct" || mode == "adaptive";
      pair_wide = mode == "paired" || mode == "adaptive";
      if (!direct_small && !pair_wide && mode != "grouped")
        throw std::invalid_argument("unknown DGPP_MX_ROUTE_TILES policy");
#ifndef DGPP_HAVE_B12X_PAIRED
      if (pair_wide) throw std::invalid_argument("missing paired MXFP4 AOT");
#endif
#ifndef DGPP_HAVE_B12X_DIRECT
      if (direct_small) throw std::invalid_argument("missing direct MXFP4 AOT");
#endif
      const char* blocks = std::getenv("DGPP_B12X_SIX_ROW_BLOCKS");
      if (blocks && std::string_view(blocks) == "40") six_row_blocks = 40;
      else if (blocks && std::string_view(blocks) != "32")
        throw std::invalid_argument("DGPP_B12X_SIX_ROW_BLOCKS must be 32 or 40");
    }
    const char* flag = std::getenv("DGPP_MX_NATIVE_VERIFY");
    native_verify = compact && flag && flag[0] == '1' && !sm12x_projection_mode();
    if ((direct_small || pair_wide) && (native_verify || sm12x_projection_mode()))
      throw std::invalid_argument("alternate MX routing requires full W4A16 projections");
    if (compact && (group != 32 || verify_split_enabled()))
      throw std::invalid_argument("MX scale packing requires MXFP4 with unsplit verification");
    if (flat_prebound) {
#ifndef DGPP_HAVE_B12X_FLAT_BOUND
      throw std::invalid_argument("missing prebound MXF1 grouped b12x export");
#endif
#ifndef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
      if (pair_wide) throw std::invalid_argument("missing prebound MXF1 paired b12x export");
#endif
    }
#ifndef DGPP_HAVE_B12X_MX_NIBBLES
    if (compact) throw std::invalid_argument("rebuild with the mxfp4-nibble b12x export");
#endif
    if (group != 16 && group != 32) throw std::invalid_argument("b12x FP4 scale group");
  }
  uint16_t *fc1 = nullptr, *act = nullptr;
  float *tmp1 = nullptr, *tmp2 = nullptr;
  int32_t* locks = nullptr;
  uint8_t *packet = nullptr, *host = nullptr;
  cudaEvent_t upload = nullptr;
  bool uploaded = false;
  template<class T> void allocate(T*& p, size_t n) {
    DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }
  void initialize() {
    if (packet_mode != expert::PacketDirect::kOff) {
      // All unsupported graph widths share this immutable all-miss table.
      // Initialize before capture on any of the nonblocking serving streams.
      allocate(miss_table, E*6);
      DGPP_CUDA_OK(cudaMemsetAsync(miss_table, 0, E*6*sizeof(uint64_t), nullptr));
      DGPP_CUDA_OK(cudaStreamSynchronize(nullptr));
    }
    if (packet_mode == expert::PacketDirect::kV1) {
      prepare_moe_mx_packet_direct();
      partial_bytes = moe_mx_packet_direct_workspace_bytes(8, H, I);
      allocate(partials, partial_bytes);
    }
#ifdef DGPP_HAVE_B12X_PACKET_CODES
    if (packet_mode == expert::PacketDirect::kB12x && !flat_prebound) packet_codes.load();
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
    if (packet_mode == expert::PacketDirect::kB12x && pair_wide && !flat_prebound) packet_paired.load();
#endif
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
    if (flat_prebound) {
      flat.load();
      if (!flat.module.module) throw std::runtime_error("prebound MXF1 grouped AOT load failed");
    }
#endif
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
    if (flat_prebound && pair_wide) {
      flat_paired.load();
      if (!flat_paired.module.module) throw std::runtime_error("prebound MXF1 paired AOT load failed");
    }
#endif
    if (flat_prebound)
      std::fprintf(stderr, "MXF1_PREBOUND_LOADED grouped=dgpp_b12x_mxfp4_flat_fp32 paired=%s decoded_weight_scratch_bytes=0\n",
                   pair_wide ? "dgpp_b12x_mxfp4_flat_fp32_paired" : "off");
#ifdef DGPP_HAVE_B12X_PAIRED
    if (pair_wide) paired.load();
#endif
#ifdef DGPP_HAVE_B12X_DIRECT
    if (direct_small) direct.load();
#endif
#ifdef DGPP_HAVE_B12X_PROJECTIONS
    if (mx_nibbles && sm12x_projection_mode()) projection.load();
#endif
#ifdef DGPP_HAVE_B12X_MX_NIBBLES
    if (mx_nibbles) nibble.load();
    else
#endif
    if (group == 32) mx.load(); else nv.load();
    allocate(fc1, M*K*2*I); allocate(act, M*K*I);
    allocate(tmp1, kTemp); allocate(tmp2, kTemp); allocate(locks, 4*256+2);
    allocate(packet, kPacket);
    if (group == 32 && verify_split_enabled()) allocate(reused, M*K*(B+1)+1);
    DGPP_CUDA_OK(cudaMemset(locks, 0, (4*256+2)*sizeof(int32_t)));
    DGPP_CUDA_OK(cudaHostAlloc(&host, kPacket, cudaHostAllocDefault));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&upload, cudaEventDisableTiming));
  }
  ~Impl() {
    if (uploaded) (void)cudaEventSynchronize(upload);
    for (void* p : std::array<void*,6>{fc1, act, tmp1, tmp2, locks, packet})
      if (p) (void)cudaFree(p);
    if (reused) (void)cudaFree(reused);
    if (partials) (void)cudaFree(partials);
    if (miss_table) (void)cudaFree(miss_table);
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
    if (flat.module.module) (void)cudaLibraryUnload(flat.module.module);
#endif
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
    if (flat_paired.module.module) (void)cudaLibraryUnload(flat_paired.module.module);
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES
    if (packet_codes.module.module) (void)cudaLibraryUnload(packet_codes.module.module);
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
    if (packet_paired.module.module) (void)cudaLibraryUnload(packet_paired.module.module);
#endif
    if (host) (void)cudaFreeHost(host);
    if (upload) (void)cudaEventDestroy(upload);
#ifdef DGPP_HAVE_B12X_PAIRED
    if (paired.module.module) (void)cudaLibraryUnload(paired.module.module);
#endif
#ifdef DGPP_HAVE_B12X_DIRECT
    if (direct.module.module) (void)cudaLibraryUnload(direct.module.module);
#endif
#ifdef DGPP_HAVE_B12X_PROJECTIONS
    if (projection.module.module) (void)cudaLibraryUnload(projection.module.module);
#endif
#ifdef DGPP_HAVE_B12X_MX_NIBBLES
    if (nibble.module.module) (void)cudaLibraryUnload(nibble.module.module);
#endif
    if (nv.module.module) (void)cudaLibraryUnload(nv.module.module);
    if (mx.module.module) (void)cudaLibraryUnload(mx.module.module);
  }
};
Sm12xMoe::Sm12xMoe(int group, bool mx_nibbles, expert::PacketDirect direct)
    : impl_(std::make_unique<Impl>(group, mx_nibbles, direct)) { impl_->initialize(); }
Sm12xMoe::~Sm12xMoe() = default;
const uint64_t* Sm12xMoe::native_miss_table() const { return impl_->miss_table; }
bool Sm12xMoe::supports_packet(int rows) const {
  const auto& c = *impl_;
  if (c.packet_mode == expert::PacketDirect::kOff || rows < 1 || rows > M ||
      prepared_verify_input(rows) || sm12x_projection_mode()) return false;
  if (c.packet_mode == expert::PacketDirect::kV1) return rows <= 8;
  if (c.direct_rows(rows)) return false;
  if (c.pair_wide && rows > 8) {
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
    if (c.flat_prebound) return c.flat_paired.module.module;
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
    return c.packet_paired.module.module;
#else
    return false;
#endif
  }
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
  if (c.flat_prebound) return c.flat.module.module;
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES
  return c.packet_codes.module.module;
#else
  return false;
#endif
}
const uint8_t* Sm12xMoe::prepared_verify_input(int rows) const {
  // Both buffers are disjoint from the shared lane. The native kernel replaces
  // b12x for the whole wave, so its FC1 and SwiGLU scratch can be reused.
  constexpr int max_rows = 8;
  static_assert(max_rows * H * 33 / 32 <= M*K*2*I*sizeof(uint16_t));
  static_assert(max_rows * K * I * 33 / 32 <= M*K*I*sizeof(uint16_t));
  return impl_->native_verify && rows >= 2 && rows <= max_rows
      ? reinterpret_cast<const uint8_t*>(impl_->fc1) : nullptr;
}
const uint8_t* Sm12xMoe::prepare_verify_input(const uint16_t* hidden, int rows, cudaStream_t stream) {
  if (auto* codes = const_cast<uint8_t*>(prepared_verify_input(rows))) {
    launch_mxfp8_quantize_rows(hidden, H, rows, H, codes, codes + rows * H, stream);
    return codes;
  }
  return nullptr;
}
void Sm12xMoe::prepare_device(const uint64_t* table, const int32_t* ids,
                            ExpertDemand* demand, int rows, cudaStream_t stream, bool resident_wave, bool encoded) {
  if (rows < 1 || rows > M) throw std::invalid_argument("b12x device route row count");
  launch_expert_route_packet(reinterpret_cast<int32_t*>(impl_->packet + E*6*sizeof(uint64_t)), table, ids, demand,
                             rows, stream, resident_wave, impl_->direct_rows(rows) ||
                             (encoded && impl_->packet_mode == expert::PacketDirect::kV1));
}
std::span<const uint64_t> Sm12xMoe::upload_packet_bindings(std::span<const expert::PacketSource> sources, cudaStream_t stream) {
  auto& c = *impl_;
  if (sources.size() != E || c.packet_mode != expert::PacketDirect::kB12x)
    throw std::invalid_argument("invalid direct prefill table");
  if (c.uploaded) DGPP_CUDA_OK(cudaEventSynchronize(c.upload));
  auto* table = reinterpret_cast<uint64_t*>(c.host);
  // W4A8 gate/up and down both consume the tagged blob ABI, including in a
  // prebound b12x world. This private table is never a b12x graph directory.
  for (int e = 0; e < E; ++e) sources[e].write_binding(table + 3*e, table + 3*(E+e), c.packet_mode, true);
  const std::span<const uint64_t> uploaded{reinterpret_cast<const uint64_t*>(c.packet), E*6};
  DGPP_CUDA_OK(cudaMemcpyAsync(c.packet, c.host, uploaded.size_bytes(), cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaEventRecord(c.upload, stream));
  c.uploaded = true;
  return uploaded;
}
void Sm12xMoe::prepare(std::span<const int32_t> ids,
    std::span<const uint8_t* const> addresses, int rows, cudaStream_t stream,
    std::span<const int> execute_experts, std::span<const expert::PacketSource> packets) {
  const bool encoded = !packets.empty();
  if (rows < 1 || rows > M || ids.size() != static_cast<size_t>(rows*K) ||
      (encoded ? (!addresses.empty() || packets.size() != E || !supports_packet(rows)) : addresses.size() != E))
    throw std::invalid_argument("b12x MoE: unsupported routing geometry");
  auto& c = *impl_;
  if (c.uploaded) DGPP_CUDA_OK(cudaEventSynchronize(c.upload));
  auto* table = reinterpret_cast<uint64_t*>(c.host);
  auto bind = [&](int e) {
    if (encoded) {
      if (!packets[e].data || !packets[e].bytes) throw std::invalid_argument("missing compressed expert binding");
      if (c.flat_prebound) packets[e].write_flat_b12x_binding(table + 3*e, table + 3*(E+e), true);
      else packets[e].write_binding(table + 3*e, table + 3*(E+e), c.packet_mode, true);
      return;
    }
    if (!addresses[e]) throw std::invalid_argument("b12x MoE: missing prepared expert binding");
    const auto p = moe_fp4_packed_view(const_cast<uint8_t*>(addresses[e]), H, I, c.group, c.mx_nibbles);
    table[e*3] = reinterpret_cast<uintptr_t>(p.w13);
    table[e*3+1] = reinterpret_cast<uintptr_t>(p.s13);
    table[e*3+2] = reinterpret_cast<uintptr_t>(p.g13);
    table[E*3+e*3] = reinterpret_cast<uintptr_t>(p.w2);
    table[E*3+e*3+1] = reinterpret_cast<uintptr_t>(p.s2);
    table[E*3+e*3+2] = reinterpret_cast<uintptr_t>(p.g2);
  };
  auto* routes = reinterpret_cast<int32_t*>(c.host + E*6*sizeof(uint64_t));
  auto* experts = routes + M*K*B;
  auto* count = experts + M*K;
  std::array<bool,E> execute;
  execute.fill(execute_experts.empty());
  for (const int e : execute_experts) {
    if (e < 0 || e >= E) throw std::invalid_argument("b12x MoE: invalid wave expert ID");
    execute[e] = true;
  }
  static const bool skip_masked_tiles = [] {
    const char* flag = std::getenv("DGPP_EXPERT_SKIP_MASKED_TILES");
    return flag && flag[0] == '1';
  }();
  // b12x skips a negative expert before reading its weights. Keep its tile
  // in the schedule so the split-K slices of every active tile stay identical.
  // The optional singleton partition uses original expert IDs even on masked tiles.
  const bool skip = skip_masked_tiles && !(c.reused && rows == 4);
  static const bool small_packet = [] {
    const char* value = std::getenv("DGPP_EXPERT_SMALL_HOST_PACKET");
    return value && value[0] == '1';
  }();
  int blocks = 0;
  if (c.direct_rows(rows) || (encoded && c.packet_mode == expert::PacketDirect::kV1)) {
    // A negative ID skips both projections. Preserve the original six slot
    // positions on every wave so independent completions write disjoint rows.
    for (int j = 0; j < rows*K; ++j) {
      const int e = ids[j];
      if (e < 0 || e >= E) throw std::invalid_argument("invalid direct expert ID");
      routes[j] = execute[e] ? e : -1;
      if (execute[e]) bind(e);
    }
  } else if (small_packet && rows <= 8) {
    // The AOT reads only the sorted live tiles. Bind just their experts,
    // including the fallback binding used for masked tiles. Encode the slot
    // in the low bits to preserve stable order across repeated expert IDs.
    constexpr int max_slots = 8*K;
    std::array<int, max_slots> keys;
    const int n = rows*K;
    for (int j = 0; j < n; ++j) {
      if (ids[j] < 0 || ids[j] >= E) throw std::invalid_argument("b12x MoE: invalid expert ID");
      keys[j] = ids[j]*max_slots + j;
    }
    std::sort(keys.begin(), keys.begin()+n);
    for (int j = 0; j < n;) {
      const int e = keys[j]/max_slots;
      bind(e);
      do {
        experts[blocks] = skip && !execute[e] ? -1 : e;
        auto* tile = routes + blocks*B;
        std::fill_n(tile, B, n);
        for (int pos = 0; pos < B && j < n && keys[j]/max_slots == e; ++j, ++pos)
          if (execute[e]) tile[pos] = keys[j]%max_slots;
        ++blocks;
      } while (j < n && keys[j]/max_slots == e);
    }
  } else {
    for (int e = 0; e < E; ++e) bind(e);
    std::fill_n(routes, M*K*B, rows*K);
    std::fill_n(experts, M*K, 0);
    std::array<std::vector<int32_t>,E> groups;
    for (int j = 0; j < rows*K; ++j) {
      if (ids[j] < 0 || ids[j] >= E) throw std::invalid_argument("b12x MoE: invalid expert ID");
      groups[ids[j]].push_back(j);
    }
    for (int e = 0; e < E; ++e)
      for (size_t begin = 0; begin < groups[e].size(); begin += B) {
        experts[blocks] = skip && !execute[e] ? -1 : e;
        if (execute[e])
          for (int j = 0; j < B && begin+j < groups[e].size(); ++j)
            routes[blocks*B+j] = groups[e][begin+j];
        ++blocks;
      }
  }
  *count = blocks*B;
  DGPP_CUDA_OK(cudaMemcpyAsync(c.packet, c.host, kPacket, cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaEventRecord(c.upload, stream));
  c.uploaded = true;
}
bool Sm12xMoe::run(const uint16_t* hidden, const int32_t* ids, const float* weights,
                   float* out, int rows, cudaStream_t stream, const uint64_t* bindings, expert::ExpertProjection part,
                   const uint8_t* verify_input, bool encoded) {
  if (rows < 1 || rows > M) throw std::invalid_argument("b12x MoE: row count exceeds capacity");
  auto& c = *impl_;
  if (part != expert::ExpertProjection::kAll) {
#ifdef DGPP_HAVE_B12X_PROJECTIONS
    if (!c.projection.module.module || bindings)
      throw std::logic_error("b12x projection requires the loaded MX backend and a host-prepared wave");
#else
    throw std::logic_error("b12x projection AOT is unavailable");
#endif
  }
  // Captured layers already own a published device table. Host-serviced
  // waves carry their private masked bindings in the uploaded packet.
  auto* table = bindings ? reinterpret_cast<uint8_t*>(const_cast<uint64_t*>(bindings)) : c.packet;
  if (encoded) {
    if (!supports_packet(rows) || part != expert::ExpertProjection::kAll || verify_input)
      throw std::logic_error("incompatible compressed expert dispatch");
    if (c.packet_mode == expert::PacketDirect::kV1) {
      launch_moe_mx_packet_direct(hidden, reinterpret_cast<const int32_t*>(c.packet + E*6*sizeof(uint64_t)),
          reinterpret_cast<const uint64_t*>(table), out, rows, H, I, E, c.partials, c.partial_bytes, stream);
      return false;
    }
  }
  if (verify_input) {
    if (verify_input != prepared_verify_input(rows) || part != expert::ExpertProjection::kAll)
      throw std::logic_error("invalid native MX verification input");
    launch_moe_mxfp4_verify(verify_input, reinterpret_cast<uint8_t*>(c.act), out,
        reinterpret_cast<const uint64_t*>(table),
        reinterpret_cast<const int32_t*>(c.packet + E*6*sizeof(uint64_t)), rows, stream);
    return false;
  }
  auto invoke = [&]<class Backend>(Backend& backend) {
    typename Backend::Fc1 fc1{c.fc1};
    typename Backend::Act act{c.act};
    typename Backend::Fc2 fc2{out};
    auto* packed = reinterpret_cast<int32_t*>(c.packet + E*6*sizeof(uint64_t));
    if (c.reused && rows == 4) {
      launch_mxfp4_verify_singletons(hidden, c.act, out, reinterpret_cast<const uint64_t*>(table),
                                     ids, packed, c.reused, stream);
      packed = c.reused;
    }
    typename Backend::Routes routes{packed};
    typename Backend::Experts experts{packed+M*K*B};
    typename Backend::Count count{packed+M*K*(B+1)};
    typename Backend::Amax amax{c.tmp1};
    typename Backend::Tmp1 tmp1{c.tmp1};
    typename Backend::Tmp2 tmp2{c.tmp2};
    typename Backend::Locks locks{c.locks};
    // The generated C ABI does not express read-only pointer qualifiers.
    auto* input = const_cast<uint16_t*>(hidden);
    return Backend::launch(&backend.module, input, input, input,
        table, table+E*3*sizeof(uint64_t), int64_t(E)*2*I*H/8, int64_t(E)*H*I/8,
        &fc1, &act, &fc2, c.tmp1, c.tmp1, c.tmp1, c.tmp1, &routes, &experts, &count, &amax,
        static_cast<int32_t>(part), const_cast<float*>(weights), &tmp1, &tmp2, &locks, c.tmp1, c.tmp1, c.tmp1,
        const_cast<int32_t*>(ids), c.tmp1, c.tmp1,
        E, 0, rows, rows == 6 && part == expert::ExpertProjection::kAll ? c.six_row_blocks : 32, stream);
  };
#ifdef DGPP_HAVE_B12X_FLAT_BOUND
  if (encoded && c.flat_prebound) {
    const int status =
#ifdef DGPP_HAVE_B12X_FLAT_BOUND_PAIRED
        c.pair_wide && rows > 8 ? invoke(c.flat_paired) :
#endif
        invoke(c.flat);
    if (status) throw std::runtime_error("prebound MXF1 b12x launch failed: " + std::to_string(status));
    return true;
  }
#endif
  const int status =
#ifdef DGPP_HAVE_B12X_PACKET_CODES_PAIRED
      encoded && c.pair_wide && rows > 8 ? invoke(c.packet_paired) :
#endif
#ifdef DGPP_HAVE_B12X_PACKET_CODES
      encoded ? invoke(c.packet_codes) :
#endif
#ifdef DGPP_HAVE_B12X_DIRECT
      c.direct_rows(rows) ? invoke(c.direct) :
#endif
#ifdef DGPP_HAVE_B12X_PAIRED
      c.pair_wide && rows > 8 ? invoke(c.paired) :
#endif
#ifdef DGPP_HAVE_B12X_PROJECTIONS
      part != expert::ExpertProjection::kAll ? invoke(c.projection) :
#endif
#ifdef DGPP_HAVE_B12X_MX_NIBBLES
      c.mx_nibbles ? invoke(c.nibble) :
#endif
      c.group == 32 ? invoke(c.mx) : invoke(c.nv);
  if (status) throw std::runtime_error("b12x MoE AOT launch failed: " + std::to_string(status));
  return false;
}
#else
struct Sm12xMoe::Impl {};
const uint64_t* Sm12xMoe::native_miss_table() const { return nullptr; }
bool Sm12xMoe::supports_packet(int) const { return false; }
std::span<const uint64_t> Sm12xMoe::upload_packet_bindings(std::span<const expert::PacketSource>, cudaStream_t) {
  throw std::logic_error("b12x AOT is unavailable");
}
const uint8_t* Sm12xMoe::prepared_verify_input(int) const { return nullptr; }
const uint8_t* Sm12xMoe::prepare_verify_input(const uint16_t*, int, cudaStream_t) { return nullptr; }
void Sm12xMoe::prepare_device(const uint64_t*, const int32_t*, ExpertDemand*, int, cudaStream_t, bool, bool) {
  throw std::logic_error("b12x AOT is unavailable");
}
Sm12xMoe::Sm12xMoe(int, bool, expert::PacketDirect) { throw std::logic_error("b12x AOT is unavailable"); }
Sm12xMoe::~Sm12xMoe() = default;
void Sm12xMoe::prepare(std::span<const int32_t>, std::span<const uint8_t* const>, int, cudaStream_t,
                       std::span<const int>, std::span<const expert::PacketSource>) {
  throw std::logic_error("b12x AOT is unavailable");
}
bool Sm12xMoe::run(const uint16_t*, const int32_t*, const float*, float*, int, cudaStream_t, const uint64_t*, expert::ExpertProjection, const uint8_t*, bool) {
  throw std::logic_error("b12x AOT is unavailable");
}
#endif
}  // namespace dgpp
