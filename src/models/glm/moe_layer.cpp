#include "loaders/exl3_global_arena.hpp"
#include "loaders/exl3_request_residency.hpp"
#include "loaders/exl3_prefill_reader.hpp"
#include "loaders/exl3_ready_routes.hpp"
#include "loaders/exl3_retained_slots.hpp"
#include "models/glm/moe_layer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sys/mman.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <thread>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/log.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/dspark_experts.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/hadamard32.hpp"
#include "kernels/moe_w4a4.hpp"
#include "kernels/moe_mxfp4_native.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/moe_fp4_pack.hpp"
#include "kernels/packq_gemm.hpp"
#include "kernels/scale_gemm.hpp"
#include "kernels/sm12x_moe.hpp"
#include "kernels/expert_demand.hpp"
#include "models/glm/step_timing.hpp"
#include "loaders/expert_cache_cuda.hpp"

namespace dgpp {

static bool moe_w4a4_eligible(int hidden, int inter, size_t rows);

namespace {
int native_mx_prefill_mode() {
  static const int mode = [] {
    const char* v = std::getenv("DGPP_MOE_MX_NATIVE_PREFILL");
    return v ? std::atoi(v) : 0;
  }();
  return mode;
}
int mx_fused_activation_mode() {
  static const int mode = [] {
    const char* v = std::getenv("DGPP_MX_FUSED_ACTIVATION");
    return v && !std::getenv("DGPP_MOE_CHAIN_DUMP") ? std::atoi(v) : 0;
  }();
  return mode;
}
bool direct_mx_prefill_schedule() {
  static const bool matching = [] {
    const char* tile = std::getenv("DGPP_MOE_MX_NATIVE_TILE_ROWS");
    const char* stages = std::getenv("DGPP_MOE_MX_NATIVE_STAGES");
    const char* skip = std::getenv("DGPP_MOE_MX_NATIVE_TAIL_SKIP");
    return tile && std::atoi(tile) == 128 && (!stages || std::atoi(stages) == 2) && (!skip || skip[0] != '0');
  }();
  return matching && native_mx_prefill_mode() == 1 && mx_fused_activation_mode() == 3;
}
bool exl3_indexed_rotation() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_EXL3_INDEXED_ROTATION");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

bool exl3_prefill_reuses_views() {
  static const bool enabled = [] {
    const char* flag = std::getenv("DGPP_EXL3_PREFILL_REUSE_VIEWS");
    return flag && std::string_view(flag) == "1";
  }();
  return enabled;
}

bool prefill_needs_gather(const GlmMoeConfig& cfg) {
  return !cfg.exl3_experts || !exl3_indexed_rotation() || std::getenv("DGPP_MOE_CHAIN_DUMP");
}

// The routed tables' per-matrix view (the per-projection form reads each
// projection from its own table; the uniform forms from the one bound).
MoeExpertView routed_view(const GlmMoeWeights& w, size_t i, const expert::Exl3RequestResidency* cache) {
  if (w.exl3()) {
    // The rotations and geometry follow the logical expert. Only the
    // trellis payload follows a promotion into a different physical slot.
    auto view = MoeExpertView::of(w.experts_exl3[i]);
    const size_t physical = cache ? size_t(cache->location(i / 3)) * 3 + i % 3 : i;
    const size_t offset = w.exl3_stage_offsets ? w.exl3_stage_offsets[physical] : SIZE_MAX;
    view.payload = offset == SIZE_MAX ? w.experts_exl3[physical].tiles : w.exl3_stage_device + offset;
    return view;
  }
  if (w.fp4_of(static_cast<int>(i % 3))) return MoeExpertView::of(w.experts_fp4[i]);
  if (w.packq()) return MoeExpertView::of(w.experts_packed[i]);
  return MoeExpertView::of(w.experts[i]);
}
// The routed inter slice: expert 0's gate rows in whichever table holds it
// — under EXL3 the widest expert's (the slices alternate by parity:
// exl3_expert_block_split), the buffers' width.
int routed_inter_of(const GlmMoeWeights& w, int E) {
  if (w.exl3()) {
    int64_t widest = 0;
    for (int e = 0; e < E; ++e) widest = std::max(widest, w.experts_exl3[static_cast<size_t>(e) * 3].rows);
    return static_cast<int>(widest);
  }
  if (w.packq()) return static_cast<int>(w.experts_packed[0].rows);
  if (w.fp4_of(0)) return static_cast<int>(w.experts_fp4[0].rows);
  return static_cast<int>(w.experts[0].rows);
}
// The fp4 scale group of the layer's NVFP4 / MXFP4 matrices (kFp4Group
// when there are none).
int fp4_group_of(const GlmMoeWeights& w) {
  for (int i = 0; i < 3; ++i)
    if (w.fp4_of(i)) return w.experts_fp4[static_cast<size_t>(i)].scale_group;
  return kFp4Group;
}

int paged_shared_rows(int tokens, int hidden, int intermediate) {
  static const bool wide = [] {
    const char* flag = std::getenv("DGPP_SHARED_WIDE_ROWS");
    return flag && flag[0] == '1';
  }();
  if (wide && tokens > 4 && tokens <= 8 && size_t(tokens) * intermediate * 2 <= 48 * 1024)
    return tokens;
  return moe_shared_run_rows(tokens, hidden);
}

bool fp4_grouped_decode_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_MOE_FP4_GROUPED_DECODE");
    const char* w4a4 = std::getenv("DGPP_MOE_W4A4");
    return value && value[0] == '1' && !(w4a4 && w4a4[0] == '1');
  }();
  return enabled;
}

expert::Exl3PrefillReader::Job exl3_read_job(const GlmMoeWeights& w, int expert, int scratch) {
  if (!w.exl3_extents || !w.exl3_stage_offsets || !w.exl3_stage_host || !w.exl3_stage_device)
    throw std::logic_error("EXL3 miss requires prepared extents and mapped scratch");
  expert::Exl3PrefillReader::Job job{expert, {}};
  for (int p = 0; p < 3; ++p) {
    const int logical = 3 * expert + p, physical = 3 * scratch + p;
    const size_t bytes = w.experts_exl3[logical].tiles_bytes();
    const size_t offset = w.exl3_stage_offsets[physical];
    if (offset == SIZE_MAX || w.exl3_extents[logical].fd < 0 || bytes != w.experts_exl3[physical].tiles_bytes())
      throw std::logic_error("EXL3 missing projection extent or incompatible scratch slot");
    job.ranges[p] = {w.exl3_extents[logical], w.exl3_stage_host + offset, bytes};
  }
  return job;
}

std::array<size_t, 3> exl3_retained_offsets(const GlmMoeWeights& w, int expert_id) {
  const size_t base = 3 * size_t(expert_id);
  std::array<int, 3> order{0, 1, 2};
  if (expert::coalesce_exl3_projections()) {
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return w.exl3_extents[base + a].offset < w.exl3_extents[base + b].offset;
    });
  }
  std::array<size_t, 3> offsets;
  size_t next = 0;
  for (int p : order) {
    offsets[p] = next;
    next += w.experts_exl3[base + p].tiles_bytes();
  }
  return offsets;
}

bool promote_exl3_from_scratch(const GlmMoeWeights& w, int expert, int scratch, int slot, cudaStream_t stream,
                              bool batch_copy = false, const uint8_t* retained = nullptr) {
  std::array<Exl3CopyBatch::Range, 3> ranges;
  const auto offsets = retained ? exl3_retained_offsets(w, expert) : std::array<size_t, 3>{};
  for (int p = 0; p < 3; ++p) {
    const auto& target = w.experts_exl3[3 * slot + p];
    const size_t bytes = w.experts_exl3[3 * expert + p].tiles_bytes();
    const size_t offset = w.exl3_stage_offsets[3 * scratch + p];
    if (offset == SIZE_MAX || w.exl3_stage_offsets[3 * slot + p] != SIZE_MAX || target.tiles_bytes() != bytes)
      throw std::logic_error("EXL3 incompatible promotion slots");
    ranges[p] = {retained ? retained + offsets[p] : w.exl3_stage_device + offset,
                 const_cast<uint8_t*>(target.tiles), bytes};
  }
  const auto aligned = [](const Exl3CopyBatch::Range& range) {
    return ((reinterpret_cast<uintptr_t>(range.source) |
             reinterpret_cast<uintptr_t>(range.destination) | range.bytes) & 15) == 0;
  };
  if (batch_copy && std::all_of(ranges.begin(), ranges.end(), aligned)) {
    Exl3CopyBatch batch{};
    batch.count = static_cast<int>(ranges.size());
    std::copy(ranges.begin(), ranges.end(), batch.ranges);
    launch_exl3_copy(batch, stream);
    return true;
  }
  for (const auto& range : ranges)
    DGPP_CUDA_OK(cudaMemcpyAsync(range.destination, range.source, range.bytes, cudaMemcpyDeviceToDevice, stream));
  return false;
}
}  // namespace

namespace {
bool g_prefill_bf16_partials = false;
bool g_prefill_fold_scales = false;
bool g_expert_tile_list = true;
bool g_expert_gemm_pair = false;
}  // namespace

void GlmMoeLayer::set_prefill_options(bool bf16_partials, bool fold_scales, bool tile_list, bool pair) {
  g_prefill_bf16_partials = bf16_partials;
  g_prefill_fold_scales = fold_scales;
  g_expert_tile_list = tile_list;
  g_expert_gemm_pair = pair;
}
bool GlmMoeLayer::prefill_bf16_partials() { return g_prefill_bf16_partials; }
bool GlmMoeLayer::prefill_fold_scales() { return g_prefill_fold_scales; }

size_t GlmMoeLayer::scratch_bytes(const GlmMoeConfig& cfg, int max_tokens,
                                  int decode_slots, int graph_table_slots,
                                  size_t* pinned_bytes) {
  const size_t M = static_cast<size_t>(std::max(max_tokens, 0));
  const size_t H = static_cast<size_t>(cfg.hidden);
  const size_t I = static_cast<size_t>(cfg.inter);
  const size_t K = static_cast<size_t>(cfg.top_k);
  const size_t E = static_cast<size_t>(cfg.n_experts);
  const size_t rows_total = M * (K + 1);
  const size_t tk_max = M * K;
  const size_t segs_max = E + 1;
  size_t dev = 0, pin = 0;
  if (decode_slots > 0 && sm12x_moe_enabled(cfg.hidden, cfg.inter, cfg.n_experts, cfg.top_k)) {
    dev += Sm12xMoe::device_bytes(cfg.packet_direct);
    pin += Sm12xMoe::pinned_bytes();
  }
  dev += M * K * 4 * 2;              // d_ids_, d_weights_
  dev += M * E * 4 * 2;              // d_biased_, d_scores_
  dev += rows_total * 4;             // d_rows_
  dev += tk_max * 4 * 2;             // d_row_w_, d_slot_row_
  dev += segs_max * sizeof(MoeSegment);
  dev += segs_max * 3 * sizeof(MoeExpertView);
  dev += static_cast<size_t>(moe_tile_list_capacity(static_cast<int>(segs_max), static_cast<int>(tk_max),
                                                    kPackqGemmWideRows)) * sizeof(MoeTile) + 4;
  pin += tk_max * 4 * 2;             // h_ids_pinned_, h_weights_pinned_
  pin += M * E * 4;                  // h_biased_pinned_
  pin += rows_total * 4;             // h_seg_rows_
  pin += tk_max * 4;                 // h_slot_row_
  pin += segs_max * sizeof(MoeSegment);
  pin += static_cast<size_t>(kViewRing) * segs_max * 3 * sizeof(MoeExpertView);
  if (prefill_needs_gather(cfg)) dev += rows_total * H * 2;
  dev += rows_total * I * 2 * 3;     // d_gate_, d_up_, d_act_
  dev += rows_total * H * 4;         // d_down_
  dev += M * H * 4;                  // d_acc_
  if (cfg.routed_int8_activations) {
    const size_t rows_h = std::max(rows_total, static_cast<size_t>(std::max(decode_slots, 0)));
    const size_t rows_a = std::max(rows_total, static_cast<size_t>(std::max(decode_slots, 0)) * (K + 1));
    dev += rows_h * H + rows_h * (H / 128) * 4;  // d_hidden_q_, d_hidden_qs_
    dev += rows_a * I + rows_a * (I / 128) * 4;  // d_act_q_, d_act_qs_
  }
  if (cfg.exl3_experts) {
    // d_xh_g_, d_xh_u_ [rows_x, H] and d_xh_d_ [rows_x, I] fp16: the
    // decode slots' rows and the grouped chain's gathered rows share them.
    const size_t rows_x = std::max(rows_total, static_cast<size_t>(std::max(decode_slots, 0)) * (K + 1));
    dev += rows_x * H * 2 * 2 + rows_x * I * 2;
  }
  if (decode_slots > 0) {
    const size_t rows = static_cast<size_t>(decode_slots) * (K + 1);
    dev += rows * I * 2 + rows * H * 4 + rows * 4;
    dev += static_cast<size_t>(decode_slots) * H * 2;  // d_hidden_rot_
    dev += static_cast<size_t>(decode_slots) * sizeof(int);
    if (cfg.shared_mma_aside) dev += static_cast<size_t>(decode_slots) * I * 2 * 3;
    dev += sizeof(MoeExpertView) * (E + 1) * 3;
    if (graph_table_slots > 0) {
      const size_t table = sizeof(MoeExpertView) * (E + 1) * 3 * static_cast<size_t>(graph_table_slots);
      pin += table;
      dev += table;
      if (cfg.exl3_experts && expert::paged_exl3_decode()) {
        pin += E * (static_cast<size_t>(graph_table_slots) + std::min(E, size_t(decode_slots) * K));
        dev += E;
      }
    }
  }
  if (pinned_bytes) *pinned_bytes = pin;
  return dev;
}

GlmMoeLayer::GlmMoeLayer(const GlmMoeWeights& weights, const GlmMoeConfig& cfg,
                          int max_tokens, int decode_slots,
                          int graph_table_slots)
    : w_(weights), cfg_(cfg), max_tokens_(max_tokens),
      decode_slots_(decode_slots), graph_table_slots_(graph_table_slots) {
  if (w_.exl3()) {
    int device = 0, host_tables = 0, pageable = 0;
    DGPP_CUDA_OK(cudaGetDevice(&device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&host_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device));
    exl3_gpu_copy_ = host_tables && pageable;
  }
  if (decode_slots > 0 && sm12x_moe_enabled(cfg.hidden, cfg.inter, cfg.n_experts, cfg.top_k))
    sm12x_moe_ = std::make_unique<Sm12xMoe>(fp4_group_of(w_), cfg.mx_packed_scales, cfg.packet_direct);
  GlmMoeConfig::validate_config(cfg_);
  if (max_tokens_ <= 0)
    throw std::invalid_argument("GlmMoeLayer: max_tokens must be positive");
  if (decode_slots_ < 0)
    throw std::invalid_argument("GlmMoeLayer: decode_slots must be >= 0");
  if (graph_table_slots_ < 0)
    throw std::invalid_argument(
        "GlmMoeLayer: graph_table_slots must be >= 0");
  const bool bias_required = cfg_.router_mode == MoeRouterMode::SigmoidBias;
  if (!w_.router_gate || (bias_required && !w_.router_bias) ||
      (!w_.experts && !w_.experts_fp4 && !w_.experts_packed && !w_.experts_exl3) ||
      (has_shared() && !w_.shared[0].payload && !w_.shared_fp4[0].payload &&
       !w_.shared_packed[0].packed && !w_.shared_exl3[0].tiles))
    throw std::invalid_argument("GlmMoeLayer: null weight pointer");
  if (w_.shared_nvfp4() && !w_.nvfp4())
    throw std::invalid_argument(
        "GlmMoeLayer: an NVFP4 shared expert needs NVFP4 routed experts (one table)");
  if (w_.shared_packq() && !w_.packq())
    throw std::invalid_argument(
        "GlmMoeLayer: a packed shared expert needs packed routed experts (one table)");
  if (w_.packq() && has_shared() && !w_.shared_packq())
    throw std::invalid_argument(
        "GlmMoeLayer: packed routed experts need a packed shared expert (the slot kernels' table)");
  if (w_.shared_exl3_set() && !w_.exl3())
    throw std::invalid_argument("GlmMoeLayer: an EXL3 shared expert needs EXL3 routed experts (one table)");
  if (w_.exl3() && has_shared() && !w_.shared_exl3_set())
    throw std::invalid_argument("GlmMoeLayer: EXL3 routed experts need an EXL3 shared expert (the slot kernels' table)");
  {
    const int forms = (w_.experts != nullptr) + (w_.experts_fp4 != nullptr) + (w_.experts_packed != nullptr) +
                      (w_.experts_exl3 != nullptr);
    // One format, or the per-projection form (docs/flint_plan.md D2): the
    // fp8 and NVFP4 tables both bound with a mask naming a true mix.
    const bool mixed_ok = forms == 2 && w_.mixed() && w_.routed_fp4_mask != 0 && w_.routed_fp4_mask < 7;
    if (forms != 1 && !mixed_ok)
      throw std::invalid_argument(
          "GlmMoeLayer: routed experts must be bound in exactly one format (or the fp8 and NVFP4 "
          "tables with a per-projection mask)");
  }

  const int M = max_tokens_;
  const size_t H = static_cast<size_t>(cfg_.hidden);
  const size_t I = static_cast<size_t>(cfg_.inter);
  // Plain device memory, not managed: nothing on the host
  // ever dereferences these (the traces and the diagnostic path leave via
  // cudaMemcpyAsync), and on the GB10 managed pages are the slow
  // translation path for every kernel that touches them — the decode
  // slot chain touches them ~700 times per token.
  DGPP_CUDA_OK(cudaMalloc(&d_ids_, static_cast<size_t>(M) * cfg_.top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_weights_, static_cast<size_t>(M) * cfg_.top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_biased_,
                                  static_cast<size_t>(M) * cfg_.n_experts * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_scores_,
                                  static_cast<size_t>(M) * cfg_.n_experts * 4));
  // The grouped prefill path's rows: every routed (token, slot) plus the
  // tokens once more for the shared expert.
  const size_t rows_total = static_cast<size_t>(M) * (cfg_.top_k + 1);
  const size_t tk_max = static_cast<size_t>(M) * cfg_.top_k;
  const size_t segs_max = static_cast<size_t>(cfg_.n_experts) + 1;
  DGPP_CUDA_OK(cudaMalloc(&d_rows_, rows_total * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_row_w_, tk_max * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_slot_row_, tk_max * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_segs_, segs_max * sizeof(MoeSegment)));
  DGPP_CUDA_OK(cudaMalloc(&d_views_prefill_, segs_max * 3 * sizeof(MoeExpertView)));
  tiles_cap_ = moe_tile_list_capacity(static_cast<int>(segs_max), static_cast<int>(tk_max), kPackqGemmWideRows);
  DGPP_CUDA_OK(cudaMalloc(&d_tiles_, static_cast<size_t>(tiles_cap_) * sizeof(MoeTile)));
  DGPP_CUDA_OK(cudaMalloc(&d_tile_count_, sizeof(int32_t)));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_pinned_), tk_max * 4,
                             cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_weights_pinned_),
                             tk_max * 4, cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_biased_pinned_),
                             static_cast<size_t>(M) * cfg_.n_experts * 4,
                             cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_seg_rows_),
                             rows_total * 4, cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_slot_row_), tk_max * 4,
                             cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_segs_),
                             segs_max * sizeof(MoeSegment), cudaHostAllocDefault));
  // The expert-view upload ring (see the member's comment).
  view_table_entries_ = segs_max * 3;
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_view_ring_),
                             static_cast<size_t>(kViewRing) * view_table_entries_ *
                                 sizeof(MoeExpertView),
                             cudaHostAllocDefault));
  for (int i = 0; i < kViewRing; ++i)
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&view_ring_event_[i],
                                          cudaEventDisableTiming));
  if (prefill_needs_gather(cfg_)) DGPP_CUDA_OK(cudaMalloc(&d_gather_, rows_total * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_gate_, rows_total * I * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_up_, rows_total * I * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_act_, rows_total * I * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_down_, rows_total * H * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&d_acc_, M * H * sizeof(float)));
  if (cfg_.routed_int8_activations) {
    if (H % 128 != 0 || I % 128 != 0)
      throw std::invalid_argument("GlmMoeLayer: the int8 activation codes need hidden and inter multiples of 128");
    const size_t rows_h = std::max(rows_total, static_cast<size_t>(std::max(decode_slots_, 0)));
    const size_t rows_a = std::max(rows_total, static_cast<size_t>(std::max(decode_slots_, 0)) * (cfg_.top_k + 1));
    DGPP_CUDA_OK(cudaMalloc(&d_hidden_q_, rows_h * H));
    DGPP_CUDA_OK(cudaMalloc(&d_hidden_qs_, rows_h * (H / 128) * sizeof(float)));
    DGPP_CUDA_OK(cudaMalloc(&d_act_q_, rows_a * I));
    DGPP_CUDA_OK(cudaMalloc(&d_act_qs_, rows_a * (I / 128) * sizeof(float)));
  }
  if (cfg_.exl3_experts) {
    if (H % kExl3Block != 0 || I % kExl3Block != 0)
      throw std::invalid_argument("GlmMoeLayer: the EXL3 experts need hidden and inter multiples of 128");
    const size_t rows_x =
        std::max(rows_total, static_cast<size_t>(std::max(decode_slots_, 0)) * (cfg_.top_k + 1));
    DGPP_CUDA_OK(cudaMalloc(&d_xh_g_, rows_x * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_xh_u_, rows_x * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_xh_d_, rows_x * I * 2));
  }
  h_counts_.assign(cfg_.n_experts, 0);

  // Decode-slot scratch: tokens*(top_k+1) rows — routed slots plus the
  // shared expert's, per token. Sized by the decode-row bound, not
  // max_tokens: a short-prompt model still decodes full slots.
  if (decode_slots_ > 0) {
    const size_t rows =
        static_cast<size_t>(decode_slots_) * (cfg_.top_k + 1);
    DGPP_CUDA_OK(cudaMalloc(&d_slot_act_, rows * I * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_hidden_rot_, static_cast<size_t>(decode_slots_) * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_slot_down_, rows * H * sizeof(float)));
    DGPP_CUDA_OK(cudaMalloc(&d_slot_order_, rows * sizeof(int32_t)));
    DGPP_CUDA_OK(cudaMalloc(&d_slot_runs_, (rows + moe_run_groups_max(static_cast<int>(rows))) * sizeof(int32_t)));
    DGPP_CUDA_OK(cudaMalloc(&d_tile_counter_, 2 * sizeof(int)));
    DGPP_CUDA_OK(cudaMemset(d_tile_counter_, 0, 2 * sizeof(int)));
    if (cfg_.shared_mma_aside) {
      const size_t sh = static_cast<size_t>(decode_slots_) * I * 2;
      DGPP_CUDA_OK(cudaMalloc(&d_sh_gate_, sh));
      DGPP_CUDA_OK(cudaMalloc(&d_sh_up_, sh));
      DGPP_CUDA_OK(cudaMalloc(&d_sh_act_, sh));
      for (cudaStream_t& st : sh_side_) DGPP_CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_up_done_, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming));
    }
    if (cfg_.shared_run_lane && cfg_.n_shared_experts > 0) {
      DGPP_CUDA_OK(cudaStreamCreateWithFlags(&sh_lane_, cudaStreamNonBlocking));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_lane_fork_, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_lane_join_, cudaEventDisableTiming));
      int dev = 0, sms = 0;
      DGPP_CUDA_OK(cudaGetDevice(&dev));
      DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
      sh_lane_blocks_ = sms;  // one block an SM (the kernels' comment)
    }
    // The fused router selection's tickets: one per decode row, zero at
    // rest (the last block of each launch resets its own).
    DGPP_CUDA_OK(cudaMalloc(&d_router_counters_,
                            static_cast<size_t>(decode_slots_) * sizeof(int)));
    DGPP_CUDA_OK(cudaMemset(d_router_counters_, 0,
                            static_cast<size_t>(decode_slots_) * sizeof(int)));
    // One table of every expert's three views (plus the NVFP4 shared
    // expert's three, entry n_experts — the (E+1)-entry table, sized so
    // whatever the shared format), re-uploaded per eager enqueue_decode
    // from the upload ring (see h_view_ring_'s comment).
    DGPP_CUDA_OK(cudaMalloc(
        &d_expert_views_,
        sizeof(MoeExpertView) * static_cast<size_t>(cfg_.n_experts + 1) * 3));
    // Per-slot capture sources: each recorded upload node bakes its
    // slot's address, whose contents freeze at capture time (resident
    // bindings). The eager path never touches these.
    if (graph_table_slots_ > 0) {
      const size_t table_bytes =
          sizeof(MoeExpertView) * static_cast<size_t>(cfg_.n_experts + 1) * 3 *
          static_cast<size_t>(graph_table_slots_);
      DGPP_CUDA_OK(cudaHostAlloc(
          reinterpret_cast<void**>(&h_expert_views_graph_), table_bytes,
          cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaMalloc(&d_expert_views_graph_, table_bytes));
      graph_table_ready_.assign(static_cast<size_t>(graph_table_slots_),
                                false);
      exl3_graph_views_.resize(static_cast<size_t>(graph_table_slots_));
    }
  }
}

GlmMoeLayer::~GlmMoeLayer() {
  if (exl3_reader_ && exl3_reader_->limited_notifications())
    DGPP_LOG_INFO("EXL3 staging: {} decode batches notified only required readers",
                  exl3_reader_->limited_notifications());
  if (exl3_retained_) {
    DGPP_LOG_INFO("EXL3 decode retention: {} hits, {} direct fills", exl3_retained_hits_, exl3_retained_fills_);
    DGPP_LOG_INFO("EXL3 retained service views: {} uploads, {} bytes",
                  exl3_retained_view_uploads_, exl3_retained_view_bytes_);
    cudaFree(d_exl3_retained_views_);
    cudaFreeHost(h_exl3_retained_views_);
  }
  if (exl3_reader_ && expert::coalesce_exl3_projections())
    DGPP_LOG_INFO("EXL3 staging: {} coalesced expert reads", exl3_reader_->coalesced_reads());
  if (exl3_reader_ && exl3_reader_->aio_reads())
    DGPP_LOG_INFO("EXL3 staging: {} native AIO expert reads", exl3_reader_->aio_reads());
  if (h_exl3_ready_routes_)
    DGPP_LOG_INFO("EXL3 staging: {} packed cold waves", exl3_ready_compact_waves_);
  if (exl3_batched_promotions_)
    DGPP_LOG_INFO("EXL3 batched promotion copies: {}", exl3_batched_promotions_);
  if (exl3_prefill_view_uploads_ || exl3_prefill_view_reuses_)
    DGPP_LOG_INFO("EXL3 prefill graph views: {} uploads, {} reuses",
                  exl3_prefill_view_uploads_, exl3_prefill_view_reuses_);
  for (int decode = 0; decode < 2; ++decode) {
    const auto& s = exl3_stage_stats_[decode];
    if (s.calls) DGPP_LOG_INFO("EXL3 {} staging: {} layer calls, {} unique expert calls, {} cold, {} bytes staged ({} by GPU), {} promotions",
                               decode ? "decode" : "prefill", s.calls, s.requested, s.cold, s.bytes, s.gpu_bytes, s.promotions);
  }
  for (int cold = 0; cold < 2; ++cold) {
    const auto& tiles = exl3_prefill_tiles_[cold];
    if (tiles.issued) DGPP_LOG_INFO("EXL3 prefill routed tiles: {} issued_weighted={} used_weighted={}",
                                    cold ? "cold" : "resident", tiles.issued, tiles.used);
    if (tiles.waves) DGPP_LOG_INFO("EXL3 prefill routed waves: {} waves={} short={} short_issued_weighted={}",
                                     cold ? "cold" : "resident", tiles.waves, tiles.short_waves,
                                     tiles.short_wave_issued);
  }
  for (auto& [key, binding] : paged_bindings_) {
    for (auto& [rows, graph] : binding.decode_graphs) cudaGraphExecDestroy(graph.exec);
    cudaFree(binding.device);
  }
  cudaFree(d_ids_);
  cudaFree(d_slot_row_);
  cudaFree(d_segs_);
  cudaFree(d_views_prefill_);
  cudaFree(d_tiles_);
  cudaFree(d_tile_count_);
  if (h_ids_pinned_) cudaFreeHost(h_ids_pinned_);
  if (h_weights_pinned_) cudaFreeHost(h_weights_pinned_);
  if (h_biased_pinned_) cudaFreeHost(h_biased_pinned_);
  if (h_seg_rows_) cudaFreeHost(h_seg_rows_);
  if (h_slot_row_) cudaFreeHost(h_slot_row_);
  if (h_segs_) cudaFreeHost(h_segs_);
  if (h_view_ring_) cudaFreeHost(h_view_ring_);
  for (int i = 0; i < kViewRing; ++i)
    if (view_ring_event_[i]) cudaEventDestroy(view_ring_event_[i]);
  cudaFree(d_weights_);
  cudaFree(d_biased_);
  cudaFree(d_scores_);
  cudaFree(d_rows_);
  cudaFree(d_row_w_);
  cudaFree(d_gather_);
  cudaFree(d_gate_);
  cudaFree(d_up_);
  cudaFree(d_act_);
  cudaFree(d_q_codes_);
  cudaFree(d_q_scales_);
  cudaFree(d_q_gs_);
  cudaFree(d_down_);
  cudaFree(d_acc_);
  cudaFree(d_slot_act_);
  cudaFree(d_xh_g_);
  cudaFree(d_xh_u_);
  cudaFree(d_xh_d_);
  cudaFree(d_hidden_rot_);
  cudaFree(d_hidden_q_);
  cudaFree(d_hidden_qs_);
  cudaFree(d_act_q_);
  cudaFree(d_act_qs_);
  cudaFree(d_slot_down_);
  cudaFree(d_slot_order_);
  cudaFree(d_slot_runs_);
  cudaFree(d_tile_counter_);
  cudaFree(d_sh_gate_);
  cudaFree(d_sh_up_);
  cudaFree(d_sh_act_);
  if (sh_fork_) cudaEventDestroy(sh_fork_);
  if (sh_up_done_) cudaEventDestroy(sh_up_done_);
  if (sh_join_) cudaEventDestroy(sh_join_);
  if (sh_lane_fork_) cudaEventDestroy(sh_lane_fork_);
  if (sh_lane_join_) cudaEventDestroy(sh_lane_join_);
  if (sh_lane_) cudaStreamDestroy(sh_lane_);
  for (cudaStream_t st : sh_side_)
    if (st) {
      cudaStreamSynchronize(st);
      cudaStreamDestroy(st);
    }
  cudaFree(d_router_counters_);
  cudaFree(d_expert_views_);
  cudaFree(d_expert_views_graph_);
  cudaFreeHost(h_expert_views_graph_);
  if (exl3_service_done_) cudaEventDestroy(exl3_service_done_);
  if (d_exl3_logical_slots_) cudaFree(d_exl3_logical_slots_);
  if (d_exl3_ready_) cudaFree(d_exl3_ready_);
  if (d_exl3_ready_routes_) cudaFree(d_exl3_ready_routes_);
  if (h_exl3_ready_routes_) cudaFreeHost(h_exl3_ready_routes_);
  if (h_exl3_masks_) cudaFreeHost(h_exl3_masks_);
}

void GlmMoeLayer::prepare_graph_table(int table_slot, cudaStream_t stream) {
  if (table_slot < 0 || table_slot >= graph_table_slots_ ||
      h_expert_views_graph_ == nullptr)
    throw std::invalid_argument(
        "GlmMoeLayer: graph table slot out of range (construct with "
        "graph_table_slots)");
  exl3_graph_views_[table_slot] = {};
  const size_t E3 = static_cast<size_t>(cfg_.n_experts) * 3;
  const size_t stride = E3 + 3;  // the (E+1)-entry table
  const size_t off = static_cast<size_t>(table_slot) * stride;
  MoeExpertView* src = h_expert_views_graph_ + off;
  for (size_t i = 0; i < E3; ++i)
    src[i] = routed_view(w_, i, exl3_cache_);
  // The shared triple is entry E of the table in the view-table forms
  // (NVFP4, packed-int and EXL3): the same branches as upload_expert_views,
  // the eager table — the decode graph read a stale shared view on an
  // EXL3 layer before this branch existed (2026-10-23: right first token,
  // then degrading output on the real pack; eager decode was right).
  size_t n = E3;
  if (w_.shared_exl3_set()) {
    for (int m = 0; m < 3; ++m) src[E3 + static_cast<size_t>(m)] = MoeExpertView::of(w_.shared_exl3[m]);
    n += 3;
  } else if (w_.shared_nvfp4()) {
    for (int m = 0; m < 3; ++m) src[E3 + static_cast<size_t>(m)] = MoeExpertView::of(w_.shared_fp4[m]);
    n += 3;
  } else if (w_.shared_packq()) {
    for (int m = 0; m < 3; ++m) src[E3 + static_cast<size_t>(m)] = MoeExpertView::of(w_.shared_packed[m]);
    n += 3;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(d_expert_views_graph_ + off, src,
                               sizeof(MoeExpertView) * n,
                               cudaMemcpyHostToDevice, stream));
  graph_table_ready_[static_cast<size_t>(table_slot)] = true;
}

bool GlmMoeLayer::prepare_exl3_graph_views(int slot, cudaStream_t stream) {
  const Exl3GraphViews binding{w_.experts_exl3, exl3_cache_, exl3_cache_ ? exl3_cache_->revision() : 1};
  auto& published = exl3_graph_views_.at(slot);
  if (published == binding) return false;
  prepare_graph_table(slot, stream);
  published = binding;
  return true;
}

void GlmMoeLayer::publish_exl3_layer(int layer, uint8_t* device_resident, cudaStream_t stream) {
  if (!w_.exl3() || !has_shared() || !device_resident || !d_expert_views_graph_ ||
      layer < 0 || layer >= graph_table_slots_)
    throw std::invalid_argument("EXL3 publication requires a shared expert, graph table and residency mask");
  check_expert_geometry();
  const size_t E = cfg_.n_experts;
  if (exl3_cache_ && exl3_cache_->needed().size() != E)
    throw std::logic_error("EXL3 residency population differs from the layer");
  // First publication precedes graph execution. Allocate all service CUDA
  // storage here, including a distinct upload source per possible ready group.
  if (!h_exl3_masks_) {
    if (const char* flag = std::getenv("DGPP_EXL3_SINGLE_SLOT"); flag && std::string_view(flag) == "1") {
      const size_t slots = size_t(decode_slots_) * (cfg_.top_k + 1);
      std::vector<int32_t> logical(slots);
      std::iota(logical.begin(), logical.end(), 0);
      DGPP_CUDA_OK(cudaMalloc(&d_exl3_logical_slots_, slots * sizeof(int32_t)));
      DGPP_CUDA_OK(cudaMemcpy(d_exl3_logical_slots_, logical.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
      exl3_single_slots_.resize(E);
    }
    if (const char* flag = std::getenv("DGPP_EXL3_COMPACT_COLD"); flag && std::string_view(flag) == "1") {
      // Across all ready waves, each routed assignment can be packed once.
      // Disjoint upload sources live until the existing service event retires.
      const size_t bytes = 2 * size_t(decode_slots_) * cfg_.top_k * sizeof(int32_t);
      DGPP_CUDA_OK(cudaHostAlloc(&h_exl3_ready_routes_, bytes, cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaMalloc(&d_exl3_ready_routes_, bytes));
    }
    const size_t groups = std::min(E, size_t(decode_slots_) * cfg_.top_k);
    DGPP_CUDA_OK(cudaHostAlloc(&h_exl3_masks_, E * (graph_table_slots_ + groups), cudaHostAllocDefault));
  }
  if (!d_exl3_ready_) DGPP_CUDA_OK(cudaMalloc(&d_exl3_ready_, E));
  if (!exl3_service_done_) DGPP_CUDA_OK(cudaEventCreateWithFlags(&exl3_service_done_, cudaEventDisableTiming));

  if (!exl3_reader_ && w_.exl3_extents) exl3_reader();
  if (w_.exl3_global || exl3_prefill_reuses_views()) prepare_exl3_graph_views(layer, stream);
  else prepare_graph_table(layer, stream);
  publish_exl3_mask(layer, device_resident, stream);
}

bool GlmMoeLayer::exl3_resident(int e) const {
  if (w_.exl3_global) return w_.exl3_global->policy.resident(w_.exl3_global_layer, e);
  return exl3_cache_ ? exl3_cache_->resident(e)
                     : !w_.exl3_stage_offsets || w_.exl3_stage_offsets[3 * e] == SIZE_MAX;
}

void GlmMoeLayer::publish_exl3_mask(int layer, uint8_t* device_resident, cudaStream_t stream) {
  const size_t E = cfg_.n_experts;
  auto* mask = h_exl3_masks_ + size_t(layer) * E;
  for (size_t e = 0; e < E; ++e) {
    mask[e] = exl3_resident(e);
    if (exl3_cache_ && bool(mask[e]) != (!w_.exl3_stage_offsets ||
        w_.exl3_stage_offsets[3 * exl3_cache_->location(e)] == SIZE_MAX))
      throw std::logic_error("EXL3 placement disagrees with its physical slot");
    if (!mask[e] && !w_.exl3_stage_device)
      throw std::logic_error("EXL3 cold slot has no GPU-visible scratch");
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(device_resident, mask, E, cudaMemcpyHostToDevice, stream));
}

void GlmMoeLayer::enqueue_exl3_slots(const uint16_t* hidden, const MoeExpertView* table, const int32_t* order,
                                     const int32_t* runs, int slots, int inter, int shared_inter, cudaStream_t stream,
                                     bool allow_two_blocks) {
  const int H = cfg_.hidden, K = cfg_.top_k, shared_base = cfg_.n_experts * 3;
  const int stride = cfg_.inter;
  const int rb = w_.experts_exl3[0].bits, sb = shared_inter ? w_.shared_exl3[0].bits : rb;
  launch_exl3_moe_rotate_slots(hidden, H, d_ids_, order, table, slots, K, H, shared_base, shared_inter, 0,
                               d_xh_g_, d_xh_u_, H, stream);
  static const Exl3DownRotation rotation = [] {
    const char* value = std::getenv("DGPP_EXL3_FUSED_DOWN_ROTATION");
    if (value && std::string_view(value) == "2") return Exl3DownRotation::FusedParallel;
    if (value && std::string_view(value) == "1") return Exl3DownRotation::Fused;
    return Exl3DownRotation::Separate;
  }();
  const bool rotate_down = rotation != Exl3DownRotation::Separate;
  launch_exl3_moe_slot_gate_up_swiglu(d_xh_g_, d_xh_u_, H, d_ids_, order, runs, table, inter, H, rb, sb,
                                      rotate_down ? d_xh_d_ : d_slot_act_, stride, slots, K, cfg_.swiglu_limit,
                                      shared_base, shared_inter, stream, rotation);
  if (!rotate_down)
    launch_exl3_moe_rotate_slots(d_slot_act_, stride, d_ids_, order, table, slots, K, inter, shared_base, shared_inter, 2,
                                 d_xh_d_, nullptr, stride, stream);
  launch_exl3_moe_slot_down(d_xh_d_, stride, d_ids_, order, runs, table, H, rb, sb, d_slot_down_, H,
                            slots, K, shared_base, shared_inter, stream, allow_two_blocks);
}

void GlmMoeLayer::enqueue_exl3_wave(const uint16_t* hidden, const MoeExpertView* table, const uint8_t* included,
                                    int slots, bool include_shared, cudaStream_t stream) {
  // The filter encodes an excluded slot as its bitwise complement. A ready
  // group can reselect any complete run in place, including every long-run
  // group, without rebuilding the order or touching the original router IDs.
  const int K = cfg_.top_k, E = cfg_.n_experts;
  launch_exl3_filter_order(d_slot_order_, d_ids_, included, slots, K, E, include_shared, stream);
  // A ready wave may contain one expert even when the graph has many slots.
  // Keep its deep ring so a tiny number of CTAs can fill the memory pipe.
  enqueue_exl3_slots(hidden, table, d_slot_order_, d_slot_runs_, slots, cfg_.inter, w_.shared_exl3[0].rows,
                     stream, /*allow_two_blocks=*/include_shared);
}

void GlmMoeLayer::enqueue_exl3_paged_device(const uint16_t* hidden, uint16_t* out, int tokens, int layer,
                                           const uint8_t* resident, ExpertDemand* demand, cudaStream_t stream) {
  if (!hidden || !out || !resident || !demand || !w_.exl3() || !w_.shared_exl3_set() ||
      !d_expert_views_graph_ || layer < 0 || layer >= graph_table_slots_ ||
      cfg_.top_k != 6 || tokens <= 0 || tokens > decode_slots_ || tokens > max_tokens_ ||
      size_t(tokens) * cfg_.top_k > std::size(demand->ids))
    throw std::invalid_argument("EXL3 paged decode: invalid target shape, binding or graph slot");
  const auto* table = d_expert_views_graph_ + size_t(layer) * view_table_entries_;
  const int slots = tokens * (cfg_.top_k + 1);
  if (exl3_moe_medium_groups(slots, cfg_.top_k)) {
    static const bool announced = [] {
      DGPP_LOG_INFO("EXL3 decode: 32-row long expert groups");
      return true;
    }();
    (void)announced;
  }
  route(hidden, tokens, stream, d_router_counters_);
  launch_exl3_route_packet(d_ids_, resident, demand, tokens, stream);
  static const bool fused_order = [] {
    const char* value = std::getenv("DGPP_EXL3_RESIDENT_ORDER");
    return value && std::string_view(value) == "1";
  }();
  if (fused_order && slots >= 112 &&
      try_launch_exl3_resident_order(d_ids_, resident, d_slot_order_, d_slot_runs_, slots,
                                     cfg_.top_k, cfg_.n_experts, stream)) {
    static const bool announced = [] {
      DGPP_LOG_INFO("EXL3 decode: fused resident slot ordering");
      return true;
    }();
    (void)announced;
    enqueue_exl3_slots(hidden, table, d_slot_order_, d_slot_runs_, slots, cfg_.inter,
                       w_.shared_exl3[0].rows, stream, /*allow_two_blocks=*/true);
  } else {
    launch_moe_slot_order(d_ids_, d_slot_order_, slots, cfg_.top_k, cfg_.n_experts, stream, false, d_slot_runs_);
    enqueue_exl3_wave(hidden, table, resident, slots, true, stream);
  }
  launch_expert_resident_gate(demand, stream);
  launch_moe_slot_accum(out, d_slot_down_, d_weights_, tokens, cfg_.hidden, cfg_.top_k, stream);
}

expert::Exl3PrefillReader& GlmMoeLayer::exl3_reader() {
  if (!exl3_reader_) {
    exl3_reader_ = std::make_unique<expert::Exl3PrefillReader>();
    DGPP_LOG_INFO("EXL3 staging: {} direct-I/O workers", expert::Exl3PrefillReader::workers);
  }
  return *exl3_reader_;
}

void GlmMoeLayer::enable_exl3_retention(uint8_t* host, const uint8_t* device, size_t slot_bytes) {
  if (exl3_retained_ || graph_table_slots_ <= 0 || !host || !device || !slot_bytes)
    throw std::logic_error("EXL3 retention requires a paged target and mapped slots");
  exl3_retained_ = std::make_unique<expert::Exl3RetainedSlots>(
      graph_table_slots_ * cfg_.n_experts, expert::Exl3RetainedSlots::capacity);
  exl3_retained_host_ = host;
  exl3_retained_device_ = device;
  exl3_retained_slot_bytes_ = slot_bytes;
  const size_t bytes = sizeof(MoeExpertView) * (cfg_.n_experts + 1) * 3;
  DGPP_CUDA_OK(cudaHostAlloc(&h_exl3_retained_views_, bytes, cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaMalloc(&d_exl3_retained_views_, bytes));
  DGPP_LOG_INFO("EXL3 decode retention: {} mapped slots, {} bytes per slot",
                expert::Exl3RetainedSlots::capacity, slot_bytes);
}

std::span<const uint64_t> GlmMoeLayer::exl3_decode_owners(std::span<const int32_t> ids) const {
  const size_t rows = ids.size() / cfg_.top_k;
  if (ids.size() % cfg_.top_k ||
      (exl3_cache_ && (rows > exl3_requests_.size() || exl3_cache_->needed().size() != size_t(cfg_.n_experts))))
    throw std::logic_error("EXL3 decode: inconsistent routes, request owners or residency population");
  return exl3_cache_ ? exl3_requests_.first(rows) : std::span<const uint64_t>{};
}

std::span<const int32_t> GlmMoeLayer::distinct_exl3_routes(std::span<const int32_t> ids) {
  exl3_distinct_.clear();
  exl3_needed_.assign(cfg_.n_experts, 0);
  for (const int32_t e : ids) {
    if (exl3_needed_.at(e)) continue;
    exl3_needed_[e] = 1;
    exl3_distinct_.push_back(e);
  }
  return exl3_distinct_;
}

void GlmMoeLayer::seed_global_exl3(const GlmMoeWeights& w, int experts, expert::Exl3PrefillReader& reader) {
  const size_t layer = w.exl3_global_layer;
  auto& arena = *w.exl3_global;
  std::vector<expert::Exl3PrefillReader::Job> jobs;
  for (int e = 0; e < experts; ++e) {
    const size_t id = layer * experts + e;
    auto job = exl3_read_job(w, e, e);
    // Check the loader and arena layouts agree, including on fully cold layers.
    size_t bytes = 0;
    auto* first = job.ranges[0].destination;
    for (const auto& range : job.ranges) {
      bytes += range.bytes;
      first = std::min(first, range.destination);
    }
    if (first != w.exl3_stage_host + (arena.policy.offset(id) - arena.policy.layer_offset(layer)) ||
        bytes != arena.policy.payload_bytes(layer))
      throw std::logic_error("EXL3 global LRU: loader and cache layouts disagree");
    if (!arena.policy.resident(layer, e)) continue;
    arena.reserve(id);
    jobs.push_back(job);
  }
  reader.run(jobs, [] {}, [](std::span<const int>) {});
}

void GlmMoeLayer::begin_global_exl3(std::span<const int32_t> ids, int row, bool decode, bool hits_only) {
  const size_t k = cfg_.top_k, count = ids.size() / k;
  if (row < 0 || size_t(row) > exl3_requests_.size() || count > exl3_requests_.size() - row)
    throw std::logic_error("EXL3 global LRU: missing request owners");
  w_.exl3_global->begin(w_.exl3_global_layer, ids, exl3_requests_.subspan(row, count), k, decode, hits_only);
}

void GlmMoeLayer::account_exl3_hits(std::span<const int32_t> ids) {
  if (w_.exl3_global) {
    begin_global_exl3(ids, 0, true, true);
    w_.exl3_global->policy.finish();
    auto& stats = exl3_stage_stats_[1];
    ++stats.calls;
    stats.requested += w_.exl3_global->policy.visit_experts();
    return;
  }
  const auto owners = exl3_decode_owners(ids);
  const auto experts = distinct_exl3_routes(ids);
  for (const int e : experts) {
    const bool resident = exl3_resident(e);
    if (!resident) throw std::logic_error("EXL3 hit accounting received a cold route");
  }
  if (exl3_cache_) {
    // Keep row/request multiplicity for the policy, including zero owners
    // for padding. An all-resident selection has no promotion candidates.
    static const bool fast = [] {
      const char* value = std::getenv("DGPP_EXL3_FAST_HIT_ACCOUNTING");
      return value && value[0] == '1' && value[1] == '\0';
    }();
    const auto now = expert::Exl3RequestResidency::Clock::now();
    const auto reject = [](int, int, int) {
      throw std::logic_error("EXL3 hit accounting attempted a promotion");
    };
    if (fast) exl3_cache_->update<true>(ids, owners, cfg_.top_k, now, reject, /*decode=*/true);
    else exl3_cache_->update(ids, owners, cfg_.top_k, now, reject, /*decode=*/true);
  }
  auto& stats = exl3_stage_stats_[1];
  ++stats.calls;
  stats.requested += experts.size();
}

GlmMoeLayer::Exl3MissStats GlmMoeLayer::service_exl3_misses(const uint16_t* hidden, int tokens, int layer,
    ExpertDemand* demand, cudaStream_t service, const std::function<void()>& release) {
  if (!hidden || !demand || !w_.exl3() || !h_exl3_masks_ || layer < 0 || layer >= graph_table_slots_ ||
      !graph_table_ready_[layer] || tokens <= 0 || tokens > decode_slots_ || tokens > max_tokens_ ||
      size_t(tokens) * cfg_.top_k > std::size(demand->ids))
    throw std::invalid_argument("EXL3 miss service requires published views and exact bounded routes");
  const int E = cfg_.n_experts, K = cfg_.top_k;
  const std::span<const int32_t> ids(demand->ids, size_t(tokens) * K);
  const auto owners = exl3_decode_owners(ids);
  const auto experts = distinct_exl3_routes(ids);
  const auto* resident = h_exl3_masks_ + size_t(layer) * E;
  const size_t table_offset = size_t(layer) * view_table_entries_;
  const auto* published = h_expert_views_graph_ + table_offset;
  const MoeExpertView* table = d_expert_views_graph_ + table_offset;
  std::vector<expert::Exl3PrefillReader::Job> jobs;
  jobs.reserve(experts.size());
  std::vector<const uint8_t*> alternate;
  std::vector<int> cached;
  if (exl3_retained_) {
    alternate.resize(E);
    cached.reserve(experts.size());
  }
  Exl3MissStats result;
  size_t wave = 0;
  size_t retained_fills = 0;
  size_t ready_routes_used = 0;
  int first_cold = E, last_cold = -1;
  auto& stats = exl3_stage_stats_[1];
  try {
    if (exl3_retained_) {
      exl3_retained_->begin_wave();
      for (const int e : experts) {
        if (resident[e]) continue;
        const int retained = exl3_retained_->touch(layer * E + e);
        if (retained < 0) continue;
        alternate[e] = exl3_retained_device_ + size_t(retained) * exl3_retained_slot_bytes_;
        cached.push_back(e);
      }
    }
    for (const int e : experts) {
      const int slot = exl3_cache_ ? exl3_cache_->location(e) : e;
      const bool hit = exl3_resident(e);
      if (hit != bool(resident[e]) || published[3 * e].payload != routed_view(w_, 3 * e, exl3_cache_).payload)
        throw std::logic_error("EXL3 physical binding changed since publication");
      if (hit) continue;
      if (exl3_retained_) {
        first_cold = std::min(first_cold, e);
        last_cold = std::max(last_cold, e);
        if (alternate[e]) continue;
      }
      auto& job = jobs.emplace_back(exl3_read_job(w_, e, slot));
      for (const auto& range : job.ranges) result.bytes += range.bytes;
      if (exl3_retained_) {
        const int retained = exl3_retained_->claim(layer * E + e);
        if (retained >= 0) {
          const size_t offset = size_t(retained) * exl3_retained_slot_bytes_;
          uint8_t* output = exl3_retained_host_ + offset;
          alternate[e] = exl3_retained_device_ + offset;
          const auto offsets = exl3_retained_offsets(w_, e);
          for (size_t p = 0; p < job.ranges.size(); ++p) {
            auto& range = job.ranges[p];
            const size_t start = offsets[p];
            if (start > exl3_retained_slot_bytes_ || range.bytes > exl3_retained_slot_bytes_ - start)
              throw std::logic_error("EXL3 retained slot is smaller than the expert payload");
            range.destination = output + start;
          }
          ++retained_fills;
        }
      }
    }
    if (jobs.empty() && cached.empty()) {
      if (demand->serviced) throw std::logic_error("EXL3 graph reported a miss in an all-hit packet");
      account_exl3_hits(ids);
      return {};
    }

    if (w_.exl3_global) begin_global_exl3(ids, 0, true);
    const bool publish_alternate = retained_fills || !cached.empty();
    exl3_reader().run(jobs, [&] {
      if (d_exl3_logical_slots_) {
        std::fill(exl3_single_slots_.begin(), exl3_single_slots_.end(), -1);
        for (size_t i = 0; i < ids.size(); ++i) {
          auto& slot = exl3_single_slots_[ids[i]];
          slot = slot == -1 ? static_cast<int>(i + i / K) : -2;
        }
      }
      if (publish_alternate) {
        DGPP_CUDA_OK(cudaEventSynchronize(exl3_service_done_));
        // These waves address the table by logical ID, but can only visit
        // selected cold experts. Include scratch fallbacks in the span.
        const size_t first = size_t(first_cold) * 3;
        const size_t entries = size_t(last_cold - first_cold + 1) * 3;
        std::copy_n(published + first, entries, h_exl3_retained_views_ + first);
        for (const int e : experts) {
          const auto* payload = alternate[e];
          if (!payload) continue;
          const auto offsets = exl3_retained_offsets(w_, e);
          for (int p = 0; p < 3; ++p)
            h_exl3_retained_views_[3 * e + p].payload = payload + offsets[p];
        }
        const size_t bytes = entries * sizeof(MoeExpertView);
        DGPP_CUDA_OK(cudaMemcpyAsync(d_exl3_retained_views_ + first, h_exl3_retained_views_ + first,
                                     bytes, cudaMemcpyHostToDevice, service));
        ++exl3_retained_view_uploads_;
        exl3_retained_view_bytes_ += bytes;
        table = d_exl3_retained_views_;
      }
      // Reads are already in flight. The resident graph wave owns the
      // order, rotations and activations until its gate releases them.
      // Never wait on the paused graph's stream.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
      while (!__atomic_load_n(&demand->resident_done, __ATOMIC_ACQUIRE)) {
        if (__atomic_load_n(&demand->request, __ATOMIC_ACQUIRE) == 3 ||
            std::chrono::steady_clock::now() >= deadline)
          throw std::runtime_error("EXL3 resident wave aborted or timed out");
        std::this_thread::yield();
      }
      if (!publish_alternate)
        DGPP_CUDA_OK(cudaEventSynchronize(exl3_service_done_));  // previous service's mask arena
    }, [&](std::span<const int> ready) {
      if (d_exl3_logical_slots_ && ready.size() == 1) {
        const int slot = exl3_single_slots_[ready.front()];
        if (slot >= 0) {
          // Only intermediate activations use compact row zero. Down still
          // scatters to this token's original logical slot for accumulation.
          enqueue_exl3_slots(hidden, table, d_exl3_logical_slots_ + slot, nullptr, 1,
                             cfg_.inter, w_.shared_exl3[0].rows, service);
          return;
        }
      }
      if (h_exl3_ready_routes_) {
        // The ordinary 16-row kernel serves these compact runs with the
        // same scratch positions and original logical scatter semantics.
        constexpr int max_slots = 64;
        std::array<int32_t, max_slots> order, runs;
        const int count = expert::pack_exl3_ready_routes(ids, K, ready, kMoeRunTileRows, order, runs);
        if (count > 0) {
          if (ready_routes_used + 2 * size_t(count) > 2 * ids.size())
            throw std::logic_error("EXL3 packed ready routes exceed the routed row budget");
          auto* host = h_exl3_ready_routes_ + ready_routes_used;
          auto* device = d_exl3_ready_routes_ + ready_routes_used;
          std::copy_n(order.data(), count, host);
          std::copy_n(runs.data(), count, host + count);
          DGPP_CUDA_OK(cudaMemcpyAsync(device, host, 2 * count * sizeof(int32_t), cudaMemcpyHostToDevice, service));
          enqueue_exl3_slots(hidden, table, device, device + count, count, cfg_.inter,
                             w_.shared_exl3[0].rows, service, /*allow_two_blocks=*/false);
          ready_routes_used += 2 * count;
          ++exl3_ready_compact_waves_;
          return;
        }
      }
      auto* mask = h_exl3_masks_ + (graph_table_slots_ + wave++) * E;
      std::fill_n(mask, E, uint8_t{0});
      for (const int e : ready) mask[e] = 1;
      DGPP_CUDA_OK(cudaMemcpyAsync(d_exl3_ready_, mask, E, cudaMemcpyHostToDevice, service));
      enqueue_exl3_wave(hidden, table, d_exl3_ready_, tokens * (K + 1), false, service);
    }, /*min_ready=*/1, cached, /*graph_decode=*/true);
    if (w_.exl3_global) w_.exl3_global->policy.finish();
    if (release) release();
    const uint64_t prior_promotions = stats.promotions;
    if (exl3_cache_) {
      exl3_cache_->update(ids, owners, K, expert::Exl3RequestResidency::Clock::now(), [&](int e, int scratch, int slot) {
        static const bool batch_copy = [] {
          const char* mode = std::getenv("DGPP_EXL3_BATCH_PROMOTION_COPY");
          return mode && std::string_view(mode) == "1";
        }();
        const auto* retained = exl3_retained_ ? alternate[e] : nullptr;
        exl3_batched_promotions_ += promote_exl3_from_scratch(w_, e, scratch, slot, service, batch_copy, retained);
        if (retained) exl3_retained_->erase(layer * E + e);
        ++stats.promotions;
      }, /*decode=*/true);
    }
    DGPP_CUDA_OK(cudaEventRecord(exl3_service_done_, service));
    result.promotions_pending = release && stats.promotions != prior_promotions;
  } catch (...) {
    // The reader drains its submitted reads even if a callback throws. Also
    // retire partial CUDA submissions before their source masks can be reused.
    (void)cudaStreamSynchronize(service);
    if (exl3_retained_) exl3_retained_->clear();
    throw;
  }
  ++stats.calls;
  stats.requested += experts.size();
  result.reads = jobs.size();
  stats.cold += result.reads;
  stats.bytes += result.bytes;
  exl3_retained_hits_ += cached.size();
  exl3_retained_fills_ += retained_fills;
  return result;
}

void GlmMoeLayer::wait_exl3_service() {
  DGPP_CUDA_OK(cudaEventSynchronize(exl3_service_done_));
}

// Every expert triple must share the routed geometry (the loader's
// contract: one slice width per rank); the shared triple has its own inter
// but the same hidden. Checked once per enqueue — the views can rebind.
void GlmMoeLayer::route(const uint16_t* hidden, int tokens, cudaStream_t stream, int* counters, int token_row) {
  launch_moe_router(hidden, w_.router_gate, w_.router_bias, d_ids_, d_weights_, d_scores_, d_biased_, cfg_,
                    tokens, stream, counters);
  if (hash_tid2eid_ != nullptr)
    launch_moe_hash_routes(hash_tokens_ + token_row, hash_tid2eid_, d_scores_, d_ids_, d_weights_, cfg_, hash_vocab_, tokens,
                           stream);
}

void GlmMoeLayer::copy_route_trace(MoeTraceStaging* trace, int tokens, cudaStream_t stream, int output_row) {
  if (!trace) return;
  if (!trace->ids || !trace->weights)
    throw std::invalid_argument("GlmMoeLayer: incomplete trace staging");
  const size_t tk = static_cast<size_t>(tokens) * cfg_.top_k;
  const size_t offset = static_cast<size_t>(output_row) * cfg_.top_k;
  DGPP_CUDA_OK(cudaMemcpyAsync(trace->ids + offset, d_ids_, tk * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(trace->weights + offset, d_weights_, tk * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
  if (trace->biased)
    DGPP_CUDA_OK(cudaMemcpyAsync(trace->biased + static_cast<size_t>(output_row) * cfg_.n_experts, d_biased_,
        static_cast<size_t>(tokens) * cfg_.n_experts * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
}

void GlmMoeLayer::check_expert_geometry() const {
  const int H = cfg_.hidden, E = cfg_.n_experts;
  if (w_.routed_input_transform != kMoeInputPlain && w_.routed_input_transform != kMoeInputHadamard32 &&
      w_.routed_input_transform != kMoeInputHadamard32Int8)
    throw std::runtime_error("GlmMoeLayer: unknown routed input transform");
  if (w_.routed_hadamard32() && (H % 32 != 0))
    throw std::runtime_error("GlmMoeLayer: the H32 input rotation needs hidden a multiple of 32");
  const bool a8 = w_.routed_activation_int8();
  if (a8 && (!w_.packq() || !cfg_.routed_int8_activations || d_hidden_q_ == nullptr))
    throw std::runtime_error("GlmMoeLayer: int8 activation codes need packed experts and a layer built with routed_int8_activations");
  if (w_.exl3()) {
    if (!cfg_.exl3_experts || d_xh_g_ == nullptr)
      throw std::runtime_error("GlmMoeLayer: EXL3 experts need a layer built with exl3_experts");
    if (w_.experts || w_.experts_fp4 || w_.experts_packed)
      throw std::runtime_error("GlmMoeLayer: EXL3 experts bound beside another routed table");
    // Each expert's slice is its own (the TP slices alternate by parity,
    // exl3_expert_block_split): gate rows == up rows == down cols, whole
    // 128-blocks within cfg.inter (the widest); one width across the table.
    const Exl3Matrix& g0 = w_.experts_exl3[0];
    if (H % kExl3Block != 0) throw std::runtime_error("GlmMoeLayer: the EXL3 hidden size must be a multiple of 128");
    for (int e = 0; e < E; ++e) {
      const Exl3Matrix* m = w_.experts_exl3 + static_cast<size_t>(e) * 3;
      if (m[0].rows <= 0 || m[0].rows % kExl3Block != 0 || m[0].rows > cfg_.inter || m[0].cols != H ||
          m[1].cols != H || m[1].rows != m[0].rows || m[2].rows != H || m[2].cols != m[0].rows || !m[0].tiles ||
          !m[1].tiles || !m[2].tiles || !m[0].suh || !m[1].suh || !m[2].suh || !m[0].svh || !m[1].svh ||
          !m[2].svh || m[0].bits != g0.bits || m[1].bits != g0.bits || m[2].bits != g0.bits)
        throw std::runtime_error("GlmMoeLayer: inconsistent EXL3 routed expert matrices (expert " +
                                 std::to_string(e) + ")");
    }
    if (has_shared()) {
      if (!w_.shared_exl3_set())
        throw std::runtime_error("GlmMoeLayer: an EXL3 routed table needs an EXL3 shared expert");
      const Exl3Matrix* sh = w_.shared_exl3;
      if (sh[0].cols != H || sh[1].cols != H || sh[0].rows != sh[1].rows || sh[2].rows != H ||
          sh[2].cols != sh[0].rows || sh[0].rows % kExl3Block != 0 || sh[0].rows > cfg_.inter ||
          sh[0].bits != sh[1].bits || sh[2].bits != sh[0].bits)
        throw std::runtime_error("GlmMoeLayer: inconsistent EXL3 shared expert matrices");
    }
    return;
  }
  if (w_.packq()) {
    const GlmPackedMatrix& g0 = w_.experts_packed[0];
    if (w_.routed_hadamard32() && g0.rows % 32 != 0)
      throw std::runtime_error("GlmMoeLayer: the H32 input rotation needs the routed inter slice a multiple of 32");
    if (a8 && (g0.rows % 128 != 0 || H % 128 != 0))
      throw std::runtime_error("GlmMoeLayer: the int8 activation codes need hidden and the routed inter slice multiples of 128");
    if (!a8 && g0.bits != 4 && g0.bits != 8)
      throw std::runtime_error("GlmMoeLayer: the packed routed width must be 4 or 8");
    for (int e = 0; e < E; ++e) {
      const GlmPackedMatrix* m = w_.experts_packed + static_cast<size_t>(e) * 3;
      if (m[0].cols != H || m[1].cols != H || m[0].rows != g0.rows ||
          m[1].rows != g0.rows || m[2].rows != H || m[2].cols != g0.rows ||
          !m[0].packed || !m[1].packed || !m[2].packed || !m[0].scales || !m[1].scales ||
          !m[2].scales)
        throw std::runtime_error(
            "GlmMoeLayer: inconsistent packed routed expert matrices (expert " +
            std::to_string(e) + ")");
      if (a8) {
        // The Mixed346 layer: an expert is a converted triple (format 3,
        // gate and up at one width of 3 / 4 / 6, down at its own) or the
        // baseline int4 g64 triple — the slot kernels' two paths.
        const int f = m[0].scale_fmt;
        if ((f != kPackedScaleBf16G128Mixed346 && f != kPackedScaleBf16G64) || m[1].scale_fmt != f ||
            m[2].scale_fmt != f || !packed_bits_allowed(f, m[0].bits) || !packed_bits_allowed(f, m[2].bits) ||
            m[0].bits != m[1].bits || (f == kPackedScaleBf16G64 && m[0].bits != 4) ||
            (f == kPackedScaleBf16G64 && m[2].bits != 4))
          throw std::runtime_error("GlmMoeLayer: a Mixed346 layer's expert " + std::to_string(e) +
                                   " is neither a converted triple nor the baseline int4 one");
      } else if (m[0].bits != g0.bits || m[1].bits != g0.bits || m[2].bits != g0.bits ||
                 m[0].scale_fmt != g0.scale_fmt || m[1].scale_fmt != g0.scale_fmt ||
                 m[2].scale_fmt != g0.scale_fmt) {
        throw std::runtime_error(
            "GlmMoeLayer: inconsistent packed routed expert matrices (expert " +
            std::to_string(e) + ")");
      }
    }
    if (!packed_scale_fmt_known(g0.scale_fmt))
      throw std::runtime_error("GlmMoeLayer: unknown packed routed scale format");
    if (!a8 && packed_codebook(g0.scale_fmt) && g0.bits != 4)
      throw std::runtime_error("GlmMoeLayer: the NF4I8 codebook routed experts are 4-bit");
    if (!a8 && packed_mixed346(g0.scale_fmt))
      throw std::runtime_error("GlmMoeLayer: Mixed346 triples need the int8 activation transform");
    if (has_shared()) {
      const GlmPackedMatrix* sh = w_.shared_packed;
      if (sh[0].rows != sh[1].rows || sh[2].cols != sh[0].rows || sh[2].rows != H ||
          sh[0].cols != H || sh[1].cols != H || !sh[0].packed || !sh[1].packed ||
          !sh[2].packed || !sh[0].scales || !sh[1].scales || !sh[2].scales)
        throw std::runtime_error("GlmMoeLayer: inconsistent packed shared matrices");
      if (sh[0].bits != 8 || sh[1].bits != 8 || sh[2].bits != 8)
        throw std::runtime_error("GlmMoeLayer: the packed shared expert is int8 (the slot kernels' width)");
      if (sh[0].scale_fmt != kPackedScaleBf16G64 || sh[1].scale_fmt != kPackedScaleBf16G64 ||
          sh[2].scale_fmt != kPackedScaleBf16G64)
        throw std::runtime_error("GlmMoeLayer: the packed shared expert carries bf16 scales per 64");
      // The slot kernels run the shared slot at the routed K.
      if (sh[2].cols != g0.rows)
        throw std::runtime_error(
            "GlmMoeLayer: the packed shared expert's inter must equal the routed experts' (the "
            "slot kernels' K)");
    }
    return;
  }
  // The fp8 / NVFP4 tables, per projection (the uniform layers are the
  // all-fp8 and all-fp4 masks of the same walk).
  const bool any_fp4 = w_.experts_fp4 != nullptr;
  const int fp4_group = fp4_group_of(w_);
  if (any_fp4 && fp4_group != kFp4Group && fp4_group != kMxfp4Group)
    throw std::runtime_error("GlmMoeLayer: the fp4 scale group must be 16 (NVFP4) or 32 (MXFP4)");
  // NVFP4 matrices carry a global; MXFP4 ones (2026-09-13, DeepSeek-V4.1)
  // carry none — one group across the table.
  const bool needs_global = any_fp4 && fp4_group == kFp4Group;
  const int64_t I_r = routed_inter_of(w_, E);
  auto grid_ok = [](int b) { return b >= 16 && (b & (b - 1)) == 0 && b <= 128; };
  for (int e = 0; e < E; ++e) {
    for (int i = 0; i < 3; ++i) {
      const int64_t want_rows = i == 2 ? H : I_r, want_cols = i == 2 ? I_r : H;
      const size_t at = static_cast<size_t>(e) * 3 + static_cast<size_t>(i);
      if (w_.fp4_of(i)) {
        const GlmFp4Matrix& m = w_.experts_fp4[at];
        if (!m.payload || !m.scales || m.rows != want_rows || m.cols != want_cols || m.scale_group != fp4_group ||
            (needs_global && !m.global_scale))
          throw std::runtime_error("GlmMoeLayer: inconsistent fp4 routed expert matrices (expert " +
                                   std::to_string(e) + ")");
      } else {
        const GlmQuantMatrix& m = w_.experts[at];
        if (!m.payload || !m.scales || m.rows != want_rows || m.cols != want_cols)
          throw std::runtime_error("GlmMoeLayer: inconsistent routed expert matrices (expert " +
                                   std::to_string(e) + ")");
        // One scale grid per matrix index across the experts (the sliced
        // axis re-blocked at a power of two >= 16: gate/up rows, down
        // columns; the other axis stays the checkpoint's 128).
        const GlmQuantMatrix& gi = w_.experts[static_cast<size_t>(i)];
        if (m.scale_block_rows != gi.scale_block_rows || m.scale_block_cols != gi.scale_block_cols ||
            !grid_ok(m.scale_block_rows) || !grid_ok(m.scale_block_cols))
          throw std::runtime_error("GlmMoeLayer: inconsistent or unsupported expert scale grid (expert " +
                                   std::to_string(e) + ")");
      }
    }
  }
  if (has_shared() && w_.shared_nvfp4()) {
    const GlmFp4Matrix* sh = w_.shared_fp4;
    if (sh[0].rows != sh[1].rows || sh[2].cols != sh[0].rows || sh[2].rows != H ||
        sh[0].cols != H || sh[1].cols != H ||
        sh[0].scale_group != fp4_group || sh[1].scale_group != fp4_group ||
        sh[2].scale_group != fp4_group ||
        (needs_global && (!sh[0].global_scale || !sh[1].global_scale || !sh[2].global_scale)))
      throw std::runtime_error("GlmMoeLayer: inconsistent NVFP4 shared matrices");
    // The slot kernels run the shared slot at the routed K (D3): the
    // shared down's K is the shared inter, which must be the routed's.
    if (sh[2].cols != I_r)
      throw std::runtime_error(
          "GlmMoeLayer: the NVFP4 shared expert's inter must equal the routed experts' (the "
          "slot kernels' K)");
  } else if (has_shared() &&
             (w_.shared[0].rows != w_.shared[1].rows ||
              w_.shared[2].cols != w_.shared[0].rows || w_.shared[2].rows != H ||
              w_.shared[0].cols != H || w_.shared[1].cols != H)) {
    throw std::runtime_error("GlmMoeLayer: inconsistent shared matrices");
  }
}

void GlmMoeLayer::enqueue(const uint16_t* hidden, uint16_t* out, int tokens,
                          cudaStream_t stream, MoeExpertKernel kernel) {
  enqueue_host(hidden, out, nullptr, tokens, stream, kernel);
}

void GlmMoeLayer::enqueue_f32(const uint16_t* hidden, float* out, int tokens,
                              cudaStream_t stream, MoeExpertKernel kernel) {
  enqueue_host(hidden, nullptr, out, tokens, stream, kernel);
}

void GlmMoeLayer::enqueue_paged(const uint16_t* hidden, uint16_t* out, int tokens, expert::ExpertCache& cache,
                                std::span<const size_t> cache_experts, cudaStream_t stream, MoeExpertKernel kernel,
                                MoeTraceStaging* trace, const ReadyRoutes* ready, MoeSharedOutput shared_output) {
  cudaStreamCaptureStatus capture;
  DGPP_CUDA_OK(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::logic_error("GlmMoeLayer: expert paging requires eager execution outside graph capture");
  cache.require_execution_context(stream);
  if (w_.packq() || w_.exl3() || w_.experts || !w_.experts_fp4 ||
      w_.routed_input_transform != kMoeInputPlain)
    throw std::invalid_argument("GlmMoeLayer: paged execution requires a uniform plain-input FP4 table");
  const auto& layout = cache.execution_layout();
  if (layout.gate.cols != static_cast<uint64_t>(cfg_.hidden) ||
      layout.intermediate_size > static_cast<uint64_t>(cfg_.inter) ||
      cache_experts.size() != static_cast<size_t>(cfg_.n_experts))
    throw std::invalid_argument("GlmMoeLayer: cache geometry/population does not match the layer");
  const auto& experts = cache.experts();
  for (size_t e = 0; e < cache_experts.size(); ++e) {
    if (cache_experts[e] >= experts.size()) throw std::out_of_range("GlmMoeLayer: cache expert index");
    const auto& key = experts[cache_experts[e]];
    const auto& first = experts[cache_experts.front()];
    if (key.expert != e || key.layer != first.layer || key.draft != first.draft)
      throw std::invalid_argument("GlmMoeLayer: cache mapping mixes layers or expert IDs");
  }
  enqueue_host(hidden, out, nullptr, tokens, stream, kernel, &cache, cache_experts, ready, shared_output);
  copy_route_trace(trace, tokens, stream);
}

void GlmMoeLayer::enqueue_host(const uint16_t* hidden, uint16_t* out_bf16, float* out_f32, int tokens,
                               cudaStream_t stream, MoeExpertKernel kernel, expert::ExpertCache* cache,
                               std::span<const size_t> cache_experts, const ReadyRoutes* ready,
                               MoeSharedOutput shared_output) {
  step_timing::Scope tick(step_timing::kMoe);
  native_hidden_ready_ = false;
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
  if (!hidden || (!out_bf16 && !out_f32))
    throw std::invalid_argument("GlmMoeLayer: null pointer");
  const int E = cfg_.n_experts, K = cfg_.top_k;
  const bool shared = has_shared() && !shared_output;
  if (!cache) check_expert_geometry();

  // The shared expert needs only the FFN input, not the router's result.
  // Its existing tail rows are disjoint from every routed wave's scratch.
  const bool early_shared_prefill = [] {
    const char* value = std::getenv("DGPP_EXPERT_SHARED_PREFILL_EARLY");
    return value && value[0] == '1';
  }();
  // A packed DSpark verification pass can have more rows than the b12x
  // export. Try the prepared grouped MX kernel for that range so all
  // requests selecting an expert share the same group. Demand accounting
  // below still sees a decoder, including on a miss.
  static const bool wide_verify_enabled = [] {
    const char* flag = std::getenv("DGPP_MX_GROUPED_WIDE_VERIFY");
    return flag && std::string_view(flag) == "1";
  }();
  const bool wide_verify = wide_verify_enabled && kernel == MoeExpertKernel::kGemv &&
      sm12x_moe_ && cache && cache->memory().native_mx_image && cache->packed_fp4() &&
      fp4_group_of(w_) == 32 && out_bf16 && tokens > Sm12xMoe::kCapacity && tokens <= decode_slots_;
  const auto execution_kernel = wide_verify ? MoeExpertKernel::kMma : kernel;
  const bool early_shared = early_shared_prefill && cache && cache->packed_fp4() &&
      fp4_group_of(w_) == 32 && execution_kernel == MoeExpertKernel::kMma && tokens > 16 &&
      out_bf16 && shared && shared_lane_takes(true, tokens) &&
      !(sm12x_moe_ && tokens <= Sm12xMoe::kCapacity && (tokens <= decode_slots_ || !down_bf16_));
  if (early_shared) {
    const size_t width = static_cast<size_t>(routed_inter_of(w_, E));
    const size_t offset = static_cast<size_t>(tokens) * K * width;
    const auto& g = w_.shared[0];
    const auto& u = w_.shared[1];
    const auto& d = w_.shared[2];
    const int inter = static_cast<int>(g.rows);
    const auto shift = [](int block) { int n = 0; while ((1 << n) < block) ++n; return n; };
    DGPP_CUDA_OK(cudaEventRecord(sh_lane_fork_, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, sh_lane_fork_));
    launch_scale_gemm_grid_bf16(hidden, cfg_.hidden, g.payload, g.scales, d_gate_ + offset,
        tokens, inter, cfg_.hidden, sh_lane_, width, shift(g.scale_block_rows), shift(g.scale_block_cols),
        true, nullptr, 0, true);
    launch_scale_gemm_grid_bf16(hidden, cfg_.hidden, u.payload, u.scales, d_up_ + offset,
        tokens, inter, cfg_.hidden, sh_lane_, width, shift(u.scale_block_rows), shift(u.scale_block_cols),
        true, nullptr, 0, true);
    launch_moe_swiglu_clamp(d_gate_ + offset, d_up_ + offset, d_act_ + offset,
        static_cast<int64_t>(tokens) * width, cfg_.swiglu_limit, sh_lane_);
    launch_scale_gemm_grid_f32(d_act_ + offset, width, d.payload, d.scales,
        d_down_ + static_cast<size_t>(tokens) * K * cfg_.hidden,
        tokens, cfg_.hidden, inter, sh_lane_, cfg_.hidden,
        shift(d.scale_block_rows), shift(d.scale_block_cols), true, nullptr, 0, true);
    DGPP_CUDA_OK(cudaEventRecord(sh_lane_join_, sh_lane_));
  }

  // Router and a single host decision fence. Paging needs route IDs for
  // demand I/O, but builds row/slot maps on the GPU. Keep host getter copies
  // of IDs and weights consistent with the diagnostic enqueue contract.
  // Paging provisions the same replay-safe router counters as resident
  // decode. Use its fused dot/selection kernel before the host decision.
  const size_t tk = static_cast<size_t>(tokens) * K;
  if (ready) {
    if (!cache || !cache->packed_fp4() || !sm12x_moe_ || tokens > decode_slots_ ||
        ready->ids.size() != tk || ready->device_ids != d_ids_ || ready->device_weights != d_weights_)
      throw std::invalid_argument("GlmMoeLayer: supplied routes must belong to this paused graph executor");
    for (const auto id : ready->ids)
      if (id < 0 || id >= E) throw std::out_of_range("GlmMoeLayer: supplied route ID");
    h_ids_.assign(ready->ids.begin(), ready->ids.end());
    h_weights_.clear(); h_biased_.clear();
  } else {
    expert::DemandReadWindow demand_window(cache);
    route(hidden, tokens, stream, cache && tokens <= decode_slots_ ? d_router_counters_ : nullptr);
    DGPP_CUDA_OK(cudaMemcpyAsync(h_ids_pinned_, d_ids_, tk * 4,
                                 cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(h_weights_pinned_, d_weights_, tk * 4,
                                 cudaMemcpyDeviceToHost, stream));
    if (!cache) {
      DGPP_CUDA_OK(cudaMemcpyAsync(h_biased_pinned_, d_biased_,
                                   static_cast<size_t>(tokens) * E * 4,
                                   cudaMemcpyDeviceToHost, stream));
    }
    {
      step_timing::Scope sync_tick(step_timing::kMoeSync);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    }
    // Exact IDs are available now. Start I/O before host copies, counts,
    // history, segment construction, binding preparation or shared kernels.
    if (cache && expert::early_demand_enabled())
      (void)cache->prime_demand({h_ids_pinned_, tk}, cache_experts, kernel == MoeExpertKernel::kMma);
    demand_window.end();
    h_ids_.assign(h_ids_pinned_, h_ids_pinned_ + tk);
    h_weights_.assign(h_weights_pinned_, h_weights_pinned_ + tk);
    if (!cache) {
      h_biased_.assign(h_biased_pinned_,
                       h_biased_pinned_ + static_cast<size_t>(tokens) * E);
    } else {
      h_biased_.clear();
    }
  }

  const int shared_row0 = shared || shared_output ? static_cast<int>(tk) : -1;
  const auto accumulate = [&] {
    if (shared_output) {
      if (down_bf16_) throw std::logic_error("adapted shared output requires FP32 routed slots");
      DGPP_CUDA_OK(cudaStreamWaitEvent(stream, shared_output.ready));
      DGPP_CUDA_OK(cudaMemcpyAsync(d_down_ + tk * cfg_.hidden, shared_output.rows,
                                   size_t(tokens) * cfg_.hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    accumulate_grouped(out_bf16, out_f32, shared_row0, tokens, stream);
  };
  const size_t rows_total = tk + (shared ? static_cast<size_t>(tokens) : 0);
  int n_segs = 0, max_rows = 1;
  std::vector<int> active_experts;
  if (cache) {
    // Route IDs are already required for demand admission. Count them here
    // rather than building and copying the GPU segment table. Native fused
    // decode does not need segments at all; grouped paths build them below.
    std::fill(h_counts_.begin(), h_counts_.end(), 0);
    active_experts.reserve(std::min(static_cast<size_t>(E), tk));
    for (const int e : h_ids_) {
      if (h_counts_[e]++ == 0) active_experts.push_back(e);
      max_rows = std::max(max_rows, h_counts_[e]);
    }
    // Preserve ascending expert order for admission and reconstruction.
    std::sort(active_experts.begin(), active_experts.end());
    n_segs = static_cast<int>(active_experts.size());
  } else {
    // 2. Segment by expert (ascending expert id — the accumulation order)
    //    straight into the pinned staging: the routed rows in segment order,
    //    then every token once more for the shared expert; per (token, slot)
    //    its gathered row; the segment table; the expert views (the shared
    //    triple last). one upload of each per layer.
    std::fill(h_counts_.begin(), h_counts_.end(), 0);
    for (size_t i = 0; i < tk; ++i) ++h_counts_[h_ids_[i]];
    std::vector<int> seg_begin(E, 0);
    for (int e = 1; e < E; ++e) seg_begin[e] = seg_begin[e - 1] + h_counts_[e - 1];
    std::vector<int> fill(seg_begin.begin(), seg_begin.end());
    for (int t = 0; t < tokens; ++t)
      for (int i = 0; i < K; ++i) {
        const int e = h_ids_[static_cast<size_t>(t) * K + i];
        h_seg_rows_[fill[e]] = t;
        h_slot_row_[static_cast<size_t>(t) * K + i] = fill[e];
        ++fill[e];
      }
    // The shared segment (when the chain has one): every token once more,
    // after the routed rows; shared_row0 = -1 tells the accumulation to end
    // the chain after the routed slots.
    if (shared)
      for (int t = 0; t < tokens; ++t) h_seg_rows_[tk + t] = t;
    for (int e = 0; e < E; ++e) {
      if (h_counts_[e] == 0) continue;
      h_segs_[n_segs++] = MoeSegment{seg_begin[e], h_counts_[e], e};
      max_rows = std::max(max_rows, h_counts_[e]);
    }
    if (shared) h_segs_[n_segs] = MoeSegment{shared_row0, tokens, E};
    DGPP_CUDA_OK(cudaMemcpyAsync(d_rows_, h_seg_rows_, rows_total * 4,
                                 cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(d_slot_row_, h_slot_row_, tk * 4,
                                 cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_, h_segs_,
                                 static_cast<size_t>(n_segs + (shared ? 1 : 0)) *
                                     sizeof(MoeSegment),
                                 cudaMemcpyHostToDevice, stream));
  }
  if (cache) {
    static const bool prefill_demand_history = [] {
      const char* value = std::getenv("DGPP_EXPERT_PREFILL_DEMAND_HISTORY");
      return value && std::atoi(value) != 0;
    }();
    // DSV4.1 supplies prefill readers as MMA and decode/verifier rows as
    // GEMV, including mixed batches. The optional prefill policy counts one
    // demand per expert in this invocation, rather than treating a thousand
    // rows sharing its weights as a thousand independent fetch opportunities.
    // It also bounds clock advancement; default and decode retain token counts.
    const bool demand_history = prefill_demand_history && kernel == MoeExpertKernel::kMma;
    std::vector<size_t> selected;
    selected.reserve(demand_history ? active_experts.size() : tk);
    const auto& observations = demand_history ? active_experts : h_ids_;
    for (const auto id : observations) selected.push_back(cache_experts[static_cast<size_t>(id)]);
    cache->observe(selected, kernel == MoeExpertKernel::kMma);
    if (cache->packed_fp4() && sm12x_moe_ && tokens <= Sm12xMoe::kCapacity &&
        (tokens <= decode_slots_ || !down_bf16_) && out_bf16) {
      enqueue_paged_sm12x(hidden, out_bf16, tokens, stream, *cache, cache_experts, active_experts, ready,
                          kernel == MoeExpertKernel::kMma, shared_output);
      return;
    }
    // Metadata-only tables are rebound to a live reconstruction before a
    // kernel can see them. All entries carry its geometry; only this wave's
    // single routed segment can dereference the corresponding weights.
    const auto original = w_;
    struct Restore {
      GlmMoeWeights& target;
      GlmMoeWeights saved;
      ~Restore() { target = saved; }
    } restore{w_, original};
    const auto& full = cache->execution_layout();
    const auto format = full.gate.global_offset ? expert::Format::kNvfp4 : expert::Format::kMxfp4;
    std::vector<size_t> routed;
    routed.reserve(static_cast<size_t>(n_segs));
    for (int wave = 0; wave < n_segs; ++wave)
      routed.push_back(cache_experts[static_cast<size_t>(active_experts[wave])]);
    if (!cache->packed_fp4() && cache->prepare_resident(routed)) {
      // The executor may be rebound across all model layers. Keep tables
      // separate by the layer's global expert base, not by executor address.
      auto& binding = paged_bindings_[cache_experts.front()];
      auto& views = binding.views;
      if (binding.cache_identity != cache->binding_identity()) {
        for (auto& [rows, graph] : binding.decode_graphs) cudaGraphExecDestroy(graph.exec);
        binding.decode_graphs.clear();
        binding.cache_identity = cache->binding_identity();
        binding.valid = false;
        views.resize(static_cast<size_t>(E) * 3);
        binding.addresses.assign(static_cast<size_t>(E), nullptr);
      }
      if (!binding.device)
        DGPP_CUDA_OK(cudaMalloc(&binding.device, static_cast<size_t>(E + 1) * 3 * sizeof(MoeExpertView)));
      struct RestoreTable {
        MoeExpertView*& target;
        MoeExpertView* saved;
        ~RestoreTable() { target = saved; }
      } restore_table{d_views_prefill_, d_views_prefill_};
      d_views_prefill_ = binding.device;
      std::vector<expert::ExpertExecutionLease> leases;
      leases.reserve(routed.size());
      bool changed = !binding.valid;
      if (!binding.valid)
        std::fill(binding.addresses.begin(), binding.addresses.end(), nullptr);
      for (int wave = 0; wave < n_segs; ++wave) {
        leases.push_back(cache->acquire(routed[static_cast<size_t>(wave)]));
        const auto e = static_cast<size_t>(active_experts[wave]);
        const auto* address = leases.back().data();
        if (!binding.valid || binding.addresses[e] != address) {
          const auto matrices = expert::execution_matrices(leases.back(), full, format);
          if (!binding.valid && wave == 0)
            for (int entry = 0; entry < E; ++entry)
              std::copy(matrices.begin(), matrices.end(), views.begin() + static_cast<size_t>(entry) * 3);
          std::copy(matrices.begin(), matrices.end(), views.begin() + e * 3);
          binding.addresses[e] = address;
          changed = true;
        }
      }
      w_.experts_fp4 = views.data();
      if (changed) {
        check_expert_geometry();
        // Both core visits reuse this table. The stock visit can need the
        // shared entries even when the adapted visit populated it first.
        upload_expert_views(d_views_prefill_, has_shared(), stream);
        binding.valid = true;
      }
      if (kernel == MoeExpertKernel::kGemv && tokens <= decode_slots_ &&
          out_bf16 && shared && !down_bf16_) {
        if (fp4_grouped_decode_enabled() && tokens > 1 && tokens <= 16 &&
            shared_lane_takes(true, tokens) && !shared_aside_takes(true, tokens)) {
          // Routing is already on the host for cache admission. Upload a
          // compact segment table rather than launching over all E experts.
          // Pad to the token-dependent bound so graph replay can change routes.
          std::vector<int> begin(static_cast<size_t>(E), 0);
          for (int e = 1; e < E; ++e) begin[e] = begin[e - 1] + h_counts_[e - 1];
          auto next = begin;
          for (int t = 0; t < tokens; ++t)
            for (int j = 0; j < K; ++j) {
              const size_t slot = static_cast<size_t>(t) * K + j;
              const int row = next[h_ids_[slot]]++;
              h_seg_rows_[row] = t;
              h_slot_row_[slot] = row;
            }
          const int cap = static_cast<int>(std::min(static_cast<size_t>(E), tk));
          std::fill_n(h_segs_, cap, MoeSegment{0, 0, 0});
          for (int i = 0; i < n_segs; ++i) {
            const int e = active_experts[i];
            h_segs_[i] = MoeSegment{begin[e], h_counts_[e], e};
          }
          DGPP_CUDA_OK(cudaMemcpyAsync(d_rows_, h_seg_rows_, tk * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
          DGPP_CUDA_OK(cudaMemcpyAsync(d_slot_row_, h_slot_row_, tk * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
          DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_, h_segs_, cap * sizeof(MoeSegment),
                                       cudaMemcpyHostToDevice, stream));
        }
        // Reuse the resident decode recipe: fused gate/up/SwiGLU and
        // per-routed-slot kernels, not a grid over every empty expert.
        // Routing is already available and this layer's table is persistent.
        // Paging still makes an eager host decision. Replay just the native
        // expert kernels as one graph launch; IDs/weights and the persistent
        // table remain device inputs, so changing routes/addresses needs no
        // recapture. The shared FP8 lane forks and rejoins within the graph.
        if (stream && stream != cudaStreamLegacy && tokens <= 16 && !w_.shared_nvfp4() &&
            !shared_aside_takes(true, tokens)) {
          std::array<uint64_t, 18> signature{};
          for (size_t m = 0; m < 3; ++m) {
            const auto& q = w_.shared[m];
            signature[m * 6] = reinterpret_cast<uintptr_t>(q.payload);
            signature[m * 6 + 1] = reinterpret_cast<uintptr_t>(q.scales);
            signature[m * 6 + 2] = q.rows;
            signature[m * 6 + 3] = q.cols;
            signature[m * 6 + 4] = q.scale_block_rows;
            signature[m * 6 + 5] = q.scale_block_cols;
          }
          auto& graph = binding.decode_graphs[tokens];
          if (graph.exec && (graph.hidden != hidden || graph.out != out_bf16 ||
                             graph.shared_signature != signature)) {
            DGPP_CUDA_OK(cudaGraphExecDestroy(graph.exec));
            graph.exec = nullptr;
          }
          if (!graph.exec) {
            DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            cudaGraph_t captured = nullptr;
            try {
              enqueue_decode_impl(hidden, out_bf16, nullptr, tokens, nullptr, stream,
                                  -1, true, binding.device);
            } catch (...) {
              (void)cudaStreamEndCapture(stream, &captured);
              if (captured) cudaGraphDestroy(captured);
              throw;
            }
            DGPP_CUDA_OK(cudaStreamEndCapture(stream, &captured));
            const auto status = cudaGraphInstantiate(&graph.exec, captured, nullptr, nullptr, 0);
            DGPP_CUDA_OK(cudaGraphDestroy(captured));
            DGPP_CUDA_OK(status);
            graph.hidden = hidden;
            graph.out = out_bf16;
            graph.shared_signature = signature;
          }
          DGPP_CUDA_OK(cudaGraphLaunch(graph.exec, stream));
        } else {
          enqueue_decode_impl(hidden, out_bf16, nullptr, tokens, nullptr, stream,
                              -1, true, binding.device);
        }
        cache->release_native_leases(leases);
        return;
      }
      launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream);
      const int tile_cap = tile_list_for(kernel, E, static_cast<int>(tk), stream);
      grouped_expert_chain(kernel, hidden, d_segs_, E, max_rows,
          shared ? d_segs_ + E : nullptr, tokens, rows_total,
          stream, tile_cap ? d_tiles_ : nullptr, d_tile_count_, tile_cap);
      accumulate();
      cache->release_native_leases(leases);
      return;
    }
    const size_t i_max = static_cast<size_t>(std::max<int64_t>(full.intermediate_size,
        shared ? (w_.shared_nvfp4() ? w_.shared_fp4[0].rows : w_.shared[0].rows) : 0));
    // Local activation reads only the rows produced by this wave. Only
    // W4A4's full-batch quantization can inspect not-yet-produced rows.
    const bool full_batch_activation = !w_.weight_only_fp4 && format == expert::Format::kNvfp4 &&
        kernel == MoeExpertKernel::kMma && moe_w4a4_eligible(cfg_.hidden, cfg_.inter, rows_total);
    if (full_batch_activation) {
      DGPP_CUDA_OK(cudaMemsetAsync(d_gate_, 0, rows_total * i_max * sizeof(uint16_t), stream));
      DGPP_CUDA_OK(cudaMemsetAsync(d_up_, 0, rows_total * i_max * sizeof(uint16_t), stream));
    }
    const bool grouped_decode = !shared_output && fp4_grouped_decode_enabled() && kernel == MoeExpertKernel::kGemv &&
                                out_bf16 && tokens > 1 && tokens <= 16 && tokens <= decode_slots_ &&
                                shared_lane_takes(true, tokens) && !shared_aside_takes(true, tokens);
    if (grouped_decode) {
      // Keep the same arithmetic on a miss as on a native hit. The shared
      // lane writes after all routed rows; each miss wave uses W4A16 too.
      const auto& g = w_.shared[0];
      const auto& u = w_.shared[1];
      const auto& d = w_.shared[2];
      const int width = static_cast<int>(g.rows);
      const auto shift = [](int block) {
        int result = 0;
        while ((1 << result) < block) ++result;
        return result;
      };
      DGPP_CUDA_OK(cudaEventRecord(sh_lane_fork_, stream));
      DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, sh_lane_fork_));
      auto* act = d_act_ + tk * i_max;
      launch_moe_shared_run_gate_up_swiglu(hidden, cfg_.hidden, g.payload, g.scales, u.payload, u.scales,
          act, i_max, tokens, width, cfg_.hidden, cfg_.swiglu_limit,
          moe_shared_run_rows(tokens, cfg_.hidden), sh_lane_blocks_, sh_lane_,
          shift(g.scale_block_rows), shift(g.scale_block_cols));
      launch_moe_shared_run_down(act, i_max, d.payload, d.scales, d_down_ + tk * cfg_.hidden,
          cfg_.hidden, tokens, cfg_.hidden, width, moe_shared_run_rows(tokens, cfg_.hidden),
          sh_lane_blocks_, sh_lane_, shift(d.scale_block_rows), shift(d.scale_block_cols));
      DGPP_CUDA_OK(cudaEventRecord(sh_lane_join_, sh_lane_));
    }
    // Canonical staging is bounded by the existing execution reservation.
    // Selected experts are ascending; inactive IDs between them have empty
    // segments, so a wave can use the original segment table and row order.
    // Leave another bank of scratch for the next wave while this one runs.
    // Native-only waves need no scratch and retain their existing grouping.
    static const bool chunk_direct_enabled = [] {
      const char* value = std::getenv("DGPP_EXPERT_CHUNK_DIRECT");
      return value && std::atoi(value) != 0;
    }();
    const auto& chunk_layout = cache->chunk_layout();
    const size_t chunks_per_expert = cache->experts().front().records.size();
    const bool native_image = cache->memory().native_mx_image;
    const bool packet_image = cache->memory().compressed_packet_pool();
    const bool chunk_direct_prefill = !native_image && chunk_direct_enabled && kernel == MoeExpertKernel::kMma &&
        cache->packed_fp4() && !full_batch_activation && chunk_layout.intermediate_size % 64 == 0 &&
        (chunk_layout.intermediate_size & (chunk_layout.intermediate_size-1)) == 0 &&
        full.intermediate_size % chunk_layout.intermediate_size == 0;
    static const bool ready_prefill = [] {
      const char* value = std::getenv("DGPP_EXPERT_READY_PREFILL");
      return value && std::atoi(value) != 0;
    }();
    const size_t staging_buffers = cache->memory().staging_bytes / chunk_layout.record_bytes;
    size_t wave_capacity = std::min(std::max<size_t>(1, cache->memory().execution_slots / 2),
        chunk_direct_prefill ? std::max<size_t>(1, staging_buffers / (2*chunks_per_expert))
                             : static_cast<size_t>(cache->memory().execution_slots));
    std::vector<expert::ExpertExecutionLease> leases;
    leases.reserve(std::min(wave_capacity, static_cast<size_t>(n_segs)));
    static const bool prepared_prefill = [] {
      const char* e = std::getenv("DGPP_MOE_PREPARED_PREFILL");
      return e == nullptr || e[0] != '0';
    }();
    const bool direct_prefill = prepared_prefill && cache->packed_fp4() &&
        execution_kernel == MoeExpertKernel::kMma &&
        (format == expert::Format::kMxfp4 || w_.weight_only_fp4 ||
         !moe_w4a4_eligible(cfg_.hidden, cfg_.inter, rows_total));
    const bool encoded_prefill = cfg_.packet_direct == expert::PacketDirect::kB12x &&
        direct_prefill && sm12x_moe_ && d_gather_ && tokens > 16 && tokens <= max_tokens_ &&
        cfg_.hidden == 5120 && full.intermediate_size == 1152 && fp4_group_of(w_) == 32 &&
        w_.fp4_of(0) && w_.fp4_of(1) && w_.fp4_of(2) && direct_mx_prefill_schedule();
    static const bool packet_group_enabled = [] {
      const char* flag = std::getenv("DGPP_MX_PACKET_DIRECT_PREFILL_GROUP");
      return flag && std::string_view(flag) == "1";
    }();
    // Both genuine prefill and wide verification have selected the same W4A8
    // consumer here. Demand policy below still uses the original phase.
    const bool grouped_packet_prefill = encoded_prefill && packet_image && packet_group_enabled;
    if (encoded_prefill) wave_capacity = std::min(wave_capacity, cache->staging_slots());
    static const bool resident_first_enabled = [] {
      const char* value = std::getenv("DGPP_MOE_RESIDENT_FIRST");
      return value && std::atoi(value) != 0;
    }();
    static const bool demand_lookahead = [] {
      const char* value = std::getenv("DGPP_EXPERT_DEMAND_LOOKAHEAD");
      return !value || std::atoi(value) != 0;
    }();
    // Submit known prefill demand earlier without enlarging the cache's
    // staging reservation. lookahead_demand itself enforces the shared cap.
    static const int prefill_lookahead = [] {
      const char* value = std::getenv("DGPP_EXPERT_PREFILL_LOOKAHEAD");
      return value ? std::clamp(std::atoi(value), 1, 16) : 2;
    }();
    const int lookahead_experts = !demand_lookahead ? 1 :
        (kernel == MoeExpertKernel::kMma ? prefill_lookahead : 2);
    const auto read_ahead = [&](size_t expert) {
      return demand_lookahead ? cache->lookahead_demand(expert) : cache->prefetch(expert);
    };
    const bool group_reads = expert::group_reads_enabled();
    const auto submit_group = [&](size_t first, size_t count) {
      if (!group_reads || first >= active_experts.size()) return;
      std::vector<size_t> selected;
      const size_t end = std::min(active_experts.size(), first+count);
      selected.reserve(end-first);
      for (size_t j = first; j < end; ++j)
        selected.push_back(cache_experts[static_cast<size_t>(active_experts[j])]);
      (void)cache->prime_group(selected, kernel == MoeExpertKernel::kMma);
    };
    const bool resident_first = direct_prefill && resident_first_enabled;
    static const bool ready_groups_enabled = [] {
      const char* value = std::getenv("DGPP_EXPERT_READY_GROUPS");
      return value && std::atoi(value) != 0;
    }();
    const bool ready_groups = ready_groups_enabled && resident_first && (chunk_direct_prefill || native_image);
    std::vector<MoeSegment> original_segments(ready_groups ? E : 0);
    size_t resident_count = 0;
    if (resident_first) {
      const auto boundary = std::stable_partition(active_experts.begin(), active_experts.end(), [&](int e) {
        const size_t index = cache_experts[static_cast<size_t>(e)];
        return cache->residency().chunks[index] == cache->experts()[index].records.size();
      });
      resident_count = static_cast<size_t>(boundary-active_experts.begin());
      // Reserve and enqueue the entire next streamed group before layout
      // preparation or launching the ready resident group.
      submit_group(resident_count, wave_capacity);
      // Grouped kernels use explicit expert ids in each segment. Reorder only
      // gathered-row storage, retaining the original token/route-slot mapping
      // used by final ordered accumulation. Prepared rows are then contiguous
      // and can share one activation/kernel group regardless of scratch slots.
      std::vector<int> fill(E, 0);
      int row = 0;
      for (size_t j = 0; j < active_experts.size(); ++j) {
        const int e = active_experts[j];
        if (packet_image) routed[j] = cache_experts[e];
        h_segs_[j] = MoeSegment{row, h_counts_[e], e};
        fill[e] = row; row += h_counts_[e];
      }
      h_segs_[E] = MoeSegment{static_cast<int>(tk), tokens, E};
      for (int t = 0; t < tokens; ++t) for (int k = 0; k < K; ++k) {
        const size_t slot = static_cast<size_t>(t)*K+k;
        const int gathered = fill[h_ids_[slot]]++;
        h_seg_rows_[gathered] = t; h_slot_row_[slot] = gathered;
      }
      if (shared) for (int t = 0; t < tokens; ++t) h_seg_rows_[tk+t] = t;
      DGPP_CUDA_OK(cudaMemcpyAsync(d_rows_, h_seg_rows_, rows_total*sizeof(int), cudaMemcpyHostToDevice, stream));
      DGPP_CUDA_OK(cudaMemcpyAsync(d_slot_row_, h_slot_row_, tk*sizeof(int), cudaMemcpyHostToDevice, stream));
      if (ready_groups) {
        for (size_t j = 0; j < active_experts.size(); ++j)
          original_segments[active_experts[j]] = h_segs_[j];
        // Each routed staging slice is uploaded once, after its wave is chosen.
        // Never rewrite pinned descriptors still being consumed by a copy.
        DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_ + E, h_segs_ + E, sizeof(MoeSegment), cudaMemcpyHostToDevice, stream));
      } else {
        DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_, h_segs_, (E+1)*sizeof(MoeSegment), cudaMemcpyHostToDevice, stream));
      }
      if (!group_reads)
        for (size_t j = resident_count; j < std::min(active_experts.size(), resident_count + static_cast<size_t>(lookahead_experts)); ++j)
          (void)read_ahead(cache_experts[static_cast<size_t>(active_experts[j])]);
    } else {
      launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream);
    }
    std::vector<GlmFp4Matrix> views(grouped_packet_prefill ? 0 : static_cast<size_t>(E)*3);
    std::vector<MoeExpertView> prepared_views(direct_prefill && !grouped_packet_prefill ? static_cast<size_t>(E)*3 : 0);
    std::vector<expert::PacketSource> packet_sources(encoded_prefill ? E : 0);
    auto bind_packed = [&](int e, const expert::ExpertExecutionLease& lease) {
      const auto p = moe_fp4_packed_view(const_cast<uint8_t*>(lease.packed_data()),
          cfg_.hidden, static_cast<int>(full.intermediate_size), fp4_group_of(w_), cache->memory().mx_packed_scales());
      for (int m = 0; m < 3; ++m) {
        auto& v = prepared_views[static_cast<size_t>(e)*3+m];
        v = MoeExpertView{};
        v.payload = m == 2 ? p.w2 : p.w13;
        v.fp4_scales = m == 2 ? p.s2 : p.s13;
        v.fp4_global = m == 2 ? p.g2 : (p.g13 ? p.g13 + m : nullptr);
        v.fp4_packed_rows = m == 2 ? cfg_.hidden : 2*full.intermediate_size;
        v.fp4_mx_nibbles = p.mx_nibbles;
        v.fp4_packed_row0 = m == 1 ? full.intermediate_size : 0;
      }
    };
    std::vector<expert::ExpertExecutionLease> native_leases;
    native_leases.reserve(wave_capacity);
    int activation_row = 0;
    const auto run_group = [&](int first, int end, int wave_rows, int wave_max_rows, bool prepared,
                               const uint64_t* bindings = nullptr) {
      const bool execute_shared = end == n_segs && !early_shared;
      size_t view_bytes = 0;
      if (!bindings || !grouped_packet_prefill)
        view_bytes = upload_expert_views(d_views_prefill_, shared, stream, direct_prefill ? prepared_views.data() : nullptr);
      else if (shared && execute_shared)
        view_bytes = upload_expert_views(d_views_prefill_, true, stream, nullptr, /*shared_only=*/true);
      const int first_expert = resident_first ? first : active_experts[first];
      const int expert_span = resident_first ? end-first : active_experts[end-1] - first_expert + 1;
      grouped_expert_chain(grouped_decode ? MoeExpertKernel::kMma : execution_kernel, hidden,
                           d_segs_ + first_expert, expert_span, wave_max_rows,
                           shared && !grouped_decode ? d_segs_ + E : nullptr, tokens,
                           grouped_decode ? tk : rows_total, stream, nullptr, nullptr, 0,
                           execute_shared, ready_groups ? -1 : activation_row,
                           wave_rows, direct_prefill && prepared, false, nullptr, bindings);
      activation_row += wave_rows;
      return view_bytes;
    };
    const auto run_encoded_group = [&](int first, int end, bool bulk, const auto& source_at) {
      int rows = 0, max_rows = 0;
      for (int j = first; j < end; ++j) {
        const int e = active_experts[j];
        packet_sources[e] = source_at(j - first);
        rows += h_counts_[e];
        max_rows = std::max(max_rows, h_counts_[e]);
      }
      const auto bindings = sm12x_moe_->upload_packet_bindings(packet_sources, stream);
      const auto view_bytes = run_group(first, end, rows, max_rows, true, bindings.data());
      if (kernel == MoeExpertKernel::kMma)
        cache->record_packet_prefill_w4a8(end-first, rows, bulk, bindings.size_bytes(), view_bytes);
      else cache->record_packet_wide_verify_w4a8(end-first, rows, bulk, bindings.size_bytes(), view_bytes);
      for (int j = first; j < end; ++j) packet_sources[active_experts[j]] = {};
    };
    for (int wave = 0; wave < n_segs;) {
      const int first = wave;
      const bool resident_group = resident_first && wave == 0 && resident_count && (!packet_image || grouped_packet_prefill);
      const bool bulk_packet = resident_group && packet_image;
      int end = resident_group
          ? static_cast<int>(resident_count)
          : wave + static_cast<int>(std::min(wave_capacity, static_cast<size_t>(n_segs - wave)));
      if (ready_groups && !resident_group) {
        const int scan_end = std::min(n_segs, first + static_cast<int>(2*wave_capacity));
        if (group_reads) submit_group(first, wave_capacity);
        else for (int j = first; j < scan_end; ++j)
          (void)read_ahead(cache_experts[static_cast<size_t>(active_experts[j])]);
        if (!packet_image) {
          const auto from = active_experts.begin() + first, to = active_experts.begin() + scan_end;
          const auto is_ready = [&](int e) { return cache->demand_ready(cache_experts[e]); };
          // Packet arms may shorten a group, but a later file completion must
          // not jump an earlier demand when these experts compete for a slot.
          const auto ready_end = cache->memory().packet_native_bytes
              ? std::find_if_not(from, to, is_ready) : std::stable_partition(from, to, is_ready);
          const size_t ready = static_cast<size_t>(ready_end - (active_experts.begin() + first));
          // If none are ready, wait for the earliest queued expert. Otherwise
          // launch a useful bounded group without waiting for its successors.
          end = first + static_cast<int>(std::min(wave_capacity, std::max<size_t>(1, ready)));
        }
      }
      if (packet_image) {
        // Normal prefill primes the bounded wave before checking its ready
        // successors. Ready groups already primed their scan window above.
        if (!ready_groups && !bulk_packet) submit_group(first, static_cast<size_t>(end-first));
        end = first + static_cast<int>(cache->packet_prefill_group_size(std::span(routed).subspan(first),
            wave_capacity, bulk_packet ? resident_count : 0, ready_groups, direct_prefill && ready_prefill));
      }
      if (ready_groups) {
        for (int j = first; j < end; ++j) h_segs_[j] = original_segments[active_experts[j]];
        DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_ + first, h_segs_ + first,
            static_cast<size_t>(end-first)*sizeof(MoeSegment), cudaMemcpyHostToDevice, stream));
      }
      if (!packet_image || (ready_groups && !bulk_packet)) submit_group(first, static_cast<size_t>(end-first));
      if (packet_image) {
        const auto group = std::span(routed).subspan(first, end-first);
        if (bulk_packet) {
          cache->execute_resident_packets(group, [&](auto sources) {
            run_encoded_group(first, end, true, [&](size_t j) { return sources[j]; });
          });
        } else cache->execute_ready(group, [&](auto inputs, auto ready) {
          if (encoded_prefill) {
            // kCompletePacketWave delivers this whole segment slice in input order.
            run_encoded_group(first, end, false, [&](size_t j) { return ready[j].packet_source(); });
            return;
          }
          int rows = 0, max_rows = 0;
          for (size_t i = 0; i < inputs.size(); ++i) {
            const int e = active_experts[first+inputs[i]];
            if (direct_prefill) bind_packed(e, ready[i]);
            else {
              const auto matrices = expert::execution_matrices(ready[i], full, format);
              if (i == 0)
                for (int entry = 0; entry < E; ++entry)
                  std::copy(matrices.begin(), matrices.end(), views.begin() + static_cast<size_t>(entry)*3);
              std::copy(matrices.begin(), matrices.end(), views.begin() + static_cast<size_t>(e)*3);
            }
            rows += h_counts_[e];
            max_rows = std::max(max_rows, h_counts_[e]);
          }
          w_.experts_fp4 = direct_prefill ? original.experts_fp4 : views.data();
          if (!direct_prefill) check_expert_geometry();
          run_group(first, end, rows, max_rows, true);
        }, nullptr, {}, kernel == MoeExpertKernel::kMma, false, expert::ReadyGrouping::kCompletePacketWave,
           encoded_prefill ? expert::PacketDirect::kB12x : expert::PacketDirect::kOff);
        submit_group(static_cast<size_t>(end), wave_capacity);
        wave = end;
        continue;
      }
      // Full resident chunks need only one conversion to the direct layout.
      // Do it before this wave owns any scratch/native leases: preparation
      // relocates cache slots and uses the existing reconstruction reservation.
      static const bool prepare_prefill = [] {
        const char* e = std::getenv("DGPP_MOE_PREFILL_PREPARE_RESIDENT");
        return e == nullptr || e[0] != '0';
      }();
      if (direct_prefill && prepare_prefill) {
        std::vector<size_t> complete;
        complete.reserve(static_cast<size_t>(end-first));
        for (int j = first; j < end; ++j) {
          const size_t e = cache_experts[static_cast<size_t>(active_experts[j])];
          if (!cache->prepared_address(e) &&
              cache->residency().chunks[e] == cache->experts()[e].records.size())
            complete.push_back(e);
        }
        if (!complete.empty() && !cache->prepare_resident(complete))
          throw std::logic_error("GlmMoeLayer: resident prefill bindings changed during preparation");
      }
      std::vector<bool> reconstructed(static_cast<size_t>(end-first), false);
      // Complete admissions before pinning native addresses. An admission can
      // evict an earlier prepared selection, so revisit skipped selections
      // until every remaining one is prepared. Each pass either reconstructs
      // another expert or terminates; all scratch stays in this wave's budget.
      bool progress;
      do {
        progress = false;
        for (int j = first; j < end; ++j) {
          const int e = active_experts[j];
          const size_t expert = cache_experts[static_cast<size_t>(e)];
          if (reconstructed[j-first] || (direct_prefill && cache->prepared_address(expert))) continue;
          auto lease = cache->acquire(expert, /*canonical=*/true, chunk_direct_prefill && direct_prefill);
          if (!lease) throw std::runtime_error("GlmMoeLayer: paged execution slots are held by another caller");
          if (!group_reads)
            for (int next = j+1; next < std::min(n_segs, j+1+lookahead_experts); ++next)
              (void)read_ahead(cache_experts[static_cast<size_t>(active_experts[next])]);
          if (lease.chunked()) {
            const std::array<expert::MatrixLayout,3> matrices{chunk_layout.gate,chunk_layout.up,chunk_layout.down};
            for (int m = 0; m < 3; ++m) {
              MoeExpertView view;
              view.fp4_chunks = lease.chunk_sources();
              view.fp4_chunk_width = static_cast<int>(chunk_layout.intermediate_size);
              view.fp4_chunk_columns = m == 2;
              view.fp4_chunk_payload = matrices[m].payload_offset;
              view.fp4_chunk_scales = matrices[m].scales_offset;
              view.fp4_chunk_global = matrices[m].global_offset.value_or(0);
              prepared_views[static_cast<size_t>(e)*3+m] = view;
            }
          } else if (native_image && direct_prefill) {
            bind_packed(e, lease);
          } else {
            const auto matrices = expert::execution_matrices(lease, full, format);
            if (leases.empty())
              for (int entry = 0; entry < E; ++entry)
                std::copy(matrices.begin(), matrices.end(), views.begin() + static_cast<size_t>(entry)*3);
            std::copy(matrices.begin(), matrices.end(), views.begin() + static_cast<size_t>(e)*3);
            if (direct_prefill)
              for (int m = 0; m < 3; ++m)
                prepared_views[static_cast<size_t>(e)*3+m] = MoeExpertView::of(matrices[m]);
          }
          leases.push_back(std::move(lease));
          reconstructed[j-first] = true;
          progress = true;
          // Submit the ready prefix instead of blocking this entire wave on
          // the next SSD read. Keep segment/accumulation order unchanged and
          // preserve the existing lookahead and staging-reader retirement.
          // Native-only groups retain their larger grouping above.
          if (ready_prefill && !ready_groups && (chunk_direct_prefill || native_image) && direct_prefill && j+1 < end &&
              !cache->demand_ready(cache_experts[static_cast<size_t>(active_experts[j+1])]))
            end = j+1;
        }
      } while (direct_prefill && progress);
      int wave_rows = 0, wave_max_rows = 0;
      for (; wave < end; ++wave) {
        const int e = active_experts[wave];
        if (!reconstructed[wave-first]) {
          auto lease = cache->acquire(cache_experts[static_cast<size_t>(e)]);
          if (!lease) throw std::runtime_error("GlmMoeLayer: missing prepared execution lease");
          bind_packed(e, lease);
          native_leases.push_back(std::move(lease));
        }
        wave_rows += h_counts_[e];
        wave_max_rows = std::max(wave_max_rows, h_counts_[e]);
      }
      w_.experts_fp4 = direct_prefill ? original.experts_fp4 : views.data();
      if (!direct_prefill) check_expert_geometry();
      // All current-group sources are owned. Reserving the next group can
      // no longer steal a destination needed to make the current group run.
      submit_group(static_cast<size_t>(end), wave_capacity);
      run_group(first, end, wave_rows, wave_max_rows, leases.empty() || native_image);
      cache->release_native_leases(native_leases);
      native_leases.clear();
      for (auto& lease : leases) lease.release();
      leases.clear();
    }
    if (grouped_decode || early_shared) DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
    accumulate();
    return;
  }
  if (w_.exl3_stage_offsets)
    stage_exl3_host_demands(h_ids_, kernel == MoeExpertKernel::kGemv, stream, 0);
  upload_expert_views(d_views_prefill_, /*with_shared=*/shared, stream);
  const int tile_cap = tile_list_for(kernel, n_segs, static_cast<int>(tk), stream);

  // 3. The grouped chain: gather every row once; gate and up over the
  //    routed segments in one launch each and the shared segment in one
  //    more (its inter may differ); swiglu over every row; the down
  //    projection in the selected chain's FP32 or BF16 format.
  //    The inter dims come from the matrix views (the rank's slices).
  grouped_expert_chain(kernel, hidden, d_segs_, n_segs, max_rows,
                       shared ? d_segs_ + n_segs : nullptr, tokens, rows_total,
                       stream, tile_cap ? d_tiles_ : nullptr, d_tile_count_, tile_cap);

  // 4. The ordered accumulation: per token its K slots in ascending expert
  //    id, then the shared row (weight 1), the fmaf chain from zero, one
  //    rounding onto the wire buffer — or the chain unrounded, for a
  //    caller that continues it.
  accumulate();
}

bool GlmMoeLayer::packet_decode(int rows) const {
  return cfg_.packet_direct != expert::PacketDirect::kOff && cfg_.swiglu_limit == 10.f &&
      sm12x_moe_ && sm12x_moe_->supports_packet(rows);
}
bool GlmMoeLayer::enqueue_paged_device(const uint16_t* hidden, uint16_t* out, int tokens, const uint64_t* table,
                                       ExpertDemand* demand, cudaStream_t stream, cudaEvent_t before_demand,
                                       cudaEvent_t after_routed, bool resident_wave, bool* captured_flat_prebound,
                                       MoeSharedOutput shared_output) {
  if (!sm12x_moe_ || tokens > decode_slots_ || !shared_lane_takes(true, tokens) ||
      shared_aside_takes(true, tokens) || !has_shared() || w_.shared_nvfp4())
    throw std::logic_error("GPU paging requires prepared b12x and the FP8 shared lane");
  const int K = cfg_.top_k, H = cfg_.hidden, I = cfg_.inter;
  const auto& g = w_.shared[0]; const auto& u = w_.shared[1]; const auto& d = w_.shared[2];
  const auto shift = [](int block) { int n = 0; while ((1 << n) < block) ++n; return n; };
  static const int shared_limit = [] {
    const char* flag = std::getenv("DGPP_EXPERT_SHARED_BLOCKS");
    if (!flag) return 0;
    char* end = nullptr;
    const long value = std::strtol(flag, &end, 10);
    if (end == flag || *end != '\0' || value < 0 || value > 128)
      throw std::invalid_argument("DGPP_EXPERT_SHARED_BLOCKS must be 0..128");
    return static_cast<int>(value);
  }();
  // The persistent routed grid shares the GPU with this branch. Bound only
  // the shared expert of the paged target graph; its row arithmetic is fixed.
  const int blocks = shared_limit ? std::min(shared_limit, sh_lane_blocks_) : sh_lane_blocks_;
  const int run = paged_shared_rows(tokens, H, static_cast<int>(g.rows));
  static const bool route_first = [] {
    const char* v = std::getenv("DGPP_EXPERT_ROUTE_BEFORE_SHARED");
    return v && std::string_view(v) == "1";
  }();
  // The shared result is only consumed after the routed down projection.
  // Give the router an exclusive read window before arming the shared lane.
  if (route_first) route(hidden, tokens, stream, d_router_counters_);
  DGPP_CUDA_OK(cudaEventRecord(sh_lane_fork_, stream));
  DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, sh_lane_fork_));
  auto* act = d_slot_act_ + K*I;
  if (shared_output) {
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, shared_output.ready));
    DGPP_CUDA_OK(cudaMemcpy2DAsync(d_slot_down_ + K * H, size_t(K + 1) * H * sizeof(float), shared_output.rows,
                                   H * sizeof(float), H * sizeof(float), tokens, cudaMemcpyDeviceToDevice, sh_lane_));
  } else {
    launch_moe_shared_run_gate_up_swiglu(hidden, H, g.payload, g.scales, u.payload, u.scales, act,
                                         static_cast<size_t>(K + 1) * I, tokens, static_cast<int>(g.rows), H,
                                         cfg_.swiglu_limit, run, blocks, sh_lane_, shift(g.scale_block_rows),
                                         shift(g.scale_block_cols));
    launch_moe_shared_run_down(act, static_cast<size_t>(K + 1) * I, d.payload, d.scales, d_slot_down_ + K * H,
                               static_cast<size_t>(K + 1) * H, tokens, H, static_cast<int>(g.rows), run, blocks,
                               sh_lane_, shift(d.scale_block_rows), shift(d.scale_block_cols));
  }
  DGPP_CUDA_OK(cudaEventRecord(sh_lane_join_, sh_lane_));
  // The shared slots are disjoint from routed slots on both execution paths.
  if (!route_first) route(hidden, tokens, stream, d_router_counters_);
  if (before_demand) DGPP_CUDA_OK(cudaEventRecord(before_demand, stream));
  const bool encoded = packet_decode(tokens);
  if (encoded && resident_wave) throw std::logic_error("direct graph requires complete-layer miss service");
  if (!encoded && cfg_.packet_direct != expert::PacketDirect::kOff) table = sm12x_moe_->native_miss_table();
  const auto* verify_input = sm12x_moe_->prepare_verify_input(hidden, tokens, stream);
  sm12x_moe_->prepare_device(table, d_ids_, demand, tokens, stream, resident_wave, encoded);
  const bool prebound = sm12x_moe_->run(hidden, d_ids_, d_weights_, d_slot_down_, tokens, stream, table,
                                        expert::ExpertProjection::kAll, verify_input, encoded);
  if (captured_flat_prebound) *captured_flat_prebound = prebound;
  if (resident_wave) launch_expert_resident_gate(demand, stream);
  if (after_routed) DGPP_CUDA_OK(cudaEventRecord(after_routed, stream));
  DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
  launch_moe_slot_accum(out, d_slot_down_, d_weights_, tokens, H, K, stream);
  return encoded;
}

void GlmMoeLayer::enqueue_paged_sm12x(const uint16_t* hidden, uint16_t* out, int tokens, cudaStream_t stream,
                                      expert::ExpertCache& cache, std::span<const size_t> cache_experts,
                                      std::span<const int> active_experts, const ReadyRoutes* ready, bool prefill,
                                      MoeSharedOutput shared_output) {
  const bool graph_finishes = ready != nullptr;
  auto* projections = ready ? ready->projections : nullptr;
  if (!sm12x_moe_ || !stream || stream == cudaStreamLegacy || !shared_lane_takes(true, tokens) ||
      shared_aside_takes(true, tokens) || !has_shared() || w_.shared_nvfp4() ||
      w_.shared[0].rows > cfg_.inter)
    throw std::logic_error("b12x paged MoE requires its prepared target and FP8 shared lane");
  const int E = cfg_.n_experts, K = cfg_.top_k, H = cfg_.hidden, I = cfg_.inter;
  auto* const slots = tokens <= decode_slots_ ? d_slot_down_ : d_down_;
  auto* const shared_act = tokens <= decode_slots_ ? d_slot_act_ : d_act_;
  // A paused graph has already produced its input before publishing demand.
  const auto* verify_input = ready ? sm12x_moe_->prepared_verify_input(tokens)
                                  : sm12x_moe_->prepare_verify_input(hidden, tokens, stream);
  auto run_wave = [&](expert::ExpertProjection part = expert::ExpertProjection::kAll, bool encoded = false) {
    return sm12x_moe_->run(hidden, d_ids_, d_weights_, slots, tokens, stream, nullptr, part, verify_input, encoded);
  };
  std::vector<size_t> routed;
  for (const int e : active_experts) routed.push_back(cache_experts[static_cast<size_t>(e)]);
  const bool resident = cache.prepare_resident(routed);
  // Keep cache observations, lease order and admission identical. Skip only
  // the slots the graph already produced from its published pointers.
  auto run_complete = [&](std::span<const int> group, const auto& addresses) {
    std::vector<int> remaining;
    if (ready && ready->executed_bindings) {
      for (int id : group)
        if (!ready->executed_bindings[id * 3]) remaining.push_back(id);
      if (remaining.empty()) return;
      group = remaining;
    }
    sm12x_moe_->prepare(h_ids_, addresses, tokens, stream, group);
    run_wave();
  };
  std::vector<const uint8_t*> addresses(static_cast<size_t>(E), nullptr);
  auto shared = [&] {
    if (graph_finishes || shared_output) return;
    const auto& g = w_.shared[0];
    const auto& u = w_.shared[1];
    const auto& d = w_.shared[2];
    const auto shift = [](int block) { int n = 0; while ((1 << n) < block) ++n; return n; };
    const int run = paged_shared_rows(tokens, H, static_cast<int>(g.rows));
    DGPP_CUDA_OK(cudaEventRecord(sh_lane_fork_, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, sh_lane_fork_));
    auto* act = shared_act + K*I;
    launch_moe_shared_run_gate_up_swiglu(hidden, H, g.payload, g.scales, u.payload, u.scales,
        act, static_cast<size_t>(K+1)*I, tokens, static_cast<int>(g.rows), H, cfg_.swiglu_limit,
        run, sh_lane_blocks_, sh_lane_, shift(g.scale_block_rows), shift(g.scale_block_cols));
    launch_moe_shared_run_down(act, static_cast<size_t>(K+1)*I, d.payload, d.scales,
        slots + K*H, static_cast<size_t>(K+1)*H, tokens, H, static_cast<int>(g.rows),
        run, sh_lane_blocks_, sh_lane_, shift(d.scale_block_rows), shift(d.scale_block_cols));
    DGPP_CUDA_OK(cudaEventRecord(sh_lane_join_, sh_lane_));
  };
  auto finish = [&] {
    if (graph_finishes) return;
    if (shared_output) {
      DGPP_CUDA_OK(cudaStreamWaitEvent(stream, shared_output.ready));
      DGPP_CUDA_OK(cudaMemcpy2DAsync(slots + K * H, size_t(K + 1) * H * sizeof(float), shared_output.rows,
                                     H * sizeof(float), H * sizeof(float), tokens, cudaMemcpyDeviceToDevice, stream));
    } else {
      DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
    }
    launch_moe_slot_accum(out, slots, d_weights_, tokens, H, K, stream);
  };
  using Group = expert::EagerPacketGroup;
  auto account_encoded = [&](size_t experts, size_t rows, bool prebound, Group group) {
    if (prebound) {
      const auto path = graph_finishes ? expert::FlatDispatch::kGraphService :
                        prefill ? expert::FlatDispatch::kEagerPrefill : expert::FlatDispatch::kEagerDecode;
      cache.record_flat_dispatch(path, experts, rows);
    }
    cache.record_packet_dispatch(prefill, experts, rows, graph_finishes);
    if (!prefill) {
      if (graph_finishes) cache.record_service_packet_group(group == Group::kResident, experts);
      else cache.record_eager_packet_group(group, experts);
    }
  };
  // prepare() uploads the current route and bindings before every launch. The
  // graph captures their stable device address, the chosen reader and the fold.
  auto launch_eager_graph = [&](bool encoded) {
    if (shared_output) {
      shared();
      const bool bound = run_wave(expert::ExpertProjection::kAll, encoded);
      finish();
      if (encoded) account_encoded(routed.size(), h_ids_.size(), bound, Group::kResident);
      return;
    }
    auto& binding = paged_bindings_[cache_experts.front()];
    if (binding.cache_identity != cache.binding_identity()) {
      for (auto& [rows, graph] : binding.decode_graphs) DGPP_CUDA_OK(cudaGraphExecDestroy(graph.exec));
      binding.decode_graphs.clear();
      binding.cache_identity = cache.binding_identity();
    }
    std::array<uint64_t,18> signature{};
    for (size_t m = 0; m < 3; ++m) {
      const auto& q = w_.shared[m];
      signature[m*6] = reinterpret_cast<uintptr_t>(q.payload);
      signature[m*6+1] = reinterpret_cast<uintptr_t>(q.scales);
      signature[m*6+2] = q.rows;
      signature[m * 6 + 3] = q.cols;
      signature[m*6+4] = q.scale_block_rows;
      signature[m * 6 + 5] = q.scale_block_cols;
    }
    auto& graph = binding.decode_graphs[tokens];
    if (graph.exec && (graph.hidden != hidden || graph.out != out ||
                       graph.shared_signature != signature || graph.encoded != encoded)) {
      DGPP_CUDA_OK(cudaGraphExecDestroy(graph.exec));
      graph.exec = nullptr;
    }
    const bool captured = !graph.exec;
    if (captured) {
      cudaGraph_t captured_graph = nullptr;
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        shared();
        graph.flat_prebound = run_wave(expert::ExpertProjection::kAll, encoded);
        finish();
      } catch (...) {
        (void)cudaStreamEndCapture(stream, &captured_graph);
        if (captured_graph) (void)cudaGraphDestroy(captured_graph);
        throw;
      }
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &captured_graph));
      const auto status = cudaGraphInstantiate(&graph.exec, captured_graph, nullptr, nullptr, 0);
      DGPP_CUDA_OK(cudaGraphDestroy(captured_graph));
      DGPP_CUDA_OK(status);
      graph.hidden = hidden;
      graph.out = out;
      graph.shared_signature = signature;
      graph.encoded = encoded;
    }
    DGPP_CUDA_OK(cudaGraphLaunch(graph.exec, stream));
    if (encoded)
      account_encoded(routed.size(), h_ids_.size(), graph.flat_prebound,
                      captured ? Group::kGraphCapture : Group::kGraphReplay);
  };
  if (resident) {
    std::vector<expert::ExpertExecutionLease> leases;
    leases.reserve(routed.size());
    for (size_t j = 0; j < routed.size(); ++j) {
      leases.push_back(cache.acquire(routed[j]));
      const auto* data = leases.back().packed_data();
      if (j == 0) std::fill(addresses.begin(), addresses.end(), data);
      addresses[static_cast<size_t>(active_experts[j])] = data;
    }
    if (graph_finishes) {
      // A complete cold layout can become executable while servicing the miss.
      run_complete(active_experts, addresses);
      cache.release_native_leases(leases);
      return;
    }
    sm12x_moe_->prepare(h_ids_, addresses, tokens, stream);
    launch_eager_graph(false);
    cache.release_native_leases(leases);
    return;
  }
  // A single missing expert must not turn all cached experts into serial
  // waves. Execute the complete resident subset once, then retire its leases
  // before admitting misses, which may relocate their cache slots.
  std::vector<size_t> complete, missing;
  std::vector<int> complete_ids;
  const bool packets = cache.memory().compressed_packet_pool();
  const bool encoded = packets && packet_decode(tokens);
  static const bool group_eager_decode = [] {
    const char* flag = std::getenv("DGPP_MX_PACKET_EAGER_DECODE_GROUP");
    return flag && std::string_view(flag) == "1";
  }();
  static const bool group_service_decode = [] {
    const char* flag = std::getenv("DGPP_MX_PACKET_SERVICE_DECODE_GROUP");
    return flag && std::string_view(flag) == "1";
  }();
  // A complete-layer demand leaves every routed slot to the service stream.
  // Partial execution and split projections retain their own ownership rules.
  const bool group_residents = !prefill && encoded && cache.memory().packet_direct == expert::PacketDirect::kB12x &&
      (ready ? group_service_decode && !ready->executed_bindings && !projections : group_eager_decode);
  std::vector<expert::PacketSource> sources(encoded ? E : 0);
  auto prepare_encoded = [&](std::span<const int> ids, const auto& source_at) {
    std::fill(sources.begin(), sources.end(), source_at(0));
    size_t rows = h_counts_[ids.front()];
    for (size_t i = 1; i < ids.size(); ++i) {
      sources[ids[i]] = source_at(i);
      rows += h_counts_[ids[i]];
    }
    sm12x_moe_->prepare(h_ids_, {}, tokens, stream, ids, sources);
    return rows;
  };
  for (size_t j = 0; j < routed.size(); ++j) {
    const auto e = routed[j];
    if ((!packets || group_residents) && cache.residency().chunks[e] == cache.experts()[e].records.size()) {
      complete.push_back(e);
      complete_ids.push_back(active_experts[j]);
    } else missing.push_back(j);
  }
  // File workers can fill the bounded staging window while the shared and
  // resident experts run. No speculative device allocation or cache binding
  // changes occur here.
  if (!projections && !missing.empty()) {
    if (group_residents || expert::group_reads_enabled()) {
      std::vector<size_t> next;
      const size_t capacity = group_residents ? cache.demand_group_capacity() : cache.memory().execution_slots;
      const size_t count = std::min(missing.size(), capacity);
      for (size_t j = 0; j < count; ++j) next.push_back(routed[missing[j]]);
      (void)cache.prime_group(next, prefill);
    } else (void)cache.prefetch(routed[missing.front()]);
  }
  if (!graph_finishes && group_residents && missing.empty()) {
    cache.execute_resident_packets(complete, [&](auto resident_sources) {
      prepare_encoded(complete_ids, [&](size_t i) { return resident_sources[i]; });
      launch_eager_graph(true);
    });
    return;
  }
  shared();
  if (group_residents && !complete.empty()) {
    cache.execute_resident_packets(complete, [&](auto resident_sources) {
      const auto rows = prepare_encoded(complete_ids, [&](size_t i) { return resident_sources[i]; });
      const bool prebound = run_wave(expert::ExpertProjection::kAll, true);
      account_encoded(complete.size(), rows, prebound, Group::kResident);
    });
    // The outer graph owns shared, fold and commit. A stale directory can
    // pause a layer whose selected experts are now all physically resident.
    if (missing.empty()) return;
  } else if (!complete.empty()) {
    if (!cache.prepare_resident(complete)) throw std::logic_error("b12x resident subset changed during preparation");
    std::vector<expert::ExpertExecutionLease> leases;
    leases.reserve(complete.size());
    for (size_t j = 0; j < complete.size(); ++j) {
      leases.push_back(cache.acquire(complete[j]));
      const auto* data = leases.back().packed_data();
      if (j == 0) std::fill(addresses.begin(), addresses.end(), data);
      addresses[static_cast<size_t>(complete_ids[j])] = data;
    }
    run_complete(complete_ids, addresses);
    cache.release_native_leases(leases);
  }
  // Optional independent completion path; retain grouped baseline until a
  // matched serving comparison establishes whether early launches pay off.
  static const bool independent_ready = [] {
    const char* value = std::getenv("DGPP_MOE_ASYNC_MISSES");
    return value && std::atoi(value) != 0;
  }();
  if ((packets || independent_ready || projections) && !missing.empty()) {
    std::vector<size_t> selected;
    for (auto j : missing) selected.push_back(routed[j]);
    cache.execute_ready(selected, [&](std::span<const size_t> inputs,
                                     std::span<const expert::ExpertExecutionLease> leases) {
      std::vector<int> ids;
      for (size_t i = 0; i < inputs.size(); ++i) {
        const int id = active_experts[missing[inputs[i]]];
        if (!encoded) {
          const auto* data = leases[i].packed_data();
          if (!i) std::fill(addresses.begin(), addresses.end(), data);
          addresses[id] = data;
        }
        ids.push_back(id);
      }
      if (encoded) {
        const auto rows = prepare_encoded(ids, [&](size_t i) { return leases[i].packet_source(); });
        const bool prebound = run_wave(expert::ExpertProjection::kAll, true);
        account_encoded(ids.size(), rows, prebound, Group::kBounded);
      } else {
        sm12x_moe_->prepare(h_ids_, addresses, tokens, stream, ids);
        run_wave();
      }
    }, projections, [&](std::span<const uint8_t* const> packed, expert::ExpertProjection part) {
      if (part == expert::ExpertProjection::kGateUp) {
        std::vector<int> ids;
        std::fill(addresses.begin(), addresses.end(), packed.front());
        for (size_t i = 0; i < missing.size(); ++i) {
          const int id = active_experts[missing[i]];
          addresses[id] = packed[i];
          ids.push_back(id);
        }
        sm12x_moe_->prepare(h_ids_, addresses, tokens, stream, ids);
      }
      run_wave(part);
    }, prefill, graph_finishes, expert::ReadyGrouping::kAvailable, encoded ? cfg_.packet_direct : expert::PacketDirect::kOff);
    finish();
    return;
  }
  // Reconstructed experts have independent, preallocated execution slots.
  // Keep a bounded wave alive through one grouped launch instead of paying
  // for a persistent kernel and route upload for each missing expert.
  // Diagnostic cap: one launches each reconstructed expert immediately,
  // allowing queued next-expert reads to overlap its stream-ordered execution.
  // The default retains grouped execution; this cap changes no reservation.
  static const size_t ready_limit = [] {
    const char* e = std::getenv("DGPP_MOE_MISS_READY_LIMIT");
    if (!e) return size_t{0};
    const long value = std::strtol(e, nullptr, 10);
    return value > 0 ? static_cast<size_t>(value) : size_t{0};
  }();
  const size_t wave_capacity = std::min(missing.size(),
      ready_limit ? std::min(ready_limit, static_cast<size_t>(cache.memory().execution_slots))
                  : static_cast<size_t>(cache.memory().execution_slots));
  std::vector<expert::ExpertExecutionLease> leases;
  std::vector<int> wave_ids;
  leases.reserve(wave_capacity);
  wave_ids.reserve(wave_capacity);
  for (size_t at = 0; at < missing.size();) {
    const size_t end = at + std::min(wave_capacity, missing.size() - at);
    for (; at < end; ++at) {
      const size_t j = missing[at];
      // Even if an earlier admission completed this expert, use independent
      // scratch: a native lease would prevent subsequent cache admissions.
      auto lease = cache.acquire(routed[j], /*canonical=*/true);
      if (!lease) throw std::runtime_error("b12x paged MoE: execution slot backpressure");
      if (at+1 < missing.size()) (void)cache.prefetch(routed[missing[at+1]]);
      const auto* data = lease.packed_data();
      if (leases.empty()) std::fill(addresses.begin(), addresses.end(), data);
      addresses[static_cast<size_t>(active_experts[j])] = data;
      wave_ids.push_back(active_experts[j]);
      leases.push_back(std::move(lease));
    }
    sm12x_moe_->prepare(h_ids_, addresses, tokens, stream, wave_ids);
    run_wave();
    for (auto& lease : leases) lease.release();
    leases.clear();
    wave_ids.clear();
  }
  finish();
}

void GlmMoeLayer::accumulate_grouped(uint16_t* out_bf16, float* out_f32, int shared_row0,
                                     int tokens, cudaStream_t stream) {
  const int H = cfg_.hidden, K = cfg_.top_k;
  if (down_bf16_) {
    const auto* down = reinterpret_cast<const uint16_t*>(d_down_);
    if (out_bf16)
      launch_moe_accum_ordered_bf16down(out_bf16, down, H, d_slot_row_, d_ids_, d_weights_, tokens,
                                        K, H, stream);
    else
      launch_moe_accum_ordered_f32_bf16down(out_f32, down, H, d_slot_row_, d_ids_, d_weights_,
                                            tokens, K, H, stream);
  } else if (out_bf16)
    launch_moe_accum_ordered(out_bf16, d_down_, H, d_slot_row_, d_ids_,
                             d_weights_, shared_row0, tokens, K,
                             static_cast<int>(H), stream);
  else
    launch_moe_accum_ordered_f32(out_f32, d_down_, H, d_slot_row_, d_ids_,
                                 d_weights_, shared_row0, tokens, K,
                                 static_cast<int>(H), stream);
}

size_t GlmMoeLayer::upload_expert_views(MoeExpertView* d_dst, bool with_shared, cudaStream_t stream,
                                       const MoeExpertView* routed, bool shared_only) {
  const int E = cfg_.n_experts;
  const size_t first = shared_only ? static_cast<size_t>(E) * 3 : 0;
  const int slot = view_ring_next_;
  view_ring_next_ = (view_ring_next_ + 1) % kViewRing;
  // The entry's previous upload must have executed before the fill
  // overwrites its source; the host is only ever made to wait here when
  // it is kViewRing uploads ahead of the stream.
  if (view_ring_armed_[slot])
    DGPP_CUDA_OK(cudaEventSynchronize(view_ring_event_[slot]));
  MoeExpertView* h = h_view_ring_ + static_cast<size_t>(slot) * view_table_entries_;
  for (size_t i = first; i < static_cast<size_t>(E) * 3; ++i)
    h[i] = routed ? routed[i] : routed_view(w_, i, exl3_cache_);
  size_t n = static_cast<size_t>(E) * 3;
  if (with_shared) {
    for (int w = 0; w < 3; ++w)
      h[n + static_cast<size_t>(w)] = w_.shared_exl3_set()  ? MoeExpertView::of(w_.shared_exl3[w])
                                      : w_.shared_nvfp4()   ? MoeExpertView::of(w_.shared_fp4[w])
                                      : w_.shared_packq()   ? MoeExpertView::of(w_.shared_packed[w])
                                                            : MoeExpertView::of(w_.shared[w]);
    n += 3;
  }
  const size_t bytes = (n - first) * sizeof(MoeExpertView);
  DGPP_CUDA_OK(cudaMemcpyAsync(d_dst + first, h + first, bytes,
                               cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaEventRecord(view_ring_event_[slot], stream));
  view_ring_armed_[slot] = true;
  return bytes;
}

bool GlmMoeLayer::packq_tile_list() const {
  // engine.expert_tile_list (default on; off keeps the max_rows grid).
  // Every wide form (variants 1-5) takes the tile list; the narrow kernel (0) keeps the max_rows grid.
  // The int4 rows and the Mixed346 form (whose views carry each expert's
  // width; the table's first expert may be any of them).
  return g_expert_tile_list && w_.packq() &&
         (w_.experts_packed[0].bits == 4 || w_.experts_packed[0].scale_fmt == kPackedScaleBf16G128Mixed346) &&
         (packq_gemm_variant_default() != 0 || g_prefill_fold_scales);
}

// Builds the routed segments' tile list on the stream when the chain's
// tensor-core launches take it and returns its capacity (0: not built).
int GlmMoeLayer::tile_list_for(MoeExpertKernel kernel, int n_segs, int routed_rows,
                               cudaStream_t stream) {
  if (kernel != MoeExpertKernel::kMma || !packq_tile_list() || n_segs <= 0) return 0;
  const int cap = moe_tile_list_capacity(n_segs, routed_rows, kPackqGemmWideRows);
  if (cap > tiles_cap_) throw std::logic_error("GlmMoeLayer: the tile list outgrew its buffer");
  launch_moe_tile_list(d_segs_, n_segs, kPackqGemmWideRows, d_tiles_, d_tile_count_, stream);
  return cap;
}

int GlmMoeLayer::routed_seg_max_rows(const MoeSegment* d_segs, int n_segs,
                                     int fallback, cudaStream_t stream) {
  static const bool enabled = [] {
    const char* e = std::getenv("DGPP_MOE_SEG_MAX");
    return e == nullptr || e[0] != '0';  // default on; =0 keeps tokens-wide
  }();
  if (!enabled || d_segs == nullptr || n_segs <= 0) return fallback;
  // h_segs_ is pinned staging sized to n_experts + 1 (the host path uploads
  // from it; here it is download scratch — the uses never interleave).
  DGPP_CUDA_OK(cudaMemcpyAsync(h_segs_, d_segs,
                               static_cast<size_t>(n_segs) * sizeof(MoeSegment),
                               cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  int longest = 1;
  for (int e = 0; e < n_segs; ++e) longest = std::max(longest, h_segs_[e].rows);
  return longest;
}

void GlmMoeLayer::enqueue_prefill(const uint16_t* hidden, uint16_t* out,
                                  int tokens, MoeTraceStaging* trace,
                                  cudaStream_t stream, int decode_prefix) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens) || decode_prefix > decode_slots_)
    throw std::invalid_argument("GlmMoeLayer: mixed decoder prefix exceeds row capacity");
  if (decode_prefix == tokens && decode_prefix) {
    if (tokens > max_tokens_) throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
    enqueue_decode(hidden, out, decode_prefix, nullptr, stream);
    // Prefill staging permits omitted biased scores. Update the prefix
    // after native routing without changing the decode staging contract.
    copy_route_trace(trace, decode_prefix, stream);
    return;
  }
  if (tokens <= 0) return;
  if (!has_shared())
    throw std::logic_error(
        "GlmMoeLayer: the prefill path without the shared expert is not wired "
        "(the Qwen engine milestone)");
  if (tokens > max_tokens_)
    throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
  if (!hidden || !out)
    throw std::invalid_argument("GlmMoeLayer: null pointer");
  const int K = cfg_.top_k, readers = tokens - decode_prefix;
  check_expert_geometry();
  const size_t offset = static_cast<size_t>(decode_prefix) * cfg_.hidden;
  const auto* reader_hidden = hidden + offset;
  const size_t tk = static_cast<size_t>(readers) * K;

  {
    step_timing::Scope tick(step_timing::kMoe);
    route(reader_hidden, readers, stream, nullptr, decode_prefix);
    copy_route_trace(trace, readers, stream, decode_prefix);
    // Fused codes, when supplied, start at the original decoder prefix.
    // Rebuild for the shifted reader input instead of reading those codes.
    if (decode_prefix) hidden_codes_ready_ = false;
    prefill_chain(reader_hidden, readers, stream, 0, decode_prefix);
    accumulate_grouped(out + offset, nullptr, static_cast<int>(tk), readers, stream);
  }
  if (decode_prefix) {
    enqueue_decode(hidden, out, decode_prefix, nullptr, stream);
    copy_route_trace(trace, decode_prefix, stream);
  }
}

GlmMoeLayer::SharedPrefillRow GlmMoeLayer::research_shared_prefill_last_row(int tokens) const {
  if (tokens <= 0 || tokens > max_tokens_ || !has_shared() || !w_.shared_packq() || down_bf16_)
    throw std::logic_error("research shared capture requires packed GLM unmixed prefill");
  const int width = static_cast<int>(w_.shared_packed[0].rows);
  const int stride = std::max(routed_inter_of(w_, cfg_.n_experts), width);
  const size_t row = static_cast<size_t>(tokens) * (cfg_.top_k + 1) - 1;
  return {d_act_ + row * stride, d_down_ + row * cfg_.hidden, width};
}

GlmMoeLayer::SharedProjectionInput GlmMoeLayer::shared_projection_input(int tokens,
                                                                        bool decode) const {
  if (tokens <= 0 || tokens > max_tokens_ || !has_shared() || !w_.shared_packq())
    throw std::logic_error("runtime adapters require packed GLM shared-expert inputs");
  const int width = static_cast<int>(w_.shared_packed[0].rows);
  const int routed = routed_inter_of(w_, cfg_.n_experts);
  if (decode) {
    if (width > routed) throw std::logic_error("shared projection exceeds decode slot stride");
    return {d_slot_act_ + static_cast<size_t>(cfg_.top_k) * routed, (cfg_.top_k + 1) * routed,
            width};
  }
  const int stride = std::max(routed, width);
  return {d_act_ + static_cast<size_t>(tokens) * cfg_.top_k * stride, stride, width};
}

void GlmMoeLayer::route_prefill_rows(const uint16_t* hidden, int r0, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  if (r0 < 0 || r0 + rows > max_tokens_) throw std::invalid_argument("GlmMoeLayer: router rows exceed max_tokens");
  const size_t E = static_cast<size_t>(cfg_.n_experts), K = static_cast<size_t>(cfg_.top_k), R = static_cast<size_t>(r0);
  launch_moe_router(hidden + R * cfg_.hidden, w_.router_gate, w_.router_bias, d_ids_ + R * K, d_weights_ + R * K,
                    d_scores_ + R * E, d_biased_ + R * E, cfg_, rows, stream, nullptr);
  if (hash_tid2eid_ != nullptr)
    launch_moe_hash_routes(hash_tokens_ + R, hash_tid2eid_, d_scores_ + R * E, d_ids_ + R * K, d_weights_ + R * K, cfg_,
                           hash_vocab_, rows, stream);
}

void GlmMoeLayer::enqueue_prefill_phased(const uint16_t* hidden, int tokens, cudaStream_t stream,
                                       int decode_prefix, uint16_t* out) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens) ||
      decode_prefix > decode_slots_ || (decode_prefix && !out))
    throw std::invalid_argument("GlmMoeLayer: phased mixed decoder prefix");
  if (decode_prefix) {
    if (tokens > max_tokens_) throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
    if (decode_prefix < tokens) {
      step_timing::Scope tick(step_timing::kMoe);
      if (!hidden) throw std::invalid_argument("GlmMoeLayer: null pointer");
      if (!has_shared() || down_bf16_) throw std::logic_error("GlmMoeLayer: phased prefill requires fp32 shared rows");
      check_expert_geometry();
      hidden_codes_ready_ = false;
      prefill_chain(hidden + static_cast<size_t>(decode_prefix) * cfg_.hidden,
                    tokens - decode_prefix, stream, decode_prefix);
    }
    // Slot down rows and grouped down rows have separate storage. Native
    // routing changes only the prefix; reader maps and weights stay valid
    // for the later per-block accumulations.
    enqueue_decode(hidden, out, decode_prefix, nullptr, stream);
    return;
  }
  step_timing::Scope tick(step_timing::kMoe);
  if (tokens <= 0) return;
  if (!has_shared()) throw std::logic_error("GlmMoeLayer: the phased prefill takes a shared expert");
  if (tokens > max_tokens_) throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
  if (!hidden) throw std::invalid_argument("GlmMoeLayer: null pointer");
  if (down_bf16_) throw std::logic_error("GlmMoeLayer: the phased prefill takes the fp32 down rows");
  check_expert_geometry();
  prefill_chain(hidden, tokens, stream);
}

void GlmMoeLayer::accumulate_prefill_rows(uint16_t* out, int tokens, int r0, int rows, cudaStream_t stream,
                                         int decode_prefix) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens))
    throw std::invalid_argument("GlmMoeLayer: accumulation decoder prefix");
  if (rows <= 0) return;
  if (!out || r0 < 0 || r0 + rows > tokens) throw std::invalid_argument("GlmMoeLayer: accumulation rows");
  const int skip = std::min(rows, std::max(0, decode_prefix - r0));
  r0 += skip;
  rows -= skip;
  if (rows <= 0) return;
  const size_t H = cfg_.hidden, K = static_cast<size_t>(cfg_.top_k), R = static_cast<size_t>(r0);
  launch_moe_accum_ordered(out + R * H, d_down_, H, d_slot_row_ + R * K, d_ids_ + R * K, d_weights_ + R * K,
                           static_cast<int>(static_cast<size_t>(tokens - decode_prefix) * K) + r0 - decode_prefix,
                           rows, static_cast<int>(K),
                           static_cast<int>(H), stream);
}

// The chain behind the router: the segmentation, the expert views, the
// grouped kernels over every segment (the down rows left for the caller's
// accumulation).
void GlmMoeLayer::stage_exl3_demands(const int32_t* ids, size_t selections, bool decode, cudaStream_t stream, int request_row) {
  // One shared slab holds a layer's cold trellises. Synchronizing the actual
  // router packet also retires the previous layer's readers before CPU writes.
  DGPP_CUDA_OK(cudaMemcpyAsync(h_ids_pinned_, ids, selections * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  stage_exl3_host_demands({h_ids_pinned_, selections}, decode, stream, request_row);
}

void GlmMoeLayer::stage_exl3_host_demands(std::span<const int32_t> ids, bool decode,
                                         cudaStream_t stream, int request_row) {
  auto& stats = exl3_stage_stats_[decode];
  ++stats.calls;
  if (w_.exl3_global || (decode && w_.exl3_extents && expert::paged_exl3_decode())) {
    const int K = cfg_.top_k;
    const size_t rows = ids.size() / K;
    if (ids.size() % K || (exl3_cache_ && (request_row < 0 || size_t(request_row) + rows > exl3_requests_.size() ||
                                           exl3_cache_->needed().size() != size_t(cfg_.n_experts))))
      throw std::logic_error("EXL3 fallback decode: inconsistent routes, request owners or residency population");

    const auto now = expert::Exl3RequestResidency::Clock::now();
    const auto experts = distinct_exl3_routes(ids);
    std::vector<expert::Exl3PrefillReader::Job> jobs;
    size_t bytes = 0;
    // The host route handoff has retired the previous scratch consumers.
    // Read each logical triple into its current physical slot before any swap.
    for (const int e : experts) {
      const int scratch = exl3_cache_ ? exl3_cache_->location(e) : e;
      if (exl3_resident(e)) continue;
      const auto& job = jobs.emplace_back(exl3_read_job(w_, e, scratch));
      for (const auto& range : job.ranges) bytes += range.bytes;
    }
    if (w_.exl3_global) begin_global_exl3(ids, request_row, decode);
    if (!jobs.empty())
      exl3_reader().run(jobs, [] {}, [](std::span<const int>) {}, jobs.size());
    if (w_.exl3_global) w_.exl3_global->policy.finish();
    stats.requested += experts.size();
    stats.cold += jobs.size();
    stats.bytes += bytes;

    if (exl3_cache_) {
      try {
        exl3_cache_->update(ids, exl3_requests_.subspan(request_row, rows), K, now, [&](int e, int scratch, int slot) {
          promote_exl3_from_scratch(w_, e, scratch, slot, stream);
          ++stats.promotions;
        }, decode);
      } catch (...) {
        (void)cudaStreamSynchronize(stream);  // retire any partial promotion before releasing scratch
        throw;
      }
    }
    return;
  }
  Exl3CopyBatch batch{};
  const auto flush = [&] {
    if (!batch.count) return;
    // ATS alone does not keep file pages resident. Protect the physical
    // backing and register the merged virtual ranges through copy completion.
    // Adjacent trellises can share the same 64 KiB OS page.
    static const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    std::array<std::pair<uintptr_t, uintptr_t>, Exl3CopyBatch::capacity> ranges;
    for (int i = 0; i < batch.count; ++i) {
      const auto& r = batch.ranges[i];
      const auto start = reinterpret_cast<uintptr_t>(r.source);
      ranges[i] = {start - start % page, ((start + r.bytes + page - 1) / page) * page};
    }
    std::sort(ranges.begin(), ranges.begin() + batch.count);
    int count = 0;
    for (int i = 0; i < batch.count; ++i) {
      if (count && ranges[i].first <= ranges[count - 1].second)
        ranges[count - 1].second = std::max(ranges[count - 1].second, ranges[i].second);
      else ranges[count++] = ranges[i];
    }
    int locked = 0, registered = 0;
    const auto release = [&] {
      while (registered > 0) {
        --registered;
        DGPP_CUDA_OK(cudaHostUnregister(reinterpret_cast<void*>(ranges[registered].first)));
      }
      while (locked > 0) {
        --locked;
        munlock(reinterpret_cast<void*>(ranges[locked].first), ranges[locked].second - ranges[locked].first);
      }
    };
    try {
      for (int i = 0; i < count; ++i) {
        auto* ptr = reinterpret_cast<void*>(ranges[i].first);
        const size_t size = ranges[i].second - ranges[i].first;
        if (mlock(ptr, size) != 0) break;
        ++locked;
        const auto rc = cudaHostRegister(ptr, size, cudaHostRegisterMapped);
        if (rc != cudaSuccess) {
          if (rc != cudaErrorNotSupported && rc != cudaErrorHostMemoryAlreadyRegistered &&
              rc != cudaErrorMemoryAllocation && rc != cudaErrorInvalidValue) DGPP_CUDA_OK(rc);
          cudaGetLastError();
          break;
        }
        ++registered;
      }
      if (registered == count) {
        launch_exl3_copy(batch, stream);
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        if (!stats.gpu_bytes) DGPP_LOG_INFO("EXL3 decode: GPU staging from locked file pages");
        for (int i = 0; i < batch.count; ++i) stats.gpu_bytes += batch.ranges[i].bytes;
      } else {
        for (int i = 0; i < batch.count; ++i) {
          const auto& r = batch.ranges[i];
          DGPP_CUDA_OK(cudaMemcpyAsync(r.destination, r.source, r.bytes, cudaMemcpyHostToDevice, stream));
        }
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      }
    } catch (...) {
      release();
      throw;
    }
    release();
    batch.count = 0;
  };
  const auto stage = [&](size_t expert, size_t scratch_slot, int resident_slot) {
    ++stats.cold;
    for (size_t proj = 0; proj < 3; ++proj) {
      const size_t i = expert * 3 + proj;
      const size_t bytes = w_.experts_exl3[i].tiles_bytes();
      const size_t offset = w_.exl3_stage_offsets[scratch_slot * 3 + proj];
      const auto* src = exl3_cache_ ? exl3_sources_[i] : w_.experts_exl3[i].tiles;
      auto* dst = const_cast<uint8_t*>(w_.exl3_stage_device) + offset;
      if (resident_slot >= 0) {
        const auto& dest = w_.experts_exl3[size_t(resident_slot) * 3 + proj];
        if (dest.tiles_bytes() != bytes) throw std::logic_error("EXL3 resident slot size mismatch");
        dst = const_cast<uint8_t*>(dest.tiles);
      }
      stats.bytes += bytes;
      if (decode && exl3_gpu_copy_) {
        const auto address = reinterpret_cast<uintptr_t>(src);
        if (((address | reinterpret_cast<uintptr_t>(dst) | bytes) & 15) == 0) {
          batch.ranges[batch.count++] = {src, dst, bytes};
          if (batch.count == Exl3CopyBatch::capacity) flush();
          continue;
        }
      }
      std::memcpy(w_.exl3_stage_host + offset, src, bytes);
      if (resident_slot >= 0)
        DGPP_CUDA_OK(cudaMemcpyAsync(dst, w_.exl3_stage_device + offset, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    // Enqueue all resident writes before the policy publishes the new
    // owner. Stream order then protects the next consumer of that slot.
    if (resident_slot >= 0) flush();
  };
  if (exl3_cache_) {
    const size_t rows = ids.size() / cfg_.top_k;
    if (request_row < 0 || size_t(request_row) + rows > exl3_requests_.size() ||
        exl3_sources_.size() != size_t(cfg_.n_experts) * 3)
      throw std::logic_error("EXL3 request residency: missing sources or request owners");
    exl3_cache_->update(ids, exl3_requests_.subspan(request_row, rows), cfg_.top_k,
                        expert::Exl3RequestResidency::Clock::now(), [&](int expert, int scratch, int slot) {
      stage(expert, scratch, slot);
      ++stats.promotions;
    }, decode);
  } else {
    exl3_needed_.assign(cfg_.n_experts, 0);
    for (const int32_t id : ids) exl3_needed_.at(id) = 1;
  }
  const auto needed = exl3_cache_ ? exl3_cache_->needed() : std::span<const uint8_t>(exl3_needed_);
  for (size_t e = 0; e < needed.size(); ++e) {
    if (!needed[e]) continue;
    ++stats.requested;
    const size_t slot = exl3_cache_ ? exl3_cache_->location(e) : e;
    if (w_.exl3_stage_offsets[3 * slot] != SIZE_MAX) stage(e, slot, -1);
  }
  flush();
}

void GlmMoeLayer::direct_exl3_prefill_chain(const uint16_t* hidden, int tokens, int route_row,
                                           int owner_row, bool shared, MoeExpertKernel kernel,
                                           cudaStream_t stream) {
  const int E = cfg_.n_experts, K = cfg_.top_k, tk = tokens * K;
  const int32_t* routes = d_ids_ + route_row * K;
  DGPP_CUDA_OK(cudaMemcpyAsync(h_ids_pinned_, routes, tk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));  // routes ready, previous scratch consumers retired
  const std::span<const int32_t> ids(h_ids_pinned_, tk);
  std::fill(h_counts_.begin(), h_counts_.end(), 0);
  for (const int id : ids) ++h_counts_.at(id);
  auto& stats = exl3_stage_stats_[0];
  ++stats.calls;
  static const bool profile_tiles = [] {
    const char* value = std::getenv("DGPP_EXL3_PREFILL_TILE_STATS");
    return value && std::string_view(value) == "1";
  }();
  std::vector<MoeSegment> segments(E);
  std::vector<int> resident;
  std::vector<expert::Exl3PrefillReader::Job> jobs;
  int row = 0;
  for (int e = 0; e < E; ++e) {
    const int rows = h_counts_[e];
    if (!rows) continue;
    ++stats.requested;
    segments[e] = {row, rows, e};
    row += rows;
    const int slot = exl3_cache_ ? exl3_cache_->location(e) : e;
    const bool cold = !exl3_resident(e);
    if (profile_tiles) {
      // All three projections use the same routed rows. Weight each by its
      // matrix elements so different shard widths contribute proportionally.
      uint64_t weights = 0;
      for (int p = 0; p < 3; ++p) {
        const auto& matrix = w_.experts_exl3[3 * e + p];
        weights += uint64_t(matrix.rows) * matrix.cols;
      }
      auto& tiles = exl3_prefill_tiles_[cold];
      tiles.issued += weights * (4 * ((rows + kExl3GroupedRows - 1) / kExl3GroupedRows));
      tiles.used += weights * ((rows + 15) / 16);
    }
    if (!cold) {
      resident.push_back(e);
      continue;
    }
    ++stats.cold;
    const auto& job = jobs.emplace_back(exl3_read_job(w_, e, slot));
    for (const auto& range : job.ranges) stats.bytes += range.bytes;
  }
  const int total = tk + (shared ? tokens : 0);
  const MoeExpertView* views = d_views_prefill_;
  int used = 0;
  const auto issue = [&](std::span<const int> experts, bool include_shared, bool cold) {
    if (experts.empty() && !include_shared) return;
    int count = 0, longest = 1;
    const int begin = used;
    for (const int e : experts) {
      h_segs_[used++] = segments[e];
      count += segments[e].rows;
      longest = std::max(longest, segments[e].rows);
    }
    if (profile_tiles && !experts.empty()) {
      auto& tiles = exl3_prefill_tiles_[cold];
      ++tiles.waves;
      if (longest <= 16) {
        ++tiles.short_waves;
        for (const int e : experts)
          for (int p = 0; p < 3; ++p) {
            const auto& matrix = w_.experts_exl3[3 * e + p];
            tiles.short_wave_issued += 4 * uint64_t(matrix.rows) * matrix.cols;
          }
      }
    }
    if (used > begin)
      DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_ + begin, h_segs_ + begin, (used-begin) * sizeof(MoeSegment),
                                   cudaMemcpyHostToDevice, stream));
    grouped_expert_chain(kernel, hidden, d_segs_ + begin, used-begin, longest,
                         shared ? d_segs_ + E : nullptr, tokens, total, stream,
                         nullptr, nullptr, 0, include_shared, -1, count, false, true, views);
  };
  if (w_.exl3_global) begin_global_exl3(ids, owner_row, false);
  exl3_reader().run(jobs, [&] {
    static const bool host_segments = [] {
      const char* flag = std::getenv("DGPP_EXL3_HOST_PREFILL_SEGMENTS");
      return flag && std::string_view(flag) == "1";
    }();
    if (host_segments) {
      // Reads are already in flight. Reuse the host histogram and the
      // pinned maps instead of scanning all route IDs once per expert.
      for (int e = 0; e < E; ++e) h_counts_[e] = segments[e].row0;
      for (int i = 0; i < tk; ++i) {
        const int pos = h_counts_[ids[i]]++;
        h_seg_rows_[pos] = i / K;
        h_slot_row_[i] = pos;
      }
      if (shared) {
        std::iota(h_seg_rows_ + tk, h_seg_rows_ + total, 0);
        h_segs_[E] = MoeSegment{tk, tokens, E};
        DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_ + E, h_segs_ + E, sizeof(MoeSegment),
                                     cudaMemcpyHostToDevice, stream));
      }
      DGPP_CUDA_OK(cudaMemcpyAsync(d_rows_, h_seg_rows_, total * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      DGPP_CUDA_OK(cudaMemcpyAsync(d_slot_row_ + route_row * K, h_slot_row_, tk * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    } else {
      launch_moe_segment(routes, tokens, K, E, d_rows_, d_slot_row_ + route_row * K, d_segs_, stream);
    }
    if (exl3_prefill_reuses_views() && exl3_prefill_table_slot_ >= 0 && exl3_prefill_table_slot_ < graph_table_slots_ &&
        w_.shared_exl3_set()) {
      // The route synchronization above retired every reader and upload of
      // the slot on this model stream. The same binding serves all ready
      // waves, before this layer's residency promotions can change it.
      const int slot = exl3_prefill_table_slot_;
      if (prepare_exl3_graph_views(slot, stream)) ++exl3_prefill_view_uploads_;
      else ++exl3_prefill_view_reuses_;
      views = d_expert_views_graph_ + static_cast<size_t>(slot) * view_table_entries_;
    } else {
      upload_expert_views(d_views_prefill_, shared, stream);
    }
    if (!exl3_indexed_rotation())
      launch_moe_gather_rows(hidden, d_rows_, d_gather_, total, cfg_.hidden, stream);
    issue(resident, shared, false);
  }, [&](std::span<const int> ready) { issue(ready, false, true); });

  if (w_.exl3_global) w_.exl3_global->policy.finish();

  // Each promoted expert already has all three projections in its old
  // scratch slot. Publish the new owner in stream order after this layer.
  if (exl3_cache_) {
    if (owner_row < 0 || size_t(owner_row + tokens) > exl3_requests_.size())
      throw std::logic_error("EXL3 direct prefill: missing request owners");
    exl3_cache_->update(ids, exl3_requests_.subspan(owner_row, tokens), K,
                        expert::Exl3RequestResidency::Clock::now(), [&](int e, int scratch, int slot) {
      promote_exl3_from_scratch(w_, e, scratch, slot, stream);
      if (exl3_retained_ && exl3_prefill_table_slot_ >= 0)
        exl3_retained_->erase(exl3_prefill_table_slot_ * cfg_.n_experts + e);
      ++stats.promotions;
    });
  }
}

void GlmMoeLayer::prefill_chain(const uint16_t* hidden, int tokens, cudaStream_t stream, int route_row, int request_offset) {
  native_hidden_ready_ = false;
  const int E = cfg_.n_experts, K = cfg_.top_k;
  const size_t tk = static_cast<size_t>(tokens) * K;
  // 2. Segmentation on the device: rows, slot map, segment table (every
  //    expert, empty ones included; the shared segment last).
  const size_t route_offset = static_cast<size_t>(route_row) * K;
  if (w_.exl3_extents && expert::direct_exl3_prefill()) {
    direct_exl3_prefill_chain(hidden, tokens, route_row, route_row + request_offset, true, MoeExpertKernel::kMma, stream);
    return;
  }
  if (w_.exl3_stage_offsets) stage_exl3_demands(d_ids_ + route_offset, tk, false, stream, route_row + request_offset);
  launch_moe_segment(d_ids_ + route_offset, tokens, K, E, d_rows_, d_slot_row_ + route_offset, d_segs_,
                     stream);
  // The expert views: the same table the host path uploads, from the
  // upload ring (the host runs ahead of the stream here — no per-layer
  // sync — so the source must not be a single table; see h_view_ring_).
  upload_expert_views(d_views_prefill_, /*with_shared=*/true, stream);

  // 3. The grouped chain over every expert's segment (an empty one's
  //    blocks exit at once) and the shared segment.
  const size_t rows_total = tk + static_cast<size_t>(tokens);
  // Packed tensor-core partials are scaled per group without rounding
  // the weights; the smallest batches retain the GEMV launchers.
  const bool mma = mma_takes_grid() && (!w_.packq() || tokens >= kPackqMmaFromRows);
  const MoeExpertKernel kernel = mma ? MoeExpertKernel::kMma : MoeExpertKernel::kGemv;
  // With the tile list the grid no longer needs the longest segment (and
  // the host no longer syncs for it): any bound serves as max_rows.
  const int tile_cap = tile_list_for(kernel, E, static_cast<int>(tk), stream);
  grouped_expert_chain(kernel, hidden, d_segs_, E,
                       tile_cap ? std::max(tokens, 1)
                                : routed_seg_max_rows(d_segs_, E, std::max(tokens, 1), stream),
                       d_segs_ + E, tokens, rows_total, stream, tile_cap ? d_tiles_ : nullptr,
                       d_tile_count_, tile_cap);
}

bool GlmMoeLayer::mma_takes_grid() const {
  // The fp4 tile kernel reads NVFP4 and (2026-09-14) MXFP4 tables; a
  // per-projection mix takes the grid its fp8 matrices take.
  if (w_.nvfp4() || w_.exl3()) return true;
  if (w_.experts_packed)
    return cfg_.hidden % kPackedGroup == 0 && w_.experts_packed[0].rows % kPackedGroup == 0;
  const int H = cfg_.hidden;
  const int I_r = routed_inter_of(w_, cfg_.n_experts);
  for (int i = 0; i < 3; ++i) {
    if (w_.fp4_of(i)) continue;
    const int br = w_.experts[static_cast<size_t>(i)].scale_block_rows;
    const int bc = w_.experts[static_cast<size_t>(i)].scale_block_cols;
    if (br == 128 && bc == 128) continue;
    if (!((H % 32) == 0 && (I_r % 32) == 0 && br >= 32 && bc >= 32)) return false;
  }
  return true;
}

void GlmMoeLayer::enqueue_prefill_f32(const uint16_t* hidden, float* out, int tokens,
                                      MoeTraceStaging* trace, cudaStream_t stream,
                                      MoeExpertKernel kernel, int decode_prefix) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens) ||
      decode_prefix > decode_slots_)
    throw std::invalid_argument("GlmMoeLayer: mixed decoder prefix exceeds row capacity");
  if (decode_prefix == tokens && decode_prefix) {
    if (tokens > max_tokens_) throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
    enqueue_decode_f32(hidden, out, decode_prefix, nullptr, stream);
    copy_route_trace(trace, decode_prefix, stream);
    return;
  }
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("GlmMoeLayer: tokens exceed max_tokens");
  if (!hidden || !out)
    throw std::invalid_argument("GlmMoeLayer: null pointer");
  const int E = cfg_.n_experts, K = cfg_.top_k, readers = tokens - decode_prefix;
  check_expert_geometry();
  const size_t tk = static_cast<size_t>(readers) * K;
  const size_t offset = static_cast<size_t>(decode_prefix) * cfg_.hidden;
  const auto* reader_hidden = hidden + offset;
  {
    step_timing::Scope tick(step_timing::kMoe);
    route(reader_hidden, readers, stream, nullptr, decode_prefix);
    copy_route_trace(trace, readers, stream, decode_prefix);
    if (decode_prefix) hidden_codes_ready_ = false;
    if (w_.exl3_extents && expert::direct_exl3_prefill()) {
      direct_exl3_prefill_chain(reader_hidden, readers, 0, decode_prefix, false, kernel, stream);
    } else {
      if (w_.exl3_stage_offsets) stage_exl3_demands(d_ids_, tk, false, stream, decode_prefix);
      launch_moe_segment(d_ids_, readers, K, E, d_rows_, d_slot_row_, d_segs_, stream);
      upload_expert_views(d_views_prefill_, /*with_shared=*/false, stream);
      // The routed chain alone (no shared segment), returned unrounded.
      const int tile_cap = tile_list_for(kernel, E, static_cast<int>(tk), stream);
      native_hidden_ready_ = false;
      grouped_expert_chain(kernel, reader_hidden, d_segs_, E,
                           tile_cap ? readers : routed_seg_max_rows(d_segs_, E, readers, stream),
                           /*shared_seg=*/nullptr, readers, tk, stream, tile_cap ? d_tiles_ : nullptr,
                           d_tile_count_, tile_cap);
    }
    accumulate_grouped(nullptr, out + offset, /*shared_row0=*/-1, readers, stream);
  }
  if (decode_prefix) {
    enqueue_decode_f32(hidden, out, decode_prefix, nullptr, stream);
    copy_route_trace(trace, decode_prefix, stream);
  }
}

void GlmMoeLayer::ensure_w4a4(size_t rows, int k) {
  if (rows <= q_rows_cap_ && static_cast<size_t>(k) <= q_k_cap_) return;
  const size_t r = std::max(rows, q_rows_cap_), kk = std::max(static_cast<size_t>(k), q_k_cap_);
  cudaFree(d_q_codes_);
  cudaFree(d_q_scales_);
  cudaFree(d_q_gs_);
  DGPP_CUDA_OK(cudaMalloc(&d_q_codes_, r * kk / 2));
  DGPP_CUDA_OK(cudaMalloc(&d_q_scales_, r * nvfp4_act_scale_stride(static_cast<int>(kk))));
  DGPP_CUDA_OK(cudaMalloc(&d_q_gs_, r * sizeof(float)));
  q_rows_cap_ = r;
  q_k_cap_ = kk;
}

// The routed NVFP4 experts' prefill GEMMs on the native block-scaled FP4
// tensor cores (src/kernels/moe_w4a4.cu), activations quantized to NVFP4 per
// row. This changes activations and the prefill state consumed by decode;
// it requires explicit opt-in while issue #68's paired quality gate remains
// outstanding. DGPP_MOE_W4A4=1 takes it for
// chains of at least DGPP_MOE_W4A4_MIN_ROWS routed rows (default 256), eager
// only, with the checkpoint's static input_scale where the loader provides
// one and a dynamic per-row scale otherwise. Unset or anything else: W4A16
// everywhere. A calibrated scale never turns the path on by itself.
static bool moe_w4a4_opt_in() {
  static const bool v = [] {
    const char* e = std::getenv("DGPP_MOE_W4A4");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}
// DGPP_MOE_W4A4_DYNAMIC=1: a per-row dynamic activation global instead of
// the checkpoint's static input_scale (the default, SGLang's form).
static bool moe_w4a4_static() {
  static const bool v = std::getenv("DGPP_MOE_W4A4_DYNAMIC") == nullptr;
  return v;
}
static size_t moe_w4a4_min_rows() {
  static const size_t v = [] {
    const char* e = std::getenv("DGPP_MOE_W4A4_MIN_ROWS");
    return e != nullptr ? static_cast<size_t>(std::atoll(e)) : size_t{256};
  }();
  return v;
}

static bool moe_w4a4_eligible(int hidden, int inter, size_t rows) {
  return moe_w4a4_opt_in() && rows >= moe_w4a4_min_rows() && hidden > 0 && inter > 0 &&
         hidden % 64 == 0 && inter % 64 == 0 && hidden <= 16384 && inter <= 16384;
}

size_t GlmMoeLayer::w4a4_scratch_bytes(const GlmMoeConfig& cfg, int max_tokens,
                                       bool /*calibrated*/) {
  const size_t rows =
      static_cast<size_t>(std::max(max_tokens, 0)) * (cfg.top_k + cfg.n_shared_experts);
  if (!moe_w4a4_eligible(cfg.hidden, cfg.inter, rows)) return 0;
  const int k = std::max(cfg.hidden, cfg.inter);
  return rows * (static_cast<size_t>(k) / 2 + nvfp4_act_scale_stride(k) + sizeof(float));
}

void GlmMoeLayer::grouped_expert_chain(MoeExpertKernel kernel, const uint16_t* hidden,
                                       const MoeSegment* segs, int n_segs, int max_rows,
                                       const MoeSegment* shared_seg, int tokens, size_t rows_total,
                                       cudaStream_t stream, const MoeTile* tiles,
                                       const int32_t* tile_count, int tile_cap, bool execute_shared,
                                       int activation_row, int activation_rows, bool all_prepared, bool input_gathered,
                                       const MoeExpertView* view_override, const uint64_t* packet_bindings) {
  const MoeExpertView* views = view_override ? view_override : d_views_prefill_;
  const int H = static_cast<int>(cfg_.hidden);
  const bool fp4 = w_.nvfp4();
  const bool packq = w_.packq();
  const bool exl3 = w_.exl3();
  const bool shared_fp4 = w_.shared_nvfp4();
  const int I_r = routed_inter_of(w_, cfg_.n_experts);
  // shared_seg == nullptr: the chain has no shared expert (n_shared_experts 0).
  const int I_s = shared_seg ? static_cast<int>(shared_fp4 ? w_.shared_fp4[0].rows
                                                : packq   ? w_.shared_packed[0].rows
                                                : exl3    ? w_.shared_exl3[0].rows
                                                          : w_.shared[0].rows)
                             : 0;
  const int routed_bits = packq ? w_.experts_packed[0].bits : exl3 ? w_.experts_exl3[0].bits : 0;
  const int shared_bits = (packq && shared_seg) ? w_.shared_packed[0].bits
                          : (exl3 && shared_seg) ? w_.shared_exl3[0].bits
                                                 : 0;
  const int routed_sf = packq ? w_.experts_packed[0].scale_fmt : 0;  // the shared triple: format 0
  // The NF4I8 checkpoint's H32 rotation, once per row (kernels/hadamard32.cu):
  // the tensor-core chain's routed gate / up read the token rows rotated
  // into the gather buffer (unused by that chain otherwise; the row map is
  // the same) while the shared segment reads the plain rows; the GEMV
  // chain's gathered routed rows [0, tokens * top_k) are rotated in place
  // after the gather (the shared segment's rows sit past them); the
  // routed rows of the SwiGLU output are rotated in place before the down
  // projection on both chains.
  const bool rotate = packq && w_.routed_hadamard32();
  const bool a8 = packq && w_.routed_activation_int8();
  const bool rotate_mma = rotate && !a8 && kernel == MoeExpertKernel::kMma;
  const uint16_t* routed_hidden = hidden;
  if (rotate_mma) {
    launch_hadamard32_rows(hidden, static_cast<size_t>(H), d_gather_, static_cast<size_t>(H), tokens, H,
                           stream);
    routed_hidden = d_gather_;
  }
  if (a8 && kernel == MoeExpertKernel::kMma && !hidden_codes_ready_)
    // The Mixed346 tile kernel reads the token rows' int8 codes through
    // the row map (and the plain rows for an existing expert's tiles) —
    // quantized here unless the caller's fused norm already did.
    launch_hadamard32_quant_int8_rows(hidden, static_cast<size_t>(H), d_hidden_q_, static_cast<size_t>(H),
                                      d_hidden_qs_, static_cast<size_t>(H / 128), tokens, H, 0, stream);
  hidden_codes_ready_ = false;
  const int fp4_group = fp4_group_of(w_);
  static const bool compact_fp4 = [] {
    const char* v = std::getenv("DGPP_MOE_FP4_COMPACT_TILES");
    return v && v[0] == '1';
  }();
  const MoeTile* fp4_tiles = nullptr;
  int fp4_tile_cap = 0;
  if (compact_fp4 && fp4 && kernel == MoeExpertKernel::kMma && max_rows > 16 && n_segs > 0) {
    // The list covers routed segments only; rows_total also includes shared rows.
    const int rows = activation_rows >= 0 ? activation_rows : tokens * cfg_.top_k;
    fp4_tile_cap = moe_tile_list_capacity(n_segs, rows, 64);
    if (fp4_tile_cap > tiles_cap_)
      throw std::logic_error("FP4 tile list exceeds reserved capacity");
    launch_moe_tile_list(segs, n_segs, 64, d_tiles_, d_tile_count_, stream);
    fp4_tiles = d_tiles_;
  }
  const size_t I_max = static_cast<size_t>(std::max(I_r, I_s));
  const int native_mode = native_mx_prefill_mode();
  const bool native_mx = native_mode && fp4 && fp4_group == 32 &&
      kernel == MoeExpertKernel::kMma && tokens > 16 && n_segs > 0 &&
      H % 64 == 0 && I_r % 64 == 0;
  const size_t gate_bytes = size_t(tokens) * H;
  const size_t down_rows = size_t(tokens) * cfg_.top_k;
  const size_t down_bytes = down_rows * I_r;
  const size_t gate_region = (gate_bytes + gate_bytes / 32 + 15) & ~size_t(15);
  const bool native_scratch = d_gather_ && gate_region + down_bytes + down_bytes / 32 <=
      size_t(max_tokens_) * (cfg_.top_k + 1) * H * 2;
  auto* native_gate = reinterpret_cast<uint8_t*>(d_gather_);
  auto* native_gate_scales = native_scratch ? native_gate + gate_bytes : nullptr;
  auto* native_down = native_scratch ? native_gate + gate_region : nullptr;
  auto* native_down_scales = native_scratch ? native_down + down_bytes : nullptr;
  const bool native_gate_on = native_mx && native_scratch && native_mode != 3;
  const bool native_down_on = native_mx && native_scratch && native_mode != 2;
  const int mx_activation_mode = mx_fused_activation_mode();
  const int fuse_mx_blocks = mx_activation_mode == 1 ? 96 : 384;
  const bool fused_mx = mx_activation_mode >= 1 && mx_activation_mode <= 3 && native_down_on &&
                        w_.fp4_of(2) && !packq;
  const bool mx_gate_up = mx_activation_mode == 3 && all_prepared && fused_mx && native_gate_on &&
                          w_.fp4_of(0) && w_.fp4_of(1);
  if (packet_bindings && !mx_gate_up) throw std::logic_error("direct packet prefill requires both native projections");
  if (native_gate_on && !native_hidden_ready_) {
    for (int first = 0; first < tokens; first += 65535) {
      const int count = std::min(65535, tokens - first);
      launch_mxfp8_quantize_rows(hidden + size_t(first)*H, H, count, H,
          native_gate + size_t(first)*H, native_gate_scales + size_t(first)*(H/32), stream);
    }
    native_hidden_ready_ = true;
  }
  if (native_down_on && !fp4_tiles && !mx_gate_up)
    launch_moe_tile_list(segs, n_segs, 64, d_tiles_, d_tile_count_, stream);

  const bool w4a4 = fp4 && !packq && !w_.weight_only_fp4 && fp4_group == kFp4Group &&
                    kernel == MoeExpertKernel::kMma && moe_w4a4_eligible(H, I_r, rows_total);
  // The W4A4 chain's down rows in bf16 (half the write and the ordered
  // accumulation's read; SGLang's CUTLASS MoE keeps a bf16 intermediate too)
  // unless DGPP_MOE_W4A4_F32_DOWN=1; only without a shared segment, whose
  // rows would share the buffer in fp32.
  static const bool f32_down = std::getenv("DGPP_MOE_W4A4_F32_DOWN") != nullptr;
  // OPT-IN, NOT BITWISE (2026-09-30, engine.prefill_bf16_partials): the
  // packed chain's down projection written in bf16 and accumulated from
  // bf16 partials (the reference stack's form: half the 419 MB a
  // 4,096-token chunk writes and reads back); the fp32 partials' ordered
  // chain is the default and the served transcripts' contract.
  const bool packq_mma_bf16_down = packq && kernel == MoeExpertKernel::kMma && g_prefill_bf16_partials;
  // OPT-IN, NOT BITWISE (engine.prefill_fold_scales): the wide kernel's
  // folded-scale form (variant 3) for every packed tensor-core launch of
  // this chain; -1 is the default variant (engine.expert_gemm).
  const int packq_variant = g_prefill_fold_scales && routed_bits == 4 && !a8 ? 3 : -1;
  down_bf16_ = (w4a4 || packq_mma_bf16_down) && shared_seg == nullptr && !f32_down;
  if (w4a4) {
    static const bool logged = [&] {
      DGPP_LOG_INFO(
          "moe: W4A4 NVFP4 prefill experts on ({} activation scale; opted in by "
          "DGPP_MOE_W4A4=1; paired quality validation pending in issue #68)",
          moe_w4a4_static() && w_.act_scales_dev != nullptr ? "the checkpoint's static"
                                                            : "a dynamic per-row");
      return true;
    }();
    (void)logged;
    ensure_w4a4(std::max(static_cast<size_t>(tokens), rows_total), std::max(H, I_r));
    launch_quantize_rows_nvfp4(hidden, static_cast<size_t>(H), tokens, H, d_q_codes_, d_q_scales_, d_q_gs_,
                               stream, 0.f, moe_w4a4_static() ? w_.act_scales_dev : nullptr);
  }
  // The shared segment is every token: split across blocks along z (the
  // GEMV core in 16-row pieces, the tensor-core kernel in whole m-tiles).
  const bool mma = kernel == MoeExpertKernel::kMma;
  // The tensor-core kernels read 128 x 128 block scales; a re-blocked TP
  // slice (a sub-128 grid on the sliced axis) takes the GEMV core.
  // A re-blocked grid (a TP slice at gcd(128, I/W), plan D2) runs on the
  // ldmatrix fp8 tile kernel, which reads per-row scales and one scale
  // column per 32-deep stage — every k a multiple of 32; the
  // older tile kernel (other widths) knows the 128 grid only.
  if (mma && !mma_takes_grid())
    throw std::invalid_argument(
        "GlmMoeLayer: the tensor-core expert kernel needs the 128x128 scale grid, or a "
        "32/64 grid with hidden and the slice both multiples of 32; use "
        "MoeExpertKernel::kGemv");
  const int shared_split = mma ? 128 : 16;
  // The GEMV core reads a gathered copy of the rows; the tensor-core kernel
  // reads the hidden rows through the row map directly (2026-09-05: the
  // gather was 1.26 ms per layer at 2048 tokens).
  const bool indexed_rotation = exl3 && exl3_indexed_rotation();
  if ((!mma || exl3) && !indexed_rotation && !input_gathered) {
    launch_moe_gather_rows(hidden, d_rows_, d_gather_, static_cast<int>(rows_total),
                           H, stream);
    if (a8 && rows_total > static_cast<size_t>(tokens))
      // The Mixed346 layer: the routed rows' int8 codes and scales beside
      // the plain gathered rows (an existing expert's and the shared
      // segment's input), kernels/hadamard32.cu.
      launch_hadamard32_quant_int8_rows(d_gather_, static_cast<size_t>(H), d_hidden_q_, static_cast<size_t>(H),
                                        d_hidden_qs_, static_cast<size_t>(H / 128),
                                        static_cast<int>(rows_total - tokens), H, 0, stream);
    else if (rotate && rows_total > static_cast<size_t>(tokens))
      launch_hadamard32_rows(d_gather_, static_cast<size_t>(H), d_gather_, static_cast<size_t>(H),
                             static_cast<int>(rows_total - tokens), H, stream);
  }
  // `routed` selects the routed experts' kernel family: the fp4 kernels
  // (tensor-core or GEMV) for NVFP4 tables, the fp8 ones otherwise; the
  // shared segment (FP8 under both formats) always takes the fp8 kernels.
  // The fp4 tile kernel is the ldmatrix kernel on both shapes (2026-09-08
  // evening, moe_tile_bench: gate 2.37 vs the reference tile's 3.70 ms per
  // launch at 2,048 tokens, 5.0 vs 9.9 at 8,192; down 3.21 vs the two-stage
  // kernel's 3.84, 7.89 vs 9.58) — launch_moe_grouped_mma_fp4_{bf16,f32}.
  // `routed` selects the segment class; an NVFP4 shared expert (GLM-4.7,
  // view-table entry E) takes the fp4 kernels like the routed segments.
  // The EXL3 chain (kernels/exl3_gemv.hpp): the gathered rows rotated by
  // each segment's expert's gate / up suh into the layer's copies, the
  // grouped GEMM per segment at the launch's width; the SwiGLU rows
  // likewise by the down suh before the down projection.
  Exl3GroupedTiles exl3_tiles;
  static const bool compact_exl3 = [] {
    const char* value = std::getenv("DGPP_EXL3_COMPACT_PREFILL_TILES");
    return value && std::string_view(value) == "1";
  }();
  if (exl3 && compact_exl3 && max_rows > kExl3GroupedRows && n_segs > 1) {
    const int rows = activation_rows >= 0 ? activation_rows : tokens * cfg_.top_k;
    const int capacity = moe_tile_list_capacity(n_segs, rows, kExl3GroupedRows);
    const int groups = (max_rows + kExl3GroupedRows - 1) / kExl3GroupedRows;
    if (capacity <= tiles_cap_ && capacity <= 65535 && int64_t(n_segs) * groups >= 2LL * capacity) {
      launch_moe_tile_list(segs, n_segs, kExl3GroupedRows, d_tiles_, d_tile_count_, stream);
      exl3_tiles = {d_tiles_, d_tile_count_, capacity};
    }
  }
  static const bool fuse_exl3_activation = [] {
    const char* value = std::getenv("DGPP_EXL3_FUSED_PREFILL_ACTIVATION");
    return value && std::string_view(value) == "1" && !std::getenv("DGPP_MOE_CHAIN_DUMP");
  }();
  static const bool compact_exl3_activation = [] {
    const char* value = std::getenv("DGPP_EXL3_COMPACT_PREFILL_ACTIVATION");
    return value && std::string_view(value) == "1";
  }();
  const auto swiglu_tiles = compact_exl3_activation ? exl3_tiles : Exl3GroupedTiles{};
  const bool fused_exl3 = fuse_exl3_activation && exl3_tiles.tiles && activation_rows >= 0;
  if (exl3) {
    const uint16_t* source = indexed_rotation ? hidden : d_gather_;
    const int32_t* input_rows = indexed_rotation ? d_rows_ : nullptr;
    launch_exl3_moe_rotate_segments(source, static_cast<size_t>(H), segs, n_segs, max_rows, views, 0, H,
                                    d_xh_g_, d_xh_u_, static_cast<size_t>(H), stream, input_rows, exl3_tiles);
    if (shared_seg && execute_shared)
      launch_exl3_moe_rotate_segments(source, static_cast<size_t>(H), shared_seg, 1, tokens, views, 0, H,
                                      d_xh_g_, d_xh_u_, static_cast<size_t>(H), stream, input_rows);
  }
  auto gemm_bf16 = [&](const MoeSegment* sg, int ns, int mr, int split, int which,
                       uint16_t* out, int n, bool routed_arg) {
    // The launch's format: a routed projection's own (the per-projection
    // mask), the shared segment's the NVFP4 shared expert's.
    const bool fp4_w = routed_arg ? w_.fp4_of(which) : shared_fp4;
    if (exl3)
      launch_exl3_moe_grouped_bf16(which == 0 ? d_xh_g_ : d_xh_u_, static_cast<size_t>(H), sg, ns, mr,
                                   views, which, routed_arg ? routed_bits : shared_bits, out, I_max, n, H,
                                   stream, routed_arg ? exl3_tiles : Exl3GroupedTiles{});
    else if (packq && mma && a8 && routed_arg)
      launch_moe_grouped_mma_packq_bf16(hidden, H, sg, ns, mr, views, which, out, I_max, n, H, 0, stream,
                                        d_rows_, kPackedScaleBf16G128Mixed346, packq_variant, tiles, tile_count,
                                        tile_cap, nullptr, -1, d_hidden_q_, static_cast<size_t>(H), d_hidden_qs_,
                                        static_cast<size_t>(H / 128));
    else if (packq && mma)
      launch_moe_grouped_mma_packq_bf16(routed_arg ? routed_hidden : hidden, H, sg, ns, mr, views,
                                        which, out, I_max, n, H, routed_arg ? routed_bits : shared_bits,
                                        stream, d_rows_, routed_arg ? routed_sf : 0, packq_variant,
                                        routed_arg ? tiles : nullptr, tile_count, tile_cap);
    else if (a8 && routed_arg)
      launch_moe_grouped_gemv_m346_bf16(d_gather_, H, d_hidden_q_, static_cast<size_t>(H), d_hidden_qs_,
                                        static_cast<size_t>(H / 128), sg, ns, mr, split, views, which,
                                        out, I_max, n, H, stream);
    else if (packq)
      launch_moe_grouped_gemv_packq_bf16(d_gather_, H, sg, ns, mr, split, views,
                                         which, out, I_max, n, H,
                                         routed_arg ? routed_bits : shared_bits, stream,
                                         routed_arg ? routed_sf : 0);
    else if (w4a4 && routed_arg)
      launch_moe_grouped_w4a4_bf16(d_q_codes_, d_q_scales_, d_q_gs_, d_rows_, sg, ns, mr, views, which, out,
                                   I_max, n, H, stream);
    else if (native_gate_on && routed_arg && fp4_w)
      launch_moe_mxfp4_native_bf16(native_gate, native_gate_scales, sg, ns, mr,
          views, which, out, I_max, n, H, stream, d_rows_);
    else if (mma && fp4_w)
      launch_moe_grouped_mma_fp4_bf16(hidden, H, sg, ns, mr, split, views, which, out,
                                      I_max, n, H, stream, d_rows_, fp4_group, mr <= 16 ? 16 : 64,
                                      routed_arg ? fp4_tiles : nullptr, d_tile_count_,
                                      fp4_tile_cap);
    else if (mma)
      launch_moe_grouped_mma_bf16(hidden, H, sg, ns, mr, split, views,
                                  which, out, I_max, n, H, stream, d_rows_);
    else if (fp4_w)
      launch_moe_grouped_gemv_fp4_bf16(d_gather_, H, sg, ns, mr, split, views,
                                       which, out, I_max, n, H, stream, fp4_group);
    else
      launch_moe_grouped_gemv_bf16(d_gather_, H, sg, ns, mr, split, views,
                                   which, out, I_max, n, H, stream);
  };
  auto gemm_f32 = [&](const MoeSegment* sg, int ns, int mr, int split, int k,
                      bool routed_arg) {
    const bool fp4_w = routed_arg ? w_.fp4_of(2) : shared_fp4;
    if (exl3) {
      const auto routed_tiles = routed_arg ? exl3_tiles : Exl3GroupedTiles{};
      if (routed_arg && fused_exl3)
        launch_exl3_moe_swiglu_rotate(d_gate_, d_up_, I_max, sg, views, k, d_xh_d_,
                                       cfg_.swiglu_limit, stream, routed_tiles);
      else
        launch_exl3_moe_rotate_segments(d_act_, I_max, sg, ns, mr, views, 2, k, d_xh_d_, nullptr, I_max,
                                        stream, nullptr, routed_tiles);
      launch_exl3_moe_grouped_f32(d_xh_d_, I_max, sg, ns, mr, views, 2,
                                  routed_arg ? routed_bits : shared_bits, d_down_, H, H, k, stream, routed_tiles);
    } else if (packq && mma && a8 && routed_arg && down_bf16_)
      launch_moe_grouped_mma_packq_bf16(d_act_, I_max, sg, ns, mr, views, 2,
                                        reinterpret_cast<uint16_t*>(d_down_), H, H, k, 0, stream, nullptr,
                                        kPackedScaleBf16G128Mixed346, packq_variant, tiles, tile_count, tile_cap,
                                        nullptr, -1, d_act_q_, I_max, d_act_qs_, I_max / 128);
    else if (packq && mma && a8 && routed_arg)
      launch_moe_grouped_mma_packq_f32(d_act_, I_max, sg, ns, mr, views, 2, d_down_, H, H, k, 0, stream,
                                       nullptr, kPackedScaleBf16G128Mixed346, packq_variant, tiles, tile_count,
                                       tile_cap, d_act_q_, I_max, d_act_qs_, I_max / 128);
    else if (packq && mma && down_bf16_)
      launch_moe_grouped_mma_packq_bf16(d_act_, I_max, sg, ns, mr, views, 2,
                                        reinterpret_cast<uint16_t*>(d_down_), H, H, k,
                                        routed_arg ? routed_bits : shared_bits, stream, nullptr,
                                        routed_arg ? routed_sf : 0, packq_variant, routed_arg ? tiles : nullptr,
                                        tile_count, tile_cap);
    else if (packq && mma)
      launch_moe_grouped_mma_packq_f32(d_act_, I_max, sg, ns, mr, views, 2, d_down_, H,
                                       H, k, routed_arg ? routed_bits : shared_bits, stream,
                                       nullptr, routed_arg ? routed_sf : 0, packq_variant,
                                       routed_arg ? tiles : nullptr, tile_count, tile_cap);
    else if (a8 && routed_arg)
      launch_moe_grouped_gemv_m346_f32(d_act_, I_max, d_act_q_, I_max, d_act_qs_, I_max / 128, sg, ns, mr, split,
                                       views, 2, d_down_, H, H, k, stream);
    else if (packq)
      launch_moe_grouped_gemv_packq_f32(d_act_, I_max, sg, ns, mr, split, views,
                                        2, d_down_, H, H, k,
                                        routed_arg ? routed_bits : shared_bits, stream,
                                        routed_arg ? routed_sf : 0);
    else if (w4a4 && routed_arg && down_bf16_)
      launch_moe_grouped_w4a4_bf16(d_q_codes_, d_q_scales_, d_q_gs_, nullptr, sg, ns, mr, views, 2,
                                   reinterpret_cast<uint16_t*>(d_down_), H, H, k, stream);
    else if (w4a4 && routed_arg)
      launch_moe_grouped_w4a4_f32(d_q_codes_, d_q_scales_, d_q_gs_, nullptr, sg, ns, mr, views, 2, d_down_, H, H,
                                  k, stream);
    else if (native_down_on && routed_arg && fp4_w) {
      if (!mx_gate_up && fused_mx)
        launch_moe_mxfp8_swiglu_tiles(d_gate_, d_up_, cfg_.swiglu_limit, I_max, k, native_down,
                                     native_down_scales, sg, d_tiles_, d_tile_count_, stream, fuse_mx_blocks);
      else if (!mx_gate_up)
        launch_moe_mxfp8_quantize_tiles(d_act_, I_max, k, native_down, native_down_scales,
                                        sg, d_tiles_, d_tile_count_, stream);
      int compact_capacity = 0;
      // The compact list pays for its producer on highly skewed native waves.
      // Use the host's known row counts without a device-to-host round trip.
      if (mx_gate_up && activation_rows > 0) {
        const int capacity = moe_tile_list_capacity(ns, activation_rows, 128);
        if (capacity <= tiles_cap_ && int64_t(ns) * ((mr + 127) / 128) >= 8LL * capacity)
          compact_capacity = capacity;
      }
      if (packet_bindings)
        launch_moe_mxfp4_direct_down(native_down, native_down_scales, sg, ns, mr, packet_bindings + cfg_.n_experts*3,
            d_down_, H, H, k, stream, nullptr, d_tiles_, d_tile_count_, compact_capacity);
      else launch_moe_mxfp4_native_f32(native_down, native_down_scales, sg, ns, mr,
          views, 2, d_down_, H, H, k, stream, nullptr, d_tiles_, d_tile_count_, compact_capacity);
    } else if (mma && fp4_w)
      launch_moe_grouped_mma_fp4_f32(d_act_, I_max, sg, ns, mr, split, views, 2, d_down_,
                                     H, H, k, stream, nullptr, fp4_group, mr <= 16 ? 16 : 64,
                                     routed_arg ? fp4_tiles : nullptr, d_tile_count_, fp4_tile_cap);
    else if (mma)
      launch_moe_grouped_mma_f32(d_act_, I_max, sg, ns, mr, split, views,
                                 2, d_down_, H, H, k, stream);
    else if (fp4_w)
      launch_moe_grouped_gemv_fp4_f32(d_act_, I_max, sg, ns, mr, split, views,
                                      2, d_down_, H, H, k, stream, fp4_group);
    else
      launch_moe_grouped_gemv_f32(d_act_, I_max, sg, ns, mr, split, views,
                                  2, d_down_, H, H, k, stream);
  };
  // The packed tensor-core chain can run gate and up as one launch (each
  // token row gathered once for both): engine.expert_gemm_pair. Off by
  // default (2026-09-30, session P: level to +1 % on the fabric against
  // two launches — the activation re-gather is not what bounds the kernel).
  const bool paired = packq && mma && g_expert_gemm_pair && routed_bits == 4 && !a8;
  if (packet_bindings)
    launch_moe_mxfp4_direct_gate_up(native_gate, native_gate_scales, segs, n_segs, max_rows,
        packet_bindings, I_r, H, d_rows_, cfg_.swiglu_limit, native_down, native_down_scales, stream);
  else if (mx_gate_up)
    launch_moe_mxfp4_packed_gate_up(native_gate, native_gate_scales, segs, n_segs, max_rows,
                                    views, I_r, H, d_rows_, cfg_.swiglu_limit,
                                    native_down, native_down_scales, stream);
  else if (paired)
    launch_moe_grouped_mma_packq_bf16(routed_hidden, H, segs, n_segs, max_rows, views, 0, d_gate_,
                                      I_max, I_r, H, routed_bits, stream, d_rows_, routed_sf, packq_variant,
                                      tiles, tile_count, tile_cap, d_up_, 1);
  else
    gemm_bf16(segs, n_segs, max_rows, 0, 0, d_gate_, I_r, true);
  if (shared_seg && execute_shared) gemm_bf16(shared_seg, 1, tokens, shared_split, 0, d_gate_, I_s, false);
  if (!paired && !mx_gate_up) gemm_bf16(segs, n_segs, max_rows, 0, 1, d_up_, I_r, true);
  if (shared_seg && execute_shared) gemm_bf16(shared_seg, 1, tokens, shared_split, 1, d_up_, I_s, false);
  // The down projection's activations to NVFP4 (routed rows; the shared
  // expert's rows, when present, sit past them and keep the bf16 path).
  // Without a shared segment the bf16 act buffer feeds nothing but that
  // quantizer, so the activation runs inside it (bitwise the two-kernel chain;
  // DGPP_MOE_SWIGLU_QUANT=0 keeps the two launches).
  static const bool fused_act = [] {
    const char* e = std::getenv("DGPP_MOE_SWIGLU_QUANT");
    return e == nullptr || e[0] != '0';
  }();
  const bool fused_swiglu =
      w4a4 && shared_seg == nullptr && fused_act && I_max == static_cast<size_t>(I_r);
  const bool local_activation = activation_rows >= 0 && !w4a4 && !rotate && !a8;
  activation_elements_ += local_activation
      ? (static_cast<size_t>(activation_rows) + (shared_seg && execute_shared ? tokens : 0)) * I_max
      : rows_total * I_max;
  if (fused_mx) {
    if (shared_seg && execute_shared) {
      const size_t offset = static_cast<size_t>(tokens) * cfg_.top_k * I_max;
      launch_moe_swiglu_clamp(d_gate_ + offset, d_up_ + offset, d_act_ + offset,
                              static_cast<int64_t>(tokens) * I_max, cfg_.swiglu_limit, stream);
    }
  } else if (fused_swiglu) {
    launch_swiglu_quantize_rows_nvfp4(d_gate_, d_up_, I_max, static_cast<int>(rows_total), I_r, cfg_.swiglu_limit,
                                      d_q_codes_, d_q_scales_, d_q_gs_, stream,
                                      0.f, moe_w4a4_static() && w_.act_scales_dev ? w_.act_scales_dev + 1 : nullptr);
  } else {
    if (local_activation) {
      // Segment outputs retain their absolute gathered-row positions.
      // Only rows whose gate/up projections ran in this wave are consumed.
      if (!fused_exl3 && activation_row < 0) {
        launch_moe_swiglu_segments(d_gate_, d_up_, d_act_, segs, n_segs, max_rows,
            static_cast<int>(I_max), cfg_.swiglu_limit, stream,
            swiglu_tiles.tiles, swiglu_tiles.count, swiglu_tiles.capacity, kExl3GroupedRows);
      } else if (!fused_exl3) {
        const size_t offset = static_cast<size_t>(activation_row) * I_max;
        launch_moe_swiglu_clamp(d_gate_ + offset, d_up_ + offset, d_act_ + offset,
            static_cast<int64_t>(activation_rows) * I_max, cfg_.swiglu_limit, stream);
      }
      if (shared_seg && execute_shared) {
        const size_t shared_offset = static_cast<size_t>(tokens) * cfg_.top_k * I_max;
        launch_moe_swiglu_clamp(d_gate_ + shared_offset, d_up_ + shared_offset, d_act_ + shared_offset,
            static_cast<int64_t>(tokens) * I_max, cfg_.swiglu_limit, stream);
      }
    } else {
      launch_moe_swiglu_clamp(d_gate_, d_up_, d_act_,
          static_cast<int64_t>(rows_total) * I_max, cfg_.swiglu_limit, stream);
    }
    // The routed rows [0, tokens * top_k) of the SwiGLU output rotated in
    // place for the down projection; the shared rows past them stay. The
    // Mixed346 layer quantizes them into the code / scale copies instead
    // (the bf16 rows stay plain for an existing expert).
    if (a8 && rows_total > static_cast<size_t>(tokens))
      launch_hadamard32_quant_int8_rows(d_act_, I_max, d_act_q_, I_max, d_act_qs_, I_max / 128,
                                        static_cast<int>(rows_total - tokens), I_r, 0, stream);
    else if (rotate && rows_total > static_cast<size_t>(tokens))
      launch_hadamard32_rows(d_act_, I_max, d_act_, I_max, static_cast<int>(rows_total - tokens), I_r,
                             stream);
    if (w4a4)
      launch_quantize_rows_nvfp4(d_act_, I_max, static_cast<int>(rows_total), I_r, d_q_codes_, d_q_scales_, d_q_gs_,
                                 stream, 0.f, moe_w4a4_static() && w_.act_scales_dev ? w_.act_scales_dev + 1 : nullptr);
  }
  gemm_f32(segs, n_segs, max_rows, 0, I_r, true);
  if (shared_seg && execute_shared) gemm_f32(shared_seg, 1, tokens, shared_split, I_s, false);
  if (std::getenv("DGPP_MOE_CHAIN_DUMP") != nullptr) {
    native_hidden_ready_ = false;
    // Hunt instrument: per-stage checksums of the chain's buffers.
    // Materialize stages bypassed by the optimized chain before reading them.
    if (!d_gather_)
      DGPP_CUDA_OK(cudaMalloc(&d_gather_, size_t(max_tokens_) * (cfg_.top_k + 1) * H * 2));
    if (mma || indexed_rotation)
      launch_moe_gather_rows(hidden, d_rows_, d_gather_, static_cast<int>(rows_total), H, stream);
    if (fused_swiglu)
      launch_moe_swiglu_clamp(d_gate_, d_up_, d_act_, static_cast<int64_t>(rows_total) * I_max,
                              cfg_.swiglu_limit, stream);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    auto sum_bf16 = [&](const uint16_t* d, size_t n) {
      std::vector<uint16_t> h(n);
      DGPP_CUDA_OK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
      double acc = 0;
      for (uint16_t v : h) acc += std::fabs(bf16_bits_to_float(v));
      return acc;
    };
    auto sum_f32 = [&](const float* d, size_t n) {
      std::vector<float> h(n);
      DGPP_CUDA_OK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
      double acc = 0;
      for (float v : h) acc += std::fabs(v);
      return acc;
    };
    std::vector<MoeSegment> hs(static_cast<size_t>(n_segs) + (shared_seg ? 1 : 0));
    DGPP_CUDA_OK(cudaMemcpy(hs.data(), segs, n_segs * sizeof(MoeSegment),
                            cudaMemcpyDeviceToHost));
    if (shared_seg)
      DGPP_CUDA_OK(cudaMemcpy(&hs[n_segs], shared_seg, sizeof(MoeSegment),
                              cudaMemcpyDeviceToHost));
    std::string segtxt;
    for (const MoeSegment& sg : hs)
      if (sg.rows > 0)
        segtxt += " (" + std::to_string(sg.row0) + "," + std::to_string(sg.rows) + ",e" +
                  std::to_string(sg.expert) + ")";
    DGPP_LOG_INFO(
        "[chain {}] rows_total={} I_r={} I_s={} segs:{} | gather {:.6g} gate {:.6g} "
        "up {:.6g} act {:.6g} down {:.6g}",
        mma ? "mma" : "gemv", rows_total, I_r, I_s, segtxt, sum_bf16(d_gather_, rows_total * H),
        sum_bf16(d_gate_, rows_total * I_max), sum_bf16(d_up_, rows_total * I_max),
        sum_bf16(d_act_, rows_total * I_max),
        down_bf16_ ? sum_bf16(reinterpret_cast<const uint16_t*>(d_down_), rows_total * H)
                   : sum_f32(d_down_, rows_total * H));
  }
}

void GlmMoeLayer::enqueue_decode(const uint16_t* hidden, uint16_t* out,
                                 int tokens, MoeTraceStaging* trace,
                                 cudaStream_t stream, int table_slot) {
  if (!has_shared())
    throw std::logic_error(
        "GlmMoeLayer: enqueue_decode needs the shared expert in the chain "
        "(enqueue_decode_f32 runs the routed chain alone)");
  enqueue_decode_impl(hidden, out, nullptr, tokens, trace, stream, table_slot);
}

void GlmMoeLayer::enqueue_decode_f32(const uint16_t* hidden, float* out,
                                     int tokens, MoeTraceStaging* trace,
                                     cudaStream_t stream, int table_slot, bool accumulate) {
  enqueue_decode_impl(hidden, nullptr, out, tokens, trace, stream, table_slot, accumulate);
}

// A one-row decode launch with the shared expert in its slots reads the
// routed gate/up weights as streaming lines (the fp4 slot kernel's
// `streaming`, bitwise): the ffn-side prefetch window's shared expert then
// stays in L2 under the routed traffic. Rows that share experts want plain
// loads (the kernel's comment has the measurement), so one row only.
constexpr bool kSlotStreamingAtOneRow = true;

// Whether this decode launch runs the shared expert aside: the family's
// opt-in, an FP8 shared expert on launch arguments, and shapes the
// tensor-core GEMV takes (else the slots keep it).
bool GlmMoeLayer::shared_aside_takes(bool with_shared, int tokens) const {
  if (!cfg_.shared_mma_aside || !with_shared || d_sh_gate_ == nullptr) return false;
  if (w_.shared_nvfp4() || w_.packq() || w_.shared[0].payload == nullptr) return false;
  const GlmQuantMatrix& g = w_.shared[0];
  const GlmQuantMatrix& d = w_.shared[2];
  const auto pow2 = [](int b) { return b > 0 && (b & (b - 1)) == 0; };
  if (!pow2(g.scale_block_rows) || !pow2(g.scale_block_cols) || !pow2(d.scale_block_rows) || !pow2(d.scale_block_cols) ||
      g.scale_block_cols < 16 || d.scale_block_cols < 16)
    return false;
  if (g.rows != w_.shared[1].rows || g.rows > cfg_.inter || tokens > kMmaGemvMaxRows) return false;
  return (cfg_.hidden % 64) == 0 && (g.rows % 64) == 0 && (reinterpret_cast<uintptr_t>(g.payload) & 15u) == 0 &&
         (reinterpret_cast<uintptr_t>(w_.shared[1].payload) & 15u) == 0 &&
         (reinterpret_cast<uintptr_t>(d.payload) & 15u) == 0;
}

// Whether this decode launch runs the shared expert in its own launches
// (GlmMoeConfig::shared_run_lane): two rows or more, an FP8 shared expert
// on launch arguments, and shapes the fp8 core takes.
bool GlmMoeLayer::shared_lane_takes(bool with_shared, int tokens) const {
  if (!cfg_.shared_run_lane || !with_shared || sh_lane_ == nullptr || tokens < cfg_.shared_run_lane_min_rows) return false;
  if (w_.shared_nvfp4() || w_.packq() || w_.exl3() || w_.shared[0].payload == nullptr) return false;
  const auto pow2 = [](int b) { return b > 0 && (b & (b - 1)) == 0; };
  for (int m = 0; m < 3; ++m) {
    const GlmQuantMatrix& q = w_.shared[m];
    if (q.payload == nullptr || q.scales == nullptr || (reinterpret_cast<uintptr_t>(q.payload) & 15u) != 0 ||
        !pow2(q.scale_block_rows) || !pow2(q.scale_block_cols) || q.scale_block_cols < 16)
      return false;
  }
  const int I_s = static_cast<int>(w_.shared[0].rows);
  if (w_.shared[1].rows != I_s || I_s <= 0 || I_s > routed_inter_of(w_, cfg_.n_experts)) return false;
  if (w_.shared[0].scale_block_rows != w_.shared[1].scale_block_rows ||
      w_.shared[0].scale_block_cols != w_.shared[1].scale_block_cols)
    return false;
  // One staged row within the default shared memory, k a multiple of 16.
  return (cfg_.hidden % 16) == 0 && (I_s % 16) == 0 &&
         static_cast<size_t>(cfg_.hidden) * 2 <= size_t{48} * 1024;
}

void GlmMoeLayer::enqueue_decode_impl(const uint16_t* hidden, uint16_t* out_bf16,
                                      float* out_f32, int tokens,
                                      MoeTraceStaging* trace, cudaStream_t stream,
                                      int table_slot, bool accumulate,
                                      const MoeExpertView* paged_table) {
  step_timing::Scope tick(step_timing::kMoe);
  if (tokens <= 0) return;
  const bool with_shared = out_bf16 != nullptr;
  if (with_shared == (out_f32 != nullptr))
    throw std::invalid_argument("GlmMoeLayer: exactly one decode output");
  if (with_shared && !has_shared())
    throw std::logic_error("GlmMoeLayer: no shared expert for the full chain");
  if (decode_slots_ <= 0)
    throw std::runtime_error(
        "GlmMoeLayer: decode path not provisioned (construct with "
        "decode_slots > 0)");
  if (tokens > decode_slots_)
    throw std::invalid_argument(
        "GlmMoeLayer: decode rows exceed decode_slots");
  if (!hidden)
    throw std::invalid_argument("GlmMoeLayer: null pointer");
  const int H = cfg_.hidden, E = cfg_.n_experts, K = cfg_.top_k;
  if (!paged_table) check_expert_geometry();

  // 0. The shared expert aside (GlmMoeConfig::shared_mma_aside): gate and up
  //    on the two side streams, forked HERE — before the router, so both
  //    start at once — then the activation and the down GEMV behind them,
  //    their rows into the shared slots of d_slot_down_; joined before the
  //    accumulation.
  const bool shared_aside = shared_aside_takes(with_shared, tokens);
  if (shared_aside) {
    const GlmQuantMatrix& g = w_.shared[0];
    const GlmQuantMatrix& u = w_.shared[1];
    const GlmQuantMatrix& d = w_.shared[2];
    const int I_sh = static_cast<int>(g.rows);
    const auto log2_of = [](int b) {
      int sft = 0;
      while ((1 << sft) < b) ++sft;
      return sft;
    };
    DGPP_CUDA_OK(cudaEventRecord(sh_fork_, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_side_[0], sh_fork_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_side_[1], sh_fork_));
    launch_mma_gemv_fp8_bf16(hidden, static_cast<size_t>(H), g.payload, g.scales, d_sh_gate_, tokens, I_sh, H,
                             static_cast<size_t>(I_sh), log2_of(g.scale_block_rows), log2_of(g.scale_block_cols),
                             sh_side_[0]);
    launch_mma_gemv_fp8_bf16(hidden, static_cast<size_t>(H), u.payload, u.scales, d_sh_up_, tokens, I_sh, H,
                             static_cast<size_t>(I_sh), log2_of(u.scale_block_rows), log2_of(u.scale_block_cols),
                             sh_side_[1]);
    DGPP_CUDA_OK(cudaEventRecord(sh_up_done_, sh_side_[1]));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_side_[0], sh_up_done_));
    // The activation inside the down GEMV's staging: no launch between the
    // two that would become ready behind the gate/up slot kernel's queue.
    launch_mma_gemv_fp8_swiglu_f32(d_sh_gate_, d_sh_up_, cfg_.swiglu_limit, static_cast<size_t>(I_sh), d.payload,
                                   d.scales, d_slot_down_ + static_cast<size_t>(K) * H, tokens, H, I_sh,
                                   static_cast<size_t>(K + 1) * H, log2_of(d.scale_block_rows),
                                   log2_of(d.scale_block_cols), sh_side_[0]);
    DGPP_CUDA_OK(cudaEventRecord(sh_join_, sh_side_[0]));
  }

  // 0b. The shared expert's lane (GlmMoeConfig::shared_run_lane): forked
  //     here, at the layer's input, and launched behind the router's own
  //     launches so the router's blocks are placed first; its rows go into
  //     the shared slots of d_slot_act_ and d_slot_down_.
  const bool shared_lane = !shared_aside && shared_lane_takes(with_shared, tokens);
  const bool grouped_fp4 = fp4_grouped_decode_enabled() && shared_lane && w_.nvfp4() &&
                           !moe_w4a4_opt_in() && tokens > 1 && tokens <= 16;
  if (shared_lane) DGPP_CUDA_OK(cudaEventRecord(sh_lane_fork_, stream));

  // 1. Router, dots and selection in one launch — ids ASCENDING per row,
  //    on device.
  if (!paged_table) route(hidden, tokens, stream, d_router_counters_);
  if (shared_lane) {
    const GlmQuantMatrix& g = w_.shared[0];
    const GlmQuantMatrix& u = w_.shared[1];
    const GlmQuantMatrix& d = w_.shared[2];
    const int I_sh = static_cast<int>(g.rows);
    const int I_row = routed_inter_of(w_, cfg_.n_experts);  // the slot launches' act stride
    const auto log2_of = [](int b) {
      int sft = 0;
      while ((1 << sft) < b) ++sft;
      return sft;
    };
    const int run = moe_shared_run_rows(tokens, H);
    const size_t shared_row = grouped_fp4 ? static_cast<size_t>(tokens) * K : K;
    uint16_t* sh_act = (grouped_fp4 ? d_act_ : d_slot_act_) + shared_row * I_row;
    const size_t act_step = grouped_fp4 ? I_row : static_cast<size_t>(K + 1) * I_row;
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, sh_lane_fork_));
    launch_moe_shared_run_gate_up_swiglu(hidden, static_cast<size_t>(H), g.payload, g.scales, u.payload, u.scales, sh_act,
                                         act_step, tokens, I_sh, H, cfg_.swiglu_limit, run, sh_lane_blocks_, sh_lane_,
                                         log2_of(g.scale_block_rows), log2_of(g.scale_block_cols));
    launch_moe_shared_run_down(sh_act, act_step, d.payload, d.scales,
                               (grouped_fp4 ? d_down_ : d_slot_down_) + shared_row * H,
                               grouped_fp4 ? H : static_cast<size_t>(K + 1) * H,
                               tokens, H, I_sh, run, sh_lane_blocks_, sh_lane_,
                               log2_of(d.scale_block_rows), log2_of(d.scale_block_cols));
    DGPP_CUDA_OK(cudaEventRecord(sh_lane_join_, sh_lane_));
  }
  // 2. Route traces ride ASYNC copies into the caller's pinned staging;
  //    the caller materializes them after its next stream sync (the
  //    decode step's final sync). No round-trip on the hot path.
  copy_route_trace(trace, tokens, stream);

  if (w_.exl3_stage_offsets) stage_exl3_demands(d_ids_, static_cast<size_t>(tokens) * K, true, stream);

  // 3. The slot chain. Slot layout: tokens*(K+1); slot t*(K+1)+j is row
  //    t's routed expert j (ascending id — the router's contract) and
  //    slot ..+K is the shared expert. EAGER: the expert-view table is
  //    RE-UPLOADED EVERY CALL (see the member's comment: the streaming
  //    loader makes binding-keyed caching a wrong-weights factory; one
  //    small async upload per layer per step is the honest price).
  //    CAPTURE (table_slot >= 0): the kernels read the slot's OWN device
  //    table, prepared before the capture — no upload node at all. A
  //    slot never prepared is refused (the wrong-weights class the 4c
  //    cache bug taught, caught at capture time instead of in the
  //    transcript).
  const MoeExpertView* table = paged_table ? paged_table : d_expert_views_;
  if (paged_table) {
    // Already routed, pinned and bound by enqueue_host's native-hit path.
  } else if (table_slot >= 0) {
    if (table_slot >= graph_table_slots_ || d_expert_views_graph_ == nullptr)
      throw std::invalid_argument(
          "GlmMoeLayer: graph table slot out of range (construct with "
          "graph_table_slots)");
    if (!graph_table_ready_[static_cast<size_t>(table_slot)])
      throw std::logic_error(
          "GlmMoeLayer: graph table slot " + std::to_string(table_slot) +
          " was not prepared (call prepare_graph_table before capturing)");
    table = d_expert_views_graph_ +
            static_cast<size_t>(table_slot) * static_cast<size_t>(E + 1) * 3;
  } else {
    upload_expert_views(d_expert_views_,
                        /*with_shared=*/w_.shared_nvfp4() || w_.shared_packq() || w_.shared_exl3_set(), stream);
  }

  if (grouped_fp4) {
    // Reuse each routed expert's decoded weight tile across its token rows,
    // while the FP8 shared expert keeps its concurrent decode lane.
    if (!paged_table)
      launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream);
    struct RestoreTable {
      MoeExpertView*& target;
      MoeExpertView* saved;
      ~RestoreTable() { target = saved; }
    } restore_table{d_views_prefill_, d_views_prefill_};
    d_views_prefill_ = const_cast<MoeExpertView*>(table);
    const int segments = paged_table ? std::min(E, tokens * K) : E;
    grouped_expert_chain(MoeExpertKernel::kMma, hidden, d_segs_, segments, tokens,
                         nullptr, tokens, static_cast<size_t>(tokens) * K, stream);
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
    accumulate_grouped(out_bf16, nullptr, tokens * K, tokens, stream);
    return;
  }

  const int slots = tokens * (K + 1);
  const bool fp4 = w_.nvfp4();
  const bool mixed = w_.mixed();
  const bool packq = w_.packq();
  const int I_r = routed_inter_of(w_, cfg_.n_experts);  // routed inter slice
  // The shared inter slice; 0 = no shared slot (the routed chain alone).
  // An NVFP4 shared expert (GLM-4.7) is view-table entry E, read through
  // the fp4 core; the FP8 one rides the launch arguments.
  const bool shared_fp4 = with_shared && w_.shared_nvfp4();
  const int shared_view_base = shared_fp4 ? E * 3 : -1;
  // (Aside: the slot kernels see no shared slot — its blocks find n == 0.)
  const bool slot_shared = with_shared && !shared_aside && !shared_lane;
  const bool exl3 = w_.exl3();
  const int I_s = slot_shared ? static_cast<int>(shared_fp4 ? w_.shared_fp4[0].rows
                                                 : packq   ? w_.shared_packed[0].rows
                                                 : exl3    ? w_.shared_exl3[0].rows
                                                           : w_.shared[0].rows)
                              : 0;
  const bool sh_args = slot_shared && !shared_fp4 && !packq && !exl3;
  // The fp8 shared expert's own scale grid (the checkpoint's 128 x 128,
  // or the DeepSeek-V4.1 release's 32 x 32).
  const auto log2_of = [](int b) {
    int s = 0;
    while ((1 << s) < b) ++s;
    return s;
  };
  const int sh_rs = sh_args ? log2_of(w_.shared[0].scale_block_rows) : 7;
  const int sh_cs = sh_args ? log2_of(w_.shared[0].scale_block_cols) : 7;
  const uint8_t* sh_gate_p = sh_args ? w_.shared[0].payload : nullptr;
  const float* sh_gate_s = sh_args ? w_.shared[0].scales : nullptr;
  const uint8_t* sh_up_p = sh_args ? w_.shared[1].payload : nullptr;
  const float* sh_up_s = sh_args ? w_.shared[1].scales : nullptr;
  const uint8_t* sh_down_p = sh_args ? w_.shared[2].payload : nullptr;
  const float* sh_down_s = sh_args ? w_.shared[2].scales : nullptr;
  if (dspark_expert_mma_ && !paged_table && fp4 && shared_lane && H == 5120 &&
      I_r == 1152 && K == 3 && tokens == 5 && fp4_group_of(w_) == kMxfp4Group) {
    launch_dspark_mx_experts(hidden, d_ids_, table, d_slot_runs_, d_slot_act_, d_slot_down_,
                             cfg_.swiglu_limit, stream);
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
    launch_moe_slot_accum(out_bf16, d_slot_down_, d_weights_, tokens, H, K, stream);
    return;
  }
  // Multi-token batches (a speculative verify) run their slots in
  // expert order so an expert two rows share is read from DRAM once (see
  // launch_moe_slot_order); one token has nothing to share. The EXL3
  // chain takes the order's equal-expert runs too: its run leader
  // computes the run's rows as one tile (kernels/exl3_gemv.hpp).
  const int32_t* order = nullptr;
  const int32_t* runs = nullptr;
  // ... and the shared expert's slots run beside the first routed ones
  // (one token included: its shared slot would be the launch's tail too),
  // except in the EXL3 chain, whose run form wants them adjacent.
  const bool shared_early = cfg_.shared_slots_early && slot_shared && !exl3;
  if (tokens > 1 || shared_early) {
    launch_moe_slot_order(d_ids_, d_slot_order_, slots, K, E, stream, shared_early,
                          exl3 ? d_slot_runs_ : nullptr);
    order = d_slot_order_;
    if (exl3) runs = d_slot_runs_;
  }
  // Without the shared expert in the slots the order's first tokens * K
  // positions are the routed slots (the expert order sorts the shared ones
  // last; one row's identity order has them first too): the fp4 launches'
  // grids cover those alone.
  const int live_slots = slot_shared ? slots : tokens * K;
  // Gate + up + swiglu in one launch (bit-identical to the three-launch
  // chain — see the launcher). Per-slot bounds are consumed downstream
  // (the down GEMV reads only k=I_s of the shared slot).
  // The shared slot's gate/up k and down n (0: no shared slot — its blocks
  // find n == 0 and return).
  const int K_s = slot_shared ? H : 0;
  const int N_s = slot_shared ? H : 0;
  if (exl3) {
    // The EXL3 chain (kernels/exl3_gemv.hpp): the token rows rotated once
    // per slot by its expert's gate and up suh, gate + up + SwiGLU per
    // slot, the SwiGLU rows rotated by the down suh, the down projection;
    // the shared expert is view-table entry E (an EXL3 triple) at its own
    // widths. The rotation copies are the layer's (d_xh_*), sized for the
    // decode slots. (Rotating inside the slot kernels' stages instead was
    // measured 2026-10-23: 30-50 % slower kernels; the plan's §7.)
    enqueue_exl3_slots(hidden, table, order, runs, slots, std::max(I_r, I_s), I_s, stream);
  } else if (packq) {
    // The packed table: the shared expert (int8) is view-table entry E,
    // read at the routed K; no launch-argument matrices.
    const int rb = w_.experts_packed[0].bits;
    const int rsf = w_.experts_packed[0].scale_fmt;
    const int sb = slot_shared ? w_.shared_packed[0].bits : 0;
    const int sbase = slot_shared ? E * 3 : -1;
    // The NF4I8 checkpoint's H32 rotation (kernels/hadamard32.cu), once
    // per token row: the routed slots stage the rotated rows (the shared
    // slot the plain ones), and the routed slots' SwiGLU rows are rotated
    // in place before the down projection (slot t * (K + 1) + K, the
    // shared one, skipped) — not per block inside the slot kernels, whose
    // 64 blocks a slot would each repeat the row's rotation.
    const bool rot = w_.routed_hadamard32();
    if (w_.routed_activation_int8()) {
      // The Mixed346 layer (kernels/hadamard32.cu): the token rows rotated
      // and quantized once per step into the code / scale copies the
      // converted experts' slots read (the shared slot and an existing
      // expert's slots read `hidden`); the SwiGLU rows likewise before the
      // down projection, the shared slot's row (t * (K + 1) + K) skipped
      // and every bf16 row kept as written.
      if (!hidden_codes_ready_)
        launch_hadamard32_quant_int8_rows(hidden, static_cast<size_t>(H), d_hidden_q_, static_cast<size_t>(H),
                                          d_hidden_qs_, static_cast<size_t>(H / 128), tokens, H, 0, stream);
      hidden_codes_ready_ = false;
      launch_moe_slot_gate_up_swiglu_m346(hidden, H, d_hidden_q_, static_cast<size_t>(H), d_hidden_qs_,
                                          static_cast<size_t>(H / 128), d_ids_, order, table, I_r, H, I_s,
                                          d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream, sbase);
      launch_hadamard32_quant_int8_rows(d_slot_act_, static_cast<size_t>(I_r), d_act_q_, static_cast<size_t>(I_r),
                                        d_act_qs_, static_cast<size_t>(I_r / 128), slots, I_r, K + 1, stream);
      launch_moe_slot_down_m346(d_slot_act_, I_r, d_act_q_, static_cast<size_t>(I_r), d_act_qs_,
                                static_cast<size_t>(I_r / 128), d_ids_, order, table, H, I_r, N_s, d_slot_down_, H,
                                slots, K, stream, sbase);
    } else {
    if (rot)
      launch_hadamard32_rows(hidden, static_cast<size_t>(H), d_hidden_rot_, static_cast<size_t>(H),
                             tokens, H, stream);
    launch_moe_slot_gate_up_swiglu_packq(hidden, H, d_ids_, order, table, I_r, H, rb, I_s, sb,
                                         d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream,
                                         sbase, rsf, rot ? d_hidden_rot_ : nullptr);
    if (rot)
      launch_hadamard32_rows_skip(d_slot_act_, static_cast<size_t>(I_r), d_slot_act_,
                                  static_cast<size_t>(I_r), slots, I_r, K + 1, stream);
    launch_moe_slot_down_packq(d_slot_act_, I_r, d_ids_, order, table, H, I_r, rb, N_s, sb,
                               d_slot_down_, H, slots, K, stream, sbase, rsf);
    }
  } else if (fp4 || mixed) {
    // Each phase on its projections' format (the per-projection form,
    // docs/flint_plan.md D2): a uniform gate/up pair on its kernel, a
    // mixed pair on the mixed kernel; the down projection on its own.
    const int fp4_group = fp4_group_of(w_);
    const bool gate_fp4 = w_.fp4_of(0), up_fp4 = w_.fp4_of(1), down_fp4 = w_.fp4_of(2);
    if (gate_fp4 && up_fp4) {
      launch_moe_slot_gate_up_swiglu_fp4(
          hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
          sh_up_p, sh_up_s, d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream,
          shared_view_base, fp4_group, sh_rs, sh_cs, /*streaming=*/kSlotStreamingAtOneRow && tokens == 1 && slot_shared,
          live_slots);
    } else if (!gate_fp4 && !up_fp4) {
      launch_moe_slot_gate_up_swiglu(
          hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
          sh_up_p, sh_up_s, d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream, sh_rs,
          sh_cs);
    } else {
      launch_moe_slot_gate_up_swiglu_mixed(hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
                                           sh_up_p, sh_up_s, d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, gate_fp4,
                                           fp4_group, stream, sh_rs, sh_cs);
    }
    if (down_fp4)
      launch_moe_slot_down_fp4(d_slot_act_, I_r, d_ids_, order, table, H, I_r, N_s,
                               I_s, sh_down_p, sh_down_s, d_slot_down_, H, slots, K,
                               stream, shared_view_base, fp4_group, sh_rs, sh_cs, d_tile_counter_, live_slots);
    else
      launch_moe_slot_down(d_slot_act_, I_r, d_ids_, order, table, H, I_r, N_s,
                           I_s, sh_down_p, sh_down_s, d_slot_down_, H, slots, K,
                           stream, sh_rs, sh_cs);
  } else {
    launch_moe_slot_gate_up_swiglu(
        hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
        sh_up_p, sh_up_s, d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream, sh_rs,
        sh_cs);
    launch_moe_slot_down(d_slot_act_, I_r, d_ids_, order, table, H, I_r, N_s,
                         I_s, sh_down_p, sh_down_s, d_slot_down_, H, slots, K,
                         stream, sh_rs, sh_cs);
  }
  if (shared_aside) DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_join_));
  if (shared_lane) DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
  if (with_shared)
    launch_moe_slot_accum(out_bf16, d_slot_down_, d_weights_, tokens, H, K, stream);
  else if (accumulate)
    launch_moe_slot_accum_routed_f32(out_f32, d_slot_down_, d_weights_, tokens, H,
                                     K, stream);
  // else: the consumer folds the accumulation from decode_slot_down() /
  // decode_weights() (the Qwen shared tail, 2026-09-29).
}

}  // namespace dgpp
