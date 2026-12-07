#include "models/qwen/moe_layer.hpp"

#include <string>

#include <cstdlib>

#include "kernels/fp8_dequant.hpp"
#include "kernels/scale_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/qwen_moe.hpp"

namespace dgpp {

// Scratch and routing are shared across layers. Resident plane addresses are
// passed as kernel arguments, so capture records the active layer directly.
class QwenNativeRouted {
 public:
  QwenNativeRouted(const GlmMoeConfig& cfg, int max_tokens, int decode_slots)
      : cfg_(cfg), decode_slots_(decode_slots) {
    if (decode_slots < 0 || decode_slots > max_tokens ||
        static_cast<int64_t>(decode_slots) * cfg_.top_k > 65535 ||
        static_cast<int64_t>(max_tokens) * (cfg_.top_k + 1) > std::numeric_limits<int>::max())
      throw std::invalid_argument("Qwen native routed row capacity");
    DGPP_CUDA_OK(cudaMalloc(&storage_, layout(cfg, max_tokens, decode_slots, nullptr, nullptr)));
    layout(cfg, max_tokens, decode_slots, storage_, this);
  }

  ~QwenNativeRouted() { cudaFree(storage_); }

  static size_t bytes(const GlmMoeConfig& cfg, int tokens, int decode_slots) {
    return layout(cfg, tokens, decode_slots, nullptr, nullptr);
  }

  void prefill(const QwenMoeWeights& w, const uint16_t* hidden, float* out, int tokens,
               MoeTraceStaging* trace, cudaStream_t stream) {
    route(w, hidden, tokens, trace, stream);
    const int experts = cfg_.n_experts, routed_rows = tokens * cfg_.top_k;
    const int tile_rows = kQwenNativePrefillTileRows;
    launch_moe_segment(ids_, tokens, cfg_.top_k, experts, rows_, slot_row_, segments_, stream);
    launch_moe_tile_list(segments_, experts, tile_rows, tiles_, tile_count_, stream);
    const int capacity = tile_capacity(experts, routed_rows);
    qwen_native_grouped(w.native_experts.front(), hidden, cfg_.inter, rows_, segments_,
                         tiles_, tile_count_, capacity, routed_rows, gate_, up_, active_, down_, stream);
    launch_moe_accum_ordered_f32(out, down_, cfg_.hidden, slot_row_, ids_, weights_,
                                -1, tokens, cfg_.top_k, cfg_.hidden, stream);
  }

  void decode(const QwenMoeWeights& w, const uint16_t* hidden, float* out, int tokens,
              MoeTraceStaging* trace, const int64_t* positions, bool fold, cudaStream_t stream) {
    if (tokens > decode_slots_)
      throw std::invalid_argument("Qwen native decode exceeds configured slots");
    route(w, hidden, tokens, trace, stream);
    qwen_native_slots(w.native_experts.front(), hidden, cfg_.hidden, cfg_.inter, ids_, positions,
                       tokens, cfg_.top_k, active_, down_, stream);
    if (!fold)
      launch_moe_slot_accum_routed_f32(out, down_, weights_, tokens, cfg_.hidden, cfg_.top_k, stream);
  }

  const float* down() const { return down_; }
  const float* weights() const { return weights_; }

 private:
  static int tile_capacity(int experts, int routed_rows) {
    return std::min(routed_rows, moe_tile_list_capacity(experts, routed_rows, kQwenNativePrefillTileRows));
  }

  static size_t layout(const GlmMoeConfig& cfg, int tokens, int decode_slots,
                       uint8_t* storage, QwenNativeRouted* self) {
    const int routed = tokens * cfg.top_k;
    size_t offset = 0;
    auto carve = [&]<typename T>(T* QwenNativeRouted::*field, size_t count) {
      constexpr size_t align = 16;
      offset = (offset + align - 1) / align * align;
      if (self) self->*field = reinterpret_cast<T*>(storage + offset);
      offset += count * sizeof(T);
    };
    carve(&QwenNativeRouted::ids_, routed);
    carve(&QwenNativeRouted::weights_, routed);
    carve(&QwenNativeRouted::scores_, static_cast<size_t>(tokens) * cfg.n_experts);
    carve(&QwenNativeRouted::biased_, static_cast<size_t>(tokens) * cfg.n_experts);
    carve(&QwenNativeRouted::rows_, static_cast<size_t>(routed) + tokens);
    carve(&QwenNativeRouted::slot_row_, routed);
    carve(&QwenNativeRouted::segments_, static_cast<size_t>(cfg.n_experts) + 1);
    carve(&QwenNativeRouted::tiles_, tile_capacity(cfg.n_experts, routed));
    carve(&QwenNativeRouted::tile_count_, 1);
    const size_t act = static_cast<size_t>(routed) * cfg.inter;
    carve(&QwenNativeRouted::gate_, act);
    carve(&QwenNativeRouted::up_, act);
    carve(&QwenNativeRouted::active_, act);
    const size_t decode_rows = static_cast<size_t>(decode_slots) * (cfg.top_k + 1);
    carve(&QwenNativeRouted::down_, std::max(static_cast<size_t>(routed), decode_rows) * cfg.hidden);
    return offset;
  }

  void route(const QwenMoeWeights& w, const uint16_t* hidden, int tokens, MoeTraceStaging* trace,
             cudaStream_t stream) {
    if (trace && (!trace->ids || !trace->weights))
      throw std::invalid_argument("Qwen native route trace requires ids and weights");
    launch_moe_router(hidden, w.router, nullptr, ids_, weights_, scores_, biased_, cfg_, tokens, stream);
    if (!trace) return;
    const size_t count = static_cast<size_t>(tokens) * cfg_.top_k;
    DGPP_CUDA_OK(cudaMemcpyAsync(trace->ids, ids_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(trace->weights, weights_, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (trace->biased)
      DGPP_CUDA_OK(cudaMemcpyAsync(trace->biased, biased_, static_cast<size_t>(tokens) * cfg_.n_experts * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
  }

  GlmMoeConfig cfg_;
  int decode_slots_;
  uint8_t* storage_ = nullptr;
  int32_t* ids_ = nullptr;
  int32_t* rows_ = nullptr;
  int32_t* slot_row_ = nullptr;
  int32_t* tile_count_ = nullptr;
  MoeSegment* segments_ = nullptr;
  MoeTile* tiles_ = nullptr;
  float* weights_ = nullptr;
  float* scores_ = nullptr;
  float* biased_ = nullptr;
  float* down_ = nullptr;
  uint16_t* gate_ = nullptr;
  uint16_t* up_ = nullptr;
  uint16_t* active_ = nullptr;
};

GlmMoeConfig QwenMoeLayer::routed_config(int hidden, int inter, int n_experts,
                                         int top_k, bool norm_topk_prob) {
  GlmMoeConfig c;
  c.hidden = hidden;
  c.inter = inter;
  c.n_experts = n_experts;
  c.top_k = top_k;
  c.n_shared_experts = 0;
  c.routed_scaling_factor = 1.0f;
  c.norm_topk_prob = norm_topk_prob;
  c.swiglu_limit = std::numeric_limits<float>::infinity();
  c.router_mode = MoeRouterMode::SoftmaxTopk;
  GlmMoeConfig::validate_config(c);
  return c;
}

GlmMoeWeights QwenMoeLayer::routed_view(const QwenMoeWeights& w) {
  GlmMoeWeights g;
  g.router_gate = w.router;
  g.router_bias = w.router_bias;
  g.experts = w.experts;
  g.experts_fp4 = w.experts_fp4;
  g.routed_fp4_mask = w.routed_fp4_mask;
  g.experts_packed = w.experts_packed;
  g.act_scale_w13 = w.act_scale_w13;
  g.act_scales_dev = w.act_scales_dev;
  g.act_scale_w2 = w.act_scale_w2;
  g.weight_only_fp4 = w.experts_weight_only;
  return g;
}

// The shared expert's fp8 scale grid as the kernels' log2 block sizes:
// 7 / 7 for the 128 x 128 blocks (engine.dense_weights = fp8, the AutoRound
// hybrid), 0 / 5 for the QAD export's MXFP8. The three matrices share it.
void QwenMoeLayer::shared_grid(int& rs, int& cs) const {
  rs = 7;
  cs = 7;
  if (!w_.shared_fp8) return;
  if (!quant_scale_shifts(w_.shared_fp8[0], rs, cs))
    throw std::invalid_argument("QwenMoeLayer: the shared expert's scale grid is not a power-of-two block size");
}
bool QwenMoeLayer::shared_block128() const {
  return w_.shared_fp8 && w_.shared_fp8[0].scale_block_rows == 128 && w_.shared_fp8[0].scale_block_cols == 128;
}

QwenMoeLayer::QwenMoeLayer(const QwenMoeWeights& weights, const GlmMoeConfig& cfg,
                           IGemm& gemm, int max_tokens, int decode_slots,
                           int graph_table_slots)
    : w_(weights), cfg_(cfg), gemm_(gemm), max_tokens_(max_tokens) {
  // The routed config: routed_config()'s (the softmax router) or Flint's
  // (the sigmoid router with its zero bias, FlintTextConfig::moe_config);
  // the shared expert never in the chain.
  if (cfg_.n_shared_experts != 0 ||
      (cfg_.router_mode != MoeRouterMode::SoftmaxTopk && cfg_.router_mode != MoeRouterMode::SigmoidBias))
    throw std::invalid_argument(
        "QwenMoeLayer: the routed config must be routed_config()'s (softmax "
        "router, no shared expert in the chain) or a sigmoid router's");
  check_weights();
  if (w_.native_experts.empty())
    routed_.emplace(routed_view(w_), cfg_, max_tokens, decode_slots, graph_table_slots);
  else
    native_ = std::make_unique<QwenNativeRouted>(cfg_, max_tokens, decode_slots);
  // Measured 2026-09-29 (serve_round4): the gate/up half beside the routed
  // experts takes 35 us there instead of 21 on the chain and the pass does
  // not move — the experts are DRAM-bound and the shared bytes cost the
  // same DRAM time wherever they run. Off by default; DGPP_QWEN_SHARED_SIDE=on.
  if (const char* v = std::getenv("DGPP_QWEN_SHARED_SIDE"); v && std::string(v) == "on") {
    int least = 0, greatest = 0;
    DGPP_CUDA_OK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    DGPP_CUDA_OK(cudaStreamCreateWithPriority(&shared_side_, cudaStreamNonBlocking, greatest));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&shared_fork_, cudaEventDisableTiming));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&shared_join_, cudaEventDisableTiming));
  }
  const size_t M = static_cast<size_t>(max_tokens_);
  const size_t H = static_cast<size_t>(cfg_.hidden);
  const size_t S = static_cast<size_t>(w_.shared_inter);
  DGPP_CUDA_OK(cudaMalloc(&d_acc_, M * H * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&d_sgate_, M * S * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_sup_, M * S * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_sact_, M * S * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_sdown_, M * H * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&d_sw_, M * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&d_rows_, M * sizeof(int32_t)));
  std::vector<int32_t> identity(M);
  for (size_t i = 0; i < M; ++i) identity[i] = static_cast<int32_t>(i);
  DGPP_CUDA_OK(cudaMemcpy(d_rows_, identity.data(), M * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  // The GEMM interface's workspace for the three shared-expert shapes.
  const int Hn = cfg_.hidden, Sn = static_cast<int>(w_.shared_inter);
  gemm_ws_bytes_ = std::max({gemm_.query_workspace_bytes(max_tokens_, Sn, Hn, DType::BF16),
                             gemm_.query_workspace_bytes(max_tokens_, Hn, Sn, DType::BF16),
                             static_cast<size_t>(1) << 20});
  DGPP_CUDA_OK(cudaMalloc(&gemm_ws_, gemm_ws_bytes_));
  if (w_.shared_fp8) DGPP_CUDA_OK(cudaMalloc(&d_shared_bridge_, S * H * 2));
}

QwenMoeLayer::~QwenMoeLayer() {
  if (shared_join_) cudaEventDestroy(shared_join_);
  if (shared_fork_) cudaEventDestroy(shared_fork_);
  if (shared_side_) cudaStreamDestroy(shared_side_);
  if (d_shared_bridge_) cudaFree(d_shared_bridge_);
  cudaFree(d_acc_);
  cudaFree(d_sgate_);
  cudaFree(d_sup_);
  cudaFree(d_sact_);
  cudaFree(d_sdown_);
  cudaFree(d_sw_);
  cudaFree(d_rows_);
  cudaFree(gemm_ws_);
}

void QwenMoeLayer::check_weights() const {
  const bool shared_ok = w_.shared_fp8 ? (w_.shared_fp8[0].payload && w_.shared_fp8[1].payload && w_.shared_fp8[2].payload)
                                       : (w_.shared_gate_proj && w_.shared_up_proj && w_.shared_down_proj);
  const int forms = (w_.experts != nullptr) + (w_.experts_fp4 != nullptr) +
                    (w_.experts_packed != nullptr) + !w_.native_experts.empty();
  // shared_gate null: the ungated shared expert at weight 1 (Flint).
  if (!w_.router || !shared_ok || forms == 0)
    throw std::invalid_argument("QwenMoeLayer: null weight pointer");
  const bool mixed = forms == 2 && w_.experts && w_.experts_fp4 && w_.routed_fp4_mask != 0;
  if (forms != 1 && !mixed)
    throw std::invalid_argument(
        "QwenMoeLayer: exactly one routed expert form may be bound, or the fp8 and NVFP4 "
        "tables with a per-projection mask");
  if (!w_.native_experts.empty()) {
    if (w_.native_experts.size() != static_cast<size_t>(cfg_.n_experts) || w_.shared_fp8 ||
        cfg_.router_mode != MoeRouterMode::SoftmaxTopk || cfg_.hidden % 16 || cfg_.inter % 16)
      throw std::invalid_argument("Qwen native routed geometry or format");
    const auto& first = w_.native_experts.front();
    const auto& last = w_.native_experts.back();
    const bool packed = first[0].scales != nullptr;
    for (int p = 0; p < 3; ++p) {
      const auto& matrix = first[p];
      const int n = p == 2 ? cfg_.hidden : cfg_.inter;
      const int k = p == 2 ? cfg_.inter : cfg_.hidden;
      const size_t span = (w_.native_experts.size() - 1) * n * k;
      if (!matrix.values || matrix.rows != n || matrix.columns != k ||
          (matrix.scales != nullptr) != packed || (matrix.multiplier != nullptr) != packed ||
          last[p].values != matrix.values + (packed ? span / 2 : span * 2) ||
          (packed && (last[p].scales != matrix.scales + span / 16 ||
                      last[p].multiplier != matrix.multiplier + w_.native_experts.size() - 1)))
        throw std::invalid_argument("Qwen native routed planes must be contiguous and consistently typed");
    }
  }
  if (w_.shared_inter <= 0 || w_.shared_inter % 8 != 0)
    throw std::invalid_argument("QwenMoeLayer: shared_inter must be a positive multiple of 8");
  if (cfg_.hidden % 8 != 0)
    throw std::invalid_argument("QwenMoeLayer: hidden must be a multiple of 8");
}

void QwenMoeLayer::rebind(const QwenMoeWeights& w) {
  if (w.native_experts.empty() != w_.native_experts.empty())
    throw std::invalid_argument("QwenMoeLayer: rebind changes the expert family");
  if (w.shared_inter != w_.shared_inter)
    throw std::invalid_argument("QwenMoeLayer: rebind changes the shared slice width");
  w_ = w;
  check_weights();
  if (routed_) routed_->rebind(routed_view(w_));
}

void QwenMoeLayer::enqueue(const uint16_t* hidden, uint16_t* out, int tokens,
                           cudaStream_t stream, MoeExpertKernel kernel) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("QwenMoeLayer: tokens exceed max_tokens");
  if (!hidden || !out) throw std::invalid_argument("QwenMoeLayer: null pointer");

  // 1. The routed experts: the fp32 chain in ascending expert order, left
  //    unrounded in d_acc_.
  if (native_) throw std::logic_error("Qwen native experts require device prefill");
  routed_->enqueue_f32(hidden, d_acc_, tokens, stream, kernel);
  shared_tail(hidden, out, tokens, stream);
}

void QwenMoeLayer::enqueue_decode(const uint16_t* hidden, uint16_t* out, int tokens,
                                  cudaStream_t stream, int table_slot, MoeTraceStaging* trace, const int64_t* positions) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("QwenMoeLayer: tokens exceed max_tokens");
  if (!hidden || !out) throw std::invalid_argument("QwenMoeLayer: null pointer");
  const int Hs = cfg_.hidden;
  const int Ss = static_cast<int>(w_.shared_inter);
  int rs = 7, cs = 7;
  shared_grid(rs, cs);
  if (shared_side_ != nullptr && tokens <= 8) {
    // The shared gate/up beside the routed experts: forked here, joined
    // before the down half below (events; graph edges under capture).
    DGPP_CUDA_OK(cudaEventRecord(shared_fork_, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(shared_side_, shared_fork_, 0));
    if (w_.shared_fp8)
      qwen_moe_shared_gate_up_decode_fp8(hidden, static_cast<size_t>(Hs), w_.shared_fp8[0].payload,
                                         w_.shared_fp8[0].scales, w_.shared_fp8[1].payload, w_.shared_fp8[1].scales,
                                         w_.shared_gate, d_sact_, d_sw_, tokens, Hs, Ss, shared_side_, rs, cs);
    else
      qwen_moe_shared_gate_up_decode(hidden, static_cast<size_t>(Hs), w_.shared_gate_proj, w_.shared_up_proj,
                                     w_.shared_gate, d_sact_, d_sw_, tokens, Hs, Ss, shared_side_);
  }
  // The fused tails (tokens <= 8) fold the routed accumulation into the
  // shared down's epilogue (kernels/qwen_moe: bitwise the accumulate + tail
  // chain, one launch fewer per layer, 2026-09-29); the wide path and the
  // side-stream path take the accumulate kernel's output.
  const bool fold = tokens <= 8 && shared_side_ == nullptr;
  if (native_)
    native_->decode(w_, hidden, d_acc_, tokens, trace, positions, fold, stream);
  else
    routed_->enqueue_decode_f32(hidden, d_acc_, tokens, trace, stream, table_slot, /*accumulate=*/!fold);
  // Preserve the small-row fused tail, including C1 MTP. Wider batches
  // use the dense interface (Lt for BF16, streaming MMA for FP8) so the
  // shared weights are not re-read by another four-row GEMV per chunk.
  if (tokens > 8) {
    shared_tail(hidden, out, tokens, stream);
    return;
  }
  // The fused two-launch tail (bitwise the chain; qwen_moe_test pins it),
  // in the weights' form: BF16, or block FP8. With the side stream the
  // gate/up half ran beside the routed experts (forked above), and only
  // the down half is left on the chain.
  const int H = cfg_.hidden;
  const int S = static_cast<int>(w_.shared_inter);
  if (shared_side_ != nullptr) {
    DGPP_CUDA_OK(cudaEventRecord(shared_join_, shared_side_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, shared_join_, 0));
    if (w_.shared_fp8)
      qwen_moe_shared_down_decode_fp8(d_sact_, w_.shared_fp8[2].payload, w_.shared_fp8[2].scales, d_sw_, d_acc_, out,
                                      tokens, H, S, stream, rs, cs);
    else
      qwen_moe_shared_down_decode(d_sact_, w_.shared_down_proj, d_sw_, d_acc_, out, tokens, H, S, stream);
    return;
  }
  const float* contrib = native_ ? native_->down() : routed_->decode_slot_down();
  const float* weights = native_ ? native_->weights() : routed_->decode_weights();
  const int top_k = cfg_.top_k;
  if (w_.shared_fp8) {
    qwen_moe_shared_tail_decode_routed_fp8(hidden, static_cast<size_t>(H), w_.shared_fp8[0].payload,
                                           w_.shared_fp8[0].scales, w_.shared_fp8[1].payload, w_.shared_fp8[1].scales,
                                           w_.shared_fp8[2].payload, w_.shared_fp8[2].scales, w_.shared_gate, d_sact_,
                                           d_sw_, contrib, weights, top_k, out, tokens, H, S, stream, rs, cs);
    return;
  }
  qwen_moe_shared_tail_decode_routed(hidden, static_cast<size_t>(H), w_.shared_gate_proj, w_.shared_up_proj,
                                     w_.shared_down_proj, w_.shared_gate, d_sact_, d_sw_, contrib, weights, top_k, out,
                                     tokens, H, S, stream);
}

void QwenMoeLayer::enqueue_prefill(const uint16_t* hidden, uint16_t* out, int tokens,
                                   cudaStream_t stream, MoeTraceStaging* trace) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("QwenMoeLayer: tokens exceed max_tokens");
  if (!hidden || !out) throw std::invalid_argument("QwenMoeLayer: null pointer");
  // The tensor-core chain on the grids it takes (the real slices: 160 on a
  // 32 grid at TP=4, 320 on 64 at TP=2, 640 on 128 at TP=1); the GEMV core
  // on any other (a small fixture's 16-wide slice).
  if (native_)
    native_->prefill(w_, hidden, d_acc_, tokens, trace, stream);
  else
    routed_->enqueue_prefill_f32(hidden, d_acc_, tokens, trace, stream,
                                 routed_->mma_takes_grid() ? MoeExpertKernel::kMma
                                                          : MoeExpertKernel::kGemv);
  shared_tail(hidden, out, tokens, stream, true);
}

void QwenMoeLayer::shared_tail(const uint16_t* hidden, uint16_t* out, int tokens,
                               cudaStream_t stream, bool prefill) {
  const int H = cfg_.hidden;
  const int S = static_cast<int>(w_.shared_inter);
  // 2. The BF16 shared expert: gate/up (bf16 out), silu * up with the
  //    chain's two roundings and no clamps, the down projection unrounded.
  int rs = 7, cs = 7;
  shared_grid(rs, cs);
  const bool block128 = shared_block128();
  const bool tile = prefill && prefill_dense_tile_ && !block128 && H % 64 == 0 && S % 64 == 0;
  if (w_.shared_fp8 && tokens > 128 && !tile) {
    // Prefill-shaped: each FP8 matrix dequantized into the bridge (the
    // GEMV core's values) and run through the BF16 interface.
    launch_fp8_dequant_blocks(w_.shared_fp8[0].payload, w_.shared_fp8[0].scales, d_shared_bridge_, S, H, stream, rs, cs);
    gemm_.matmul(hidden, d_shared_bridge_, d_sgate_, tokens, S, H, DType::BF16,
                 GemmOut::BF16, static_cast<size_t>(H), gemm_ws_, gemm_ws_bytes_, stream);
    launch_fp8_dequant_blocks(w_.shared_fp8[1].payload, w_.shared_fp8[1].scales, d_shared_bridge_, S, H, stream, rs, cs);
    gemm_.matmul(hidden, d_shared_bridge_, d_sup_, tokens, S, H, DType::BF16,
                 GemmOut::BF16, static_cast<size_t>(H), gemm_ws_, gemm_ws_bytes_, stream);
  } else if (w_.shared_fp8 && block128) {
    // The FP8 form (engine.dense_weights): the scale GEMM's chunked GEMV at
    // decode rows; the same roundings.
    launch_scale_gemm_bf16(hidden, static_cast<size_t>(H), w_.shared_fp8[0].payload, w_.shared_fp8[0].scales,
                           d_sgate_, tokens, S, H, stream, static_cast<size_t>(S), mma_from_rows_, gemm_ws_,
                           gemm_ws_bytes_);
    launch_scale_gemm_bf16(hidden, static_cast<size_t>(H), w_.shared_fp8[1].payload, w_.shared_fp8[1].scales,
                           d_sup_, tokens, S, H, stream, static_cast<size_t>(S), mma_from_rows_, gemm_ws_,
                           gemm_ws_bytes_);
  } else if (w_.shared_fp8) {
    // The MXFP8 form (the QAD export's shipped shared experts): the grid
    // launcher on the 1 x 32 grid — the streaming MMA from mma_from_rows_
    // (the dense sites' rule), the GEMV rows below it.
    const bool mma = mma_from_rows_ > 0 && tokens >= mma_from_rows_;
    launch_scale_gemm_grid_bf16(hidden, static_cast<size_t>(H), w_.shared_fp8[0].payload, w_.shared_fp8[0].scales,
                                d_sgate_, tokens, S, H, stream, static_cast<size_t>(S), rs, cs, mma, gemm_ws_,
                                gemm_ws_bytes_, tile);
    launch_scale_gemm_grid_bf16(hidden, static_cast<size_t>(H), w_.shared_fp8[1].payload, w_.shared_fp8[1].scales,
                                d_sup_, tokens, S, H, stream, static_cast<size_t>(S), rs, cs, mma, gemm_ws_,
                                gemm_ws_bytes_, tile);
  } else {
    gemm_.matmul(hidden, w_.shared_gate_proj, d_sgate_, tokens, S, H, DType::BF16,
                 GemmOut::BF16, static_cast<size_t>(H), gemm_ws_, gemm_ws_bytes_, stream);
    gemm_.matmul(hidden, w_.shared_up_proj, d_sup_, tokens, S, H, DType::BF16,
                 GemmOut::BF16, static_cast<size_t>(H), gemm_ws_, gemm_ws_bytes_, stream);
  }
  launch_moe_swiglu_clamp(d_sgate_, d_sup_, d_sact_,
                          static_cast<int64_t>(tokens) * S,
                          std::numeric_limits<float>::infinity(), stream);
  if (w_.shared_fp8 && tokens > 128 && !tile) {
    launch_fp8_dequant_blocks(w_.shared_fp8[2].payload, w_.shared_fp8[2].scales, d_shared_bridge_, H, S, stream, rs, cs);
    gemm_.matmul(d_sact_, d_shared_bridge_, d_sdown_, tokens, H, S, DType::BF16,
                 GemmOut::F32, static_cast<size_t>(S), gemm_ws_, gemm_ws_bytes_, stream);
  } else if (w_.shared_fp8 && block128)
    launch_scale_gemm_f32(d_sact_, static_cast<size_t>(S), w_.shared_fp8[2].payload, w_.shared_fp8[2].scales,
                          d_sdown_, tokens, H, S, stream, static_cast<size_t>(H), mma_from_rows_,
                          /*last_row_only=*/false, gemm_ws_, gemm_ws_bytes_);
  else if (w_.shared_fp8)
    launch_scale_gemm_grid_f32(d_sact_, static_cast<size_t>(S), w_.shared_fp8[2].payload, w_.shared_fp8[2].scales,
                               d_sdown_, tokens, H, S, stream, static_cast<size_t>(H), rs, cs,
                               mma_from_rows_ > 0 && tokens >= mma_from_rows_, gemm_ws_, gemm_ws_bytes_, tile);
  else
    gemm_.matmul(d_sact_, w_.shared_down_proj, d_sdown_, tokens, H, S, DType::BF16,
                 GemmOut::F32, static_cast<size_t>(S), gemm_ws_, gemm_ws_bytes_, stream);

  // 3. Its weight, sigma(x . g) — bf16 as the reference's — then the
  //    chain's last fma and its one rounding.
  qwen_moe_shared_gate_bf16(hidden, w_.shared_gate, d_sw_, tokens, H, stream);
  launch_moe_accum(d_acc_, d_sdown_, d_rows_, d_sw_, tokens, H, stream);
  launch_moe_round_bf16(out, d_acc_, static_cast<int64_t>(tokens) * H, stream);
}

size_t QwenMoeLayer::scratch_bytes(const GlmMoeConfig& cfg, int64_t shared_inter,
                                   int max_tokens, size_t* pinned_bytes, int decode_slots,
                                   int graph_table_slots, bool native) {
  const size_t M = static_cast<size_t>(std::max(max_tokens, 0));
  const size_t H = static_cast<size_t>(cfg.hidden);
  const size_t S = static_cast<size_t>(std::max<int64_t>(shared_inter, 0));
  if (native && pinned_bytes) *pinned_bytes = 0;
  size_t dev = native ? QwenNativeRouted::bytes(cfg, max_tokens, decode_slots)
                      : GlmMoeLayer::scratch_bytes(cfg, max_tokens, decode_slots, graph_table_slots, pinned_bytes);
  dev += M * H * sizeof(float) * 2;  // d_acc_, d_sdown_
  dev += M * S * 2 * 3;              // d_sgate_, d_sup_, d_sact_
  dev += M * sizeof(float);          // d_sw_
  dev += M * sizeof(int32_t);        // d_rows_
  dev += static_cast<size_t>(1) << 20;  // the GEMM workspace floor
  return dev;
}

}  // namespace dgpp
