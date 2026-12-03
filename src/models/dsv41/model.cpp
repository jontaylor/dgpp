#include "loaders/exl3_global_arena.hpp"
#include "loaders/exl3_request_residency.hpp"
#include "loaders/exl3_retained_slots.hpp"
#include "models/dsv41/model.hpp"
#include "models/dsv41/paged_binding_table.hpp"
#include "engine/graph_pdl.hpp"
#include "kernels/sm12x_moe.hpp"
#include "kernels/expert_demand.hpp"
#include "kernels/moe_fp4_pack.hpp"

#include "kernels/dsv41_dspark.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/scale_gemm.hpp"

#include <cuda.h>
#include <algorithm>
#include <charconv>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <unistd.h>
#include <numeric>
#include <map>
#include <thread>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/cuda_check.hpp"
#include "common/arm_event_wait.hpp"
#include "common/log.hpp"
#include "kernels/glm_norm.hpp"
#include "kernels/kernels.hpp"
#include "loaders/expert_cache_cuda.hpp"
#include "models/dsv41/expert_image.hpp"

namespace dgpp {
using session_detail::dev_alloc;
using session_detail::pinned_alloc;

namespace {
size_t exl3_retained_slot_bytes(const Dsv41TextConfig& cfg, int world, Dsv41Residency residency) {
  if (!expert::retain_exl3_decode_misses() || !expert::paged_exl3_decode() ||
      !cfg.exl3_stage_demands || world != 2 || residency != Dsv41Residency::Resident ||
      cfg.exl3_image_rank < 0 || cfg.n_routed_experts != 384 || cfg.num_experts_per_tok != 6)
    return 0;
  int bits = 0;
  for (int l = 0; l < cfg.num_hidden_layers; ++l) bits = std::max(bits, cfg.exl3_bits_routed(l));
  const size_t bytes = 3 * size_t(cfg.hidden_size) * (cfg.moe_intermediate_size / 2) * bits / 8;
  const size_t page = sysconf(_SC_PAGESIZE);
  return (bytes + page - 1) / page * page;
}

enum class VerifyHead { Full, Screen, Shadow };
bool share_scalar_draft_graphs() {
  static const bool enabled = [] {
    const char* setting = std::getenv("DGPP_EXL3_SHARE_SCALAR_DRAFT_GRAPHS");
    return setting && std::string_view(setting) == "1";
  }();
  return enabled;
}
int paged_graph_limit() {
  const char* setting = std::getenv("DGPP_DSV41_PAGED_GRAPH_LIMIT");
  if (!setting || std::string_view(setting) == "8") return 8;
  if (std::string_view(setting) == "16") return 16;
  if (std::string_view(setting) == "32") return 32;
  throw std::invalid_argument("DGPP_DSV41_PAGED_GRAPH_LIMIT requires 8, 16 or 32");
}
bool mapped_draft_confidence() {
  const char* flag = std::getenv("DGPP_DSV41_MAPPED_CONFIDENCE");
  return flag && std::string_view(flag) == "1";
}
VerifyHead verify_head_mode() {
  static const VerifyHead mode = [] {
    const char* value = std::getenv("DGPP_DSV41_VERIFY_HEAD");
    if (!value || std::string_view(value) == "0") return VerifyHead::Full;
    if (std::string_view(value) == "1") return VerifyHead::Screen;
    if (std::string_view(value) == "shadow") return VerifyHead::Shadow;
    throw std::invalid_argument("DGPP_DSV41_VERIFY_HEAD requires 0, 1 or shadow");
  }();
  return mode;
}
int mx_draft_head_mode() {
  const char* value = std::getenv("DGPP_DSV41_MX_DRAFT_HEAD");
  if (!value || std::strcmp(value, "0") == 0) return 0;
  if (std::strcmp(value, "1") == 0) return 1;
  if (std::strcmp(value, "2") == 0) return 2;
  throw std::invalid_argument("DGPP_DSV41_MX_DRAFT_HEAD must be 0, 1 or 2");
}
DsparkMarkovOrder markov_order() {
  static const auto order = [] {
    const char* value = std::getenv("DGPP_DSV41_MARKOV_LAYOUT");
    if (!value || std::strcmp(value, "0") == 0) return DsparkMarkovOrder::RowMajor;
    if (std::strcmp(value, "1") == 0) return DsparkMarkovOrder::ReverseOdd;
    if (std::strcmp(value, "2") == 0) return DsparkMarkovOrder::Packed;
    if (std::strcmp(value, "3") == 0) return DsparkMarkovOrder::PackedReverseOdd;
    throw std::invalid_argument("DGPP_DSV41_MARKOV_LAYOUT must be 0, 1, 2 or 3");
  }();
  return order;
}
int markov_cache_slots() {
  const char* value = std::getenv("DGPP_DSV41_MARKOV_CACHE");
  if (!value || std::strcmp(value, "0") == 0) return 0;
  if (std::strcmp(value, "64") == 0) return 64;
  if (std::strcmp(value, "256") == 0) return 256;
  throw std::invalid_argument("DGPP_DSV41_MARKOV_CACHE must be 0, 64 or 256");
}
bool pack_markov() {
  return markov_order() == DsparkMarkovOrder::Packed || markov_order() == DsparkMarkovOrder::PackedReverseOdd;
}
}  // namespace

struct Dsv41Model::PagedGraphs {
  static constexpr int experts = 384, words = experts * 6;
  struct Graph {
    cudaGraphExec_t exec = nullptr;
    int variant = 0;
    uint64_t last_use = 0;
    bool segment_recorded = false;  // the TP plan can outlive a failed CUDA instantiation
    bool projects_draft = false;
    bool direct_packets = false;
    bool flat_prebound = false;
    uint16_t *cur = nullptr, *next = nullptr;
    float *pre = nullptr, *pre_next = nullptr;
    std::vector<const uint16_t*> inputs;
    std::vector<uint16_t*> outputs;
    const int32_t* route_ids = nullptr;
    const float* route_weights = nullptr;
  };
  std::map<std::array<uint64_t, 7>, Graph> graphs;
  size_t graph_limit = paged_graph_limit();
  std::array<uint64_t, 3> capacity_fallbacks{};
  std::map<std::array<int, 7>, Graph> draft_graphs, append_graphs;
  bool draft_tables_ready = false;
  uint64_t draft_use = 0, draft_replacements = 0, append_replacements = 0;
  cudaStream_t service = nullptr;
  cudaStream_t draft_input = nullptr;
  cudaEvent_t draft_start = nullptr, draft_done = nullptr;
  cudaEvent_t done = nullptr;
  cudaEvent_t ffn_window = nullptr, next_attention_window = nullptr;
  int ffn_lookahead = 0, attention_lookahead = 0;
  ExpertDemand* demands = nullptr;
  uint32_t* pending_layer = nullptr;
  uint32_t* device_pending_layer = nullptr;
  bool wait_for_gpu_signal = false;
  uint32_t* completed_layers = nullptr;
  uint32_t* device_completed_layers = nullptr;
  uint64_t hit_account_ns = 0, tail_hit_account_ns = 0, overlapped_hit_layers = 0;
  static constexpr int hit_group_layers = 8;
  ExpertDemand* release_mailboxes = nullptr;
  uint64_t exl3_early_promotion_layers = 0;
  uint64_t *tables = nullptr, *host_tables = nullptr;
  int layers, weight_layers;
  Graph* capturing = nullptr;
  uint64_t passes = 0, misses = 0;
  uint64_t projection_waves = 0, projection_pending = 0;
  uint64_t published_revision = 0;
  uint8_t* exl3_resident = nullptr;
  std::vector<uint64_t> exl3_revisions;
  struct PassTiming { uint64_t count = 0, elapsed_ns = 0, bytes = 0; };
  std::array<std::array<PassTiming, 3>, ExpertDemand::max_packed_rows + 1> exl3_timings{};
  bool time_exl3 = false;
  uint64_t target_replacements = 0;
  bool overlap_target_destroy = false;
  uint64_t async_target_destroys = 0, target_destroy_join_ns = 0;
  uint64_t exl3_full_hit_passes = 0, exl3_reads = 0, exl3_bytes = 0;
  std::vector<int> changed_layers;
  bool profile_publish = false;
  bool bulk_publish = true;
  bool gpu_resident_wave = false;
  uint64_t publish_calls = 0, publish_build_ns = 0, publish_transfer_wait_ns = 0;
  uint64_t publish_bytes = 0, profiled_walk_ns = 0;
  uint64_t* layer_stamps = nullptr;
  std::ofstream layer_trace;
  PagedGraphs(int n, int rank, bool exl3, int extra = 0) : layers(n), weight_layers(n - extra) {
    const char* overlap_destroy = std::getenv("DGPP_EXL3_OVERLAP_TARGET_DESTROY");
    overlap_target_destroy = exl3 && overlap_destroy && std::string_view(overlap_destroy) == "1";
    const char* profile = std::getenv("DGPP_EXPERT_PROFILE_PUBLISH");
    profile_publish = profile && std::atoi(profile) != 0;
    const char* bulk = std::getenv("DGPP_EXPERT_BULK_BINDINGS");
    bulk_publish = !bulk || std::atoi(bulk) != 0;
    const auto lookahead = [](const char* key, int maximum) {
      const char* setting = std::getenv(key);
      if (!setting) return 0;
      if (setting[0] < '0' || setting[0] > '0' + maximum || setting[1] != '\0')
        throw std::invalid_argument(std::string(key) + " must be 0.." + std::to_string(maximum));
      return setting[0] - '0';
    };
    ffn_lookahead = lookahead("DGPP_DSV41_FFN_LOOKAHEAD", 6);
    attention_lookahead = lookahead("DGPP_DSV41_ATTENTION_LOOKAHEAD", 2);
    if (ffn_lookahead >= 1 && ffn_lookahead <= 4)
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&ffn_window, cudaEventDisableTiming));
    if (attention_lookahead) DGPP_CUDA_OK(cudaEventCreateWithFlags(&next_attention_window, cudaEventDisableTiming));
    changed_layers.reserve(n);
    if (!exl3) prepare_moe_fp4_pack();
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&service, cudaStreamNonBlocking));
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    DGPP_CUDA_OK(cudaHostAlloc(&demands, n * sizeof(ExpertDemand), cudaHostAllocMapped));
    if (const char* flag = std::getenv("DGPP_EXPERT_STREAM_RELEASE"); (flag ? flag[0] == '1' : exl3)) {
      DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&release_mailboxes), demands, 0));
      // Exercise the actual mapped address before the first graph can block.
      // Some device/driver combinations do not support these stream writes.
      const auto status = cuStreamWriteValue32(service, reinterpret_cast<CUdeviceptr>(&release_mailboxes->request),
                                               0, CU_STREAM_WRITE_VALUE_DEFAULT);
      if (status == CUDA_SUCCESS) {
        DGPP_CUDA_OK(cudaStreamSynchronize(service));
        DGPP_LOG_INFO("dsv41 GPU paging: service stream releases completed expert reads");
      } else if (status == CUDA_ERROR_NOT_SUPPORTED || status == CUDA_ERROR_INVALID_VALUE) {
        release_mailboxes = nullptr;
        DGPP_LOG_WARN("dsv41 GPU paging: using host release for unsupported stream writes");
      } else {
        throw std::runtime_error("GPU paging: could not initialize service stream writes");
      }
    }
    if (const char* flag = std::getenv("DGPP_EXPERT_DEMAND_SIGNAL"); (flag ? (flag[0] == '1' || flag[0] == '2' || flag[0] == '3') : exl3)) {
      DGPP_CUDA_OK(cudaHostAlloc(&pending_layer, sizeof(*pending_layer), cudaHostAllocMapped));
      DGPP_CUDA_OK(cudaHostGetDevicePointer(&device_pending_layer, pending_layer, 0));
      *pending_layer = 0;
      wait_for_gpu_signal = (flag ? flag[0] == '2' : exl3) && arm_timed_event_wait_available();
      DGPP_LOG_INFO("dsv41 GPU paging: using one demand signal for {} layers, bounded CPU wait={}", n, wait_for_gpu_signal);
    }
    if (const char* flag = std::getenv("DGPP_EXPERT_EARLY_HIT_ACCOUNT"); flag ? flag[0] == '1' : exl3) {
      DGPP_CUDA_OK(cudaHostAlloc(&completed_layers, sizeof(*completed_layers), cudaHostAllocMapped));
      DGPP_CUDA_OK(cudaHostGetDevicePointer(&device_completed_layers, completed_layers, 0));
    }
    for (int l = 0; l < n; ++l) {
      demands[l].pending_layer = device_pending_layer;
      demands[l].layer_plus_one = static_cast<uint32_t>(l + 1);
    }
    if (exl3) {
      DGPP_CUDA_OK(cudaMalloc(&exl3_resident, size_t(n) * experts));
      exl3_revisions.resize(n, 0);
      const char* timing = std::getenv("DGPP_EXL3_DECODE_TIMING");
      time_exl3 = timing && std::string_view(timing) == "1";
    } else {
      DGPP_CUDA_OK(cudaHostAlloc(&host_tables, weight_layers * words * sizeof(uint64_t), cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaMalloc(&tables, weight_layers * words * sizeof(uint64_t)));
      std::fill_n(host_tables, weight_layers * words, uint64_t{0});
    }
    if (const char* prefix = std::getenv("DGPP_EXPERT_LAYER_TRACE"); prefix && *prefix) {
      layer_trace.open(std::string(prefix) + ".r" + std::to_string(rank) + ".p" +
                       std::to_string(getpid()) + ".bin", std::ios::binary);
      if (!layer_trace) throw std::runtime_error("cannot open expert layer trace");
      DGPP_CUDA_OK(cudaHostAlloc(&layer_stamps, (n+1) * sizeof(uint64_t), cudaHostAllocMapped));
    }
  }
  ~PagedGraphs() {
    if (overlap_target_destroy)
      DGPP_LOG_INFO("EXL3 overlapped {} target exec destroys; join {} ns",
                    async_target_destroys, target_destroy_join_ns);
    if (exl3_early_promotion_layers)
      DGPP_LOG_INFO("EXL3 graph early release layers: {}", exl3_early_promotion_layers);
    if (exl3_resident && passes)
      DGPP_LOG_INFO("EXL3 target graphs final: {} passes, {} entirely resident, {} layer misses, {} expert reads, {} bytes, {} target replacements",
                    passes, exl3_full_hit_passes, misses, exl3_reads, exl3_bytes, target_replacements);
    if (time_exl3)
      for (size_t rows = 1; rows < exl3_timings.size(); ++rows)
        for (size_t bucket = 0; bucket < 3; ++bucket) {
          const auto& t = exl3_timings[rows][bucket];
          if (t.count) DGPP_LOG_INFO("EXL3 target timing: rows={} miss_bucket={} passes={} elapsed_ns={} bytes={}",
                                     rows, bucket, t.count, t.elapsed_ns, t.bytes);
        }
    if (capacity_fallbacks[0] || capacity_fallbacks[1] || capacity_fallbacks[2])
      DGPP_LOG_INFO("paged graph capacity {}: target fallbacks={} draft fallbacks={} append fallbacks={}",
                    graph_limit, capacity_fallbacks[0], capacity_fallbacks[1], capacity_fallbacks[2]);
    if (service) (void)cudaStreamSynchronize(service);
    for (auto& [key,g] : graphs) if (g.exec) (void)cudaGraphExecDestroy(g.exec);
    for (auto& [key,g] : draft_graphs) if (g.exec) (void)cudaGraphExecDestroy(g.exec);
    for (auto& [key,g] : append_graphs) if (g.exec) (void)cudaGraphExecDestroy(g.exec);
    if (exl3_resident) (void)cudaFree(exl3_resident);
    if (tables) (void)cudaFree(tables);
    if (host_tables) (void)cudaFreeHost(host_tables);
    if (demands) (void)cudaFreeHost(demands);
    if (pending_layer) (void)cudaFreeHost(pending_layer);
    if (completed_layers) (void)cudaFreeHost(completed_layers);
    if (layer_stamps) (void)cudaFreeHost(layer_stamps);
    if (ffn_window) (void)cudaEventDestroy(ffn_window);
    if (next_attention_window) (void)cudaEventDestroy(next_attention_window);
    if (done) (void)cudaEventDestroy(done);
    if (draft_start) (void)cudaEventDestroy(draft_start);
    if (draft_done) (void)cudaEventDestroy(draft_done);
    if (draft_input) (void)cudaStreamDestroy(draft_input);
    if (service) (void)cudaStreamDestroy(service);
  }
  int next_demand(int first) const {
    if (pending_layer) {
      const uint32_t signal = __atomic_load_n(pending_layer, __ATOMIC_ACQUIRE);
      if (signal == 0 || (wait_for_gpu_signal && signal == static_cast<uint32_t>(layers + 1))) return layers;
      if (signal <= static_cast<uint32_t>(first) || signal > static_cast<uint32_t>(layers))
        throw std::runtime_error("GPU paging: out-of-order layer demand");
      return static_cast<int>(signal - 1);
    }
    for (int l = first; l < layers; ++l)
      if (__atomic_load_n(&demands[l].request, __ATOMIC_ACQUIRE) == 1) return l;
    return layers;
  }
  void publish(expert::ExpertCache& cache, const std::vector<std::vector<size_t>>& mapping,
               int hidden, int inter, int scale_group, bool pending_experts = false, bool encoded = false,
               cudaStream_t graph_entry = nullptr, bool flat_prebound = false) {
    if (encoded || graph_entry) cache.join_packet_transfers();
    const bool first = !published_revision;
    if (!first && published_revision == cache.prepared_revision()) {
      if (pending_experts && !release_mailboxes) DGPP_CUDA_OK(cudaStreamSynchronize(service));
      return;
    }
    const auto started = profile_publish ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
    uint64_t transferred = 0;
    std::array<const uint8_t*, experts> addresses;
    changed_layers.clear();
    for (int l = 0; l < weight_layers; ++l) {
      if (!first && cache.prepared_layer_revision(l) <= published_revision) continue;
      if (encoded) {
        std::array<expert::PacketSource, experts> sources;
        cache.packet_bindings(mapping[l], sources);
        auto* table = host_tables + l * words;
        bool changed = first;
        for (int e = 0; e < experts; ++e) {
          auto* w13 = table + 3*e;
          auto* w2 = table + 3*(experts + e);
          changed |= flat_prebound ? sources[e].write_flat_b12x_binding(w13, w2, first) :
                                     sources[e].write_binding(w13, w2, cache.memory().packet_direct, first);
        }
        if (changed) changed_layers.push_back(l);
        continue;
      }
      if (bulk_publish) cache.prepared_addresses(mapping[l], addresses, pending_experts);
      else for (int e = 0; e < experts; ++e) addresses[e] = cache.prepared_address(mapping[l][e]);
      const bool changed = dsv41_detail::update_paged_binding_table(
          std::span<uint64_t>(host_tables + l * words, words), addresses,
          [hidden, inter, scale_group, nibbles = cache.memory().mx_packed_scales()](const uint8_t* address) {
            const auto p = moe_fp4_packed_view(const_cast<uint8_t*>(address), hidden, inter, scale_group, nibbles);
            return std::array<uint64_t, 6>{reinterpret_cast<uintptr_t>(p.w13),
                reinterpret_cast<uintptr_t>(p.s13), reinterpret_cast<uintptr_t>(p.g13),
                reinterpret_cast<uintptr_t>(p.w2), reinterpret_cast<uintptr_t>(p.s2),
                reinterpret_cast<uintptr_t>(p.g2)};
          }, first);
      if (changed) changed_layers.push_back(l);
    }
    const auto built = profile_publish ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
    // Adjacent dirty layers share a transfer. Unchanged layers retain the
    // previous device table; the first publication initializes every layer.
    for (size_t i = 0; i < changed_layers.size();) {
      const int begin = changed_layers[i++];
      int end = begin + 1;
      while (i < changed_layers.size() && changed_layers[i] == end) { ++i; ++end; }
      const size_t bytes = (end - begin) * words * sizeof(uint64_t);
      DGPP_CUDA_OK(cudaMemcpyAsync(tables + begin * words, host_tables + begin * words,
                                  bytes, cudaMemcpyHostToDevice, graph_entry ? graph_entry : service));
      transferred += bytes;
    }
    // Revision changes may also enqueue payload mutations. Preserve their
    // visibility to consumers even when the final pointer values are unchanged.
    if (!graph_entry && (!pending_experts || !release_mailboxes)) DGPP_CUDA_OK(cudaStreamSynchronize(service));
    if (profile_publish) {
      ++publish_calls;
      publish_build_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(built-started).count();
      publish_transfer_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now()-built).count();
      publish_bytes += transferred;
    }
    published_revision = cache.prepared_revision();
  }
};

namespace {
std::string_view mx_packet_mode() {
  const auto* value = std::getenv("DGPP_MX_PACKET");
  return value ? std::string_view(value) : std::string_view{};
}
expert::PacketDirect mx_packet_direct_mode() {
  const auto* value = std::getenv("DGPP_MX_PACKET_DIRECT");
  const std::string_view mode = value ? value : "";
  if (mx_direct::flat_prebound_requested() && (mx_packet_mode() != "1" || mode != "b12x"))
    throw std::invalid_argument("DGPP_MX_PACKET_FLAT_PREBOUND requires DGPP_MX_PACKET=1 and DGPP_MX_PACKET_DIRECT=b12x");
  if (mode.empty() || mode == "0") return expert::PacketDirect::kOff;
  if (mx_packet_mode() != "1") throw std::invalid_argument("DGPP_MX_PACKET_DIRECT requires DGPP_MX_PACKET=1");
  if (mode == "v1" || mode == "1") return expert::PacketDirect::kV1;
  if (mode == "b12x") return expert::PacketDirect::kB12x;
  throw std::invalid_argument("DGPP_MX_PACKET_DIRECT must be 0, v1 or b12x");
}
std::string paging_image_path(const Dsv41ExpertPaging& paging, int rank, int world, bool page_drafts) {
  return (std::filesystem::path(paging.image_directory) /
      ("tp" + std::to_string(world) + "-rank" + std::to_string(rank) +
       "-chunk" + std::to_string(paging.chunk_intermediate) + "-draft" + std::to_string(page_drafts) + ".experts")).string();
}
expert::StoreIdentity paging_identity(const Dsv41TextConfig& cfg, int rank, int world,
                                      const Dsv41ExpertPaging& paging) {
  expert::StoreIdentity id;
  id.format = cfg.experts_nvfp4 ? expert::Format::kNvfp4 : expert::Format::kMxfp4;
  id.hidden = cfg.hidden_size;
  id.intermediate = cfg.moe_intermediate_size;
  id.native_mx = paging.native_mx_image;
  const auto mode = mx_packet_mode();
  id.mx_packet = mode == "1" || mode == "admit";
  id.mx_direct_tiles = mx_packet_direct_mode() == expert::PacketDirect::kB12x;
  id.chunk_intermediate = id.native_mx ? id.intermediate / world : paging.chunk_intermediate;
  id.rank = static_cast<uint32_t>(rank);
  id.world = static_cast<uint32_t>(world);
  return id;
}
expert::CacheConfig paging_cache_config(const Dsv41TextConfig& cfg, int rank, int world,
    const Dsv41ExpertPaging& paging, bool mtp) {
  auto cache = paging.cache;
  cache.packet_direct = mx_packet_direct_mode();
  cache.packet_native_admission = mx_packet_mode() == "admit";
  if (const char* classes = std::getenv("DGPP_MX_PACKET_SIZE_CLASSES"))
    cache.packet_size_classes = mx_packet_mode() == "1" && std::string_view(classes) == "1";
  cache.packed_fp4 = sm12x_moe_enabled(cfg.hidden_size,
      cfg.moe_intermediate_size / world, cfg.n_routed_experts, cfg.num_experts_per_tok);
  const char* packed = std::getenv("DGPP_MX_PACKED_SCALES");
  cache.reads.require_mx_nibbles = packed && std::atoi(packed) != 0;
  if (const char* batch = std::getenv("DGPP_EXPERT_ADJACENT_READS"))
    cache.reads.adjacent_records = std::stoi(batch);
  if (const char* batch = std::getenv("DGPP_EXPERT_PREFILL_ADJACENT_READS"))
    cache.reads.prefill_adjacent_records = std::stoi(batch);
  if (mtp) {
    auto resident = cfg, descriptors = cfg;
    resident.runtime_page_experts = false;
    descriptors.runtime_page_experts = true;
    descriptors.runtime_resident_draft_experts = false;
    uint64_t draft_bytes = 0;
    for (int layer = cfg.num_hidden_layers; layer < cfg.max_layer(); ++layer)
      draft_bytes += Dsv41LayerStream::layer_bytes(resident, layer, rank, world) -
          Dsv41LayerStream::layer_bytes(descriptors, layer, rank, world);
    if (draft_bytes >= cache.planner.budget_bytes)
      throw std::invalid_argument("Dsv41Model: expert budget cannot cover resident DSpark draft experts");
    cache.planner.budget_bytes -= draft_bytes;
  }
  return cache;
}
Dsv41TextConfig paging_config(const Dsv41TextConfig& source, Dsv41Residency residency,
    const Dsv41ExpertPaging* paging, int rank, int world, bool mtp, expert::CacheMemory* memory_plan = nullptr) {
  auto cfg = source;
  if (const char* mode = std::getenv("DGPP_EXL3_GLOBAL_LRU");
      mode && (std::string_view(mode) == "1" || std::string_view(mode) == "decode75")) {
    if (paging || !cfg.weights_exl3 || cfg.exl3_image_rank != rank || world != 2 ||
        residency != Dsv41Residency::Resident || !cfg.exl3_stage_demands ||
        !expert::paged_exl3_decode() || !expert::direct_exl3_prefill())
      throw std::invalid_argument("EXL3 global LRU requires prepared TP2 weights and direct prefill and paged decode");
    cfg.exl3_global_lru = true;
    cfg.exl3_protect_decode = std::string_view(mode) == "decode75";
  }
  if (!paging) {
    if (cfg.runtime_page_experts)
      throw std::invalid_argument("Dsv41Model: runtime_page_experts requires explicit cache options");
    return cfg;
  }
  if (residency != Dsv41Residency::Resident || cfg.weights_exl3 || cfg.fp4_block_size != 32 ||
      cfg.num_hidden_layers <= 0 || cfg.n_routed_experts <= 0 ||
      (mtp && (cfg.num_nextn_predict_layers <= 0 || cfg.dspark_n_routed_experts <= 0)) ||
      paging->image_directory.empty() || !paging->adapt_every_routes || rank < 0 || world <= 0)
    throw std::invalid_argument("Dsv41Model: expert paging needs a resident native-FP4 backbone and bounded cache options");
  const auto id = paging_identity(cfg, rank, world, *paging);
  const auto cache = paging_cache_config(cfg, rank, world, *paging, mtp);
  const size_t population = static_cast<size_t>(cfg.num_hidden_layers) * cfg.n_routed_experts;
  expert::MxPacketSizes packets;
  if (id.mx_packet) {
    const auto path = dsv41_expert_image_path(paging_image_path(*paging, rank, world, false), id.native_mx, true,
                                              id.mx_direct_tiles);
    packets = expert::ExpertStore::plan_packet_sizes(path, id, population, cache.packet_size_classes);
  }
  const auto memory = expert::expert_cache_memory(id, cache, packets);
  if (memory_plan) *memory_plan = memory;
  const auto chunks = expert::partition(id.hidden, id.intermediate, id.world, id.rank, id.chunk_intermediate, id.format);
  auto planner_cfg = cache.planner;
  memory.set_planner_budget(planner_cfg);
  // Validate the entire model's rounded fractional floor before the loader
  // allocates even its backbone, not just one layer's expert population.
  expert::ResidencyPlanner planner(planner_cfg, std::vector<expert::ExpertSpec>(population,
      expert::ExpertSpec{std::vector<uint64_t>(chunks.size(), memory.cache_slot_bytes), 1.0}));
  cfg.runtime_page_experts = true;
  cfg.runtime_resident_draft_experts = mtp;
  return cfg;
}
}

// ---------------------------------------------------------------------------
// The shapes.
// ---------------------------------------------------------------------------
Csa2Config Dsv41Model::csa2_config(const Dsv41TextConfig& cfg, int tp_world) {
  Csa2Config c;
  c.hidden = cfg.hidden_size;
  c.q_lora = cfg.q_lora_rank;
  c.o_lora = cfg.o_lora_rank;
  c.num_heads = cfg.num_attention_heads;
  c.o_groups = cfg.o_groups;
  c.index_heads = cfg.index_n_heads;
  c.index_topk = cfg.index_topk;
  if (const char* splits = std::getenv("DGPP_CSA2_PREFILL_SPLITS")) {
    const std::string value(splits);
    if (value != "1" && value != "2" && value != "4")
      throw std::invalid_argument("DGPP_CSA2_PREFILL_SPLITS must be 1, 2 or 4");
    c.prefill_splits = value[0] - '0';
  }
  c.candidate_block = cfg.candidate_block_size > 0 ? cfg.candidate_block_size : 8;
  c.candidate_blocks = cfg.candidate_topk_blocks > 0 ? cfg.candidate_topk_blocks : 2048;
  c.window = cfg.sliding_window;
  c.ring_slots = std::max(kRingSlots, cfg.sliding_window + cfg.runtime_eager_verify_rows);
  c.block_tokens = kBlockTokens;
  c.eps = cfg.rms_norm_eps;
  c.tp = tp_world;
  c.exl3 = cfg.weights_exl3;
  Csa2Config::validate(c);
  return c;
}

Csa2PoolShape Dsv41Model::pool_shape(const Dsv41TextConfig& cfg, int max_requests, int64_t cache_tokens) {
  Csa2PoolShape s;
  if (cfg.runtime_eager_verify_rows <= 0 || cfg.runtime_eager_verify_rows > kMaxEagerVerifyRows)
    throw std::invalid_argument("DSpark verification row limit outside the supported range");
  s.layers = cfg.max_layer() + cfg.loop_visits();
  int tails = 0;
  for (const int l : cfg.kv_source_layer_ids) {
    s.cache_ratio.push_back(cfg.compress_ratio(l));
    if (cfg.compress_ratio(l) == 2) ++tails;
  }
  s.tail_ordinals = tails;
  s.max_requests = max_requests;
  s.token_slots = cache_tokens;
  s.block_tokens = kBlockTokens;
  s.ring_slots = std::max(kRingSlots, cfg.sliding_window + cfg.runtime_eager_verify_rows);
  return s;
}

size_t Dsv41Model::kv_block_bytes_static(const Dsv41TextConfig& cfg) {
  const auto bytes = [&](int64_t tokens) {
    const Csa2PoolShape s = pool_shape(cfg, 1, tokens);
    size_t total = 0;
    for (const int r : s.cache_ratio) {
      const size_t slots = static_cast<size_t>(tokens / s.block_tokens) * static_cast<size_t>(s.block_tokens / r);
      total += slots * latent_row_bytes(Csa2StatePool::kMainFormat, kCsa2Latent) + slots * kCsa2IndexDim +
               slots * sizeof(float);
    }
    return total;
  };
  return bytes(2 * kBlockTokens) - bytes(kBlockTokens);
}

int Dsv41Model::cache_ordinal(int layer) const { return cache_ord_[static_cast<size_t>(layer)]; }
int Dsv41Model::tail_ordinal(int layer) const { return tail_ord_[static_cast<size_t>(layer)]; }

// ---------------------------------------------------------------------------
// Construction.
// ---------------------------------------------------------------------------
Dsv41Model::Dsv41Model(const Dsv41TextConfig& cfg, const std::string& checkpoint_dir,
                       int max_tokens, int64_t max_cache_tokens, Dsv41Residency residency,
                       BoundaryReducer* boundary, int tp_rank, int tp_world, int max_requests,
                       bool mtp, int decode_rows, bool serving_logits, const Dsv41ExpertPaging* expert_paging,
                       bool collect_prefill_routes)
    : cfg_(paging_config(cfg, residency, expert_paging, tp_rank, tp_world, mtp)),
      loader_(cfg_, checkpoint_dir, tp_rank, tp_world, residency,
              tp_world > 1 ? Dsv41HeadSharding::VocabSharded : Dsv41HeadSharding::Full,
              mtp && residency == Dsv41Residency::Resident),
      world_(tp_world) {
  if (max_tokens <= 0) throw std::invalid_argument("Dsv41Model: max_tokens must be positive");
  if (mtp) {
    if (cfg_.num_nextn_predict_layers < 1 || cfg_.dspark_target_layer_ids.empty())
      throw std::invalid_argument("Dsv41Model: mtp needs the DSpark draft stages and target layers");
    if (cfg_.dspark_block_size < 1 || cfg_.dspark_block_size > Csa2Layer::kMaxDraftBlock ||
        cfg_.dspark_block_size > kSpecRows - 1)
      throw std::invalid_argument("Dsv41Model: dspark_block_size must be in [1, min(kMaxDraftBlock, kSpecRows - 1)]");
    if (cfg_.dspark_markov_rank < 1 || cfg_.dspark_markov_rank > 512 || cfg_.dspark_noise_token_id < 0 ||
        cfg_.dspark_noise_token_id >= cfg_.vocab_size)
      throw std::invalid_argument("Dsv41Model: the DSpark Markov rank or noise token is out of range");
    for (const int l : cfg_.dspark_target_layer_ids)
      if (l < 0 || l >= cfg_.num_hidden_layers) throw std::invalid_argument("Dsv41Model: a DSpark target layer is out of range");
    targets_ = static_cast<int>(cfg_.dspark_target_layer_ids.size());
  }
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument("Dsv41Model: max_requests must be in [1, kPickMaxRequests]");
  if (max_requests > decode_rows_cap() || decode_rows > decode_rows_cap())
    throw std::invalid_argument("Dsv41Model: the decode batch is bounded at " + std::to_string(decode_rows_cap()) +
                                " rows: max_requests and decode_rows must not exceed it");
  if ((tp_world > 1) != (boundary != nullptr))
    throw std::invalid_argument("Dsv41Model: a boundary reducer is required exactly when tp_world > 1");
  init_stream();
  loader_.set_reader_stream(stream_);
  log_memory_ledger("dsv41: loader opened");
  const int H = cfg_.hidden_size;
  std::shared_ptr<expert::ExpertStore> expert_store;
  if (expert_paging) {
    const bool page_drafts = mtp && !cfg_.runtime_resident_draft_experts;
    std::filesystem::create_directories(expert_paging->image_directory);
    const auto image = paging_image_path(*expert_paging, tp_rank, tp_world, page_drafts);
    const auto id = paging_identity(cfg_, tp_rank, tp_world, *expert_paging);
    expert_store = loader_.prepare_expert_image(image, expert_paging->chunk_intermediate, page_drafts,
                                               expert_paging->io_mode, id.native_mx, id.mx_packet, id.mx_direct_tiles,
                                               expert_paging->source_sha256);
    if (id.mx_packet)
      DGPP_LOG_INFO("dsv41: using MX packet archive, {} compressed TP shards", expert_store->records().size());
    else if (id.native_mx)
      DGPP_LOG_INFO("dsv41: using native MX expert image, {} prepared TP shards", expert_store->records().size());
  }
  globals_ = loader_.load_globals();
  embed_sharded_ = globals_.embed_vocab_count < cfg_.vocab_size;
  if (embed_sharded_ && boundary == nullptr)
    throw std::invalid_argument("Dsv41Model: a vocab-sharded embedding needs the boundary reducer (world > 1)");
  // The Engram tables and their constants: mapped before the sources go.
  const bool has_engram = !cfg_.engram_layer_ids.empty();
  if (has_engram) {
    sidecar_ = dsv41_load_engram_sidecar_for(checkpoint_dir, cfg_, Dsv41LayerStream::engram_source_dir());
    (void)loader_.load_engram_tables(&sidecar_);
  }
  if (residency == Dsv41Residency::Resident) {
    for (int l = 0; l < (mtp ? cfg_.max_layer() : cfg_.num_hidden_layers); ++l) (void)loader_.load_layer(l);
    loader_.release_sources();
  }
  if (expert_paging) {
    const auto cache_config = paging_cache_config(cfg_, tp_rank, tp_world, *expert_paging, mtp);
    expert_cache_ = std::make_unique<expert::ExpertCache>(expert_store,
        cache_config, expert::cuda_cache_storage(expert_store->identity(), stream_, cache_config.packed_fp4),
        expert::linux_expert_resource_sampler(expert_paging->image_directory));
    expert_cache_->initialize();
    expert_adapt_every_routes_ = expert_paging->adapt_every_routes;
    expert_cache_map_.resize(static_cast<size_t>(cfg_.max_layer()));
    for (int l = 0; l < (mtp && !cfg_.runtime_resident_draft_experts ? cfg_.max_layer() : cfg_.num_hidden_layers); ++l)
      expert_cache_map_[l].resize(static_cast<size_t>(cfg_.is_draft(l) ? cfg_.dspark_n_routed_experts : cfg_.n_routed_experts));
    const auto& population = expert_cache_->experts();
    for (size_t e = 0; e < population.size(); ++e)
      expert_cache_map_[population[e].layer][population[e].expert] = e;
    // Fold overlap has an all-resident expert-table contract. Paging starts
    // with the ordinary eager walk and model-stream transfers at boundaries.
    fold_overlap_ = false;
    const auto& memory = expert_cache_->memory();
    DGPP_LOG_INFO("dsv41 expert cache: budget={} cache_slots={} cache_bytes={} execution={}x{} staging={} unallocated={}",
        memory.budget_bytes, memory.cache_slots, memory.cache_pool_bytes(), memory.execution_slots,
        memory.execution_slot_bytes, memory.staging_bytes, memory.unallocated_bytes);
    if (memory.packet_native_bytes)
      DGPP_LOG_INFO("dsv41 MX packets: rank={} resident_layout={} pool_bytes={} max_stride={} decoded_V2_per_expert={} "
                    "execution_scratch={} pinned_reads={} resident_draft_bytes={}",
          tp_rank, memory.packet_native_admission ? "native_v2" : "compressed",
          memory.cache_pool_bytes(), memory.cache_slot_bytes, memory.packet_native_bytes,
          memory.execution_slots * memory.execution_slot_bytes, memory.staging_bytes,
          expert_paging->cache.planner.budget_bytes - cache_config.planner.budget_bytes);
    if (memory.packet_pool.enabled())
      DGPP_LOG_INFO("dsv41 MX packet size classes: small_slots={} small_stride={} large_slots={} large_stride={}",
          memory.packet_pool.small_slots, memory.packet_pool.small_stride,
          memory.packet_pool.large_slots, memory.packet_pool.large_stride);
    if (expert_cache_->packed_fp4())
      DGPP_LOG_INFO("dsv41 experts: b12x SM121 W4A16, BF16 activations, FP32 slots, capacity {}, graph/shared lane enabled",
                    Sm12xMoe::kCapacity);
  }
  log_memory_ledger("dsv41: layers resident, sources released");
  {
    SessionParams sp;
    sp.max_tokens = max_tokens;
    sp.max_cache_tokens =
        ((std::max<int64_t>(max_cache_tokens, max_tokens) + kBlockTokens - 1) / kBlockTokens) * kBlockTokens;
    sp.rank = tp_rank;
    sp.world = tp_world;
    sp.boundary = boundary;
    sp.max_requests = max_requests;
    sp.decode_rows = decode_rows;
    sp.logits_rows = compact_logits_rows(serving_logits, decode_rows, max_requests);
    sp.mtp = mtp;
    sp.vocab_size = cfg_.vocab_size;
    sp.hidden = H;
    sp.lm_vocab_begin = globals_.lm_vocab_begin;
    sp.lm_vocab_count = globals_.lm_vocab_count > 0 ? globals_.lm_vocab_count : cfg_.vocab_size;
    sp.max_position_embeddings = cfg_.max_position_embeddings;
    sp.block_tokens = kBlockTokens;
    sp.snapshot_align = kBlockTokens;  // a whole block of the ratio-1 cache (two of the ratio-2 caches')
    // A sub-block cut (align 2, to cache prompts shorter than a block) is
    // deferred: the partial-block copy lands on the CSA2 state pool, a
    // second paged pool the scheduler's block reservation does not size,
    // so a sub-block snapshot under real load acquires a block the pool
    // still needs and a later kernel writes out of range (surfaced at
    // reset_request's ring memset on the four-slot plain world, 2026-09-14).
    // The fix is to size the CSA2 pool's snapshot headroom; the plan §8.
    sp.draft_width = mtp ? targets_ * H : H;  // the draft window holds [h_t1 | h_t2 | h_t3] per row
    sp.eos = static_cast<int32_t>(cfg_.eos_token_id);
    init_session(sp);
  }
  if (max_decode_rows_ > decode_rows_cap())
    throw std::logic_error("Dsv41Model: the session core widened the decode batch past the family's cap");
  gemm_ws_bytes_ = std::max<size_t>(64u << 20, gemm_.query_workspace_bytes(max_tokens_, lm_vocab_count_, H, DType::BF16));
  gemm_ws_ = dev_alloc<char>(gemm_ws_bytes_);
  if (cfg_.weights_exl3) {
    // The EXL3 GEMV's own workspace for the head and the DSpark main
    // projection (its arrival counters must start at zero and stay the
    // launcher's: the cuBLASLt workspace above is written by cuBLASLt).
    exl3_ws_bytes_ = std::max(exl3_gemm_ws_bytes_for(lm_vocab_count_, H),
                              exl3_gemm_ws_bytes_for(H, std::max(1, targets_) * H));
    exl3_ws_ = dev_alloc<char>(exl3_ws_bytes_);
    DGPP_CUDA_OK(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_));
  }
  gemm_.set_decode_rows(max_decode_rows_);
  const Dsv41LocalGeometry& geo = loader_.geometry();
  // Each rank may have a different resident set. A fully resident prepared
  // rank must still replay the same TP segment as its peer.
  exl3_paged_decode_ = expert::paged_exl3_decode() && tp_world == 2 && cfg_.exl3_image_rank == tp_rank &&
      residency == Dsv41Residency::Resident && cfg_.n_routed_experts == PagedGraphs::experts &&
      cfg_.num_experts_per_tok == 6;
  if (const char* mode = std::getenv("DGPP_EXL3_BATCH_PROMOTION_COPY");
      exl3_paged_decode_ && mode && std::string_view(mode) == "1") {
    // Force the same copy launch before any target graph can wait on it.
    // The zeroed startup workspace is available on both TP ranks.
    if (!exl3_ws_ || exl3_ws_bytes_ < 32)
      throw std::logic_error("EXL3 promotion copy preload requires startup workspace");
    auto* scratch = reinterpret_cast<uint8_t*>(exl3_ws_);
    Exl3CopyBatch copy{};
    copy.count = 1;
    copy.ranges[0] = {scratch, scratch + 16, 16};
    launch_exl3_copy(copy, nullptr);
    DGPP_CUDA_OK(cudaStreamSynchronize(nullptr));
    DGPP_LOG_INFO("EXL3 startup: preloaded batched promotion copy");
  }
  if (const size_t bytes = cfg_.exl3_stage_bytes()) {
    if (cfg_.exl3_request_window_seconds || cfg_.exl3_global_lru) {
      if (residency != Dsv41Residency::Resident)
        throw std::invalid_argument("adaptive EXL3 residency requires a resident TP backbone");
      const size_t experts = cfg_.n_routed_experts;
      const char* frequency = std::getenv("DGPP_EXL3_DECODE_FREQUENCY");
      const bool decode_frequency = frequency && std::string_view(frequency) == "1";
      if (const char* path = std::getenv("DGPP_EXL3_RESIDENCY_TRACE"); path && *path) {
        exl3_residency_trace_ = std::make_unique<std::ofstream>(
            std::string(path) + ".r" + std::to_string(rank_) + ".bin", std::ios::binary);
        const uint64_t header[] = {uint64_t(cfg_.num_hidden_layers), experts,
            uint64_t(cfg_.exl3_request_window_seconds), uint64_t(decode_frequency)};
        auto& trace = *exl3_residency_trace_;
        const char* global_format = cfg_.exl3_protect_decode ? "DGEXDPR1" : "DGEXLRU1";
        trace.write(cfg_.exl3_global_lru ? global_format : "DGEXRSD1", 8);
        trace.write(reinterpret_cast<const char*>(header), sizeof(header));
        if (cfg_.exl3_global_lru) {
          const uint64_t limits[] = {uint64_t(sysconf(_SC_PAGESIZE)), bytes};
          trace.write(reinterpret_cast<const char*>(limits), sizeof(limits));
        }
        trace.write(reinterpret_cast<const char*>(cfg_.exl3_mapped.data()), cfg_.exl3_mapped.size());
        if (!trace) throw std::runtime_error("EXL3 residency trace: failed to write header");
      }
      if (cfg_.exl3_global_lru) {
        int device, host_tables, pageable;
        DGPP_CUDA_OK(cudaGetDevice(&device));
        DGPP_CUDA_OK(cudaDeviceGetAttribute(&host_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device));
        DGPP_CUDA_OK(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device));
        if (!host_tables || !pageable || !exl3_paged_decode_)
          throw std::runtime_error("EXL3 global LRU requires coherent host page tables and paged target graphs");
        std::vector<size_t> sizes;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) sizes.push_back(cfg_.exl3_target_expert_bytes(l));
        exl3_global_ = std::make_unique<expert::Exl3GlobalArena>(cfg_.exl3_mapped, std::move(sizes),
            experts, sysconf(_SC_PAGESIZE), bytes, exl3_residency_trace_.get(), cfg_.exl3_protect_decode);
        expert::Exl3PrefillReader reader;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l)
          GlmMoeLayer::seed_global_exl3(moe_view(loader_.load_layer(l).moe), experts, reader);
        DGPP_LOG_INFO("EXL3 global LRU: seeded {} physical bytes, limit {} including staged reads",
                      exl3_global_->policy.backed_bytes(), exl3_global_->policy.limit());
        if (cfg_.exl3_protect_decode)
          DGPP_LOG_INFO("EXL3 global LRU: two decode visits earn protection, 75% byte cap, 64 prefill candidates");
      } else {
        for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer)
          exl3_residency_.emplace_back(std::span(cfg_.exl3_mapped).subspan(layer * experts, experts),
                                       std::chrono::seconds(cfg_.exl3_request_window_seconds),
                                       decode_frequency, exl3_residency_trace_.get(), layer);
      }
    }
    if (!exl3_global_ && expert::direct_exl3_staging()) {
      // Regular, page-aligned memory can be pinned by both O_DIRECT and CUDA.
      void* slab = nullptr;
      const size_t align = sysconf(_SC_PAGESIZE);
      exl3_retained_slot_bytes_ = exl3_retained_slot_bytes(cfg_, tp_world, residency);
      exl3_retained_offset_ = (bytes + align - 1) / align * align;
      const size_t rounded = exl3_retained_offset_ + exl3_retained_slot_bytes_ * expert::Exl3RetainedSlots::capacity;
      if (posix_memalign(&slab, align, rounded)) throw std::bad_alloc();
      const auto rc = cudaHostRegister(slab, rounded, cudaHostRegisterMapped);
      if (rc != cudaSuccess) { std::free(slab); DGPP_CUDA_OK(rc); }
      exl3_stage_host_ = static_cast<uint8_t*>(slab);
    } else if (!exl3_global_) {
      DGPP_CUDA_OK(cudaHostAlloc(&exl3_stage_host_, bytes, cudaHostAllocMapped));
    }
    if (exl3_stage_host_) DGPP_CUDA_OK(cudaHostGetDevicePointer(&exl3_stage_device_, exl3_stage_host_, 0));
  }
  moe_cfg_ = cfg_.moe_config(static_cast<int>(geo.local_inter), /*draft=*/false);
  moe_cfg_.mx_packed_scales = expert_cache_ && expert_cache_->memory().mx_packed_scales();
  if (expert_cache_) moe_cfg_.packet_direct = expert_cache_->memory().packet_direct;
  if (mtp) draft_moe_cfg_ = cfg_.moe_config(static_cast<int>(geo.local_inter), /*draft=*/true);
  mhc_cfg_.hc_mult = cfg_.hc_mult;
  mhc_cfg_.hidden = H;
  mhc_cfg_.sinkhorn_iters = cfg_.hc_sinkhorn_iters;
  mhc_cfg_.hc_eps = cfg_.hc_eps;
  mhc_cfg_.norm_eps = cfg_.rms_norm_eps;
  GlmMhcConfig::validate_config(mhc_cfg_);
  csa2_cfg_ = csa2_config(cfg_, tp_world);
  // The decode form of every dense bf16/fp8 site (the csa2 projections, the
  // engram wkv, the draft's main_proj, the lm head): the streaming
  // tensor-core GEMM unless the environment asks for the GEMV chunks (an
  // A/B switch: the two forms are tolerance-equal, not bitwise, and a
  // request's rows must meet the same form batched and alone).
  dense_mma_ = std::getenv("DGPP_DSV41_DENSE_GEMV") == nullptr;
  if (const char* value = std::getenv("DGPP_DSV41_PAGED_DRAFT_GRAPH"))
    resident_draft_graphs_ = value[0] == '1' && (cfg_.runtime_resident_draft_experts || exl3_paged_decode_);
  if (const char* value = std::getenv("DGPP_DSV41_EARLY_DRAFT_INPUT")) {
    const std::string_view mode(value);
    if (mode != "0" && mode != "1" && mode != "2")
      throw std::invalid_argument("DGPP_DSV41_EARLY_DRAFT_INPUT requires 0, 1 or 2");
    if (mtp && residency == Dsv41Residency::Resident && !cfg_.weights_exl3 && dense_mma_)
      early_draft_input_ = mode.front() - '0';
  }
  if (const char* value = std::getenv("DGPP_DSV41_DRAFT_CANDIDATES")) {
    draft_candidates_enabled_ = std::string_view(value) == "1";
    batch_draft_candidates_enabled_ = std::string_view(value) == "2";
  }
  if (const char* value = std::getenv("DGPP_DSV41_FUSED_ROLLBACK"))
    fused_rollback_ = std::string_view(value) == "1";
  if (const char* value = std::getenv("DGPP_DSV41_ASYNC_DRAFT_APPEND")) {
    const std::string_view mode(value);
    if (mode != "0" && mode != "1" && mode != "2")
      throw std::invalid_argument("DGPP_DSV41_ASYNC_DRAFT_APPEND requires 0, 1 or 2");
    async_draft_append_ = mode.front() - '0';
  }
  if (const char* value = std::getenv("DGPP_DSV41_PICK_PREFETCH_MIB")) {
    unsigned mib = 0;
    const char* end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, mib);
    if (result.ec != std::errc{} || result.ptr != end || mib > 64)
      throw std::invalid_argument("DGPP_DSV41_PICK_PREFETCH_MIB requires 0..64");
    draft_pick_prefetch_bytes_ = size_t{mib} << 20;
  }
  if (const char* value = std::getenv("DGPP_DSV41_PAGED_GRAPH_TAIL")) paged_graph_tail_ = value[0] == '1';
  if (const char* value = std::getenv("DGPP_DSV41_PAGED_BATCH_VERIFY"))
    paged_batch_verify_ = std::string_view(value) == "1";
  if (const char* value = std::getenv("DGPP_DSV41_PAGED_ASYNC_PROLOGUE")) paged_async_prologue_ = value[0] == '1';
  if (const char* value = std::getenv("DGPP_DSV41_PAGED_PDL")) {
    const std::string_view mode(value);
    paged_pdl_ = s_default_paged_pdl && (mode == "1" || mode == "2");
    paged_woa_lead_ = s_default_paged_pdl && (mode == "2" || mode == "3");
  }
  if (boundary_) boundary_->bind_stream(stream_);  // the stream-ordered reducer's stream (plan D9)
  csa2_cfg_.dense_mma = dense_mma_;
  gemm_.set_decode_mma(dense_mma_);
  // The mHC dots take the tiled form at every prefill row count: a row's
  // collapse coefficients are then one chain whatever rows share the
  // launch, and a prompt prefilled in a group (session_prefill_group) is
  // bitwise the prompt alone (the vector form under 16 rows was not).
  mhc_set_tile_min_tokens(1);
  // The layer -> cache / tail ordinals.
  cache_ord_.assign(static_cast<size_t>(cfg_.max_layer()), -1);
  tail_ord_.assign(static_cast<size_t>(cfg_.max_layer()), -1);
  {
    std::vector<int> tail_of_source(cfg_.kv_source_layer_ids.size(), -1);
    int t = 0;
    for (size_t i = 0; i < cfg_.kv_source_layer_ids.size(); ++i)
      if (cfg_.compress_ratio(cfg_.kv_source_layer_ids[i]) == 2) tail_of_source[i] = t++;
    tails_ = t;
    for (int l = 0; l < cfg_.max_layer(); ++l) {
      const int kv = cfg_.kv_source_of(l);
      if (kv < 0) continue;
      for (size_t i = 0; i < cfg_.kv_source_layer_ids.size(); ++i)
        if (cfg_.kv_source_layer_ids[i] == kv) {
          cache_ord_[static_cast<size_t>(l)] = static_cast<int>(i);
          if (cfg_.is_kv_source(l)) tail_ord_[static_cast<size_t>(l)] = tail_of_source[i];
        }
    }
  }
  // The pool and the CSA2 scratch.
  const int64_t slots = max_cache_tokens_;
  pool_.init(pool_shape(cfg_, max_requests_, slots));
  csa2_scratch_bytes_ = Csa2Layer::scratch_bytes(csa2_cfg_, max_tokens_, max_context_, max_decode_rows_, kDecodeSplit, kDotBudget);
  csa2_scratch_ = dev_alloc<char>(csa2_scratch_bytes_);
  log_memory_ledger("dsv41: pool and scratch");
  // The rotary tables: the window's (theta, no YaRN) and the compressed
  // layers' (compress theta with YaRN).
  {
    std::vector<float> win(32), comp(32);
    csa2_rope_inv_freq_host(cfg_.qk_rope_head_dim, cfg_.rope_theta, 0, cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow,
                            win.data());
    csa2_rope_inv_freq_host(cfg_.qk_rope_head_dim, cfg_.compress_rope_theta, cfg_.original_max_position_embeddings,
                            cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow, comp.data());
    inv_freq_window_ = dev_alloc<float>(32);
    inv_freq_compressed_ = dev_alloc<float>(32);
    DGPP_CUDA_OK(cudaMemcpy(inv_freq_window_, win.data(), 32 * 4, cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(cudaMemcpy(inv_freq_compressed_, comp.data(), 32 * 4, cudaMemcpyHostToDevice));
  }
  if (!cfg_.loop_adapter.empty()) recurrent_ = std::make_unique<Dsv41Recurrent>(cfg_, tp_rank, tp_world, max_tokens_);
  const size_t M = static_cast<size_t>(max_tokens_);
  const size_t R = static_cast<size_t>(max_requests_);
  const size_t rows = static_cast<size_t>(std::max(max_decode_rows_, max_tokens_));
  streams_a_ = dev_alloc<uint16_t>(M * 4 * H);
  streams_b_ = dev_alloc<uint16_t>(M * 4 * H);
  x_ = dev_alloc<uint16_t>(M * H);
  y_ = dev_alloc<uint16_t>(M * H);
  collapsed_ = dev_alloc<uint16_t>(M * H);
  post_bf16_ = dev_alloc<uint16_t>(M * 4);
  comb_bf16_ = dev_alloc<uint16_t>(M * 16);
  post_f32_ = dev_alloc<float>(M * 4);
  comb_f32_ = dev_alloc<float>(M * 16);
  pre_a_ = dev_alloc<float>(M * 4);
  pre_b_ = dev_alloc<float>(M * 4);
  one_hot_ = dev_alloc<float>(M * 4);
  mhc_logits_ = dev_alloc<float>(M * static_cast<size_t>(mhc_cfg_.coeff_rows()));
  mhc_counters_ = dev_alloc<int>(M);
  DGPP_CUDA_OK(cudaMemset(mhc_counters_, 0, M * sizeof(int)));
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&mhc_side_, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&mhc_fork_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&mhc_join_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&attn_side_, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&attn_fork_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&attn_join_, cudaEventDisableTiming));
  {
    std::vector<float> oh(M * 4, 0.0f);
    for (size_t t = 0; t < M; ++t) oh[t * 4] = 1.0f;
    DGPP_CUDA_OK(cudaMemcpy(one_hot_, oh.data(), oh.size() * 4, cudaMemcpyHostToDevice));
  }
  if (has_engram) {
    engram_ = std::make_unique<Dsv41EngramLayer>(cfg_, loader_.load_engram_tables(), sidecar_, max_tokens_, max_requests_);
    engram_->set_dense_mma(dense_mma_);
    engram_kv_ = dev_alloc<uint16_t>(M * 5 * H);
    d_ctx_ = dev_alloc<int32_t>(R * 4);
    spec_ctx_ = dev_alloc<int32_t>(rows * 4);
    std::vector<int32_t> pad(R * 4, sidecar_.pad_class);
    DGPP_CUDA_OK(cudaMemcpy(d_ctx_, pad.data(), pad.size() * 4, cudaMemcpyHostToDevice));
  }
  if (tails_ > 0) spec_tails_ = dev_alloc<float>(static_cast<size_t>(tails_) * static_cast<size_t>(max_decode_rows_) * 2 * kCsa2Latent);
  {
    // The bounded prefill's tail and segment coefficients (window rows).
    const size_t win = static_cast<size_t>(cfg_.sliding_window);
    tail_streams_ = dev_alloc<uint16_t>(R * win * 4 * H);
    tail_move_ = dev_alloc<uint16_t>(win * 4 * H);
    tail_pre_ = dev_alloc<float>(R * win * 4);
    prefill_tails_.resize(R);
    seg_pre_ = dev_alloc<float>(win * 4);
    if (cfg_.sliding_window > max_tokens_)
      throw std::invalid_argument("Dsv41Model: max_tokens must cover the sliding window (the bounded prefill's segment)");
    const int dec0 = cfg_.decoder_first_layer();
    for (int l = dec0; l < cfg_.num_hidden_layers; ++l)
      if (cfg_.compress_ratio(l) > 1 || (cfg_.is_kv_source(l) && l != dec0))
        throw std::invalid_argument("Dsv41Model: the decoder (from the last kv source on) must read that source at ratio 1");
  }
  if (mtp) {
    const size_t W = static_cast<size_t>(targets_) * H;
    const size_t D = static_cast<size_t>(max_decode_rows_);
    const size_t block = static_cast<size_t>(cfg_.dspark_block_size);
    main_hidden_ = dev_alloc<uint16_t>(M * W);
    main_gather_ = dev_alloc<uint16_t>(D * W);
    main_x_ = dev_alloc<uint16_t>(std::max(M, D) * H);
    blk_pos_ = dev_alloc<int64_t>(D);
    blk_tok_ = dev_alloc<int64_t>(D);
    blk_req_ = dev_alloc<int32_t>(D);
    blk_spans_ = dev_alloc<int32_t>(D + 1);
    base_logits_ = dev_alloc<float>(D * static_cast<size_t>(lm_vocab_count_));
    if (mapped_draft_confidence()) {
      host_conf_ = pinned_alloc<float>(R * block);
      DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&conf_), host_conf_, 0));
    } else {
      conf_ = dev_alloc<float>(R * block);
    }
    d_draft_pos_ = dev_alloc<int64_t>(M);
    d_draft_req_ = dev_alloc<int32_t>(M);
    DGPP_CUDA_OK(cudaMemsetAsync(conf_, 0, R * block * 4, stream_));
  }
  if (collect_prefill_routes) {
    const size_t layers = static_cast<size_t>(cfg_.num_hidden_layers + cfg_.loop_visits());
    const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
    h_route_ids_ = pinned_alloc<int32_t>(layers * M * K);
    h_route_weights_ = pinned_alloc<float>(layers * M * K);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  // The lm head's 12-bit companion (engine.bf16_weights; bitwise the bf16
  // values): the tensor-core decode form reads 12 bits per weight through
  // it (mma_gemv.hpp's bf12 form, 2026-10-20; before that the companion
  // was packed and never read: the form took every width from the bf16
  // bytes) — the head is read twice per pass, the draft's base logits and
  // the verify's. The bf16 bytes stay resident for the prefill forms (the
  // tensor-core instance refuses the release). Before the draft head's
  // screen, which takes the companion when the bf16 bytes are gone.
  if (Bf12Companions::enabled() && globals_.lm_head != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    bf12_.pack_and_release(globals_.lm_head, lm_vocab_count_, cfg_.hidden_size, gemm_, stream_,
                           [&](const void* w) { return loader_.release_packed(-1, w); });
    bf12_.finish(gemm_, kBf12ExpandSlots);
    bf12_.log_summary(loader_.rank(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  if (mtp_ && !pack_markov() && cfg_.dspark_markov_rank % 8 == 0 && markov_cache_slots()) {
    markov_cache_.slots = markov_cache_slots();
    const size_t keys = size_t(markov_cache_.slots) * ((lm_vocab_count_ + 255) / 256);
    markov_cache_.keys = dev_alloc<int32_t>(keys);
    markov_cache_.biases = dev_alloc<float>(size_t(markov_cache_.slots) * lm_vocab_count_);
    DGPP_CUDA_OK(cudaMemsetAsync(markov_cache_.keys, 0xff, keys * sizeof(int32_t), stream_));
    DGPP_LOG_INFO("rank {} DSpark Markov bias cache: {} token rows", rank_, markov_cache_.slots);
  }
  if (mtp_ && pack_markov()) {
    const int rank = cfg_.dspark_markov_rank;
    const auto& last = draft_stage(cfg_.num_nextn_predict_layers - 1);
    if (!last.markov_head) throw std::runtime_error("DSpark Markov head is unbound");
    const size_t bytes = dsv41_markov_packed_bytes(lm_vocab_count_, rank);
    packed_markov_head_ = dev_alloc<uint16_t>(bytes / sizeof(uint16_t));
    dsv41_pack_markov_head(last.markov_head + size_t(lm_vocab_begin_) * rank, packed_markov_head_,
                          lm_vocab_count_, rank, stream_);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_LOG_INFO("rank {} packed DSpark Markov head: {} bytes, {} rows, {} coefficients", rank_, bytes, lm_vocab_count_, rank);
  }
  if (mtp_ && mx_draft_head_mode()) {
    if (!globals_.lm_head || loader_.residency() != Dsv41Residency::Resident ||
        bf12_.released() || cfg_.hidden_size % 64)
      throw std::invalid_argument("the MXFP8 vocabulary head needs resident BF16 rows and a hidden width divisible by 64");
    const int H = cfg_.hidden_size;
    const size_t values = size_t(lm_vocab_count_) * H;
    mx_draft_head_ = dev_alloc<uint8_t>(values + values / 32);
    if (verify_head_mode() != VerifyHead::Full)
      screen_tiles_ = dev_alloc<sample::Candidate>(size_t(max_decode_rows_) * dsv41_verify_tiles(lm_vocab_count_));
    if (mx_draft_head_mode() == 2)
      draft_block_max_ = dev_alloc<float>(size_t(max_requests_) * ((lm_vocab_count_ + 255) / 256));
    // Each row has its own K32 scales. Bound grid.y for a full-vocabulary rank.
    for (int row = 0; row < lm_vocab_count_; row += 16384) {
      const size_t offset = size_t(row) * H;
      launch_mxfp8_quantize_rows(globals_.lm_head + offset, H, std::min(16384, lm_vocab_count_ - row), H,
                                 mx_draft_head_ + offset, mx_draft_head_ + values + offset / 32, stream_);
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_LOG_INFO("rank {} MXFP8 draft head: {} bytes, near-maximum rescoring {}", rank_,
                  values + values / 32, draft_block_max_ != nullptr);
  }
  log_memory_ledger("dsv41: model ready");
  // The draft head's screen (engine.draft_head): from the served head, for
  // the decode drafts only; off (with a logged reason) when the setting or
  // the head's form says so.
  // (The EXL3 head has no bf16 bytes: the screen reads the bf16 / bf12
  // head alone and stays off — the draft takes the EXL3 head's logits.)
  if (mtp_ && globals_.lm_head != nullptr)
    draft_head_.init(draft_head_matrix(), max_decode_rows_, loader_.rank(), stream_, /*quiet=*/true);
}

void Dsv41Model::set_eager_draft_outputs(int depth, bool schedule, int batch_depth) {
  const char* setting = std::getenv("DGPP_DSV41_DRAFT_OUTPUTS");
  const std::string_view mode = setting ? setting : "full";
  if (mode != "full" && mode != "head" && mode != "confidence" && mode != "chain" && mode != "compact")
    throw std::invalid_argument("invalid DGPP_DSV41_DRAFT_OUTPUTS");
  eager_draft_head_rows_ = mode == "head" || mode == "compact" ? std::min(depth, cfg_.dspark_block_size) : 0;
  eager_draft_confidence_ = schedule || (mode != "confidence" && mode != "compact");
  eager_token_only_chain_ = mode == "compact" || mode == "chain";
  const char* batch = std::getenv("DGPP_DSV41_COMPACT_BATCH_DRAFT_HEAD");
  batch_draft_head_rows_ = batch_depth > 0 && batch && std::string_view(batch) == "1"
      ? std::min(batch_depth, cfg_.dspark_block_size) : 0;
}

int Dsv41Model::draft_head_rows_per_group(int groups) const {
  const int rows = groups == 1 ? eager_draft_head_rows_ : batch_draft_head_rows_;
  return rows ? rows : cfg_.dspark_block_size;
}

void Dsv41Model::normalize_head(int first, int count) {
  const int h = cfg_.hidden_size;
  const size_t offset = static_cast<size_t>(first) * h;
  launch_mhc_collapse_normed(cur_, pre_cur_, nullptr, cfg_.rms_norm_eps, collapsed_ + offset,
                             nullptr, mhc_cfg_, count, stream_);
  csa2_rmsnorm_bf16(collapsed_ + offset, h, globals_.final_norm, h_ + offset, h, count, h, cfg_.rms_norm_eps, stream_);
}

void Dsv41Model::head_logits(const uint16_t* h, int rows, float* out, cudaStream_t stream) {
  const int H = cfg_.hidden_size;
  if (globals_.lm_head_x.tiles != nullptr) {
    launch_exl3_gemm_f32(h, static_cast<size_t>(H), globals_.lm_head_x, out, rows, lm_vocab_count_, H, 0, stream,
                         exl3_ws_, exl3_ws_bytes_);
    return;
  }
  gemm_.matmul(h, globals_.lm_head, out, rows, lm_vocab_count_, H, DType::BF16, GemmOut::F32, static_cast<size_t>(H),
               gemm_ws_, gemm_ws_bytes_, stream);
}

void Dsv41Model::mx_head_logits(const uint16_t* h, int rows, float* out) {
  const int H = cfg_.hidden_size;
  launch_mma_gemv_fp8e8m0_f32(h, H, mx_draft_head_, mx_draft_head_ + size_t(lm_vocab_count_) * H,
                              out, rows, lm_vocab_count_, H, lm_vocab_count_, 0, 5, stream_);
}

bool Dsv41Model::screened_target_head() const {
  return screen_tiles_ && !exact_batch_head_ && verify_head_mode() == VerifyHead::Screen;
}

void Dsv41Model::target_head_logits(const uint16_t* h, int rows, float* out) {
  if (compact_verify_ && screened_target_head())
    mx_head_logits(h, rows, out);
  else
    head_logits(h, rows, out, stream_);
}

void Dsv41Model::target_tile_max(int rows) {
  if (screened_target_head())
    dsv41_rescore_verify_tiles(logits_, h_, globals_.lm_head, cfg_.hidden_size, rows, lm_vocab_count_,
                               lm_vocab_begin_, screen_tiles_, verify_maxima_, stream_);
  else
    dsv41_verify_tile_max(logits_, rows, lm_vocab_count_, lm_vocab_begin_, verify_maxima_, stream_);
}

void Dsv41Model::restore_full_target_logits() {
  // Every constrained row still gets the original scores when its local
  // winner is forbidden. Compute the original batch shape once for all rows.
  if (pending_full_head_rows_) {
    ++full_target_restores_;
    head_logits(h_, pending_full_head_rows_, logits_, stream_);
    pending_full_head_rows_ = 0;
  }
}

HeadMatrix Dsv41Model::draft_head_matrix() const {
  HeadMatrix m;
  m.bf16 = globals_.lm_head;
  m.bf12 = gemm_.bf12_lookup(globals_.lm_head);
  m.n = lm_vocab_count_;
  m.k = cfg_.hidden_size;
  return m;
}


Dsv41Model::~Dsv41Model() {
  if (full_target_restores_ || sparse_projected_rows_)
    DGPP_LOG_INFO("dsv41 target grammar: {} full head restorations, {} restricted row projections",
                  full_target_restores_, sparse_projected_rows_);
  if (stream_) (void)cudaStreamSynchronize(stream_);
  paged_graphs_.reset();
  cudaStreamSynchronize(stream_);
  expert_cache_.reset();
  for (cudaEvent_t e : ov_ev_)
    if (e) cudaEventDestroy(e);
  csa2_.reset();
  moe_.reset();
  engram_.reset();
  cudaFreeHost(h_verify_maxima_);
  cudaFree(gemm_ws_);
  if (exl3_stage_host_ && expert::direct_exl3_staging()) {
    cudaHostUnregister(exl3_stage_host_);
    std::free(exl3_stage_host_);
  } else if (exl3_stage_host_) cudaFreeHost(exl3_stage_host_);
  cudaFree(exl3_ws_);
  cudaFree(csa2_scratch_);
  cudaFree(inv_freq_window_);
  cudaFree(inv_freq_compressed_);
  cudaFree(streams_a_);
  cudaFree(streams_b_);
  cudaFree(x_);
  cudaFree(y_);
  cudaFree(collapsed_);
  cudaFree(post_bf16_);
  cudaFree(comb_bf16_);
  cudaFree(post_f32_);
  cudaFree(comb_f32_);
  cudaFree(pre_a_);
  cudaFree(pre_b_);
  cudaFree(one_hot_);
  cudaFree(mhc_logits_);
  cudaFree(mhc_counters_);
  if (mhc_join_) cudaEventDestroy(mhc_join_);
  if (mhc_fork_) cudaEventDestroy(mhc_fork_);
  if (mhc_side_) {
    cudaStreamSynchronize(mhc_side_);
    cudaStreamDestroy(mhc_side_);
  }
  if (attn_join_) cudaEventDestroy(attn_join_);
  if (attn_fork_) cudaEventDestroy(attn_fork_);
  if (attn_side_) {
    cudaStreamSynchronize(attn_side_);
    cudaStreamDestroy(attn_side_);
  }
  cudaFree(engram_kv_);
  cudaFree(d_ctx_);
  cudaFree(spec_ctx_);
  cudaFree(spec_tails_);
  cudaFree(tail_streams_);
  cudaFree(tail_move_);
  cudaFree(tail_pre_);
  cudaFree(seg_pre_);
  cudaFree(main_hidden_);
  cudaFree(main_gather_);
  cudaFree(main_x_);
  cudaFree(blk_pos_);
  cudaFree(blk_tok_);
  cudaFree(blk_req_);
  cudaFree(blk_spans_);
  cudaFree(mx_draft_head_);
  cudaFree(screen_tiles_);
  cudaFree(draft_block_max_);
  cudaFree(packed_markov_head_);
  cudaFree(markov_cache_.keys);
  cudaFree(markov_cache_.biases);
  cudaFree(base_logits_);
  if (host_conf_) cudaFreeHost(host_conf_);
  else cudaFree(conf_);
  cudaFree(d_draft_pos_);
  cudaFree(d_draft_req_);
  draft_moe_.reset();
  if (h_route_ids_) cudaFreeHost(h_route_ids_);
  if (h_route_weights_) cudaFreeHost(h_route_weights_);
}

// ---------------------------------------------------------------------------
// The memory plan.
// ---------------------------------------------------------------------------
Dsv41Model::MemoryPlan Dsv41Model::plan_memory(const Dsv41TextConfig& source_cfg, int max_tokens,
                                               int64_t max_cache_tokens, int tp_rank, int tp_world,
                                               Dsv41Residency residency, int max_requests, bool mtp,
                                               int decode_rows, bool serving_logits, const Dsv41ExpertPaging* expert_paging,
                                               bool collect_prefill_routes) {
  expert::CacheMemory memory;
  const auto cfg = paging_config(source_cfg, residency, expert_paging, tp_rank, tp_world, mtp, &memory);
  if (max_tokens <= 0) throw std::invalid_argument("plan_memory: max_tokens must be positive");
  if (mtp && (cfg.num_nextn_predict_layers < 1 || cfg.dspark_target_layer_ids.empty()))
    throw std::invalid_argument("plan_memory: mtp needs the DSpark draft stages and target layers");
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument("plan_memory: max_requests must be in [1, kPickMaxRequests]");
  if (max_requests > decode_rows_cap() || decode_rows > decode_rows_cap())
    throw std::invalid_argument("plan_memory: the decode batch is bounded at " + std::to_string(decode_rows_cap()) + " rows");
  const int rows = std::max({kDecodeRows, decode_rows, max_requests});
  const Dsv41HeadSharding head = tp_world > 1 ? Dsv41HeadSharding::VocabSharded : Dsv41HeadSharding::Full;
  const Dsv41LocalGeometry geo = Dsv41LocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const int64_t cache_tokens =
      ((std::max<int64_t>(max_cache_tokens, max_tokens) + kBlockTokens - 1) / kBlockTokens) * kBlockTokens;
  MemoryPlan plan;
  if (!cfg.loop_adapter.empty())
    plan.add("recurrent factors and workspace", Dsv41Recurrent::planned_bytes(cfg, tp_world, max_tokens));
  if (expert_paging) {
    plan.add("expert cache (bounded chunks, reconstruction slots, pinned I/O)",
             memory.allocated_bytes() - memory.staging_bytes, memory.staging_bytes);
    const auto* gpu_paging = std::getenv("DGPP_EXPERT_GPU_PAGING");
    if (memory.packet_direct != expert::PacketDirect::kOff && gpu_paging && gpu_paging[0] == '1') {
      const size_t layers = cfg.num_hidden_layers;
      const size_t bindings = layers * PagedGraphs::words * sizeof(uint64_t);
      plan.add("paged target graph (compressed bindings, pinned mirror and route mailboxes)", bindings,
               bindings + (layers + cfg.loop_visits()) * sizeof(ExpertDemand));
    }
  }
  plan.context_tokens = std::min<int64_t>(cache_tokens, cfg.max_position_embeddings);
  const size_t M = static_cast<size_t>(max_tokens);
  const size_t R = static_cast<size_t>(max_requests);
  const size_t H = static_cast<size_t>(cfg.hidden_size);
  const size_t V = static_cast<size_t>(Dsv41LayerStream::lm_vocab_count(cfg, tp_rank, tp_world, head));
  if (Bf12Companions::enabled()) {
    plan.add("bf16 decode packing (the lm head's 12-bit companion)",
             Bf12Companions::planned_bytes(static_cast<int64_t>(V), static_cast<int64_t>(H)));
    if (Bf12Companions::packed_only())
      plan.add("bf16 prefill expansion scratch",
               static_cast<size_t>(kBf12ExpandSlots) * Bf12Companions::planned_slot_bytes({V * H * 2}));
  }
  size_t staging = 0;
  if (residency == Dsv41Residency::Resident) {
    plan.add("model weights (resident)", Dsv41LayerStream::resident_bytes(cfg, tp_rank, tp_world, head, mtp));
    staging = Dsv41LayerStream::staging_plan_bytes(cfg, tp_rank, tp_world, head, mtp);
  } else {
    size_t largest = 0;
    for (int l = 0; l < (mtp ? cfg.max_layer() : cfg.num_hidden_layers); ++l)
      largest = std::max(largest, Dsv41LayerStream::layer_bytes(cfg, l, tp_rank, tp_world));
    plan.add("model weights (one streamed layer + globals)",
             largest + Dsv41LayerStream::globals_bytes(cfg, tp_rank, tp_world, head));
  }
  const size_t after_weights = plan.total_bytes();
  plan.add("gemm workspace (at least)", size_t{64} << 20);
  const Csa2Config c2 = csa2_config(cfg, tp_world);
  const Csa2PoolShape shape = pool_shape(cfg, max_requests, cache_tokens);
  plan.add("csa2 cache pool (fp4_block main KV + index keys on the kv sources, the window rings, the compressor tails)",
           Csa2StatePool::cache_bytes(shape));
  plan.add("csa2 scratch (projections, selection, attention, the prefill dot tiles)",
           Csa2Layer::scratch_bytes(c2, max_tokens, plan.context_tokens, rows, kDecodeSplit, kDotBudget));
  {
    size_t core_dev = 0, core_pin = 0;
    const size_t targets = cfg.dspark_target_layer_ids.size();
    const int draft_width = mtp ? static_cast<int>(targets) * cfg.hidden_size : cfg.hidden_size;
    session_core_plan_bytes(max_tokens, max_requests, cfg.hidden_size, static_cast<int>(V), mtp,
                            draft_width, &core_dev, &core_pin, rows, serving_logits);
    const size_t K = static_cast<size_t>(cfg.num_experts_per_tok);
    size_t act = core_dev + 2 * M * 4 * H * 2 + 3 * M * H * 2 + M * (4 + 16) * 2 + M * (4 + 16 + 4 + 4 + 4) * 4 +
                 M * 24 * 4;
    if (mtp) {
      const size_t D = static_cast<size_t>(rows);
      act += M * targets * H * 2 + D * targets * H * 2 + std::max(M, D) * H * 2 + D * (8 + 8 + 4 + 4) + 4 + D * V * 4 + M * 12;
      const size_t confidence_bytes = R * static_cast<size_t>(cfg.dspark_block_size) * sizeof(float);
      if (mapped_draft_confidence()) core_pin += confidence_bytes;
      else act += confidence_bytes;
    }
    if (!cfg.engram_layer_ids.empty()) act += M * 5 * H * 2 + R * 16 + std::max(M, static_cast<size_t>(rows)) * 16;
    act += static_cast<size_t>(shape.tail_ordinals) * static_cast<size_t>(rows) * 2 * kCsa2Latent * 4;
    // The bounded prefill's tail streams and the tail/segment coefficients.
    act += (R + 1) * static_cast<size_t>(cfg.sliding_window) * 4 * H * 2 +
           (R + 1) * static_cast<size_t>(cfg.sliding_window) * 4 * 4;
    core_pin += static_cast<size_t>(rows) * dsv41_verify_tiles(static_cast<int>(V)) * sizeof(sample::Candidate);
    if (collect_prefill_routes) core_pin += static_cast<size_t>(cfg.num_hidden_layers + cfg.loop_visits()) * M * K * 8;
    plan.add("activations (session core, the four residual streams, block io, mHC coefficients, route staging)", act, core_pin);
  }
  {
    GlmMoeConfig moe_cfg = cfg.moe_config(static_cast<int>(geo.local_inter), false);
    moe_cfg.packet_direct = memory.packet_direct;
    const int slots = residency == Dsv41Residency::Resident && !expert_paging ? cfg.num_hidden_layers : 0;
    size_t moe_pinned = 0;
    const size_t moe_dev = GlmMoeLayer::scratch_bytes(moe_cfg, max_tokens, rows, slots, &moe_pinned);
    if (cfg.exl3_global_lru) {
      size_t backing_limit = cfg.exl3_stage_bytes();
      for (size_t id = 0; id < cfg.exl3_mapped.size(); ++id)
        if (!cfg.exl3_mapped[id]) backing_limit += cfg.exl3_target_expert_bytes(id / cfg.n_routed_experts);
      plan.add("EXL3 global resident experts and in-flight direct reads", 0, backing_limit);
    } else if (const size_t bytes = cfg.exl3_stage_bytes()) {
      plan.add("EXL3 expert staging", 0, bytes);
      if (const size_t slot = exl3_retained_slot_bytes(cfg, tp_world, residency)) {
        const size_t views = sizeof(MoeExpertView) * (cfg.n_routed_experts + 1) * 3;
        const size_t page = sysconf(_SC_PAGESIZE);
        const size_t padding = (page - bytes % page) % page;
        plan.add("EXL3 retained decode experts and service views", views,
                 padding + slot * expert::Exl3RetainedSlots::capacity + views);
      }
    }
    plan.add("moe scratch (routed slots, shared expert, graph tables)", moe_dev, moe_pinned);
    if (mtp) {
      const GlmMoeConfig draft_cfg = cfg.moe_config(static_cast<int>(geo.local_inter), true);
      const char* draft_graph = std::getenv("DGPP_DSV41_PAGED_DRAFT_GRAPH");
      const bool tables = residency == Dsv41Residency::Resident &&
                          (!expert_paging || (cfg.runtime_resident_draft_experts && draft_graph && draft_graph[0] == '1'));
      const int draft_slots = tables ? cfg.num_nextn_predict_layers : 0;
      size_t draft_pinned = 0;
      const size_t draft_dev = GlmMoeLayer::scratch_bytes(draft_cfg, rows, rows, draft_slots, &draft_pinned);
      plan.add("dspark moe scratch (the draft stages' routed chain)", draft_dev, draft_pinned);
      if (!pack_markov() && cfg.dspark_markov_rank % 8 == 0 && markov_cache_slots())
        plan.add("DSpark Markov bias cache", size_t(markov_cache_slots()) * (V + (V + 255) / 256) * 4);
      if (pack_markov())
        plan.add("packed DSpark Markov head", dsv41_markov_packed_bytes(static_cast<int>(V), cfg.dspark_markov_rank));
      if (mx_draft_head_mode()) {
        if (verify_head_mode() != VerifyHead::Full)
          plan.add("verification shortlist tile maxima", size_t(rows) * dsv41_verify_tiles(static_cast<int>(V)) * sizeof(sample::Candidate));
        const size_t maxima = mx_draft_head_mode() == 2 ? R * ((V + 255) / 256) * sizeof(float) : 0;
        plan.add("MXFP8 draft vocabulary head and rescore scratch", V * H + V * H / 32 + maxima);
      }
      plan.add("draft head screen (2-bit rotated head copy, scratch)", DraftHead::plan_bytes(static_cast<int>(V), cfg.hidden_size, rows));
    }
  }
  if (!cfg.engram_layer_ids.empty()) {
    plan.add("engram (the mmap'ed tables' staging, the hash ids, the embedded rows, the kv partial)",
             Dsv41EngramLayer::device_bytes(cfg, tp_world, max_tokens),
             Dsv41EngramLayer::staging_bytes(cfg, tp_world, max_tokens));
    if (const size_t scales = DirectRowCache::resident_scale_budget())
      plan.add("Engram resident rank-local scales", 0, scales);
  }
  if (staging > 0) {
    const size_t later = plan.total_bytes() - after_weights;
    plan.add("loader staging beyond the caches that replace it (pinned host, transient)", 0,
             staging > later ? staging - later : 0);
  }
  return plan;
}

size_t Dsv41Model::session_snapshot_bytes(const Dsv41TextConfig& cfg, int, bool mtp) {
  const size_t ring = static_cast<size_t>(std::max(kRingSlots, cfg.sliding_window + cfg.runtime_eager_verify_rows)) *
                      latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent);
  size_t tails = 0;
  for (const int l : cfg.kv_source_layer_ids)
    if (cfg.compress_ratio(l) == 2) ++tails;
  size_t b =
      static_cast<size_t>(cfg.max_layer() + cfg.loop_visits()) * ring + tails * 2 * kCsa2Latent * sizeof(float) + 16;
  // Under MTP the snapshot carries the draft window's row too ([h_t1 | h_t2
  // | h_t3]: targets x H bf16 — SessionModel::session_snapshot_bytes adds
  // draft_width * 2), which the estimate left out: the arena came out one
  // page per slot above the plan (2026-10-27).
  if (mtp) b += cfg.dspark_target_layer_ids.size() * static_cast<size_t>(cfg.hidden_size) * 2;
  return b;
}

size_t Dsv41Model::snapshot_state_bytes() const { return session_snapshot_bytes(cfg_, world_, false); }

// ---------------------------------------------------------------------------
// Views and layer objects.
// ---------------------------------------------------------------------------
Csa2LayerWeights Dsv41Model::csa2_view(const Dsv41LayerResident& r, int layer) const {
  const Dsv41AttnResident& a = r.attn;
  Csa2LayerWeights w;
  w.wq_a = a.wq_a;
  w.wkv = a.wkv;
  w.wq_b = a.wq_b;
  w.wo_a = a.wo_a;
  w.wo_b = a.wo_b;
  w.wq_a_x = a.wq_a_x;
  w.wkv_x = a.wkv_x;
  w.wq_b_x = a.wq_b_x;
  w.wo_a_x = a.wo_a_x;
  w.wo_b_x = a.wo_b_x;
  w.idx_wq_b_x = a.idx_wq_b_x;
  w.idx_wk_x = a.idx_wk_x;
  w.comp_wkv_x = a.comp_wkv_x;
  w.comp_wgate_x = a.comp_wgate_x;
  w.q_norm = a.q_norm;
  w.kv_norm = a.kv_norm;
  w.attn_sink = a.attn_sink;
  w.idx_wq_b = a.idx_wq_b;
  w.idx_wp = a.idx_wp;
  w.idx_wk = a.idx_wk;
  w.idx_k_norm = a.idx_k_norm;
  w.comp_wkv = a.comp_wkv;
  w.comp_wgate = a.comp_wgate;
  w.comp_norm = a.comp_norm;
  w.ratio = cfg_.compress_ratio(layer);
  w.inv_freq = w.ratio > 0 ? inv_freq_compressed_ : inv_freq_window_;
  w.cache_ord = cache_ordinal(layer);
  w.tail_ord = tail_ordinal(layer);
  w.kv_source = cfg_.is_kv_source(layer);
  w.index_source = cfg_.is_index_source(layer);
  w.candidate_source = layer == cfg_.candidate_source_layer_id;
  w.uses_candidates = cfg_.uses_candidates(layer);
  return w;
}

GlmMoeWeights Dsv41Model::moe_view(const Dsv41MoeResident& m) {
  GlmMoeWeights w;
  w.router_gate = m.router;
  w.router_bias = m.router_bias;
  if (m.exl3()) {
    w.experts_exl3 = m.experts_x.data();
    if (!m.exl3_stage_offsets.empty()) {
      w.exl3_extents = m.exl3_extents.empty() ? nullptr : m.exl3_extents.data();
      w.exl3_stage_offsets = m.exl3_stage_offsets.data();
      w.exl3_stage_host = exl3_stage_host_;
      w.exl3_stage_device = exl3_stage_device_;
      if (m.exl3_global_layer >= 0) {
        w.exl3_global = exl3_global_.get();
        w.exl3_global_layer = m.exl3_global_layer;
        w.exl3_stage_device = w.exl3_stage_host = exl3_global_->layer_base(m.exl3_global_layer);
      }
    }
    for (int i = 0; i < 3; ++i) w.shared_exl3[i] = m.shared_x[i];
    return w;
  }
  for (int i = 0; i < 3; ++i) w.shared[i] = m.shared[i];
  w.experts_fp4 = m.experts.data();
  return w;
}

Dsv41EngramLayerWeights Dsv41Model::engram_view(const Dsv41EngramResident& e) const {
  Dsv41EngramLayerWeights w;
  w.wkv = e.wkv;
  w.wkv_x = e.wkv_x;
  w.q_weight = e.q_weight;
  w.k_weight = e.k_weight;
  w.table_index = e.table_index;
  return w;
}

Dsv41LoopVisit Dsv41Model::visit_for_step(int step) const {
  return dsv41_loop_visit(step, cfg_.max_layer(), bool(recurrent_), cfg_.loop_control);
}

void Dsv41Model::begin_visit(int step, int rows) {
  visit_step_ = step;
  visit_ = visit_for_step(step);
  if (!recurrent_ || cfg_.loop_control) return;
  if (step == 24 || visit_.entry || step == 48) flush_overlap();
  if (step == 24) recurrent_->save_anchor(cur_, pre_cur_, rows, stream_);
  if (visit_.entry) recurrent_->enter(cur_, pre_cur_, rows, stream_);
  if (step == 48) recurrent_->contrast(cur_, rows, stream_);
}

void Dsv41Model::build_layer_objects(const Dsv41LayerResident& r) {
  if (!csa2_) {
    csa2_ = std::make_unique<Csa2Layer>(gemm_, csa2_cfg_, max_tokens_, max_context_, csa2_scratch_, csa2_scratch_bytes_,
                                        gemm_ws_, gemm_ws_bytes_, max_decode_rows_, kDecodeSplit, kDotBudget);
  }
  const bool adapted = recurrent_ && visit_.adapted && visit_.layer == r.layer;
  csa2_->rebind(csa2_view(r, r.layer), adapted ? visit_.ring : r.layer);
  csa2_->set_recurrent(adapted ? &recurrent_->factors(r.layer) : nullptr, adapted ? recurrent_->work : LoopWorkspace{},
                       adapted ? recurrent_->scale : 0);
  // The in-layer windows read the layer's resident image; a streamed
  // layer's staging is recycled under them.
  csa2_->set_prefetcher(loader_.residency() == Dsv41Residency::Resident ? &prefetch_ : nullptr);
  csa2_->set_prefill_dense_tile(prefill_dense_tile_);
  csa2_->set_prefill_window_flash(prefill_window_flash_);
  csa2_->set_decode_window_flash(decode_window_flash_);
  csa2_->set_woa_weight_lead(paged_graph_capture_ && paged_woa_lead_ && loader_.residency() == Dsv41Residency::Resident);
  if (decode_window_beside_) csa2_->set_decode_side(attn_side_, attn_fork_, attn_join_);
  else csa2_->set_decode_side(nullptr, nullptr, nullptr);
  if (cfg_.is_draft(r.layer)) {
    if (!draft_moe_) {
      const bool tables = loader_.residency() == Dsv41Residency::Resident &&
                          (!expert_cache_ || resident_draft_graphs_);
      const int slots = tables ? cfg_.num_nextn_predict_layers : 0;
      // Draft prefill only appends window KV. Its expert stages run on
      // bidirectional proposal blocks bounded by max_decode_rows_.
      draft_moe_ = std::make_unique<GlmMoeLayer>(moe_view(r.moe), draft_moe_cfg_, max_decode_rows_, max_decode_rows_, slots);
      const char* mma = std::getenv("DGPP_DSPARK_MX_EXPERT_MMA");
      draft_moe_->set_dspark_expert_mma(mma && std::string_view(mma) == "1");
    } else {
      draft_moe_->rebind(moe_view(r.moe));
    }
    return;
  }
  if (!moe_) {
    const int slots = loader_.residency() == Dsv41Residency::Resident && !expert_cache_ ? cfg_.num_hidden_layers : 0;
    moe_ = std::make_unique<GlmMoeLayer>(moe_view(r.moe), moe_cfg_, max_tokens_, max_decode_rows_, slots);
    if (exl3_retained_slot_bytes_)
      moe_->enable_exl3_retention(exl3_stage_host_ + exl3_retained_offset_,
                                  exl3_stage_device_ + exl3_retained_offset_, exl3_retained_slot_bytes_);
  } else {
    moe_->rebind(moe_view(r.moe));
  }
  if (exl3_paged_decode_) moe_->set_exl3_prefill_table_slot(r.layer);
  if (exl3_global_) moe_->bind_exl3_residency(nullptr, {}, exl3_request_rows_);
  else if (!exl3_residency_.empty()) {
    moe_->bind_exl3_residency(&exl3_residency_.at(r.layer), r.moe.exl3_sources, exl3_request_rows_);
  }
}

int Dsv41Model::target_ordinal(int layer) const {
  for (int i = 0; i < targets_; ++i)
    if (cfg_.dspark_target_layer_ids[static_cast<size_t>(i)] == layer) return i;
  return -1;
}

const Dsv41DraftResident& Dsv41Model::draft_stage(int stage) {
  return loader_.load_layer(cfg_.num_hidden_layers + stage).draft;
}

// ---------------------------------------------------------------------------
// The session core's state hooks.
// ---------------------------------------------------------------------------
void Dsv41Model::reset_slot_state(int req) {
  prepared_draft_rows_ = 0;
  pool_.reset_request(req, stream_);
  if (engram_) {
    std::vector<int32_t> pad(4, sidecar_.pad_class);
    DGPP_CUDA_OK(cudaMemcpyAsync(ctx(req), pad.data(), 16, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  }
}

GlmSpecSegments Dsv41Model::spec_segments(int req, int snapshot_row0) const {
  GlmSpecSegments segs;
  const auto add = [&](void* dst, const void* snapshots, size_t row_stride, size_t bytes) {
    if (segs.count >= kSpecMaxSegments) throw std::logic_error("spec_segments: too many state families");
    segs.seg[segs.count++] = GlmSpecSegment{dst, snapshots, row_stride, bytes};
  };
  const size_t tail_bytes = 2 * kCsa2Latent * sizeof(float);
  for (int t = 0; t < tails_; ++t)
    add(pool_.tails(t) + static_cast<size_t>(req) * 2 * kCsa2Latent, spec_tails(t, snapshot_row0), tail_bytes, tail_bytes);
  if (engram_) add(ctx(req), spec_ctx_ + static_cast<size_t>(snapshot_row0) * 4, 16, 16);
  return segs;
}

bool Dsv41Model::restore_eager_row(int req, int row, int64_t restored_position) {
  if (!fused_rollback_) return false;
  if (row < 0 || row >= max_decode_rows_) throw std::out_of_range("rollback snapshot row");
  csa2_restore_verification_row(tails_, max_requests_, max_decode_rows_,
      tails_ ? pool_.tails(0) + size_t(req) * 2 * kCsa2Latent : nullptr,
      tails_ ? spec_tails(0, row) : nullptr, engram_ ? ctx(req) : nullptr,
      engram_ ? spec_ctx_ + size_t(row) * 4 : nullptr, d_session_pos_ + req,
      restored_position, stream_);
  return true;
}

void Dsv41Model::write_state_snapshot(int req, uint8_t* d, int spec_row) {
  const bool live = spec_row < 0;
  const size_t row = live ? 0 : static_cast<size_t>(spec_row);
  const size_t rb = pool_.ring_bytes_per_request();
  // The rings as they stand: positional, so any spec row's view is the ring
  // itself (a later row overwrote only slots no query of that position reads).
  for (int l = 0; l < pool_.shape().layers; ++l) {
    DGPP_CUDA_OK(cudaMemcpyAsync(d, pool_.ring(l) + static_cast<size_t>(req) * rb, rb, cudaMemcpyDeviceToDevice, stream_));
    d += rb;
  }
  const size_t tail_bytes = 2 * kCsa2Latent * sizeof(float);
  for (int t = 0; t < tails_; ++t) {
    DGPP_CUDA_OK(cudaMemcpyAsync(d, live ? pool_.tails(t) + static_cast<size_t>(req) * 2 * kCsa2Latent : spec_tails(t, static_cast<int>(row)),
                                 tail_bytes, cudaMemcpyDeviceToDevice, stream_));
    d += tail_bytes;
  }
  if (engram_) DGPP_CUDA_OK(cudaMemcpyAsync(d, live ? ctx(req) : spec_ctx_ + row * 4, 16, cudaMemcpyDeviceToDevice, stream_));
  else DGPP_CUDA_OK(cudaMemsetAsync(d, 0, 16, stream_));
}

void Dsv41Model::read_state_snapshot(int req, const uint8_t* s) {
  prepared_draft_rows_ = 0;
  const size_t rb = pool_.ring_bytes_per_request();
  for (int l = 0; l < pool_.shape().layers; ++l) {
    DGPP_CUDA_OK(cudaMemcpyAsync(pool_.ring(l) + static_cast<size_t>(req) * rb, s, rb, cudaMemcpyDeviceToDevice, stream_));
    s += rb;
  }
  const size_t tail_bytes = 2 * kCsa2Latent * sizeof(float);
  for (int t = 0; t < tails_; ++t) {
    DGPP_CUDA_OK(cudaMemcpyAsync(pool_.tails(t) + static_cast<size_t>(req) * 2 * kCsa2Latent, s, tail_bytes,
                                 cudaMemcpyDeviceToDevice, stream_));
    s += tail_bytes;
  }
  if (engram_) DGPP_CUDA_OK(cudaMemcpyAsync(ctx(req), s, 16, cudaMemcpyDeviceToDevice, stream_));
}

void Dsv41Model::graph_prepare() {
  if (expert_cache_ || cfg_.exl3_stage_demands) throw std::logic_error("Dsv41Model: expert paging requires the eager engine");
  if (loader_.residency() != Dsv41Residency::Resident)
    throw std::logic_error("session_graph_prepare: the decode graph needs a resident stack");
  for (int layer = 0; layer < (mtp_ ? cfg_.max_layer() : cfg_.num_hidden_layers); ++layer) {
    const Dsv41LayerResident& r = loader_.load_layer(layer);
    build_layer_objects(r);
    for (int rows = 1; rows <= max_decode_rows_; ++rows)
      if (!csa2_->prepare(rows)) throw std::runtime_error("session_graph_prepare: CSA2 GEMM plans unavailable");
    if (cfg_.is_draft(layer)) draft_moe_->prepare_graph_table(cfg_.draft_stage(layer), stream_);
    else moe_->prepare_graph_table(layer, stream_);
  }
}

// ---------------------------------------------------------------------------
// The DSpark draft (plan D8).
// ---------------------------------------------------------------------------
void Dsv41Model::session_advance_draft(int req, const std::vector<int64_t>& tokens) {
  if (!async_draft_append_ || loader_.residency() != Dsv41Residency::Resident) {
    execute_draft_rows(req, tokens, 0);
  } else {
    // A history/literal proposal already supplies the next picks. Appending
    // the target hidden rows to the draft KV rings needs only their positions.
    check_draft_rows(req, tokens);
    const int rows = static_cast<int>(tokens.size());
    const int64_t pos = mtp_pos_[req];
    csa2_stage_contiguous_rows(d_step_pos_, d_req_ids_, req, pos, rows, stream_, d_mtp_pos_ + req);
    const bool prepared = take_draft_input(req, pos, rows);
    const bool replay = async_draft_append_ == 2 && resident_draft_graphs_ && paged_graphs_ &&
                        enqueue_resident_draft_graph(req, rows, true, prepared);
    if (!replay) draft_first(req, nullptr, d_step_pos_, d_req_ids_, rows, true, false, 0, 0, 0, false, prepared);
    mtp_pos_[req] = pos + rows;
    draft_rows_ = rows;
    draft_last_row_ = rows - 1;
  }
  draft_row_ = 0;
}

Dsv41Model::Outputs Dsv41Model::session_draft_batch(
    const std::vector<int>& reqs, const std::vector<std::vector<int64_t>>& tokens) {
  if (!mtp_ || reqs.empty() || reqs.size() != tokens.size() ||
      reqs.size() * static_cast<size_t>(cfg_.dspark_block_size) > static_cast<size_t>(max_decode_rows_))
    throw std::invalid_argument("DSpark draft batch: invalid batch size");
  int width = 0;
  for (size_t q = 0; q < reqs.size(); ++q) {
    const int req = reqs[q];
    check_req(req, "DSpark draft batch");
    if (std::find(reqs.begin(), reqs.begin() + q, req) != reqs.begin() + q ||
        tokens[q].empty() || tokens[q].size() > static_cast<size_t>(eager_verify_row_limit()) ||
        session_pos_[req] <= 0 || mtp_pos_[req] + static_cast<int64_t>(tokens[q].size()) != session_pos_[req])
      throw std::invalid_argument("DSpark draft batch: invalid request rows: slot=" + std::to_string(req) +
          " rows=" + std::to_string(tokens[q].size()) + " draft=" + std::to_string(mtp_pos_[req]) +
          " target=" + std::to_string(session_pos_[req]));
    for (int64_t token : tokens[q])
      if (token < 0 || token >= vocab_size_) throw std::invalid_argument("DSpark draft batch: invalid token");
    width = std::max(width, static_cast<int>(tokens[q].size()));
  }
  const int groups = static_cast<int>(reqs.size());
  const int total = groups * width;
  if (total > max_decode_rows_) throw std::invalid_argument("DSpark draft batch: too many accepted rows");
  for (int q = 0; q < groups; ++q) for (int r = 0; r < width; ++r) {
    const int at = q * width + r;
    const bool live = r < static_cast<int>(tokens[q].size());
    h_req_ids_[at] = reqs[q];
    h_step_pos_[at] = live ? mtp_pos_[reqs[q]] + r : -1;
    h_token_[at] = live ? tokens[q][r] : 0;
  }
  step_tokens_ = d_tokens_;
  glm_upload_i32(h_req_ids_, d_req_ids_, total, stream_);
  glm_upload_i64(h_step_pos_, d_step_pos_, total, stream_);
  glm_upload_i64(h_token_, d_tokens_, total, stream_);
  const bool graph = exl3_paged_decode_ && resident_draft_graphs_ && expert::exl3_batch_draft_graph() &&
      (!boundary_ || boundary_->supports_graph_segments()) &&
      !std::getenv("DGPP_DSV41_CAPTURE_DRAFT") && !debug_teacher_ && !debug_capture_;
  // The first neural proposal can precede the first paged target pass.
  if (graph && !paged_graphs_)
    paged_graphs_ = std::make_unique<PagedGraphs>(cfg_.num_hidden_layers, rank_, /*exl3=*/true);
  if (!graph || !enqueue_resident_draft_graph(reqs.front(), width, false, false, groups)) {
    draft_first(reqs.front(), d_tokens_, d_step_pos_, d_req_ids_, total, true, false, groups, groups);
    if (boundary_) boundary_->settle();
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  for (int q = 0; q < groups; ++q) {
    mtp_pos_[reqs[q]] += static_cast<int64_t>(tokens[q].size());
    push_mtp_position(reqs[q]);
  }
  Outputs out;
  if (collect_draft_candidate(out, groups)) return out;
  out.lm_vocab_begin = lm_vocab_begin_;
  out.lm_vocab_count = lm_vocab_count_;
  out.logits.assign(h_tail_logits_, h_tail_logits_ + static_cast<size_t>(groups) * lm_vocab_count_);
  return out;
}

Dsv41Model::Outputs Dsv41Model::session_draft_chain_batch(const std::vector<int64_t>& tokens,
                                                           std::span<const float> rejected_logits) {
  if (!mtp_ || tokens.empty() || tokens.size() * static_cast<size_t>(cfg_.dspark_block_size) >
      static_cast<size_t>(max_decode_rows_))
    throw std::invalid_argument("DSpark chain batch: invalid size");
  for (size_t q = 0; q < tokens.size(); ++q) {
    if (tokens[q] < -1 || tokens[q] >= vocab_size_) throw std::invalid_argument("DSpark chain batch: invalid token");
    h_token_[q] = tokens[q];
  }
  const int groups = static_cast<int>(tokens.size());
  glm_upload_i64(h_token_, d_tokens_, groups, stream_);
  draft_chain_row(0, d_tokens_, false, groups, groups, rejected_logits);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  Outputs out;
  if (collect_draft_candidate(out, groups)) return out;
  out.lm_vocab_begin = lm_vocab_begin_;
  out.lm_vocab_count = lm_vocab_count_;
  out.logits.assign(h_tail_logits_, h_tail_logits_ + static_cast<size_t>(groups) * lm_vocab_count_);
  return out;
}

void Dsv41Model::mtp_run_rows(int req, const int64_t* tokens, int64_t first_pos, int T, bool decode_row, bool capture,
                              int head_rows, int batch_requests) {
  if (head_rows > logits_capacity_rows_)
    throw std::invalid_argument("draft head exceeds logits capacity");
  if (!mtp_) throw std::logic_error("mtp_run_rows: MTP is not enabled");
  if (T <= 0 || T > max_tokens_) throw std::invalid_argument("mtp_run_rows: rows");
  if (!decode_row && head_rows == 0) {
    // The prefill's draft rows: the rows the last walk carried target
    // hidden for — the chunk in exact mode, the replay segment in bounded
    // mode (its tail rows included: the draft rings hold the last window
    // positions) — up to the caller's end (the prompt's last row drafts
    // nothing; the session names its chunk's rows, which start before the
    // segment or, after a tail, inside it). A skipped bounded chunk has no
    // rows.
    const auto [seg_pos0, seg_rows, row0] = segment_of(req);
    const int64_t hi = std::min<int64_t>(first_pos + T, seg_pos0 + seg_rows);
    if (hi <= seg_pos0) return;
    first_pos = seg_pos0;
    T = static_cast<int>(hi - seg_pos0);
  }
  if (head_rows < 0 || head_rows > T) throw std::invalid_argument("mtp_run_rows: head_rows");
  const int groups = batch_requests > 0 ? batch_requests : 1;
  if (T % groups != 0 || (head_rows > 0 && head_rows % groups != 0))
    throw std::invalid_argument("mtp_run_rows: rows must divide into the batch's groups");
  // A chain row: every call after the step's first draft until the next
  // walk (the capture sequence is host-ordered; the eager path names the
  // row by its position past the session's).
  const bool chain = decode_row && head_rows > 0 && draft_row_ > 0 &&
                     (capture ? T == groups : first_pos >= session_pos_[static_cast<size_t>(req)]);
  if (chain) {
    draft_chain_row(req, tokens, capture, head_rows, batch_requests);
    return;
  }
  const bool prepared = decode_row && !capture && batch_requests == 0 && take_draft_input(req, first_pos, T);
  prepared_draft_rows_ = 0;
  // The accepted positions and token IDs already live in the session's
  // device input buffers. Reuse the resident first-block walk at this width.
  if (resident_draft_graphs_ && paged_graphs_ && decode_row && !capture &&
      batch_requests == 0 && head_rows == 1 && tokens == d_tokens_ &&
      !std::getenv("DGPP_DSV41_CAPTURE_DRAFT") && !debug_teacher_ && !debug_capture_ &&
      enqueue_resident_draft_graph(req, T, false, prepared)) return;
  const int64_t* d_pos = d_step_pos_;
  const int32_t* d_req = d_req_ids_;
  if (!decode_row) {
    std::vector<int64_t> pos(static_cast<size_t>(T));
    std::vector<int32_t> ids(static_cast<size_t>(T), req);
    for (int i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = first_pos + i;
    DGPP_CUDA_OK(cudaMemcpyAsync(d_draft_pos_, pos.data(), static_cast<size_t>(T) * 8, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaMemcpyAsync(d_draft_req_, ids.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    d_pos = d_draft_pos_;
    d_req = d_draft_req_;
  }
  draft_first(req, tokens, d_pos, d_req, T, decode_row, capture, head_rows, batch_requests,
               decode_row ? 0 : segment_of(req).row0, false, prepared);
  // Eager token picks use the host bus after this draft walk. A CUDA
  // stream drain alone does not retire the transport's outstanding folds.
  if (!capture && boundary_) boundary_->settle();
}

// The neural draft and history-only updates consume the same row-wise projection.
void Dsv41Model::project_draft_input(const uint16_t* src, int T, bool prefill_tile, cudaStream_t stream) {
  const int H = cfg_.hidden_size, W = targets_ * H;
  const Dsv41DraftResident& d0 = draft_stage(0);
  if ((!d0.main_proj.payload && !d0.main_proj_x.tiles) || !d0.main_norm)
    throw std::runtime_error("mtp_run_rows: the DSpark main projection is unbound");
  if (d0.main_proj_x.tiles)
    launch_exl3_gemm_bf16(src, static_cast<size_t>(W), d0.main_proj_x, main_x_, T, H, W, 0, stream, exl3_ws_,
                          exl3_ws_bytes_);
  else
    launch_scale_gemm_grid_bf16(src, static_cast<size_t>(W), d0.main_proj.payload, d0.main_proj.scales, main_x_, T, H, W,
                                stream, 0, 5, 5, dense_mma_, nullptr, 0, /*prefill_tile=*/prefill_tile);
  csa2_rmsnorm_bf16(main_x_, H, d0.main_norm, main_x_, H, T, H, cfg_.rms_norm_eps, stream);
}

bool Dsv41Model::take_draft_input(int req, int64_t pos, int rows) {
  const bool ready = rows <= prepared_draft_rows_ && req == prepared_draft_req_ && pos == prepared_draft_pos_;
  prepared_draft_rows_ = 0;
  return ready;
}

void Dsv41Model::start_draft_input(int req, int64_t pos, int rows, bool projected_in_graph) {
  if (!early_draft_input_) {
    prefetch_draft_input_weights();
    return;
  }
  if (!projected_in_graph) project_draft_input(main_hidden_, rows, false, stream_);
  prepared_draft_req_ = req;
  prepared_draft_pos_ = pos;
  prepared_draft_rows_ = rows;
}

void Dsv41Model::draft_first(int req, const int64_t* tokens, const int64_t* d_pos, const int32_t* d_req, int T,
                             bool decode_row, bool capture, int head_rows, int batch_requests, int source_row,
                             bool use_draft_tables, bool prepared) {
  const int H = cfg_.hidden_size;
  const int W = targets_ * H;
  const int block = cfg_.dspark_block_size;
  const int stages = cfg_.num_nextn_predict_layers;
  const float eps = cfg_.rms_norm_eps;
  // ---- the accepted rows' main hidden -> main_x --------------------------------
  // Decode rows gather from the slots' windows by position (a padding row,
  // pos -1, gathers zeros and appends nothing); prefill rows read the
  // last walk's rows in place (row 0 at seg_pos0_; mtp_run_rows clamped
  // them to the walk's segment). (A streamed stack holds
  // one layer at a time: every stage's tensors are used right after its
  // load.)
  const uint16_t* src = main_hidden_ + static_cast<size_t>(source_row) * W;
  if (decode_row) {
    gather_draft_hidden(d_req, d_pos, main_gather_, T);
    src = main_gather_;
  }
  if (!prepared) project_draft_input(src, T, !decode_row && prefill_dense_tile_, stream_);
  // ---- the draft rings: each stage's window latent of the real rows ------------
  // A prefill chunk appends its last min(T, ring) rows (one ring slot per
  // row; the older rows are past every window).
  const int n = decode_row ? T : std::min(T, csa2_cfg_.ring_slots);
  for (int s = 0; s < stages; ++s) {
    const Dsv41LayerResident& r = loader_.load_layer(cfg_.num_hidden_layers + s);
    build_layer_objects(r);
    csa2_->append_window_rows(main_x_ + static_cast<size_t>(T - n) * H, pool_, d_req + (T - n), d_pos + (T - n), n,
                              stream_);
  }
  if (head_rows == 0) return;  // the prefill fills the rings; no block
  // ---- the block: [next, noise x (block - 1)] at the next block positions ---------
  const int rpg = T / (batch_requests > 0 ? batch_requests : 1);
  const int groups = T / rpg;
  const int rows = groups * block;
  if (rows > max_decode_rows_) throw std::invalid_argument("mtp_run_rows: the draft blocks exceed the decode batch");
  dsv41_dspark_block_rows(d_pos, tokens, d_req, groups, rpg, block, cfg_.dspark_noise_token_id, blk_pos_, blk_tok_,
                          blk_req_, blk_spans_, stream_);
  cur_ = streams_a_;
  nxt_ = streams_b_;
  pre_cur_ = one_hot_;
  pre_nxt_ = pre_a_;
  // DGPP_DSV41_CAPTURE_DRAFT=1: the eager block walk keeps its sites (the
  // parity localizer in dsv41_forward_test).
  if (!capture && std::getenv("DGPP_DSV41_CAPTURE_DRAFT")) {
    debug_capture_ = true;
    debug_sites_.clear();
  }
  gather_embedding(blk_tok_, rows, capture);
  if (prefetching(true)) prefetch_attention_side(cfg_.num_hidden_layers, rows);
  WalkRows wr;
  wr.tokens = blk_tok_;
  wr.req_ids = blk_req_;
  wr.pos = blk_pos_;
  wr.spans = blk_spans_;
  wr.num_requests = groups;
  wr.req = req;
  wr.decode = true;
  wr.capture = capture;
  for (int s = 0; s < stages; ++s) {
    const Dsv41LayerResident& r = loader_.load_layer(cfg_.num_hidden_layers + s);
    wr.moe_table_slot = (capture || use_draft_tables) ? s : -1;
    if (!csa2_->prepare(rows)) throw std::runtime_error("mtp_run_rows: CSA2 GEMM plans unavailable");
    enqueue_layer(r, cfg_.num_hidden_layers + s, rows, wr);
  }
  debug_capture_ = false;
  // ---- the head over the block: hc_pre with the last stage's pre, the draft's
  // norm, the shared lm head -> base_logits_ [rows, vocab slice] --------------
  const Dsv41DraftResident& dl = draft_stage(stages - 1);
  if (!dl.norm || !dl.markov_embed || !dl.markov_head || !dl.confidence)
    throw std::runtime_error("mtp_run_rows: the DSpark head tensors are unbound");
  // All positions participate in the bidirectional draft layers. The
  // vocabulary head only needs the leading positions that can be proposed.
  draft_rows_scored_ = decode_row && !capture ? draft_head_rows_per_group(groups) : block;
  const int score_rows = groups * draft_rows_scored_;
  const bool compact_batch = groups > 1 && draft_rows_scored_ < block;
  launch_mhc_collapse_normed(cur_, pre_cur_, nullptr, eps, collapsed_, nullptr,
                            mhc_cfg_, compact_batch ? rows : score_rows, stream_);
  if (compact_batch)
    csa2_rmsnorm_bf16_grouped_prefix(collapsed_, dl.norm, h_, groups, block,
                                     draft_rows_scored_, H, eps, stream_);
  else
    csa2_rmsnorm_bf16(collapsed_, H, dl.norm, h_, H, score_rows, H, eps, stream_);
  const bool screened = decode_row && draft_head_.enabled() &&
      draft_head_.logits(draft_head_matrix(), h_, H, score_rows, base_logits_, lm_vocab_count_, stream_);
  if (!screened) {
    if (mx_draft_head_) mx_head_logits(h_, score_rows, base_logits_);
    else head_logits(h_, score_rows, base_logits_, stream_);
  }
  // ---- block row 0, biased by the Markov head of `next`, into the head rows ----
  const int rows_out = head_rows / groups;
  dsv41_dspark_markov_bias(base_logits_, static_cast<int64_t>(draft_rows_scored_) * lm_vocab_count_, 0, dl.markov_embed,
                           packed_markov_head_ ? packed_markov_head_ : dl.markov_head, cfg_.dspark_markov_rank,
                           lm_vocab_begin_, lm_vocab_count_, blk_tok_, block, groups, logits_,
                           static_cast<int64_t>(rows_out) * lm_vocab_count_, rows_out, stream_, draft_block_max_, markov_order(),
                           capture ? DsparkMarkovCache{} : markov_cache_);
  if (draft_block_max_) rescore_draft_head(0, groups, rows_out);
  if (capture || eager_draft_confidence_) {
    const bool indirect = exl3_paged_decode_ && use_draft_tables && !batch_requests && share_scalar_draft_graphs();
    const int base_slot = batch_requests > 0 || indirect ? 0 : req;
    dsv41_dspark_confidence(collapsed_, static_cast<int64_t>(block) * H, 0, H, dl.markov_embed, cfg_.dspark_markov_rank,
                            blk_tok_, block, dl.confidence, groups, conf_ + static_cast<size_t>(base_slot) * block,
                            block, stream_, indirect ? d_req : nullptr);
  }
  draft_row_ = 1;
  prefetch_.join(stream_);
  if (decode_row && (!capture || decode_tail_mirrors_) && head_rows <= max_decode_rows_)
    publish_draft_logits(head_rows);
}

bool Dsv41Model::enqueue_resident_draft_graph(int req, int accepted_width, bool append_only, bool prepared,
                                             int batch_requests) {
  auto& p = *paged_graphs_;
  auto& graphs = append_only ? p.append_graphs : p.draft_graphs;
  const int groups = batch_requests > 0 ? batch_requests : 1;
  const int accepted_rows = groups * accepted_width;
  const int scored_rows = draft_head_rows_per_group(groups);
  const bool confidence = !append_only && eager_draft_confidence_;
  // The rings and hidden gather use live device slot IDs. Only scalar confidence
  // bakes a request-specific address. Batch confidence starts at group zero,
  // including a one-group batch, so retain the scalar/batch distinction.
  const int key_req = exl3_paged_decode_ && (!confidence || batch_requests > 0 || share_scalar_draft_graphs())
                          ? 0 : req;
  const std::array<int, 7> key{key_req, accepted_width, batch_requests, append_only ? 0 : scored_rows,
                               int(confidence), int(prepared), int(!append_only && compact_draft_)};
  auto it = graphs.find(key);
  if (it == graphs.end() || !it->second.exec) {
    const bool replace = it == graphs.end() && graphs.size() >= p.graph_limit;
    auto slot = it;
    if (replace) {
      if (!exl3_paged_decode_) {
        ++p.capacity_fallbacks[append_only ? 2 : 1];
        return false;
      }
      slot = std::min_element(graphs.begin(), graphs.end(), [](const auto& a, const auto& b) {
        return a.second.last_use < b.second.last_use;
      });
    }
    const bool replace_segment = boundary_ && !append_only && slot != graphs.end() && slot->second.segment_recorded;
    if (replace_segment && !boundary_->supports_graph_replacement()) {
      ++p.capacity_fallbacks[append_only ? 2 : 1];
      return false;
    }
    // A target pass can rebind CSA2 between draft captures. Prepare this
    // block shape on each draft stage even when its EXL3 views are resident.
    for (int s = 0; !append_only && s < cfg_.num_nextn_predict_layers; ++s) {
      build_layer_objects(loader_.load_layer(cfg_.num_hidden_layers + s));
      if (!csa2_->prepare(groups * cfg_.dspark_block_size))
        throw std::runtime_error("draft graph: CSA2 plans unavailable");
      if (!p.draft_tables_ready) draft_moe_->prepare_graph_table(s, stream_);
    }
    // A previous append may still be using its exec and ring inputs. Every
    // draft/append launch is on stream_; a scored TP walk also finishes its
    // replay window before returning. Retire eager folds before re-recording.
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    if (!append_only && exl3_paged_decode_) p.draft_tables_ready = true;
    if (replace_segment) boundary_->settle();
    if (replace) {
      if (slot->second.exec) {
        DGPP_CUDA_OK(cudaGraphExecDestroy(slot->second.exec));
        slot->second.exec = nullptr;
        if (append_only) ++p.append_replacements;
        else ++p.draft_replacements;
        DGPP_LOG_INFO("EXL3 retired variant {} for reuse: draft replacements={} append replacements={}",
                      slot->second.variant, p.draft_replacements, p.append_replacements);
      }
      auto node = graphs.extract(slot);
      node.key() = key;
      it = graphs.insert(std::move(node)).position;
    } else if (it == graphs.end()) {
      const int variant = static_cast<int>((append_only ? 2 : 1) * p.graph_limit + graphs.size());
      it = graphs.try_emplace(key).first;
      it->second.variant = variant;
    }
    auto& g = it->second;
    cudaGraph_t graph = nullptr;
    bool recording = false, capturing = false;
    try {
      if (boundary_ && !append_only) {
        if (replace_segment) boundary_->graph_segment_replace(g.variant);
        else boundary_->graph_segment_begin(g.variant);
        recording = true;
        g.segment_recorded = false;
      }
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
      capturing = true;
      // The segment reducer operates in place on model buffers. The ordinary
      // outer capture requires staged buffers from a different reducer.
      draft_first(req, d_tokens_, d_step_pos_, d_req_ids_, accepted_rows, true, false,
                  append_only ? 0 : groups, batch_requests, 0, true, prepared);
      DGPP_CUDA_OK(cudaStreamEndCapture(stream_, &graph)); capturing = false;
      if (recording) {
        recording = false;
        boundary_->graph_segment_end();
        g.segment_recorded = true;
      }
      if (paged_pdl_) {
        const auto stats = pdl::programmatic_edges(graph);
        DGPP_LOG_INFO("dsv41 draft graph {}: {} programmatic edges", g.variant, stats.converted);
      }
      DGPP_CUDA_OK(cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0));
      DGPP_CUDA_OK(cudaGraphDestroy(graph)); graph = nullptr;
      g.cur = cur_; g.next = nxt_; g.pre = pre_cur_; g.pre_next = pre_nxt_;
      DGPP_LOG_INFO("dsv41 GPU paging: captured resident draft graph {}, slot={}, accepted rows={}, append only={}, projected input={}, batch requests={}, accepted width={}",
                    g.variant, req, accepted_rows, append_only, prepared, batch_requests, accepted_width);
    } catch (...) {
      if (capturing) (void)cudaStreamEndCapture(stream_, &graph);
      if (recording) { try { boundary_->graph_segment_end(); g.segment_recorded = true; } catch (...) {} }
      prefetch_.discard_window();
      if (graph) (void)cudaGraphDestroy(graph);
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
      g.last_use = 0;
      // Reserve the EXL3 variant ID for retry. Its TP recording may have
      // succeeded even when instantiation failed. A hole would alias a live ID.
      if (!exl3_paged_decode_) graphs.erase(it);
      throw;
    }
  }
  auto& g = it->second;
  if (boundary_ && !append_only) boundary_->graph_segment_arm(g.variant);
  DGPP_CUDA_OK(cudaGraphLaunch(g.exec, stream_));
  if (exl3_paged_decode_) g.last_use = ++p.draft_use;
  if (append_only) return true;
  if (boundary_) boundary_->graph_segment_finish();
  cur_ = g.cur; nxt_ = g.next; pre_cur_ = g.pre; pre_nxt_ = g.pre_next;
  draft_row_ = 1;
  draft_rows_scored_ = scored_rows;
  return true;
}

// Recompute close proposal logits from the source BF16 rows after the Markov bias.
// The two-logit window is the V4 DSpark heuristic. The target retains its own head.
void Dsv41Model::rescore_draft_head(int row, int groups, int rows_out) {
  const int H = cfg_.hidden_size;
  const int64_t scored = draft_rows_scored_;
  dsv41_dspark_rescore(logits_, int64_t(rows_out) * lm_vocab_count_, rows_out, base_logits_,
                       scored * lm_vocab_count_, row, lm_vocab_count_, h_, scored * H,
                       H, globals_.lm_head, draft_block_max_, 2.0f, groups, stream_);
}

void Dsv41Model::draft_chain_row(int req, const int64_t* tokens, bool capture, int head_rows, int batch_requests,
                                 std::span<const float> rejected_logits) {
  const int H = cfg_.hidden_size;
  const int block = cfg_.dspark_block_size;
  const int groups = batch_requests > 0 ? batch_requests : 1;
  if (draft_row_ >= draft_rows_scored_) throw std::logic_error("mtp_run_rows: requested an unscored draft position");
  if (head_rows != groups) throw std::invalid_argument("mtp_run_rows: a chain call heads one row per request");
  const Dsv41DraftResident& dl = draft_stage(cfg_.num_nextn_predict_layers - 1);
  const int row = draft_row_++;
  DsparkMarkovScoreGate gate;
  const auto confidence = [&] {
    dsv41_dspark_confidence(collapsed_, static_cast<int64_t>(block) * H, row, H, dl.markov_embed, cfg_.dspark_markov_rank,
                            tokens, 1, dl.confidence, groups, conf_ + static_cast<size_t>(batch_requests > 0 ? 0 : req) * block + row,
                            block, stream_);
  };
  if (!rejected_logits.empty() && eager_draft_confidence_ && !capture && batch_requests > 1 && !packed_markov_head_) {
    if (rejected_logits.size() != static_cast<size_t>(groups) || rejected_logits.size() > draft_score_gate_capacity)
      throw std::invalid_argument("DSpark confidence gate: invalid group count");
    std::copy(rejected_logits.begin(), rejected_logits.end(), gate.rejected_logit);
    gate.confidence = conf_ + row;
    gate.stride = block;
    confidence();
  }
  dsv41_dspark_markov_bias(base_logits_, static_cast<int64_t>(draft_rows_scored_) * lm_vocab_count_, row, dl.markov_embed,
                           packed_markov_head_ ? packed_markov_head_ : dl.markov_head, cfg_.dspark_markov_rank,
                           lm_vocab_begin_, lm_vocab_count_, tokens, 1, groups, logits_,
                           lm_vocab_count_, 1, stream_, draft_block_max_, markov_order(),
                           capture ? DsparkMarkovCache{} : markov_cache_, gate);
  if (draft_block_max_) rescore_draft_head(row, groups, 1);
  if (!gate.confidence && (capture || eager_draft_confidence_)) confidence();
  if (!capture || decode_tail_mirrors_)
    publish_draft_logits(head_rows);
}

// ---------------------------------------------------------------------------
// The decode walk's boundary prefetch windows (bit-identical on or off).
// ---------------------------------------------------------------------------
void Dsv41Model::prefetch_fp8(const GlmQuantMatrix& m) {
  if (m.payload) prefetch_.add(m.payload, static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols));
  if (m.scales) prefetch_.add(m.scales, m.scale_bytes());
}
void Dsv41Model::prefetch_exl3(const Exl3Matrix& m) {
  if (m.tiles) prefetch_.add(m.tiles, m.tiles_bytes());
}

// A bf16 weight into the open window through the GEMM's resident view —
// the bytes a launch streams: the weight itself (this family packs no
// companions), a packed companion where one is registered.
void Dsv41Model::prefetch_bf16(const uint16_t* w, size_t bytes, int rows) {
  if (!w) return;
  const void* view = nullptr;
  size_t view_bytes = 0;
  gemm_.resident_view(w, bytes, rows, &view, &view_bytes);
  prefetch_.add_view(w, view, view_bytes);  // a companion is its own allocation
}

// An mHC site's coefficient matrix (bf16 [24, 4H]) and the sublayer's norm.
void Dsv41Model::prefetch_mhc(const uint16_t* fn, const uint16_t* norm, int rows) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_bf16(fn, static_cast<size_t>(cfg_.hc_coeff_rows()) * 4 * H * 2, rows);
  prefetch_bf16(norm, H * 2, rows);
}

// A layer's attention side in consumption order — its mHC coefficients,
// the norm, wq_a, the q norm, wkv and wq_b — clamped to the open window.
// The compressor and indexer projections behind wq_b are past the budget.
void Dsv41Model::prefetch_attention_weights(const Dsv41LayerResident& r, int rows) {
  prefetch_mhc(r.mhc.attn_fn, r.attn_norm, rows);
  if (r.attn.exl3()) {
    prefetch_exl3(r.attn.wq_a_x);
    prefetch_bf16(r.attn.q_norm, static_cast<size_t>(cfg_.q_lora_rank) * 2, rows);
    prefetch_exl3(r.attn.wkv_x);
    prefetch_exl3(r.attn.wq_b_x);
    return;
  }
  prefetch_fp8(r.attn.wq_a);
  prefetch_bf16(r.attn.q_norm, static_cast<size_t>(cfg_.q_lora_rank) * 2, rows);
  prefetch_fp8(r.attn.wkv);
  // wq_b, not wo_a, takes the window's last 10 MB (measured 2026-10-20 with
  // the per-layer instrument): with wo_a here instead, wq_b read cold at 144
  // GB/s (+33 us a layer) and wo_a's lines did not survive the q/kv
  // projections' streaming to the output projections (182 GB/s, -8 us);
  // wo_b takes its own window behind the projections (csa2_layer.cu).
  prefetch_fp8(r.attn.wq_b);
}

void Dsv41Model::prefetch_router(const Dsv41LayerResident& r, int rows, bool limit_prefix) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const size_t matrix_bytes = static_cast<size_t>(r.moe.n_experts) * H * sizeof(uint16_t);
  if (limit_prefix) {
    static const size_t prefix_bytes = [] {
      const char* value = std::getenv("DGPP_DSV41_ROUTER_PREFETCH_KIB");
      if (!value) return size_t{3840} * 1024;
      const char* end = value + std::strlen(value);
      unsigned kib = 0;
      const auto parsed = std::from_chars(value, end, kib);
      if (parsed.ec != std::errc{} || parsed.ptr != end || kib > 3840 || kib % 256)
        throw std::invalid_argument("DGPP_DSV41_ROUTER_PREFETCH_KIB must be 0..3840 in steps of 256");
      return static_cast<size_t>(kib) * 1024;
    }();
    if (prefix_bytes < matrix_bytes) {
      prefetch_.add(r.moe.router, prefix_bytes);
      return;
    }
  }
  prefetch_bf16(r.moe.router, matrix_bytes, rows);
  if (r.moe.router_bias) prefetch_.add(r.moe.router_bias, static_cast<size_t>(r.moe.n_experts) * 4);
}

// Before the attention fold: this layer's MoE site — the mHC coefficients,
// the norm, the router and the shared expert's slices. The routed experts
// are known only behind the router.
void Dsv41Model::prefetch_ffn_side(const Dsv41LayerResident& r, int rows, cudaEvent_t ready,
                                  int lookahead) {
  if (lookahead >= 3) {
    const bool router_at_entry = r.layer == 0 && (lookahead == 4 || lookahead == 6);
    if (!router_at_entry) {
      prefetch_.open_window(stream_, 0, prefetch_.boundary_rate(), false, ready);
      prefetch_router(r, rows, lookahead == 6);
    }
    // Modes 5 and 6 append the remaining operands after the router.
    if (lookahead < 5 || router_at_entry) prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());
    if (lookahead != 6) prefetch_mhc(r.mhc.ffn_fn, r.ffn_norm, rows);
    // Prefetch the payload the active shared-expert kernels actually read.
    static const int shared_projections = [] {
      const char* value = std::getenv("DGPP_DSV41_SHARED_PREFETCH_PROJECTIONS");
      if (!value) return 0;
      if (value[0] < '0' || value[0] > '3' || value[1] != '\0')
        throw std::invalid_argument("DGPP_DSV41_SHARED_PREFETCH_PROJECTIONS must be 0..3");
      return value[0] - '0';
    }();
    for (int i = 0; i < shared_projections; ++i) {
      if (r.moe.exl3()) prefetch_exl3(r.moe.shared_x[i]);
      else prefetch_fp8(r.moe.shared[i]);
    }
    return;
  }
  prefetch_.open_window(stream_, 0, prefetch_.boundary_rate(), false, ready);
  prefetch_mhc(r.mhc.ffn_fn, r.ffn_norm, rows);
  prefetch_router(r, rows);
  if (r.moe.exl3()) {
    for (const Exl3Matrix& m : r.moe.shared_x) prefetch_exl3(m);
    return;
  }
  static const bool omit_shared_down = [] {
    const char* value = std::getenv("DGPP_DSV41_FFN_PREFETCH_SKIP_DOWN");
    return value && std::string_view(value) == "1";
  }();
  const int projections = omit_shared_down && !cfg_.is_draft(r.layer) ? 2 : 3;
  for (int i = 0; i < projections; ++i) prefetch_fp8(r.moe.shared[i]);
}

// Before the MoE fold (and at a walk's start for its first layer): the
// next layer's attention side — or, on an Engram layer, the Engram
// projection that runs first (that layer's own fold then carries its
// attention side).
void Dsv41Model::prefetch_attention_side(int layer, int rows, cudaEvent_t ready) {
  const Dsv41LayerResident& r = loader_.load_layer(layer);
  prefetch_.open_window(stream_, 0, prefetch_.boundary_rate(), false, ready);  // the budget: engine.l2_prefetch_window_mib
  if (r.engram.present) {
    if (r.engram.wkv_x.tiles) prefetch_exl3(r.engram.wkv_x);
    else prefetch_fp8(r.engram.wkv);
    return;
  }
  prefetch_attention_weights(r, rows);
}

// The head behind the last layer: the norm and the lm head's first rows
// (the draft's head screen, when it is on, reads its own copy instead).
void Dsv41Model::prefetch_head(const uint16_t* norm, bool draft, int rows, cudaEvent_t ready) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_.open_window(stream_, 0, prefetch_.boundary_rate(), false, ready);  // the budget: engine.l2_prefetch_window_mib
  prefetch_bf16(norm, H * 2, rows);
  if (draft && draft_head_.enabled()) {
    const auto codes = draft_head_.codes();
    prefetch_.add_isolated(codes.data(), codes.size_bytes());
    return;
  }
  if ((draft && mx_draft_head_) || (compact_verify_ && screened_target_head())) {
    prefetch_.add_isolated(mx_draft_head_, size_t(lm_vocab_count_) * H);
    return;
  }
  if (globals_.lm_head_x.tiles) {
    prefetch_exl3(globals_.lm_head_x);
    return;
  }
  prefetch_bf16(globals_.lm_head, static_cast<size_t>(lm_vocab_count_) * H * 2, rows);
}

// ---------------------------------------------------------------------------
// The walk.
// ---------------------------------------------------------------------------
uint16_t* Dsv41Model::stage(uint16_t* fallback, int T, int width, bool capture) {
  if (!boundary_) return fallback;
  uint16_t* s = boundary_->stage(T, width);
  if (s == nullptr && capture) throw std::runtime_error("run_rows: a capture fold does not fit the recorder's staged buffer");
  return s ? s : fallback;
}

void Dsv41Model::fold(uint16_t* buf, int T, int width, bool capture) {
  if (!boundary_) return;
  // The host-driven reducer folds after the producing kernels have
  // quiesced; the stream-ordered one (plan D9) launches the fold on this
  // stream behind them and needs no drain.
  if (!capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  boundary_->reduce(buf, T, width);
}

// The embedding on all four streams: the whole table's gather straight
// into the streams, or — vocab-sharded — this rank's rows, one fold, and
// the rows broadcast to the streams.
void Dsv41Model::gather_embedding(const int64_t* tokens, int T, bool capture) {
  const int H = cfg_.hidden_size;
  if (!embed_sharded_) {
    glm_embed_bcast_streams(globals_.embed, tokens, cur_, T, H, stream_);
    return;
  }
  uint16_t* e = stage(x_, T, H, capture);
  embed_gather_sliced_bf16(globals_.embed, tokens, e, T, H, globals_.embed_vocab_begin, globals_.embed_vocab_count, stream_);
  fold(e, T, H, capture);
  for (int s = 0; s < 4; ++s)
    DGPP_CUDA_OK(cudaMemcpy2DAsync(cur_ + static_cast<size_t>(s) * H, static_cast<size_t>(4) * H * 2, e,
                                   static_cast<size_t>(H) * 2, static_cast<size_t>(H) * 2, static_cast<size_t>(T),
                                   cudaMemcpyDefault, stream_));
}

// One mHC site: the coefficients of this site (pre_nxt_, post, comb) from
// the streams, the collapse with the coefficients in use (pre_cur_), the
// sublayer's one-rounding norm into x_.
void Dsv41Model::mhc_site(const uint16_t* streams, const GlmMhcWeights& w, const uint16_t* ln, int T, bool decode,
                          int decode_prefix) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const int dec = decode ? T : decode_prefix;
  const auto compute = [&](int first, int count, bool decoder) {
    if (!count) return;
    const size_t r = static_cast<size_t>(first);
    MhcSinglePass sp;
    sp.pre_in = pre_cur_ + r * 4;
    sp.pre_out = pre_nxt_ + r * 4;
    sp.post_f32 = post_f32_ + r * 4;
    sp.comb_f32 = comb_f32_ + r * 16;
    // Decoder rows take the fused site whatever their company (a mixed
    // decoder keeps its isolated decode's arithmetic); reader rows the
    // prefill recipe, their norm per block (csa2_rmsnorm is per row).
    if (decoder && decode_mhc_fused_) {
      mhc_site_fused(streams, w, ln, r, count, sp);
      return;
    }
    (void)launch_mhc_compute_normed(streams + r * 4 * H, w, mhc_cfg_, collapsed_ + r * H,
                                    post_bf16_ + r * 4, comb_bf16_ + r * 16,
                                    mhc_logits_ + r * mhc_cfg_.coeff_rows(), nullptr, nullptr,
                                    cfg_.rms_norm_eps, count, stream_, nullptr, false, &sp, false);
    csa2_rmsnorm_bf16(collapsed_ + r * H, cfg_.hidden_size, ln, x_ + r * H, cfg_.hidden_size, count,
                      cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
  };
  compute(0, dec, true);
  compute(dec, T - dec, false);
  pre_cur_ = pre_nxt_;
  pre_nxt_ = pre_cur_ == pre_a_ ? pre_b_ : pre_a_;
}

static bool use_vector_mhc_update() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_DSV41_PREFILL_MHC_VECTOR_UPDATE");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

void Dsv41Model::stream_update(const uint16_t* sublayer_out, int T) {
  join_comb();
  launch_mhc_stream_update_f32(post_f32_, comb_f32_, sublayer_out, cur_, nxt_, mhc_cfg_, T, stream_,
                               use_vector_mhc_update());
  std::swap(cur_, nxt_);
}

// The fused decode site (model.hpp). DeepSeek-V4's decode form, 2026-10-19:
// the site's three launches (dots, finish, norm) become one plus a comb off
// the critical path — at C1 the two sites per layer were 52 us of a 921 us
// layer for their launches alone.
void Dsv41Model::mhc_site_fused(const uint16_t* streams, const GlmMhcWeights& w, const uint16_t* ln, size_t r,
                                int count, MhcSinglePass sp) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  static const bool split = [] {
    const char* setting = std::getenv("DGPP_DSV41_SPLIT_MHC");
    return setting && setting[0] == '1';
  }();
  float* logits = mhc_logits_ + r * mhc_cfg_.coeff_rows();
  if (split && H == 5120 && count <= 16 && sp.pre_in && sp.comb_f32) {
    DGPP_CUDA_OK(cudaEventRecord(mhc_fork_, stream_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(mhc_side_, mhc_fork_, 0));
    launch_mhc_split_decode(streams + r * 4 * H, w, mhc_cfg_, sp, ln, cfg_.rms_norm_eps,
                            x_ + r * H, post_bf16_ + r * 4, comb_bf16_ + r * 16, logits,
                            mhc_counters_ + r, count, stream_, mhc_side_);
  } else {
    sp.comb_f32 = nullptr;  // the deferred comb exports it
    sp.one_round_norm = true;
    const bool deferred = launch_mhc_compute_normed(streams + r * 4 * H, w, mhc_cfg_, nullptr, post_bf16_ + r * 4,
                                                    comb_bf16_ + r * 16, logits, ln, x_ + r * H, cfg_.rms_norm_eps,
                                                    count, stream_, mhc_counters_ + r, true, &sp, true);
    if (!deferred) throw std::logic_error("mhc_site: the fused decode form must defer its comb");
    DGPP_CUDA_OK(cudaEventRecord(mhc_fork_, stream_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(mhc_side_, mhc_fork_, 0));
    launch_mhc_comb(logits, w, mhc_cfg_, comb_bf16_ + r * 16, count, mhc_side_, comb_f32_ + r * 16);
  }
  DGPP_CUDA_OK(cudaEventRecord(mhc_join_, mhc_side_));
  comb_pending_ = true;
}

void Dsv41Model::join_comb() {
  if (!comb_pending_) return;
  DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, mhc_join_, 0));
  comb_pending_ = false;
}

// ---- the prefill's fold overlap (model.hpp) -------------------------------------
void Dsv41Model::set_prefill_fold_overlap(bool on, int min_rows, bool without_reducer) {
  const char* paged = std::getenv("DGPP_EXPERT_PREFILL_OVERLAP");
  if (on && expert_cache_ && !(paged && std::atoi(paged) != 0))
    throw std::invalid_argument("set_prefill_fold_overlap: paged overlap requires explicit qualification");
  if (min_rows < 2 * kBlockTokens)
    throw std::invalid_argument("set_prefill_fold_overlap: min_rows under two blocks");
  fold_overlap_ = on;
  fold_overlap_min_rows_ = min_rows;
  fold_overlap_without_reducer_ = without_reducer;
}

// mhc_site over the rows [r0, r0 + rows) alone: the coefficients of every
// row read pre_cur_ and write pre_nxt_ at the row; the caller swaps the
// pair once both blocks of a site ran (swap_pre).
void Dsv41Model::mhc_site_rows(const uint16_t* streams, const GlmMhcWeights& w, const uint16_t* ln, int r0, int rows,
                               int decode_prefix) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const auto compute = [&](int first, int count, bool decoder) {
    if (!count) return;
    const size_t r = static_cast<size_t>(first);
    MhcSinglePass sp;
    sp.pre_in = pre_cur_ + r * 4;
    sp.pre_out = pre_nxt_ + r * 4;
    sp.post_f32 = post_f32_ + r * 4;
    sp.comb_f32 = comb_f32_ + r * 16;
    if (decoder && decode_mhc_fused_) {
      mhc_site_fused(streams, w, ln, r, count, sp);
      return;
    }
    (void)launch_mhc_compute_normed(streams + r * 4 * H, w, mhc_cfg_, collapsed_ + r * H,
                                    post_bf16_ + r * 4, comb_bf16_ + r * 16,
                                    mhc_logits_ + r * mhc_cfg_.coeff_rows(), nullptr, nullptr,
                                    cfg_.rms_norm_eps, count, stream_, nullptr, false, &sp, false);
    csa2_rmsnorm_bf16(collapsed_ + r * H, cfg_.hidden_size, ln, x_ + r * H, cfg_.hidden_size, count,
                      cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
  };
  const int dec = std::clamp(decode_prefix - r0, 0, rows);
  compute(r0, dec, true);
  compute(r0 + dec, rows - dec, false);
}

void Dsv41Model::swap_pre() {
  pre_cur_ = pre_nxt_;
  pre_nxt_ = pre_cur_ == pre_a_ ? pre_b_ : pre_a_;
}

void Dsv41Model::update_rows(const uint16_t* sublayer_out, int r0, int rows) {
  join_comb();
  const size_t H = static_cast<size_t>(cfg_.hidden_size), R = static_cast<size_t>(r0);
  launch_mhc_stream_update_f32(post_f32_ + R * 4, comb_f32_ + R * 16, sublayer_out + R * H, cur_ + R * 4 * H,
                               nxt_ + R * 4 * H, mhc_cfg_, rows, stream_, use_vector_mhc_update());
}

// A fold of rows [r0, r0 + n) of `buf` behind `ready`, the rows' producers'
// event — the caller has enqueued the other block's work behind them, so
// the GPU keeps it while the host waits for the event and submits the
// fold (2026-10-18: the drain this replaces left the GPU idle at every
// fold until the host enqueued the next kernels, 0.7 s of a 32K prefill).
// True: begun on the bus (end_fold waits). False: folded in place.
bool Dsv41Model::begin_fold_after(uint16_t* buf, int r0, int n, cudaEvent_t ready, int width) {
  if (!boundary_) return false;
  if (width <= 0) width = cfg_.hidden_size;
  uint16_t* at = buf + static_cast<size_t>(r0) * static_cast<size_t>(width);
  if (boundary_->begin_async_after(at, n, width, ready)) {
    ++overlap_async_folds_;
    return true;
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));  // a reducer without the event form: the old drain
  if (boundary_->begin_async(at, n, width)) {
    ++overlap_async_folds_;
    return true;
  }
  boundary_->reduce(at, n, width);
  return false;
}

// Block B's deferred MoE fold begins — behind whatever the caller enqueued
// since its accumulation (the next layer's block-A site and attention).
void Dsv41Model::begin_pending_fold() {
  if (!ffn_b_pending_ || ffn_b_begun_) return;
  ffn_b_begun_ = begin_fold_after(y_, overlap_ta_, overlap_rows_ - overlap_ta_, ov_ev_[3]);
  if (!ffn_b_begun_) {  // folded in place: landed now
    update_rows(y_, overlap_ta_, overlap_rows_ - overlap_ta_);
    std::swap(cur_, nxt_);
    ffn_b_pending_ = false;
  }
}

// After the last Engram table's embed of a walk: the next chunk's rows
// staged ahead (run_rows named them), behind the conversion that read the
// channel — a chunk is never gathered over rows another still reads.
void Dsv41Model::prestage_after_embed(int table_index) {
  if (!engram_ || prestage_due_.ids == nullptr || table_index + 1 != static_cast<int>(cfg_.engram_layer_ids.size())) return;
  const PrestageDue d = prestage_due_;
  prestage_due_ = {};
  engram_->prestage(d.ids, d.rows, d.pos0, d.req, d.prefix, d.n_prefix, stream_);
}

// Block B's outstanding MoE fold lands: its stream update, the swap.
void Dsv41Model::flush_overlap() {
  if (!ffn_b_pending_) return;
  begin_pending_fold();
  if (!ffn_b_pending_) return;
  if (boundary_) boundary_->end_async();
  update_rows(y_, overlap_ta_, overlap_rows_ - overlap_ta_);
  std::swap(cur_, nxt_);
  ffn_b_pending_ = false;
  ffn_b_begun_ = false;
}

int Dsv41Model::overlap_boundary(int T, const WalkRows& rows) const {
  int best = 0;
  const auto consider = [&](int c) {
    if (c < kBlockTokens || T - c < kBlockTokens) return;
    if (best == 0 || std::abs(c - T / 2) < std::abs(best - T / 2)) best = c;
  };
  if (rows.num_spans == 0) {
    if (rows.publish && rows.pos0 % kBlockTokens == 0) consider((T / 2 / kBlockTokens) * kBlockTokens);
    return best;
  }
  int row0 = 0;
  for (int s = 0; s < rows.num_spans; ++s) {
    const int len = rows.span_lens[s];
    if (s >= rows.decode_spans) {  // the decode prefix stays whole at block A's start
      consider(row0);
      if (rows.publish && rows.span_pos0[s] % kBlockTokens == 0)
        for (int off = kBlockTokens; off < len; off += kBlockTokens) consider(row0 + off);
    }
    row0 += len;
  }
  return best;
}

MoeSharedOutput Dsv41Model::recurrent_shared(const Dsv41LayerResident& r, int rows, bool decode) {
  if (!recurrent_ || !visit_.adapted || visit_.layer != r.layer) return {};
  // Attention has rejoined the walk. Its side stream and projection scratch
  // are free until the next layer, which depends on the combined MoE output.
  DGPP_CUDA_OK(cudaEventRecord(attn_fork_, stream_));
  DGPP_CUDA_OK(cudaStreamWaitEvent(attn_side_, attn_fork_));
  recurrent_->shared(r.moe, recurrent_->factors(r.layer), x_, rows, decode, gemm_ws_, gemm_ws_bytes_, attn_side_);
  if (expert_cache_)
    cast_bf16_to_f32_rows(recurrent_->shared_out, recurrent_->routed, rows, cfg_.hidden_size, attn_side_);
  DGPP_CUDA_OK(cudaEventRecord(attn_join_, attn_side_));
  return {recurrent_->routed, attn_join_};
}

void Dsv41Model::enqueue_layer_overlap(const Dsv41LayerResident& r, int layer, int T, int TA, const WalkRows& rows,
                                       bool flush) {
  const int H = cfg_.hidden_size;
  const int TB = T - TA;
  const int decode_prefix = rows.decode_spans
      ? std::accumulate(rows.span_lens, rows.span_lens + rows.decode_spans, 0) : 0;
  if (rows.decode || rows.capture || rows.trace != nullptr || debug_capture_ || cfg_.is_draft(layer) || TA <= 0 ||
      TB <= 0 || TA < decode_prefix)
    throw std::logic_error("enqueue_layer_overlap: not a two-block prefill walk");
  build_layer_objects(r);
  for (cudaEvent_t& e : ov_ev_)
    if (e == nullptr) DGPP_CUDA_OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  // A begun fold lands: the host waits for the collective while the GPU
  // runs whatever the caller enqueued behind the fold's producers.
  const auto end_fold = [&](bool begun) {
    if (begun) boundary_->end_async();
  };
  // Engram, by row block (2026-10-19): the projection per block, block
  // A's fold under B's projection, block B's fold under A's gate and
  // attention; A's gate reads A's streams (in nxt_ while the previous
  // layer's block-B fold is pending), B's gate after that fold lands and
  // before B's attention site — the two folds of (hc + 1) x hidden per
  // row were the walk's longest synchronous ones (31 ms each at 4,096
  // rows). The rows are the same rows: bitwise the one-block form.
  bool engram_split = false, engram_fold_b = false;
  Dsv41EngramLayerWeights ew;
  uint16_t* engram_kv = engram_kv_;
  if (r.engram.present) {
    engram_->embed(r.engram.table_index, T, stream_, paged_graph_capture_);
    prestage_after_embed(r.engram.table_index);
    ew = engram_view(r.engram);
    const int W = (cfg_.hc_mult + 1) * H;
    engram_->project(ew, TA, engram_kv, stream_, /*prefill_tile=*/prefill_dense_tile_, 0);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[4], stream_));
    // The previous layer's block-B MoE fold, if pending, runs under the two
    // projections and lands before the Engram folds begin (the reducer
    // holds one fold at a time); then every row's streams stand in cur_.
    if (ffn_b_pending_) begin_pending_fold();
    engram_->project(ew, TB, engram_kv, stream_, /*prefill_tile=*/prefill_dense_tile_, TA);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[5], stream_));
    flush_overlap();
    const bool fold_ka = begin_fold_after(engram_kv, 0, TA, ov_ev_[4], W);  // under B's projection
    if (fold_ka) boundary_->end_async();
    engram_->gate(ew, cur_, engram_kv, TA, stream_);
    engram_fold_b = begin_fold_after(engram_kv, TA, TB, ov_ev_[5], W);  // under A's gate, site and attention
    engram_split = true;
  }
  // DSpark: a target layer's attention input over every row (as in enqueue_layer).
  if (mtp_) {
    const int ord = target_ordinal(layer);
    if (ord >= 0) {
      flush_overlap();
      dsv41_stream_mean_bf16(cur_, 4, H, T, main_hidden_ + static_cast<size_t>(ord) * H,
                             static_cast<int64_t>(targets_) * H, stream_);
    }
  }
  // ---- the attention site ----------------------------------------------------
  GlmMhcWeights aw;
  aw.fn = r.mhc.attn_fn;
  aw.base = r.mhc.attn_base;
  aw.scale = r.mhc.attn_scale;
  // Block A's streams are updated (in nxt_) while block B's wait for the
  // previous layer's MoE fold; on an Engram layer B's wait for their gate.
  if (ffn_b_pending_)
    mhc_site_rows(nxt_, aw, r.attn_norm, 0, TA, decode_prefix);
  else if (engram_split)
    mhc_site_rows(cur_, aw, r.attn_norm, 0, TA, decode_prefix);
  else
    mhc_site_rows(cur_, aw, r.attn_norm, 0, T, decode_prefix);
  if (!csa2_->prepare(T)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
  const int tail = tail_ordinal(layer);
  uint16_t* attn_out = y_;  // rows [TA, T) may still hold the previous MoE's block B: A writes [0, TA) only
  // The attention of walk rows [r0, r0 + n): one request's rows from
  // pos0 + r0, or the part of every span of a group inside them (a span
  // the block boundary cuts runs in two calls, the second from a row of
  // its request's block grid — as at any chunk cut; its selection state
  // lives at its own row base, as a span's does).
  const auto attention = [&](int r0, int n) {
    if (rows.num_spans == 0) {
      if (!csa2_->prepare(n)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
      csa2_->enqueue_prefill(x_ + static_cast<size_t>(r0) * H, pool_, rows.req, rows.pos0 + r0, n,
                             attn_out + static_cast<size_t>(r0) * H, stream_, rows.window_floor, rows.publish, r0);
      return;
    }
    int span0 = 0;
    if (rows.decode_spans) {
      // The decode prefix, whole, at block A's start (overlap_boundary keeps it there).
      if (r0 == 0) {
        if (!csa2_->prepare(decode_prefix)) throw std::runtime_error("mixed CSA2 plans unavailable");
        csa2_->enqueue_decode(x_, pool_, rows.req_ids, rows.pos, rows.spans, rows.decode_spans, decode_prefix, attn_out,
                              stream_, (rows.snapshots && tail >= 0) ? spec_tails(tail, 0) : nullptr,
                              /*prefetch=*/true, debug_capture_);
      }
      span0 = decode_prefix;
    }
    for (int s = rows.decode_spans; s < rows.num_spans; ++s) {
      const int len = rows.span_lens[s];
      const int lo = std::max(span0, r0), hi = std::min(span0 + len, r0 + n);
      if (hi > lo) {
        if (!csa2_->prepare(hi - lo)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
        const int64_t floor = rows.span_floor ? rows.span_floor[s] : rows.window_floor;
        csa2_->enqueue_prefill(x_ + static_cast<size_t>(lo) * H, pool_, rows.span_reqs[s],
                               rows.span_pos0[s] + (lo - span0), hi - lo, attn_out + static_cast<size_t>(lo) * H, stream_,
                               floor, rows.publish, lo);
      }
      span0 += len;
    }
  };
  attention(0, TA);
  DGPP_CUDA_OK(cudaEventRecord(ov_ev_[0], stream_));  // A's attention
  const bool site_b_later = ffn_b_pending_ || engram_split;
  if (ffn_b_pending_) {
    // The previous layer's block-B fold, begun behind A's site and attention
    // and landed while they run.
    flush_overlap();
  }
  if (engram_split) {
    if (engram_fold_b) boundary_->end_async();
    engram_->gate(ew, cur_ + static_cast<size_t>(TA) * 4 * H, engram_kv + static_cast<size_t>(TA) * (cfg_.hc_mult + 1) * H,
                  TB, stream_);
  }
  if (site_b_later) mhc_site_rows(cur_, aw, r.attn_norm, TA, TB, decode_prefix);
  swap_pre();  // the attention site's coefficients stand for every row
  attention(TA, TB);
  DGPP_CUDA_OK(cudaEventRecord(ov_ev_[1], stream_));  // B's attention
  const bool fold_a = begin_fold_after(attn_out, 0, TA, ov_ev_[0]);  // under B's attention
  end_fold(fold_a);
  // ---- the MoE site: A's update, site and router under B's attention fold ----
  GlmMhcWeights fw;
  fw.fn = r.mhc.ffn_fn;
  fw.base = r.mhc.ffn_base;
  fw.scale = r.mhc.ffn_scale;
  update_rows(attn_out, 0, TA);
  mhc_site_rows(nxt_, fw, r.ffn_norm, 0, TA, decode_prefix);
  if (!expert_cache_ && !visit_.adapted) moe_->route_prefill_rows(x_, 0, TA, stream_);
  const bool fold_b = begin_fold_after(attn_out, TA, TB, ov_ev_[1]);  // under A's site and router
  end_fold(fold_b);
  update_rows(attn_out, TA, TB);
  std::swap(cur_, nxt_);
  mhc_site_rows(cur_, fw, r.ffn_norm, TA, TB, decode_prefix);
  if (!expert_cache_ && !visit_.adapted) moe_->route_prefill_rows(x_, TA, TB, stream_);
  swap_pre();
  // The expert chain over every row (its cost is the weights it decodes);
  // then the accumulation per block, so block B's runs under A's fold.
  uint16_t* ffn_out = y_;
  const auto shared_output = recurrent_shared(r, T, false);
  if (expert_cache_) {
    // Preserve the proven paged chain and its ordered accumulation. Both
    // row blocks finish together; attention/Engram folds and the following
    // layer can still overlap, without pretending the paged chain exposes
    // separate accumulation events or retaining scratch through a collective.
    const auto& mapping = expert_cache_map_[static_cast<size_t>(layer)];
    if (decode_prefix)
      moe_->enqueue_paged(x_, ffn_out, decode_prefix, *expert_cache_, mapping, stream_, MoeExpertKernel::kGemv, nullptr,
                          nullptr, shared_output);
    if (decode_prefix < T) {
      const size_t offset = static_cast<size_t>(decode_prefix)*H;
      moe_->enqueue_paged(x_ + offset, ffn_out + offset, T - decode_prefix, *expert_cache_, mapping, stream_,
                          MoeExpertKernel::kMma, nullptr, nullptr, shared_output.offset(offset));
    }
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[2], stream_));
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[3], stream_));
  } else if (shared_output) {
    moe_->enqueue_prefill_f32(x_, recurrent_->routed, T, nullptr, stream_, MoeExpertKernel::kMma, decode_prefix);
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, shared_output.ready));
    const size_t offset = size_t(TA) * H;
    loop_combine(recurrent_->routed, recurrent_->shared_out, ffn_out, offset, stream_);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[2], stream_));
    loop_combine(recurrent_->routed + offset, recurrent_->shared_out + offset, ffn_out + offset, size_t(TB) * H,
                 stream_);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[3], stream_));
  } else {
    moe_->enqueue_prefill_phased(x_, T, stream_, decode_prefix, ffn_out);
    moe_->accumulate_prefill_rows(ffn_out, T, 0, TA, stream_, decode_prefix);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[2], stream_));  // A's accumulation
    moe_->accumulate_prefill_rows(ffn_out, T, TA, TB, stream_, decode_prefix);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[3], stream_));  // B's accumulation
  }
  const bool ffn_a = begin_fold_after(ffn_out, 0, TA, ov_ev_[2]);  // under B's accumulation
  end_fold(ffn_a);
  // Block A's update; block B's fold pending — begun behind the next
  // layer's block-A site and attention, or landed here: the walk's last
  // layer of this shape.
  update_rows(ffn_out, 0, TA);
  ffn_b_pending_ = true;
  ffn_b_begun_ = false;
  overlap_rows_ = T;
  overlap_ta_ = TA;
  if (flush) flush_overlap();
  if (expert_cache_ && expert_cache_->observations() - expert_last_adapt_ >= expert_adapt_every_routes_) {
    expert_cache_->adapt();
    expert_last_adapt_ = expert_cache_->observations();
  }
}

void Dsv41Model::enqueue_layer(const Dsv41LayerResident& r, int layer, int T, const WalkRows& rows) {
  const int H = cfg_.hidden_size;
  const int decode_prefix = rows.decode_spans
      ? std::accumulate(rows.span_lens, rows.span_lens + rows.decode_spans, 0) : 0;
  build_layer_objects(r);
  const bool pf = prefetching(rows.decode);
  const auto* early = pf && paged_graph_capture_ ? paged_graphs_.get() : nullptr;
  // Engram: the hashed rows (staged at the walk's start) gate the streams
  // before this layer's coefficients read them.
  if (r.engram.present) {
    engram_->embed(r.engram.table_index, T, stream_, paged_graph_capture_);
    prestage_after_embed(r.engram.table_index);
    const Dsv41EngramLayerWeights ew = engram_view(r.engram);
    uint16_t* kv = stage(engram_kv_, T, 5 * H, rows.capture);
    engram_->project(ew, T, kv, stream_, /*prefill_tile=*/!rows.decode && prefill_dense_tile_);
    if (pf) {  // this layer's attention side under the Engram fold
      prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());  // the budget: engine.l2_prefetch_window_mib
      prefetch_attention_weights(r, T);
    }
    fold(kv, T, 5 * H, rows.capture);
    engram_->gate(ew, cur_, kv, T, stream_);
  }
  // DSpark: the target layers' attention INPUT, its stream mean, per row
  // into [h_t1 | h_t2 | h_t3] (the reference reads it before the layer).
  if (mtp_) {
    const int ord = target_ordinal(layer);
    if (ord >= 0)
      dsv41_stream_mean_bf16(cur_, 4, H, T, main_hidden_ + static_cast<size_t>(ord) * H,
                             static_cast<int64_t>(targets_) * H, stream_);
  }
  if (paged_graph_capture_ && paged_graphs_->capturing->projects_draft &&
      layer == cfg_.dspark_target_layer_ids.back() && !(recurrent_ && layer >= 24 && layer < 36 && !visit_.adapted)) {
    auto& p = *paged_graphs_;
    DGPP_CUDA_OK(cudaEventRecord(p.draft_start, stream_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(p.draft_input, p.draft_start));
    project_draft_input(main_hidden_, T, false, p.draft_input);
    DGPP_CUDA_OK(cudaEventRecord(p.draft_done, p.draft_input));
  }
  const bool draft = cfg_.is_draft(layer);
  const int ffn_lookahead = early && (!draft || early->ffn_lookahead < 3) ? early->ffn_lookahead : 0;
  // ---- the attention site ----------------------------------------------------
  GlmMhcWeights aw;
  aw.fn = r.mhc.attn_fn;
  aw.base = r.mhc.attn_base;
  aw.scale = r.mhc.attn_scale;
  mhc_site(cur_, aw, r.attn_norm, T, rows.decode, decode_prefix);
  const auto grab = [&](const uint16_t* p, size_t n) {
    std::vector<uint16_t> v(n);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_CUDA_OK(cudaMemcpy(v.data(), p, n * 2, cudaMemcpyDeviceToHost));
    return v;
  };
  SiteCapture cap;
  if (debug_capture_) cap.x_attn = grab(x_, static_cast<size_t>(T) * H);
  uint16_t* attn_out = stage(y_, T, H, rows.capture);
  if (!csa2_->prepare(T)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
  const int tail = tail_ordinal(layer);
  if (draft) {
    csa2_->enqueue_draft_block(x_, pool_, rows.req_ids, rows.pos, T, cfg_.dspark_block_size, attn_out, stream_);
  } else if (rows.decode) {
    csa2_->enqueue_decode(x_, pool_, rows.req_ids, rows.pos, rows.spans, rows.num_requests, T, attn_out, stream_,
                          (rows.snapshots && tail >= 0) ? spec_tails(tail, 0) : nullptr, pf, debug_capture_,
                          ffn_lookahead == 1 || (ffn_lookahead == 4 && layer != 0) ? early->ffn_window : nullptr,
                          ffn_lookahead == 2 || ffn_lookahead == 3 ? early->ffn_window : nullptr);
  } else if (rows.num_spans > 0) {
    int row0 = 0;
    if (rows.decode_spans) {
      for (int s = 0; s < rows.decode_spans; ++s) row0 += rows.span_lens[s];
      if (!csa2_->prepare(row0)) throw std::runtime_error("mixed CSA2 plans unavailable");
      csa2_->enqueue_decode(x_, pool_, rows.req_ids, rows.pos, rows.spans, rows.decode_spans,
                            row0, attn_out, stream_, (rows.snapshots && tail >= 0) ? spec_tails(tail, 0) : nullptr,
                            /*prefetch=*/true, debug_capture_);
    }
    for (int s = rows.decode_spans; s < rows.num_spans; ++s) {
      const int len = rows.span_lens[s];
      if (!len) continue;
      if (!csa2_->prepare(len)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
      const int64_t floor = rows.span_floor ? rows.span_floor[s] : rows.window_floor;
      csa2_->enqueue_prefill(x_ + static_cast<size_t>(row0) * H, pool_, rows.span_reqs[s], rows.span_pos0[s], len,
                             attn_out + static_cast<size_t>(row0) * H, stream_, floor, rows.publish, row0, debug_capture_);
      row0 += len;
    }
  } else {
    csa2_->enqueue_prefill(x_, pool_, rows.req, rows.pos0, T, attn_out, stream_, rows.window_floor, rows.publish, 0, debug_capture_);
  }
  if (pf) prefetch_ffn_side(r, T, ffn_lookahead ? early->ffn_window : nullptr, ffn_lookahead);
  fold(attn_out, T, H, rows.capture);  // block boundary 1: wo_b's partial
  if (debug_capture_) cap.attn_out = grab(attn_out, static_cast<size_t>(T) * H);
  stream_update(attn_out, T);
  if (debug_capture_) cap.streams_after_attn = grab(cur_, static_cast<size_t>(T) * 4 * H);
  // ---- the MoE site ------------------------------------------------------------
  GlmMhcWeights fw;
  fw.fn = r.mhc.ffn_fn;
  fw.base = r.mhc.ffn_base;
  fw.scale = r.mhc.ffn_scale;
  mhc_site(cur_, fw, r.ffn_norm, T, rows.decode, decode_prefix);
  if (debug_capture_) cap.x_ffn = grab(x_, static_cast<size_t>(T) * H);
  uint16_t* ffn_out = stage(y_, T, H, rows.capture);
  const auto shared_output = recurrent_shared(r, T, rows.decode);
  if (paged_graph_capture_ && !draft) {
    auto& p = *paged_graphs_;
    p.capturing->inputs[visit_step_] = x_;
    p.capturing->outputs[visit_step_] = ffn_out;
    p.capturing->route_ids = moe_->decode_ids();
    p.capturing->route_weights = moe_->decode_weights();
    if (exl3_paged_decode_) {
      if (early && early->attention_lookahead == 1)
        DGPP_CUDA_OK(cudaEventRecord(early->next_attention_window, stream_));
      moe_->enqueue_exl3_paged_device(x_, ffn_out, T, layer, p.exl3_resident + layer * p.experts,
                                      p.demands + layer, stream_);
      if (early && early->attention_lookahead == 2)
        DGPP_CUDA_OK(cudaEventRecord(early->next_attention_window, stream_));
    } else {
      bool flat_prebound = false;
      const bool direct = moe_->enqueue_paged_device(
          x_, ffn_out, T, p.tables + layer * PagedGraphs::words, p.demands + visit_step_, stream_,
          early && early->attention_lookahead == 1 ? early->next_attention_window : nullptr,
          early && early->attention_lookahead == 2 ? early->next_attention_window : nullptr, p.gpu_resident_wave,
          &flat_prebound, shared_output);
      if (layer && (direct != p.capturing->direct_packets || flat_prebound != p.capturing->flat_prebound))
        throw std::logic_error("inconsistent target graph packet format");
      p.capturing->direct_packets = direct;
      p.capturing->flat_prebound = flat_prebound;
    }
  } else if (expert_cache_ && !(draft && cfg_.runtime_resident_draft_experts)) {
    if (rows.capture) throw std::logic_error("Dsv41Model: expert paging cannot execute in a captured walk");
    auto& moe = draft ? *draft_moe_ : *moe_;
    const auto& mapping = expert_cache_map_[static_cast<size_t>(layer)];
    if (rows.decode || draft) {
      moe.enqueue_paged(x_, ffn_out, T, *expert_cache_, mapping, stream_, MoeExpertKernel::kGemv, rows.trace, nullptr,
                        shared_output);
    } else {
      // Keep decoder-prefix rows on their GEMV recipe while readers use the
      // existing tensor-core prefill chain. Each row still executes once.
      if (decode_prefix)
        moe.enqueue_paged(x_, ffn_out, decode_prefix, *expert_cache_, mapping, stream_, MoeExpertKernel::kGemv,
                          rows.trace, nullptr, shared_output);
      if (decode_prefix < T) {
        MoeTraceStaging reader_trace;
        if (rows.trace) {
          const size_t offset = static_cast<size_t>(decode_prefix) * moe.config().top_k;
          reader_trace.ids = rows.trace->ids ? rows.trace->ids + offset : nullptr;
          reader_trace.weights = rows.trace->weights ? rows.trace->weights + offset : nullptr;
          reader_trace.biased = rows.trace->biased ? rows.trace->biased + static_cast<size_t>(decode_prefix) * moe.config().n_experts : nullptr;
        }
        const size_t hidden_offset = static_cast<size_t>(decode_prefix) * H;
        moe.enqueue_paged(x_ + hidden_offset, ffn_out + hidden_offset, T - decode_prefix, *expert_cache_, mapping,
                          stream_, MoeExpertKernel::kMma, rows.trace ? &reader_trace : nullptr, nullptr,
                          shared_output.offset(hidden_offset));
      }
    }
  } else if (shared_output) {
    if (rows.decode)
      moe_->enqueue_decode_f32(x_, recurrent_->routed, T, rows.trace, stream_, rows.moe_table_slot);
    else
      moe_->enqueue_prefill_f32(x_, recurrent_->routed, T, rows.trace, stream_, MoeExpertKernel::kMma, decode_prefix);
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, shared_output.ready));
    loop_combine(recurrent_->routed, recurrent_->shared_out, ffn_out, size_t(T) * H, stream_);
  } else if (draft)
    draft_moe_->enqueue_decode(x_, ffn_out, T, nullptr, stream_, rows.moe_table_slot);
  else if (rows.decode)
    moe_->enqueue_decode(x_, ffn_out, T, nullptr, stream_, rows.moe_table_slot);
  else
    moe_->enqueue_prefill(x_, ffn_out, T, rows.trace, stream_, decode_prefix);
  if (pf) {
    // The next layer of the walk: a backbone layer's successor, a draft
    // stage's next stage, or the head behind the last of either.
    const int last = draft ? cfg_.max_layer() - 1 : cfg_.num_hidden_layers - 1;
    if (layer < last)
      prefetch_attention_side(
          recurrent_ && !draft ? visit_for_step(visit_step_ + 1).layer : layer + 1, T,
          early ? early->next_attention_window : nullptr);
    else
      prefetch_head(draft ? r.draft.norm : globals_.final_norm, draft, T, early ? early->next_attention_window : nullptr);
  }
  fold(ffn_out, T, H, rows.capture);  // block boundary 2: the sliced experts
  if (debug_capture_) cap.ffn_out = grab(ffn_out, static_cast<size_t>(T) * H);
  stream_update(ffn_out, T);
  if (!paged_graph_capture_ && expert_cache_ && expert_cache_->observations() - expert_last_adapt_ >= expert_adapt_every_routes_) {
    expert_cache_->adapt();
    expert_last_adapt_ = expert_cache_->observations();
  }
  if (debug_capture_) debug_sites_.push_back(std::move(cap));
}

std::string Dsv41Model::exl3_graph_recipe() const {
  const bool segments = boundary_ && boundary_->supports_graph_segments();
  const char* candidates = std::getenv("DGPP_DSV41_GPU_CANDIDATES");
  const char mode = candidates && candidates[0] >= '1' && candidates[0] <= '3' ? candidates[0] : '0';
  return std::format("exl3-{}{}{}{}{}{}{}{}-{}{}", int(segments), int(exl3_paged_decode_),
                     int(resident_draft_graphs_), int(resident_draft_graphs_ && expert::exl3_batch_draft_graph()),
                     int(paged_graph_tail_), int(draft_candidates_enabled_),
                     int(batch_draft_candidates_enabled_), mode, exl3_paged_decode_ ? paged_graph_limit() : 0,
                     exl3_global_ ? "-global-lru" : "");
}

bool Dsv41Model::enqueue_paged_graph(int T, const WalkRows& rows, bool capture_tail) {
  if (!paged_graphs_) {
    paged_graphs_ = std::make_unique<PagedGraphs>(cfg_.num_hidden_layers + cfg_.loop_visits(), rank_,
                                                  exl3_paged_decode_, cfg_.loop_visits());
    const char* flag = std::getenv("DGPP_EXPERT_GPU_RESIDENT_WAVE");
    paged_graphs_->gpu_resident_wave = expert_cache_ && flag && flag[0] == '1' &&
        expert_cache_->memory().mx_packed_scales() && !sm12x_projection_mode() &&
        expert_cache_->memory().packet_direct == expert::PacketDirect::kOff;
    if (paged_graphs_->gpu_resident_wave)
      DGPP_LOG_INFO("dsv41 GPU paging: execute published experts while demanded records are in flight");
  }
  auto& p = *paged_graphs_;
  const std::array<uint64_t,7> key{static_cast<uint64_t>(T), static_cast<uint64_t>(rows.num_requests),
      static_cast<uint64_t>(rows.snapshots), reinterpret_cast<uintptr_t>(rows.req_ids),
      reinterpret_cast<uintptr_t>(rows.pos), reinterpret_cast<uintptr_t>(rows.spans),
      capture_tail ? (compact_verify_ ? (screened_target_head() ? 3u : 2u) : 1u) : 0u};
  auto it = p.graphs.find(key);
  const bool needs_capture = it == p.graphs.end() || !it->second.exec;
  const bool replace = it == p.graphs.end() && p.graphs.size() >= p.graph_limit;
  const bool retry_segment = it != p.graphs.end() && !it->second.exec && it->second.segment_recorded;
  if ((replace && !exl3_paged_decode_) ||
      ((replace || retry_segment) && boundary_ && !boundary_->supports_graph_replacement())) {
    ++p.capacity_fallbacks[0];
    return false;
  }
  // During replay the graph follows the embedding on this same stream. The
  // external Engram event gates each consumer. Capture and sharded embedding
  // still settle producer work before (re)arming the transport segment.
  if (needs_capture || !paged_async_prologue_ || embed_sharded_)
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  if (boundary_) boundary_->settle();
  const auto bind_exl3 = [&](int l) {
    const auto& layer = loader_.load_layer(l);
    if (!moe_) build_layer_objects(layer);
    else moe_->rebind(moe_view(layer.moe));
    if (exl3_global_) moe_->bind_exl3_residency(nullptr, {}, exl3_request_rows_);
    else if (!exl3_residency_.empty())
      moe_->bind_exl3_residency(&exl3_residency_[l], layer.moe.exl3_sources, exl3_request_rows_);
  };
  if (exl3_paged_decode_) {
    // Prefill, eager fallback or a prior miss may have exchanged slot owners.
    // Each layer executes once per target pass. Republish only changed layers
    // before its next pass, after the previous graph has released all users.
    for (int l = 0; l < p.layers; ++l) {
      const uint64_t revision = exl3_global_ ? exl3_global_->policy.revision(l)
                                             : exl3_residency_.empty() ? 1 : exl3_residency_[l].revision();
      if (revision == p.exl3_revisions[l]) continue;
      bind_exl3(l);
      auto* mask = p.exl3_resident + l * p.experts;
      if (exl3_global_ && p.exl3_revisions[l]) moe_->publish_exl3_mask(l, mask, stream_);
      else moe_->publish_exl3_layer(l, mask, stream_);
      p.exl3_revisions[l] = revision;
    }
  }
  // Hold at most one retired executable. Its final replay and transport
  // have settled above. This owner also covers capture or launch failure.
  std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, decltype(&cudaGraphExecDestroy)>
      retired(nullptr, cudaGraphExecDestroy);
  if (needs_capture) {
    // All plan creation and allocations precede capture. Decode uses device
    // request/position arrays, so advancing context does not bake a position.
    for (int l = 0; l < p.weight_layers; ++l) {
      build_layer_objects(loader_.load_layer(l));
      if (!csa2_->prepare(T)) throw std::runtime_error("GPU paging: CSA2 plans unavailable");
    }
    if (capture_tail && !globals_.lm_head_x.tiles &&
        !gemm_.ensure_plan(T, lm_vocab_count_, cfg_.hidden_size, DType::BF16, GemmOut::F32, cfg_.hidden_size))
      return false;
    if (replace) {
      // Shapes change as agents come and go. Reuse a retired variant's TP
      // cells after its graph completes; its slot and memory cost stay bounded.
      auto oldest = std::min_element(p.graphs.begin(), p.graphs.end(),
          [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; });
      if (oldest->second.exec) {
        if (p.overlap_target_destroy) retired.reset(oldest->second.exec);
        else DGPP_CUDA_OK(cudaGraphExecDestroy(oldest->second.exec));
        oldest->second.exec = nullptr;
        ++p.target_replacements;
      }
      auto node = p.graphs.extract(oldest);
      node.key() = key;
      it = p.graphs.insert(std::move(node)).position;
    } else if (it == p.graphs.end()) {
      const int variant = static_cast<int>(p.graphs.size());
      it = p.graphs.try_emplace(key).first;
      it->second.variant = variant;
    }
    auto& g = it->second;
    g.projects_draft = rows.num_requests == 1 && capture_tail && compact_verify_ && early_draft_input_ == 2;
    if (g.projects_draft && !p.draft_input) {
      DGPP_CUDA_OK(cudaStreamCreateWithFlags(&p.draft_input, cudaStreamNonBlocking));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&p.draft_start, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&p.draft_done, cudaEventDisableTiming));
    }
    g.inputs.resize(p.layers); g.outputs.resize(p.layers);
    cudaGraph_t graph = nullptr;
    bool recording = false, capturing = false;
    try {
      if (boundary_) {
        if (g.segment_recorded) boundary_->graph_segment_replace(g.variant);
        else boundary_->graph_segment_begin(g.variant);
        recording = true;
        g.segment_recorded = false;
      }
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
      capturing = true; paged_graph_capture_ = true; p.capturing = &g;
      // Capture the first window as well as the per-layer boundary windows.
      // Their side stream must fork and rejoin within this graph on every replay.
      const size_t prefetch_start = prefetch_.launches();
      if (prefetching(rows.decode)) {
        if (p.ffn_lookahead == 4 || p.ffn_lookahead == 6) {
          prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());
          prefetch_router(loader_.load_layer(0), T);
        }
        prefetch_attention_side(0, T);
      }
      for (int l = 0; l < p.layers; ++l) {
        if (p.layer_stamps) launch_expert_layer_stamp(p.layer_stamps + l, stream_);
        begin_visit(l, T);
        enqueue_layer(loader_.load_layer(visit_.layer), visit_.layer, T, rows);
        if (p.completed_layers && ((l + 1) % p.hit_group_layers == 0 || l + 1 == p.layers))
          launch_expert_hit_progress(p.device_completed_layers, l + 1, stream_);
      }
      join_comb();
      prefetch_.join(stream_);
      if (p.layer_stamps) launch_expert_layer_stamp(p.layer_stamps + p.layers, stream_);
      if (capture_tail) {
        normalize_head(0, T);
        target_head_logits(h_, T, logits_);
        if (mtp_) store_draft_hidden(main_hidden_, rows.req_ids, rows.pos, T);
        if (compact_verify_)
          target_tile_max(T);
        else copy_decode_mirrors(T);
      }
      if (g.projects_draft) DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, p.draft_done));
      // This final publication wakes the same CPU that handles a paused
      // layer. The ordinary completion event still owns graph retirement.
      if (p.wait_for_gpu_signal)
        launch_expert_hit_progress(p.device_pending_layer, p.layers + 1, stream_);
      paged_graph_capture_ = false; p.capturing = nullptr;
      DGPP_CUDA_OK(cudaStreamEndCapture(stream_, &graph)); capturing = false;
      if (recording) {
        recording = false;
        boundary_->graph_segment_end();
        g.segment_recorded = true;
      }
      if (paged_pdl_ || paged_woa_lead_) {
        const pdl::EdgeFilter attention_output_edge = [](const char* from, const char* to) {
          return from && to && std::strstr(from, "attn_finish_kernel") && std::strstr(to, "woa_decode_kernel");
        };
        const auto stats = pdl::programmatic_edges(graph, paged_pdl_ ? nullptr : attention_output_edge);
        DGPP_LOG_INFO("dsv41 target graph {}: {} programmatic edges", g.variant, stats.converted);
      }
      DGPP_CUDA_OK(cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0));
      DGPP_CUDA_OK(cudaGraphDestroy(graph)); graph = nullptr;
      g.cur = cur_; g.next = nxt_; g.pre = pre_cur_; g.pre_next = pre_nxt_;
      DGPP_LOG_INFO("dsv41 GPU paging: captured target graph {}, rows={}, requests={}, L2 prefetch launches={}, output tail={}, tile maxima={}",
                    g.variant, T, rows.num_requests, prefetch_.launches() - prefetch_start, capture_tail, capture_tail && compact_verify_);
    } catch (...) {
      paged_graph_capture_ = false; p.capturing = nullptr;
      if (capturing) (void)cudaStreamEndCapture(stream_, &graph);
      prefetch_.discard_window();
      if (graph) (void)cudaGraphDestroy(graph);
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
      g.last_use = 0;
      if (recording) { try { boundary_->graph_segment_end(); g.segment_recorded = true; } catch (...) {} }
      if (!exl3_paged_decode_) p.graphs.erase(it);
      throw;
    }
  }
  auto& g = it->second;
  cur_ = g.cur; nxt_ = g.next; pre_cur_ = g.pre; pre_nxt_ = g.pre_next;
  // Each layer writes serviced and all live IDs before the host consumes
  // them. Only the request flag carries state across replays.
  for (int l = 0; l < p.layers; ++l) p.demands[l].request = 0;
  if (p.pending_layer) *p.pending_layer = 0;
  if (p.completed_layers) __atomic_store_n(p.completed_layers, 0u, __ATOMIC_RELEASE);
  // Cache changes occur only in the engine thread while a demand gate
  // holds the main stream. Its independent service stream must never wait
  // on that paused stream. Before release, service kernels are completed.
  const bool direct_store = expert_cache_ && expert_cache_->memory().packet_direct != expert::PacketDirect::kOff;
  if (expert_cache_ && !direct_store) expert_cache_->set_execution_context(p.service);
  const auto profile_started = p.profile_publish ? std::chrono::steady_clock::now()
                                                 : std::chrono::steady_clock::time_point{};
  if (expert_cache_ && !direct_store)
    p.publish(*expert_cache_, expert_cache_map_, cfg_.hidden_size, cfg_.moe_intermediate_size / world_,
              cfg_.experts_nvfp4 ? 16 : 32, false, g.direct_packets);
  int accounted = 0;
  std::vector<uint64_t> layer_bytes, layer_reads;
  if (p.layer_stamps) { layer_bytes.resize(p.layers); layer_reads.resize(p.layers); }
  std::vector<size_t> hit_experts(T * cfg_.num_experts_per_tok);
  auto account = [&](int end, bool after_graph = false) {
    if (end <= accounted) return;
    const auto start = p.profile_publish ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
    for (; accounted < end; ++accounted) {
      if (p.demands[accounted].serviced) continue;
      if (exl3_paged_decode_) {
        bind_exl3(accounted);
        moe_->account_exl3_hits({p.demands[accounted].ids, hit_experts.size()});
        continue;
      }
      for (size_t j = 0; j < hit_experts.size(); ++j)
        hit_experts[j] = expert_cache_map_[visit_for_step(accounted).layer].at(
            p.demands[accounted].ids[j]);
      expert_cache_->record_native_hits(hit_experts, g.direct_packets, g.flat_prebound);
    }
    if (p.profile_publish) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - start).count();
      p.hit_account_ns += elapsed;
      if (after_graph) p.tail_hit_account_ns += elapsed;
    }
  };
  const uint64_t initial_misses = p.misses, initial_reads = p.exl3_reads, initial_bytes = p.exl3_bytes;
  const auto target_start = p.time_exl3 ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
  static const bool early_exl3_release = [] {
    const char* mode = std::getenv("DGPP_EXL3_EARLY_PROMOTION_RELEASE");
    return mode && std::string_view(mode) == "1";
  }();
  bool promotions_pending = false;
  std::future<bool> destroy;
  cudaGraphExec_t retired_exec = nullptr;
  bool launched = false;
  try {
    if (direct_store) {
      // Queue both the payload dependency and any directory upload on the
      // launching stream, before handing the backend to the independent gate service.
      if (g.direct_packets)
        p.publish(*expert_cache_, expert_cache_map_, cfg_.hidden_size, cfg_.moe_intermediate_size / world_, 32,
                  false, true, stream_, g.flat_prebound);
      expert_cache_->set_execution_context(p.service);
    }
    if (boundary_) boundary_->graph_segment_arm(g.variant);
    expert::DemandReadWindow demand_window(expert_cache_.get());
    DGPP_CUDA_OK(cudaGraphLaunch(g.exec, stream_)); launched = true;
    DGPP_CUDA_OK(cudaEventRecord(p.done, stream_));
    if (retired) {
      CUcontext context = nullptr;
      if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
        throw std::runtime_error("GPU paging: missing context for target graph retirement");
      retired_exec = retired.get();
      destroy = std::async(std::launch::async, [context, exec = retired_exec] {
        if (cuCtxSetCurrent(context) != CUDA_SUCCESS) return false;
        DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
        return true;
      });
      retired.release();
      ++p.async_target_destroys;
    }
    for (;;) {
      if (const int l = p.next_demand(accounted); l < p.layers) {
        auto& demand = p.demands[l];
        bool released = false;
        const auto release_gate = [&] {
          // The next layer cannot publish until this layer sees its release.
          if (p.pending_layer) __atomic_store_n(p.pending_layer, 0u, __ATOMIC_RELAXED);
          if (p.release_mailboxes) {
            // The next layer cannot request another transfer until this write
            // has executed, so the pinned binding source stays valid throughout.
            const auto addr = reinterpret_cast<CUdeviceptr>(&p.release_mailboxes[l].request);
            if (cuStreamWriteValue32(p.service, addr, 2u, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS)
              throw std::runtime_error("GPU paging: failed to release a serviced layer");
          } else {
            __atomic_store_n(&demand.request, 2u, __ATOMIC_RELEASE);
          }
          released = true;
        };
        if (exl3_paged_decode_) {
          if (exl3_global_) account(l);
          bind_exl3(l);
          // Every layer shares the cold staging slab. A new read may not
          // overwrite a source still being copied into the resident pool.
          if (promotions_pending) moe_->wait_exl3_service();
          const auto stats = moe_->service_exl3_misses(
              g.inputs[l], T, l, &demand, p.service,
              !exl3_global_ && early_exl3_release && p.release_mailboxes ? std::function<void()>(release_gate) : std::function<void()>{});
          promotions_pending = stats.promotions_pending;
          p.exl3_early_promotion_layers += promotions_pending;
          p.exl3_bytes += stats.bytes;
          p.exl3_reads += stats.reads;
          if (p.layer_stamps) {
            layer_bytes[l] = stats.bytes;
            layer_reads[l] = stats.reads;
          }
          // The gated graph has consumed layers through l. A global eviction
          // from a later layer must reach its mask before the gate opens. All
          // expert addresses are stable, so these are mask-only uploads.
          if (exl3_global_) {
            for (int next = l + 1; next < p.layers; ++next) {
              const auto revision = exl3_global_->policy.revision(next);
              if (p.exl3_revisions[next] == revision) continue;
              bind_exl3(next);
              moe_->publish_exl3_mask(next, p.exl3_resident + next * p.experts, p.service);
              p.exl3_revisions[next] = revision;
            }
          }
          if (!p.release_mailboxes) DGPP_CUDA_OK(cudaStreamSynchronize(p.service));
          if (!exl3_global_) account(l);
        } else {
          const int physical = visit_for_step(l).layer;
          const auto bytes_before = p.layer_stamps ? expert_cache_->stats().demand_bytes : 0;
          const auto reads_before = p.layer_stamps ? expert_cache_->read_stats().completed : 0;
          const auto selected = std::span<const int32_t>(demand.ids, T * cfg_.num_experts_per_tok);
          const bool early = expert::early_demand_enabled();
          // The acquire-load above observes exact graph routes. Queue the first
          // known misses before accounting prior layers or rebinding the MoE.
          // This does not change residency; mutation still happens at the gate.
          expert::ProjectionReads split;
          if (sm12x_projection_mode()) {
            split = expert_cache_->prime_projections(selected, expert_cache_map_[physical]);
            split.delay_gate = sm12x_projection_mode() == 2;
          }
          if (early && split.tickets.empty()) (void)expert_cache_->prime_demand(selected, expert_cache_map_[physical]);
          account(l);
          // Reads into staging can overlap the graph wave. Wait for its last
          // weight and slot access before service reuses the packet or admits
          // an expert into a slot that the graph might still be reading.
          if (p.gpu_resident_wave) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (!__atomic_load_n(&demand.resident_done, __ATOMIC_ACQUIRE)) {
              const auto status = cudaEventQuery(p.done);
              if (status != cudaErrorNotReady) DGPP_CUDA_OK(status);
              if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("GPU paging: resident wave did not complete");
              std::this_thread::yield();
            }
          }
          // The graph started the shared expert before routing. Fill only its
          // routed slots here, then release the gate for the ordered sum.
          moe_->rebind(moe_view(loader_.load_layer(physical).moe));
          const GlmMoeLayer::ReadyRoutes ready{
              selected, g.route_ids, g.route_weights, split.tickets.empty() ? nullptr : &split,
              p.gpu_resident_wave ? p.host_tables + physical * PagedGraphs::words : nullptr};
          moe_->enqueue_paged(g.inputs[l], g.outputs[l], T, *expert_cache_, expert_cache_map_[physical], p.service,
                              MoeExpertKernel::kGemv, nullptr, &ready);
          if (ready.projections) { ++p.projection_waves; p.projection_pending += split.down_pending_at_gate; }
          // Submit dirty bindings behind the expert kernels. The release must
          // become visible after both the bindings and the expert outputs.
          if (!direct_store || g.direct_packets)
            p.publish(*expert_cache_, expert_cache_map_, cfg_.hidden_size, cfg_.moe_intermediate_size / world_,
                      cfg_.experts_nvfp4 ? 16 : 32, /*pending_experts=*/true, g.direct_packets, nullptr, g.flat_prebound);
          else if (!p.release_mailboxes)
            DGPP_CUDA_OK(cudaStreamSynchronize(p.service));
          if (p.layer_stamps) {
            layer_bytes[l] = expert_cache_->stats().demand_bytes - bytes_before;
            layer_reads[l] = expert_cache_->read_stats().completed - reads_before;
          }
        }
        ++p.misses; accounted = l + 1;
        if (!released) release_gate();
      }
      // A demanded read above always takes priority. The graph publishes
      // these milestones in layer order, after its route writes and FFN fold.
      // History still observes each hit exactly once, before any later miss
      // changes residency. On resident passes the next layers hide the work.
      if (p.completed_layers) {
        const int through = static_cast<int>(__atomic_load_n(p.completed_layers, __ATOMIC_ACQUIRE));
        if (through > accounted) {
          if (p.profile_publish) p.overlapped_hit_layers += through - accounted;
          account(through);
        }
      }
      const auto status = cudaEventQuery(p.done);
      if (status == cudaSuccess) break;
      if (status != cudaErrorNotReady) DGPP_CUDA_OK(status);
      if (p.wait_for_gpu_signal)
        arm_wait_while_equal(p.pending_layer, 0, 64);
      else
        std::this_thread::yield();
    }
    // It is now safe to republish bindings or to enter an eager path.
    if (promotions_pending) moe_->wait_exl3_service();
    // Tile maxima are visible and every demand gate has retired. Read the
    // draft weights during transport retirement, hit accounting and the
    // host token pick. The cached weights are independent of the verdict.
    // A multi-slot target stores each hidden row by device slot and position.
    // Only a single-slot pass can hand this contiguous projection to its draft.
    if (rows.num_requests == 1 && capture_tail && compact_verify_)
      start_draft_input(rows.req, rows.pos0, T, g.projects_draft);
    demand_window.end();
    if (boundary_) boundary_->graph_segment_finish();
    if (destroy.valid()) {
      const auto join = std::chrono::steady_clock::now();
      if (!destroy.get()) DGPP_CUDA_OK(cudaGraphExecDestroy(retired_exec));
      p.target_destroy_join_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - join).count();
    }
    account(p.layers, true);
    if (expert_cache_) {
      expert_cache_->set_execution_context(stream_);
      if (expert_cache_->observations() - expert_last_adapt_ >= expert_adapt_every_routes_) {
        expert_cache_->adapt(); expert_last_adapt_ = expert_cache_->observations();
      }
    }
    ++p.passes;
    g.last_use = p.passes;
    if (exl3_paged_decode_) {
      if (p.time_exl3) {
        const size_t bucket = std::min<uint64_t>(2, p.exl3_reads - initial_reads);
        auto& t = p.exl3_timings[T][bucket];
        ++t.count;
        t.bytes += p.exl3_bytes - initial_bytes;
        t.elapsed_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - target_start).count();
      }
      p.exl3_full_hit_passes += p.misses == initial_misses;
      if (p.passes == 1 || p.passes % 100 == 0)
        DGPP_LOG_INFO("EXL3 target graphs: {} passes, {} entirely resident, {} layer misses, {} expert reads, {} bytes",
                      p.passes, p.exl3_full_hit_passes, p.misses, p.exl3_reads, p.exl3_bytes);
    }
    if (p.layer_stamps) {
      const uint64_t unix_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch()).count();
      // Eight u64 per row: pass, target rows, layer, GPU start/end ns,
      // demanded file bytes, completed record reads, pass-end Unix ns.
      // Adjacent markers include all main-stream dependencies and paging
      // waits. Never subtract clocks between devices or sum rank durations.
      for (int l = 0; l < p.layers; ++l) {
        const uint64_t record[]{p.passes, static_cast<uint64_t>(T), static_cast<uint64_t>(l),
            p.layer_stamps[l], p.layer_stamps[l+1], layer_bytes[l], layer_reads[l], unix_ns};
        p.layer_trace.write(reinterpret_cast<const char*>(record), sizeof(record));
      }
      p.layer_trace.flush();
    }
    if (p.profile_publish) {
      p.profiled_walk_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now()-profile_started).count();
      // Cumulative host wall clocks, not GPU kernel timings. Publication is
      // nested in walk time; never add them together. Keep this diagnostic
      // opt-in so normal serving does not pay clock or per-pass logging cost.
      DGPP_LOG_INFO("dsv41 publish profile: passes={} rows={} misses={} calls={} build_ns={} transfer_wait_ns={} bytes={} walk_ns={} hit_ns={} trailing_hit_ns={} early_layers={}",
          p.passes, T, p.misses, p.publish_calls, p.publish_build_ns,
          p.publish_transfer_wait_ns, p.publish_bytes, p.profiled_walk_ns, p.hit_account_ns, p.tail_hit_account_ns, p.overlapped_hit_layers);
    }
    if (p.passes == 1 || p.passes % 100 == 0)
      DGPP_LOG_INFO("dsv41 GPU paging: {} target replays, {} serviced layer misses", p.passes, p.misses);
    if (sm12x_projection_mode() && p.passes % 100 == 0)
      DGPP_LOG_INFO("projection waves: {}, down reads outstanding at gate launch: {}", p.projection_waves, p.projection_pending);
  } catch (...) {
    if (p.release_mailboxes || direct_store) (void)cudaStreamSynchronize(p.service);
    for (int l = 0; l < p.layers; ++l) __atomic_store_n(&p.demands[l].request, 3u, __ATOMIC_RELEASE);
    if (launched || direct_store) (void)cudaStreamSynchronize(stream_);
    if (direct_store) p.published_revision = 0;  // retry rebuilds the complete pinned and device tables
    if (destroy.valid()) {
      try {
        if (!destroy.get()) (void)cudaGraphExecDestroy(retired_exec);
      } catch (...) {}  // preserve the original replay failure
    }
    try { if (expert_cache_) expert_cache_->set_execution_context(stream_); } catch (...) {}
    throw;
  }
  return true;
}

bool Dsv41Model::prefill_batch_fits(const RowRun& run) const {
  if (!prefill_bounded_ || !run.num_spans) return true;
  int rows = run.decode_rows();
  for (int sp = run.decode_spans; sp < run.num_spans; ++sp) {
    if (run.span_last_chunk && !run.span_last_chunk[sp]) continue;
    const int carried = !run.span_first_chunk || run.span_first_chunk[sp] ? 0
        : prefill_tails_.at(static_cast<size_t>(run.span_reqs[sp])).rows;
    rows += std::min(cfg_.sliding_window, carried + run.span_lens[sp]);
  }
  return rows <= max_tokens_;
}

void Dsv41Model::prefetch_draft_input_weights() {
  if (!draft_pick_prefetch_bytes_ || !mtp_ || !prefetching(true)) return;
  const auto& w = draft_stage(0).main_proj;
  if (!w.payload) return;
  const size_t bytes = std::min(draft_pick_prefetch_bytes_, static_cast<size_t>(w.rows) * w.cols);
  launch_l2_prefetch(w.payload, bytes, prefetch_.boundary_rate(), stream_);
}

void Dsv41Model::ensure_candidate_tiles() {
  if (verify_maxima_) return;
  if (!h_verify_maxima_)
    h_verify_maxima_ = pinned_alloc<sample::Candidate>(size_t(max_decode_rows_) * dsv41_verify_tiles(lm_vocab_count_));
  DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&verify_maxima_), h_verify_maxima_, 0));
  const char* sparse = std::getenv("DGPP_DSV41_SPARSE_GRAMMAR");
  sparse_target_projection_ = sparse && std::string_view(sparse) == "2";
  if (sparse_target_projection_ || (sparse && std::string_view(sparse) == "1"))
    DGPP_CUDA_OK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_sparse_logits_), h_tail_logits_, 0));
}

void Dsv41Model::collect_candidate_tiles(Outputs& out, int rows) {
  out.lm_vocab_begin = lm_vocab_begin_;
  out.lm_vocab_count = lm_vocab_count_;
  const int tiles = dsv41_verify_tiles(lm_vocab_count_);
  for (int r = 0; r < rows; ++r) {
    const auto* row = h_verify_maxima_ + size_t(r) * tiles;
    auto best = row[0];
    for (int i = 1; i < tiles; ++i)
      if (row[i].logit > best.logit) best = row[i];
    out.local_candidates.push_back(best);
  }
  compact_verify_rows_ = rows;
}

Dsv41Model::CandidateScope Dsv41Model::draft_candidate_scope(int requests) {
  pending_full_head_rows_ = 0;
  compact_draft_ = requests > 1 ? batch_draft_candidates_enabled_ : draft_candidates_enabled_;
  if (compact_draft_) ensure_candidate_tiles();
  return {compact_draft_};
}

bool Dsv41Model::collect_draft_candidate(Outputs& out, int rows) {
  if (!compact_draft_) return false;
  collect_candidate_tiles(out, rows);
  return true;
}

void Dsv41Model::publish_draft_logits(int rows) {
  if (compact_draft_) {
    dsv41_verify_tile_max(logits_, rows, lm_vocab_count_, lm_vocab_begin_, verify_maxima_, stream_);
  } else {
    DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits_, size_t(rows) * lm_vocab_count_ * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
  }
}

Dsv41Model::Outputs Dsv41Model::session_verify_candidates(int req, const std::vector<int64_t>& tokens, bool full_logits) {
  const char* flag = std::getenv("DGPP_DSV41_GPU_CANDIDATES");
  compact_verify_ = !full_logits && flag && (flag[0] == '1' || flag[0] == '2' || flag[0] == '3');
  compact_verify_rows_ = 0;
  pending_full_head_rows_ = 0;
  try {
    if (compact_verify_) ensure_candidate_tiles();
    auto out = Base::session_verify(req, tokens);
    if (compact_verify_ && screen_tiles_ && verify_head_mode() == VerifyHead::Shadow) {
      const int rows = static_cast<int>(tokens.size());
      // Verify on the same hidden states and leave the full logits in place
      // for the grammar. The draft base-logit buffer is free at this point.
      mx_head_logits(h_, rows, base_logits_);
      dsv41_rescore_verify_tiles(base_logits_, h_, globals_.lm_head, cfg_.hidden_size, rows, lm_vocab_count_,
                                 lm_vocab_begin_, screen_tiles_, verify_maxima_, stream_);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      Outputs screened;
      collect_candidate_tiles(screened, rows);
      std::string picks;
      for (int i = 0; i < rows; ++i) {
        const auto ref = out.local_candidates.at(i), candidate = screened.local_candidates.at(i);
        picks += std::format(" {}:{:08x}:{}:{:08x}", ref.id, std::bit_cast<uint32_t>(ref.logit),
                             candidate.id, std::bit_cast<uint32_t>(candidate.logit));
      }
      DGPP_LOG_INFO("verify head shadow rank={} rows={} picks{}", rank_, rows, picks);
    }
    if (compact_verify_ && screened_target_head())
      pending_full_head_rows_ = compact_verify_rows_;
    if (!compact_verify_) prefetch_draft_input_weights();
    compact_verify_ = false;
    return out;
  } catch (...) { compact_verify_ = false; throw; }
}

std::vector<Dsv41Model::Outputs> Dsv41Model::session_verify_batch_candidates(
    const std::vector<int>& reqs, const std::vector<std::vector<int64_t>>& feeds, std::vector<int>* offsets) {
  const char* flag = std::getenv("DGPP_DSV41_GPU_CANDIDATES");
  // A single-row feed can require arbitrary sampling or logprobs. Its
  // caller consumes the full row after rollback. Shadow diagnostics retain
  // the ordinary batched head and their separate single-request comparison.
  const std::string_view mode = flag ? flag : "";
  if ((mode != "2" && mode != "3") || verify_head_mode() == VerifyHead::Shadow ||
      std::any_of(feeds.begin(), feeds.end(), [](const auto& feed) { return feed.size() <= 1; }))
    return Base::session_verify_batch(reqs, feeds, offsets);
  ensure_candidate_tiles();
  compact_verify_ = true;
  CandidateScope restore{compact_verify_};
  // A batch can transfer only local winners while retaining the ordinary
  // target head's arithmetic. Single-request verification keeps its own head.
  exact_batch_head_ = mode == "3";
  CandidateScope restore_head{exact_batch_head_};
  compact_verify_rows_ = pending_full_head_rows_ = 0;
  auto outputs = Base::session_verify_batch(reqs, feeds, offsets);
  if (screened_target_head())
    pending_full_head_rows_ = compact_verify_rows_;
  return outputs;
}

std::optional<sample::Candidate> Dsv41Model::verification_sparse_max(
    int row, const uint32_t* mask, int vocab, int allowed) {
  if (!mapped_sparse_logits_ || !mask || allowed <= 0 || allowed > Dsv41SparseLogits::capacity)
    return std::nullopt;
  if (row < 0 || row >= compact_verify_rows_) throw std::out_of_range("compact verification row");
  Dsv41SparseLogits selected;
  const int end = std::min(vocab, lm_vocab_begin_ + lm_vocab_count_);
  for (int word = lm_vocab_begin_ / 32; word * 32 < end; ++word) {
    uint32_t bits = mask[word];
    while (bits) {
      const int id = word * 32 + std::countr_zero(bits);
      if (id >= lm_vocab_begin_ && id < end) {
        if (selected.count == selected.capacity) return std::nullopt;
        selected.offsets[selected.count++] = id - lm_vocab_begin_;
      }
      bits &= bits - 1;
    }
  }
  sample::Candidate best{lm_vocab_begin_, -INFINITY};
  if (selected.count == 0) return best;
  float* logits = logits_ + static_cast<size_t>(row) * lm_vocab_count_;
  // A screened target already has its normalized hidden rows. A sparse
  // grammar needs only the original BF16 dots for its allowed vocabulary.
  // Keep the full-head fallback armed for a later dense mask or logits read.
  const int hidden = cfg_.hidden_size;
  const bool projected = pending_full_head_rows_ && sparse_target_projection_ && dense_mma_ &&
      !gemm_.bf12_lookup(globals_.lm_head) &&
      try_mma_gemv_bf16_columns(h_ + size_t(row) * hidden, globals_.lm_head, logits, lm_vocab_count_,
                                hidden, selected.offsets, selected.count, gemm_ws_, gemm_ws_bytes_, stream_);
  if (projected) {
    if (++sparse_projected_rows_ == 1)
      DGPP_LOG_INFO("dsv41 sparse target head: projected {} allowed rank-local logits", selected.count);
  } else {
    restore_full_target_logits();
  }
  if (selected.offsets[selected.count - 1] - selected.offsets[0] + 1 == selected.count) {
    DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits + selected.offsets[0], selected.count * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
  } else {
    dsv41_gather_sparse_logits(logits, selected, mapped_sparse_logits_, stream_);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  // Visit allowed IDs in vocabulary order, matching local_masked_max even
  // for ties, a NaN at the start of the rank, and an empty rank.
  for (int i = 0; i < selected.count; ++i) {
    if (selected.offsets[i] == 0 || h_tail_logits_[i] > best.logit)
      best = {lm_vocab_begin_ + selected.offsets[i], h_tail_logits_[i]};
  }
  return best;
}

std::vector<float> Dsv41Model::verification_logits_row(int row) {
  if (row < 0 || row >= compact_verify_rows_) throw std::out_of_range("compact verification row");
  restore_full_target_logits();
  // Called before rollback/redrafting can overwrite the target head. Grammar
  // constraints need a full row only when its unmasked winner is forbidden.
  DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits_ + static_cast<size_t>(row) * lm_vocab_count_,
      static_cast<size_t>(lm_vocab_count_) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  return {h_tail_logits_, h_tail_logits_ + lm_vocab_count_};
}

Dsv41Model::Outputs Dsv41Model::run_rows(const RowRun& run) {
  prepared_draft_rows_ = 0;
  if (run.capture && expert_cache_)
    throw std::logic_error("run_rows: expert paging requires eager execution");
  const int T = run.T, req = run.req;
  if (run.capture && loader_.residency() != Dsv41Residency::Resident)
    throw std::logic_error("run_rows: a capture needs a resident stack");
  const int H = cfg_.hidden_size;
  const RowInputs in = begin_run(run);
  if (ffn_b_pending_) {  // a walk that threw past a pending fold
    if (boundary_ && ffn_b_begun_) boundary_->end_async();
    ffn_b_pending_ = false;
    ffn_b_begun_ = false;
  }
  cur_ = streams_a_;
  nxt_ = streams_b_;
  // Layer 0's collapse reads the constant one-hot (1, 0, 0, 0) directly:
  // the sites rotate through pre_a_ / pre_b_ from there (no copy node —
  // the decode graph is kernels-only by contract).
  pre_cur_ = one_hot_;
  pre_nxt_ = pre_a_;
  // The Engram staging forked before the first layer (both tables' rows
  // gathered by the host while layer 0 runs); the contexts advance now.
  if (engram_) {
    // A scalar prefill chunk names itself (its host ids, first position and
    // slot) so the stage can take the rows a prestage gathered ahead.
    // (one request's rows: the plain chunk, or the scheduler's one-span walk
    // without decoders — prefill_batch names both by the prompt's pointer).
    const bool scalar_chunk = !run.decode && !run.capture && run.decode_spans == 0 && run.num_spans <= 1 &&
                              run.ids != nullptr;
    engram_->stage(in.tokens, T, in.req_ids, in.pos, in.spans, in.num_requests, d_ctx_, stream_,
                   scalar_chunk ? run.ids : nullptr, run.pos0, req);
    engram_->context_rows(in.tokens, T, in.req_ids, in.pos, in.spans, in.num_requests, d_ctx_, spec_ctx_, stream_);
    // The next chunk's rows, gathered while this one runs (engine.ngram_prestage):
    // issued by the last Engram layer once its embed consumed the rows a
    // prestage may have staged for THIS chunk (the channel holds one chunk).
    const int n_prefix = cfg_.engram_max_ngram_size - 1;
    prestage_due_ = {};
    if (scalar_chunk && run.next_ids != nullptr && run.next_T > 0 && T >= n_prefix)
      prestage_due_ = {run.next_ids, run.next_T, run.next_pos0, req, run.ids + T - n_prefix, n_prefix};
  }
  gather_embedding(in.tokens, T, run.capture);
  Outputs out;
  const bool traces = !run.decode && route_traces_;
  // Keep the existing fold-overlap decision independent of whether the
  // caller needs the returned route vectors.
  const bool collect_routes = traces && h_route_ids_ != nullptr;
  const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
  WalkRows rows;
  rows.decode_spans = run.decode_spans;
  rows.tokens = in.tokens;
  rows.req_ids = in.req_ids;
  rows.pos = in.pos;
  rows.spans = in.spans;
  rows.num_requests = in.num_requests;
  rows.req = req;
  rows.pos0 = run.pos0;
  rows.decode = run.decode;
  rows.capture = run.capture;
  rows.snapshots = (run.decode || run.decode_spans > 0) && run.snapshots;
  rows.span_reqs = run.span_reqs;
  rows.span_pos0 = run.span_pos0;
  rows.span_lens = run.span_lens;
  rows.num_spans = run.num_spans;
  // The group prefill: several requests' cold prompts as the spans of one
  // walk. The dense sites, the MoE, the norms, the Engram and the head are
  // per row; the CSA2 attention and the kv publication run per span; each
  // reader retains its own tail and draft segment across yields. Under
  // the bounded prefill the decoder walks each span's last window rows
  // (its replay segment), packed span after span; a span within one
  // window is whole and floors at 0.
  const bool group = run.num_spans > 0;
  std::vector<int> span_row0;
  std::vector<int64_t> span_floor(static_cast<size_t>(std::max(run.num_spans, 0)), 0);
  std::vector<int32_t> dec_lens;   // the decoder phase's span tables (bounded group)
  std::vector<int64_t> dec_pos0;
  std::vector<int> dec_row0;
  if (group) {
    if (run.decode || run.capture) throw std::logic_error("run_rows: a group prefill is neither a decode nor a capture");
    if (!prefill_batch_fits(run)) throw std::invalid_argument("bounded decoder rows exceed workspace");
    int at = 0;
    for (int s = 0; s < run.num_spans; ++s) {
      const int len = run.span_lens[s];
      if (len <= 0 || len > prefill_group_span_limit())
        throw std::invalid_argument("run_rows: a group prefill span of " + std::to_string(len) +
                                    " rows exceeds the span limit " + std::to_string(prefill_group_span_limit()));
      if (s >= run.decode_spans && run.span_pos0[s] < 0) throw std::invalid_argument("negative prefill position");
      span_row0.push_back(at);
      at += len;
    }
    if (at != T) throw std::invalid_argument("run_rows: the group's spans do not cover the walk's rows");
    rows.span_floor = span_floor.data();
  }
  // DGPP_DSV41_CAPTURE_DECODE=1: an eager decode walk keeps every layer's
  // rows too (the decode-vs-prefill localizer in dsv41_model_test).
  // DGPP_DSV41_CAPTURE_PREFILL=1 likewise keeps a session prefill's
  // chunks' rows (the chunked-prefill gate's selection comparison).
  const bool capture_decode_env = std::getenv("DGPP_DSV41_CAPTURE_DECODE") != nullptr;
  const bool capture_prefill_env = std::getenv("DGPP_DSV41_CAPTURE_PREFILL") != nullptr;
  const bool capture_layers = run.capture_layers || (run.decode && !run.capture && capture_decode_env) ||
                              (!run.decode && !run.capture && capture_prefill_env);
  debug_capture_ = capture_layers;
  debug_sites_.clear();
  debug_index_logits_.clear();
  debug_layer_pre_.clear();
  // The teacher's streams replace the live ones before a layer (the
  // diagnostic forward only; the walk is synchronized per layer there).
  // The bounded prefill (plan §1.8, D8): the encoder layers over the chunk's
  // rows, the decoder's global KV published for every row at its first
  // layer, then the decoder over the replay segment only — the call's last
  // `sliding_window` rows (a chunk's tail carries over to the call's last
  // chunk, where the segment is assembled). `walk_rows` is the row count
  // the current layers walk; the head's rows land at `row_off` within the
  // chunk so finish_run's last row is the segment's.
  const bool bounded = prefill_bounded_ && !run.decode;
  const int dec0 = cfg_.decoder_first_layer();
  const int win = cfg_.sliding_window;
  auto& tail = prefill_tails_.at(static_cast<size_t>(req));
  auto* tail_streams = tail_streams_ + static_cast<size_t>(req) * win * 4 * H;
  auto* tail_pre = tail_pre_ + static_cast<size_t>(req) * win * 4;
  int walk_rows = T;
  int row_off = 0;
  if (bounded) {
    if (run.capture) throw std::logic_error("run_rows: the bounded prefill is never captured");
    for (int e : cfg_.engram_layer_ids)
      if (e >= dec0) throw std::logic_error("run_rows: the bounded prefill needs the Engram layers inside the encoder");
    if (!group && run.first_chunk) {
      tail.rows = 0;
      tail.end = run.pos0;
      tail.start = run.pos0;
    } else if (!group && tail.end != run.pos0) {
      throw std::logic_error("run_rows: a bounded chunk must follow its call's previous chunk");
    }
  }
  // The teacher's streams replace the live ones before a layer (the
  // diagnostic forward only; the walk is synchronized per layer there).
  const auto teach = [&](int i) {
    const std::vector<uint16_t>& src = (*debug_teacher_)[static_cast<size_t>(i)];
    if (src.size() != static_cast<size_t>(walk_rows) * 4 * H) throw std::invalid_argument("forward: teacher streams shape");
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_CUDA_OK(cudaMemcpy(cur_, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
    if (debug_teacher_pre_) {
      const std::vector<float>& pre = (*debug_teacher_pre_)[static_cast<size_t>(i)];
      if (pre.size() != static_cast<size_t>(walk_rows) * 4) throw std::invalid_argument("forward: teacher pre shape");
      if (pre_cur_ == one_hot_ || pre_cur_ == seg_pre_) pre_cur_ = pre_nxt_ == pre_a_ ? pre_b_ : pre_a_;
      DGPP_CUDA_OK(cudaMemcpy(pre_cur_, pre.data(), pre.size() * 4, cudaMemcpyHostToDevice));
    }
  };
  const auto rows_d2d = [&](void* dst, const void* src, size_t rows, size_t row_bytes) {
    if (rows > 0)
      DGPP_CUDA_OK(cudaMemcpyAsync(dst, src, rows * row_bytes, cudaMemcpyDeviceToDevice, stream_));
  };
  const size_t sb = static_cast<size_t>(4) * H * 2;  // a streams row's bytes
  const size_t pb = 4 * sizeof(float);               // a pre row's bytes
  std::vector<int> trace_rows;
  bool head = true;
  const int last_layer = (debug_layer_limit_ > 0 && debug_layer_limit_ < cfg_.num_hidden_layers && !run.decode)
                             ? debug_layer_limit_
                             : cfg_.num_hidden_layers;
  if (last_layer < cfg_.num_hidden_layers) head = false;  // the limited diagnostic walk: no head
  // The fold overlap: a prefill walk (one request's chunk or a group's
  // spans) on a multi-rank world, never a capture, a traced or a
  // diagnostic walk; the boundary per walk shape (the bounded decoder
  // re-packs the rows at dec0: its own, if any — the segments are short).
  const char* paged_overlap_setting = std::getenv("DGPP_EXPERT_PREFILL_OVERLAP");
  const bool paged_overlap = expert_cache_ && paged_overlap_setting && std::atoi(paged_overlap_setting) != 0;
  const bool overlap_walk = ((!expert_cache_ && fold_overlap_) || paged_overlap) && !run.decode && !run.capture && !capture_layers &&
                            debug_teacher_ == nullptr && !traces &&
                            (boundary_ != nullptr || fold_overlap_without_reducer_);
  // Construct the CPU owner of each actual expert row using the same pack
  // as the target walk. Park/resume keeps the session open; a new request
  // (including prefix attachment) opens a fresh epoch on the recycled slot.
  const auto bind_request_rows = [&] {
    exl3_request_rows_.clear();
    const auto identity = [&](int slot) {
      return session_epochs_.at(slot) * uint64_t(max_requests_) + slot + 1;
    };
    if (group) {
      for (int s = 0; s < rows.num_spans; ++s)
        exl3_request_rows_.insert(exl3_request_rows_.end(), rows.span_lens[s],
                                  rows.span_pos0[s] < 0 ? 0 : identity(rows.span_reqs[s]));
    } else if (run.batch_requests > 0) {
      for (int i = 0; i < walk_rows; ++i) exl3_request_rows_.push_back(identity(h_req_ids_[i]));
    } else {
      exl3_request_rows_.assign(walk_rows, identity(req));
    }
    if (exl3_request_rows_.size() != size_t(walk_rows))
      throw std::logic_error("EXL3 request residency: packed row count mismatch");
  };
  if (exl3_global_ || !exl3_residency_.empty()) bind_request_rows();
  const char* gpu_paging = std::getenv("DGPP_EXPERT_GPU_PAGING");
  // Eager verification stages a device span for each request. Spans, positions
  // and IDs change in place on replay, including when the scheduler swaps slots.
  const bool batch_verify = (paged_batch_verify_ || exl3_paged_decode_) && run.batch_requests > 1 && run.all_rows && rows.snapshots;
  const bool mx_paged = gpu_paging && gpu_paging[0] == '1' && expert_cache_ && expert_cache_->packed_fp4();
  const int graph_rows = exl3_paged_decode_ ? std::min(max_decode_rows_, ExpertDemand::max_packed_rows)
                                            : eager_verify_row_limit();
  const bool paged_candidate = (mx_paged || exl3_paged_decode_) && run.decode && !run.capture && !capture_layers &&
      !debug_teacher_ && !debug_capture_ && !traces && (rows.num_requests == 1 || batch_verify) &&
      last_layer == cfg_.num_hidden_layers && T <= graph_rows &&
      (!boundary_ || boundary_->supports_graph_segments());
  const bool capture_tail = paged_graph_tail_ && !packed_prefill_logits(run) &&
                            !group && T <= max_decode_rows_ && T <= logits_capacity_rows_;
  const bool paged_graph = paged_candidate && enqueue_paged_graph(T, rows, capture_tail);
  const bool tail_ready = paged_graph && capture_tail;
  if (tail_ready && mtp_) draft_row_ = 0;
  if (!paged_graph && prefetching(run.decode)) prefetch_attention_side(0, T);
  const int visits = last_layer + (last_layer > 35 ? cfg_.loop_visits() : 0);
  for (int step = 0; !paged_graph && step < visits; ++step) {
    if (debug_teacher_ && step > 0) teach(step - 1);
    begin_visit(step, walk_rows);
    const int layer = visit_.layer;
    const Dsv41LayerResident& r = loader_.load_layer(layer);
    if (bounded && layer == dec0) {
      flush_overlap();  // the prologue reads every row's streams
      // The decoder's global KV: this layer's attention-site input over the
      // chunk's rows (the site's coefficients are recomputed by the segment
      // walk below: the pointers stand). The compressor and index keys of
      // every row go to the pool now; the segment walk reads, never publishes.
      build_layer_objects(r);
      {
        float* const pc = pre_cur_;
        float* const pn = pre_nxt_;
        GlmMhcWeights aw;
        aw.fn = r.mhc.attn_fn;
        aw.base = r.mhc.attn_base;
        aw.scale = r.mhc.attn_scale;
        mhc_site(cur_, aw, r.attn_norm, T, rows.decode, run.decode_rows());
        pre_cur_ = pc;
        pre_nxt_ = pn;
      }
      if (!csa2_->prepare(T)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
      if (group) {
        float* const packed_pre = pre_cur_ == pre_a_ ? pre_b_ : pre_a_;
        int packed = 0;
        for (int sp = 0; sp < run.num_spans; ++sp) {
          const int original = span_row0[sp], len = run.span_lens[sp], request = run.span_reqs[sp];
          dec_row0.push_back(packed);
          if (sp < run.decode_spans) {
            rows_d2d(nxt_ + static_cast<size_t>(packed) * 4 * H,
                     cur_ + static_cast<size_t>(original) * 4 * H, len, sb);
            rows_d2d(packed_pre + static_cast<size_t>(packed) * 4,
                     pre_cur_ + static_cast<size_t>(original) * 4, len, pb);
            dec_lens.push_back(len); dec_pos0.push_back(run.span_pos0[sp]);
            packed += len;
            continue;
          }
          auto& carry = prefill_tails_[request];
          auto* saved = tail_streams_ + static_cast<size_t>(request) * win * 4 * H;
          auto* coefficients = tail_pre_ + static_cast<size_t>(request) * win * 4;
          if (!run.span_first_chunk || run.span_first_chunk[sp]) {
            carry.rows = 0; carry.start = carry.end = run.span_pos0[sp];
          } else if (carry.end != run.span_pos0[sp]) {
            throw std::logic_error("bounded continuation is not contiguous");
          }
          if (!csa2_->prepare(len)) throw std::runtime_error("bounded publish plans unavailable");
          csa2_->publish_prefill(x_ + static_cast<size_t>(original) * H, pool_, request, run.span_pos0[sp], len, stream_);
          const int take = std::min(len, win), keep = std::min(carry.rows, win - take);
          const int previous = carry.rows - keep;
          const bool last = !run.span_last_chunk || run.span_last_chunk[sp];
          if (!last) {
            // The source and destination can overlap. Shared temporary
            // scratch holds the retained prefix until the move completes.
            rows_d2d(tail_move_, saved + static_cast<size_t>(previous) * 4 * H, keep, sb);
            rows_d2d(saved, tail_move_, keep, sb);
            rows_d2d(seg_pre_, coefficients + static_cast<size_t>(previous) * 4, keep, pb);
            rows_d2d(coefficients, seg_pre_, keep, pb);
            rows_d2d(saved + static_cast<size_t>(keep) * 4 * H,
                     cur_ + static_cast<size_t>(original + len - take) * 4 * H, take, sb);
            rows_d2d(coefficients + static_cast<size_t>(keep) * 4,
                     pre_cur_ + static_cast<size_t>(original + len - take) * 4, take, pb);
            carry.rows = keep + take; carry.end = run.span_pos0[sp] + len;
            dec_lens.push_back(0); dec_pos0.push_back(run.span_pos0[sp]);
            segment_of(request) = {run.span_pos0[sp], 0, 0};
            continue;
          }
          rows_d2d(nxt_ + static_cast<size_t>(packed) * 4 * H,
                   saved + static_cast<size_t>(previous) * 4 * H, keep, sb);
          rows_d2d(packed_pre + static_cast<size_t>(packed) * 4,
                   coefficients + static_cast<size_t>(previous) * 4, keep, pb);
          rows_d2d(nxt_ + static_cast<size_t>(packed + keep) * 4 * H,
                   cur_ + static_cast<size_t>(original + len - take) * 4 * H, take, sb);
          rows_d2d(packed_pre + static_cast<size_t>(packed + keep) * 4,
                   pre_cur_ + static_cast<size_t>(original + len - take) * 4, take, pb);
          dec_lens.push_back(keep + take);
          dec_pos0.push_back(run.span_pos0[sp] + len - keep - take);
          span_floor[sp] = dec_pos0.back() > carry.start ? dec_pos0.back() : 0;
          packed += keep + take;
          carry.rows = 0;
        }
        if (packed == 0) { head = false; break; }
        std::swap(cur_, nxt_);
        pre_cur_ = packed_pre;
        pre_nxt_ = packed_pre == pre_a_ ? pre_b_ : pre_a_;
        walk_rows = packed;
        row_off = 0;
        rows.span_lens = dec_lens.data();
        rows.span_pos0 = dec_pos0.data();
        rows.window_floor = 0;
        rows.publish = false;
      } else {
      csa2_->publish_prefill(x_, pool_, req, run.pos0, T, stream_);
      const int take = std::min(T, win);
      if (!run.last_chunk) {
        // The tail: the last `window` rows of (old tail, this chunk) — the
        // encoder output and its collapse coefficients — for the call's last
        // chunk. No decoder, no head: this chunk's logits are unspecified.
        const int keep = std::min(tail.rows, win - take);
        const int from = tail.rows - keep;
        if (keep > 0 && from > 0) {
          rows_d2d(nxt_, tail_streams + static_cast<size_t>(from) * 4 * H, static_cast<size_t>(keep), sb);
          rows_d2d(tail_streams, nxt_, static_cast<size_t>(keep), sb);
          rows_d2d(seg_pre_, tail_pre + static_cast<size_t>(from) * 4, static_cast<size_t>(keep), pb);
          rows_d2d(tail_pre, seg_pre_, static_cast<size_t>(keep), pb);
        }
        rows_d2d(tail_streams + static_cast<size_t>(keep) * 4 * H, cur_ + static_cast<size_t>(T - take) * 4 * H,
                 static_cast<size_t>(take), sb);
        rows_d2d(tail_pre + static_cast<size_t>(keep) * 4, pre_cur_ + static_cast<size_t>(T - take) * 4,
                 static_cast<size_t>(take), pb);
        tail.rows = keep + take;
        tail.end = run.pos0 + T;
        seg_rows_ = 0;
        segment_of(req) = {run.pos0, 0};
        head = false;
        break;
      }
      // The segment: the tail's last rows before this chunk's last rows,
      // `window` at most, into the free streams buffer; its coefficients
      // into seg_pre_. The window floors at the segment's start unless the
      // segment holds every row of the call (then the rows before it stand
      // in the ring: the previous call's segment or decode wrote them).
      const int from_tail = std::min(tail.rows, win - take);
      const int R = from_tail + take;
      rows_d2d(nxt_, tail_streams + static_cast<size_t>(tail.rows - from_tail) * 4 * H, static_cast<size_t>(from_tail), sb);
      rows_d2d(seg_pre_, tail_pre + static_cast<size_t>(tail.rows - from_tail) * 4, static_cast<size_t>(from_tail), pb);
      rows_d2d(nxt_ + static_cast<size_t>(from_tail) * 4 * H, cur_ + static_cast<size_t>(T - take) * 4 * H,
               static_cast<size_t>(take), sb);
      rows_d2d(seg_pre_ + static_cast<size_t>(from_tail) * 4, pre_cur_ + static_cast<size_t>(T - take) * 4,
               static_cast<size_t>(take), pb);
      std::swap(cur_, nxt_);
      pre_cur_ = seg_pre_;
      pre_nxt_ = pre_a_;
      walk_rows = R;
      // A short final chunk can replay more rows than it contributes.
      // Keep that segment inside the scratch allocation; publish its tail
      // at the original prompt-row offset after the head has consumed it.
      row_off = std::max(0, T - R);
      rows.pos0 = run.pos0 + T - R;
      rows.window_floor = rows.pos0 > tail.start ? rows.pos0 : 0;
      rows.publish = false;
      tail.rows = 0;
      }  // !group
      if (exl3_global_ || !exl3_residency_.empty()) bind_request_rows();
    }
    MoeTraceStaging trace;
    rows.trace = nullptr;
    rows.moe_table_slot = run.capture ? layer : -1;
    if (collect_routes) {
      const size_t slot = static_cast<size_t>(step) * static_cast<size_t>(max_tokens_) * K;
      trace.ids = h_route_ids_ + slot;
      trace.weights = h_route_weights_ + slot;
      trace.biased = nullptr;
      rows.trace = &trace;
      out.route_ids.emplace_back();
      out.route_weights.emplace_back();
    }
    const int overlap_ta = (overlap_walk && walk_rows >= fold_overlap_min_rows_) ? overlap_boundary(walk_rows, rows) : 0;
    if (overlap_ta > 0) {
      enqueue_layer_overlap(r, layer, walk_rows, overlap_ta, rows,
                            /*flush=*/layer + 1 == last_layer || (bounded && layer + 1 == dec0));
    } else {
      flush_overlap();
      enqueue_layer(r, layer, walk_rows, rows);
    }
    if (collect_routes) trace_rows.push_back(walk_rows);
    if (capture_layers) {
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      std::vector<uint16_t> snap(static_cast<size_t>(walk_rows) * 4 * H);
      DGPP_CUDA_OK(cudaMemcpy(snap.data(), cur_, snap.size() * 2, cudaMemcpyDeviceToHost));
      out.layer_states.push_back(std::move(snap));
      std::vector<float> pre(static_cast<size_t>(walk_rows) * 4);
      DGPP_CUDA_OK(cudaMemcpy(pre.data(), pre_cur_, pre.size() * 4, cudaMemcpyDeviceToHost));
      debug_layer_pre_.push_back(std::move(pre));
      if (cfg_.is_index_source(layer)) {
        std::vector<int32_t> sel(static_cast<size_t>(walk_rows) * static_cast<size_t>(cfg_.index_topk));
        DGPP_CUDA_OK(cudaMemcpy(sel.data(), csa2_->debug_topk(), sel.size() * 4, cudaMemcpyDeviceToHost));
        out.dsa_selections.push_back(std::move(sel));
        IndexLogits lg;
        lg.rows = run.decode ? 0 : csa2_->debug_logits_rows();
        lg.stride = csa2_->debug_logits_stride();
        lg.entries = csa2_->debug_logits_entries();
        if (lg.rows > 0) {
          lg.values.resize(static_cast<size_t>(lg.rows) * static_cast<size_t>(lg.stride));
          DGPP_CUDA_OK(cudaMemcpy(lg.values.data(), csa2_->debug_logits(), lg.values.size() * 4, cudaMemcpyDeviceToHost));
        }
        lg.q_rows = walk_rows;
        lg.q_heads = csa2_cfg_.index_heads;
        lg.q_codes.resize(static_cast<size_t>(walk_rows) * static_cast<size_t>(lg.q_heads) * kCsa2IndexDim);
        lg.q_scales.resize(static_cast<size_t>(walk_rows) * static_cast<size_t>(lg.q_heads));
        DGPP_CUDA_OK(cudaMemcpy(lg.q_codes.data(), csa2_->debug_index_q_codes(), lg.q_codes.size(), cudaMemcpyDeviceToHost));
        DGPP_CUDA_OK(cudaMemcpy(lg.q_scales.data(), csa2_->debug_index_q_scales(), lg.q_scales.size() * 4, cudaMemcpyDeviceToHost));
        if (layer == cfg_.candidate_source_layer_id || cfg_.uses_candidates(layer)) {
          lg.cand.resize(static_cast<size_t>(walk_rows) * static_cast<size_t>(csa2_cfg_.candidate_blocks));
          lg.cand_counts.resize(static_cast<size_t>(walk_rows));
          DGPP_CUDA_OK(cudaMemcpy(lg.cand.data(), csa2_->debug_cand(), lg.cand.size() * 4, cudaMemcpyDeviceToHost));
          DGPP_CUDA_OK(cudaMemcpy(lg.cand_counts.data(), csa2_->debug_cand_counts(), lg.cand_counts.size() * 4, cudaMemcpyDeviceToHost));
        }
        debug_index_logits_.push_back(std::move(lg));
      }
    }
  }
  flush_overlap();  // the head reads every row's streams
  const bool packed_logits = packed_prefill_logits(run) || (bounded && group);
  std::vector<int> output_hidden_rows;
  if (bounded && group) {
    for (int sp = 0; sp < run.num_spans; ++sp) {
      if (sp < run.decode_spans) {
        if (!run.device_decode_outputs)
          for (int row = 0; row < run.span_lens[sp]; ++row) output_hidden_rows.push_back(span_row0[sp] + row);
      } else {
        output_hidden_rows.push_back(dec_lens[sp] ? dec_row0[sp] + dec_lens[sp] - 1 : -1);
      }
    }
  }
  if (head && !tail_ready) {
    // The head: the weighted collapse with the last site's pre, the final
    // norm, the lm head on every walked row (bounded: the segment's rows,
    // at the chunk's last rows; the rows before them read as NaN).
    if (debug_teacher_ && debug_teacher_->size() >= static_cast<size_t>(visits)) teach(visits - 1);
    if (row_off > 0 && run.all_rows) {
      DGPP_CUDA_OK(cudaMemsetAsync(logits_, 0xFF, static_cast<size_t>(row_off) * lm_vocab_count_ * sizeof(float), stream_));
      DGPP_CUDA_OK(cudaMemsetAsync(h_, 0xFF, static_cast<size_t>(row_off) * H * 2, stream_));
    }
    normalize_head(row_off, walk_rows);
    if (packed_logits) {
      auto selected = run;
      std::vector<uint8_t> keep;
      if (bounded && group) {
        keep.assign(run.num_spans, 1);
        for (int sp = run.decode_spans; sp < run.num_spans; ++sp)
          keep[sp] = dec_lens[sp] > 0 && (!run.output_spans || run.output_spans[sp]);
        selected.output_spans = keep.data();
      }
      project_head_rows(selected, [&](int input_row, int output_row, int count) {
        const int sp = run.decode_spans + output_row - run.decode_rows();
        const int source = input_row < run.decode_rows() ? input_row
                           : group && !dec_row0.empty() ? dec_row0[sp] + dec_lens[sp] - 1
                           : bounded ? row_off + walk_rows - 1 : input_row;
        head_logits(h_ + static_cast<size_t>(source) * H, count, logits_ + static_cast<size_t>(output_row) * lm_vocab_count_,
                    stream_);
      });
    } else {
      target_head_logits(h_ + static_cast<size_t>(row_off) * H, walk_rows,
                         logits_ + static_cast<size_t>(row_off) * lm_vocab_count_);
    }
    if (!group && walk_rows > T) {
      const size_t src = static_cast<size_t>(walk_rows - 1);
      const size_t dst = static_cast<size_t>(T - 1);
      if (!packed_logits)
        rows_d2d(logits_ + dst * lm_vocab_count_, logits_ + src * lm_vocab_count_, 1,
                 static_cast<size_t>(lm_vocab_count_) * sizeof(float));
      rows_d2d(h_ + dst * H, h_ + src * H, 1, static_cast<size_t>(H) * 2);
    }
    // DSpark: the last rows' target hidden into the slots' windows by
    // position (the draft gathers its accepted rows' from there); a
    // prefill's walked rows are the draft's rows (mtp_run_rows).
    if (mtp_) {
      const size_t W = static_cast<size_t>(targets_) * H;
      if (group) {
        // Per span: its last n walked rows — in the packed decoder space
        // under the bounded prefill (their positions are the span's last),
        // in place otherwise.
        for (int s = 0; s < run.num_spans; ++s) {
          const int len = run.span_lens[s], n = std::min(len, max_decode_rows_);
          const int walked = dec_row0.empty() ? span_row0[static_cast<size_t>(s)] : dec_row0[static_cast<size_t>(s)];
          const int wlen = dec_row0.empty() ? len : dec_lens[static_cast<size_t>(s)];
          const int nn = std::min(n, wlen);
          if (!nn) continue;
          const int last_walked = walked + wlen - nn;
          const int last_orig = span_row0[static_cast<size_t>(s)] + run.span_lens[s] - nn;
          store_draft_hidden(main_hidden_ + static_cast<size_t>(last_walked) * W, in.req_ids + last_orig,
                             in.pos + last_orig, nn);
        }
      } else {
        const int n = std::min(walk_rows, max_decode_rows_);
        // Retained rows precede this chunk's metadata. Restage the replay
        // segment before publishing its MTP hidden window.
        const int metadata_rows = std::max(T, walk_rows);
        if (walk_rows > T) stage_prefill_meta(req, rows.pos0, walk_rows);
        store_draft_hidden(main_hidden_ + static_cast<size_t>(walk_rows - n) * W,
                           in.req_ids + (metadata_rows - n), in.pos + (metadata_rows - n), n);
      }
      draft_row_ = 0;
    }
    if (!run.decode) {
      seg_pos0_ = rows.pos0;
      seg_rows_ = walk_rows;
      if (group) {
        for (int s = run.decode_spans; s < run.num_spans; ++s)
          segment_of(run.span_reqs[s]) = dec_row0.empty()
                                             ? WalkSegment{run.span_pos0[s], run.span_lens[s], span_row0[static_cast<size_t>(s)]}
                                             : WalkSegment{dec_pos0[static_cast<size_t>(s)], dec_lens[static_cast<size_t>(s)], dec_row0[static_cast<size_t>(s)]};
      } else {
        segment_of(req) = {rows.pos0, walk_rows};
      }
    }
  }
  // The prefetch side stream rejoins the walk (a capture ends on one stream).
  if (run.decode) prefetch_.join(stream_);
  // The stream-ordered reducer's verdict for this pass's folds (a failed
  // collective is an error here, not a wrong number read later).
  if (!run.capture && boundary_) boundary_->settle();
  if (compact_verify_ && run.decode && run.all_rows && !run.capture) {
    if (!tail_ready) {
      target_tile_max(run.T);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      if (rows.num_requests == 1) start_draft_input(req, run.pos0, run.T, false);
    }
    collect_candidate_tiles(out, run.T);
  } else {
    out = finish_run(run, std::move(out), packed_logits, -1,
                     output_hidden_rows.empty() ? nullptr : &output_hidden_rows, tail_ready);
  }
  if (!run.capture && collect_routes) {
    for (size_t l = 0; l < out.route_ids.size(); ++l) {
      const size_t slot = l * static_cast<size_t>(max_tokens_) * K;
      const size_t n = static_cast<size_t>(trace_rows[l]) * K;
      out.route_ids[l].assign(h_route_ids_ + slot, h_route_ids_ + slot + n);
      out.route_weights[l].assign(h_route_weights_ + slot, h_route_weights_ + slot + n);
    }
  }
  join_comb();  // never pending here (every site precedes its update); a capture must not end forked
  return out;
}

Dsv41Model::Outputs Dsv41Model::forward(const std::vector<int64_t>& token_ids, bool capture_layers,
                                        const std::vector<std::vector<uint16_t>>* teacher,
                                        const std::vector<std::vector<float>>* teacher_pre) {
  const int T = static_cast<int>(token_ids.size());
  if (T <= 0) throw std::invalid_argument("forward: empty token batch");
  if (teacher && !capture_layers) throw std::invalid_argument("forward: a teacher-forced walk captures its layers");
  if (teacher && teacher->size() + 1 < static_cast<size_t>(cfg_.num_hidden_layers + cfg_.loop_visits()))
    throw std::invalid_argument("forward: the teacher covers fewer layers than the model");
  if (teacher_pre && (!teacher || teacher_pre->size() < teacher->size()))
    throw std::invalid_argument("forward: the teacher's pre coefficients must match its streams");
  if (T > max_tokens_) throw std::invalid_argument("forward: tokens exceed max_tokens");
  if (T > max_context_) throw std::invalid_argument("forward: tokens exceed the context bound");
  for (int64_t id : token_ids)
    if (id < 0 || id >= cfg_.vocab_size) throw std::invalid_argument("forward: token id out of range");
  if (session_pos_[0] != 0) throw std::logic_error("forward: slot 0 holds an open session (close it first)");
  open_slot(0);
  if (!pool_.ensure_request_blocks(0, T, stream_)) throw std::runtime_error("forward: the cache pool cannot cover the batch");
  RowRun run;
  run.req = 0;
  run.ids = token_ids.data();
  run.T = T;
  run.pos0 = 0;
  run.decode = false;
  run.all_rows = true;
  run.capture_layers = capture_layers;
  debug_teacher_ = teacher;
  debug_teacher_pre_ = teacher_pre;
  Outputs out;
  try {
    out = run_rows(run);
  } catch (...) {
    debug_teacher_ = nullptr;
    debug_teacher_pre_ = nullptr;
    throw;
  }
  debug_teacher_ = nullptr;
  debug_teacher_pre_ = nullptr;
  session_close(0);
  return out;
}

}  // namespace dgpp
