// T48 eager TP2 regression. Run stock, bounded and grouped readers on the same
// one-layer native/MXF1 fixture. Each comparison checks every output bit.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>

#include <cuda.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/sm12x_moe.hpp"
#include "loaders/expert_cache_cuda.hpp"
#include "models/glm/moe_layer.hpp"

namespace eager {
void prepare(unsigned rank, const std::filesystem::path& bank, const std::filesystem::path& dir);
}

namespace {
using namespace dgpp;
using namespace dgpp::expert;
constexpr int T = 48, H = 5120, I = 1152, E = 384, K = 6, Hot = 80, Slots = 12;
const size_t host_packet_bytes = Sm12xMoe::pinned_bytes();
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

void require(bool value, const char* msg) {
  if (!value) throw std::runtime_error(msg);
}
void driver(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char* msg = nullptr;
    cuGetErrorString(status, &msg);
    throw std::runtime_error(msg ? msg : "CUDA driver");
  }
}
struct Stream {
  cudaStream_t s = nullptr;
  Stream() { DGPP_CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(s); }
};
template <class V>
struct Device {
  V* ptr = nullptr;
  explicit Device(size_t n) { DGPP_CUDA_OK(cudaMalloc(&ptr, n * sizeof(V))); }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  void upload(const std::vector<V>& v) {
    DGPP_CUDA_OK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice));
  }
};
template <class V>
std::vector<V> download(const V* ptr, size_t n) {
  std::vector<V> v(n);
  DGPP_CUDA_OK(cudaMemcpy(v.data(), ptr, n * sizeof(V), cudaMemcpyDeviceToHost));
  return v;
}
struct Calls {
  int uploads = 0, eager = 0, capture_aot = 0, graph_launches = 0, captured_nodes = 0;
  bool encoded = false, prebound = false;
  cudaGraphExec_t exec = nullptr;
};
thread_local Calls* observing = nullptr;
#define RUN_SYMBOL \
  "_ZN4dgpp8Sm12xMoe3runEPKtPKiPKfPfiP11CUstream_stPKmNS_6expert16ExpertProjectionEPKhb"
using Run = bool(Sm12xMoe*, const uint16_t*, const int32_t*, const float*, float*, int,
                 cudaStream_t, const uint64_t*, ExpertProjection, const uint8_t*, bool);
extern "C" Run original_run asm("__real_" RUN_SYMBOL);
extern "C" Run count_run asm("__wrap_" RUN_SYMBOL);
bool count_run(Sm12xMoe* self, const uint16_t* x, const int32_t* ids, const float* w, float* out,
               int n, cudaStream_t s, const uint64_t* table, ExpertProjection part,
               const uint8_t* verify, bool encoded) {
  const bool bound = original_run(self, x, ids, w, out, n, s, table, part, verify, encoded);
  if (observing) {
    require(n == T && !table && !verify && part == ExpertProjection::kAll &&
                encoded == observing->encoded && bound == observing->prebound,
            "wrong eager arithmetic or binding ABI");
    cudaStreamCaptureStatus state;
    DGPP_CUDA_OK(cudaStreamIsCapturing(s, &state));
    if (state == cudaStreamCaptureStatusActive)
      ++observing->capture_aot;
    else
      ++observing->eager;
  }
  return bound;
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind,
                                              cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t s) {
  auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, s);
  if (observing && status == cudaSuccess && kind == cudaMemcpyHostToDevice &&
      bytes == host_packet_bytes)
    ++observing->uploads;
  return status;
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  const auto status = __real_cudaGraphLaunch(exec, stream);
  if (observing && status == cudaSuccess) {
    ++observing->graph_launches;
    observing->exec = exec;
  }
  return status;
}
extern "C" cudaError_t __real_cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);
extern "C" cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
  const auto status = __real_cudaStreamEndCapture(stream, graph);
  if (!observing || status != cudaSuccess || !*graph) return status;
  const auto g = reinterpret_cast<CUgraph>(*graph);
  size_t n = 0;
  driver(cuGraphGetNodes(g, nullptr, &n));
  std::vector<CUgraphNode> nodes(n);
  driver(cuGraphGetNodes(g, nodes.data(), &n));
  for (auto node : nodes) {
    CUgraphNodeType type;
    driver(cuGraphNodeGetType(node, &type));
    if (type != CU_GRAPH_NODE_TYPE_KERNEL) continue;
    CUDA_KERNEL_NODE_PARAMS par{};
    driver(cuGraphKernelNodeGetParams(node, &par));
    CUfunction fn = par.func;
    if (!fn) driver(cuKernelGetFunction(&fn, par.kern));
    const char* name = nullptr;
    driver(cuFuncGetName(&name, fn));
    if (!std::strstr(name, "W4A16FusedMoeKernel")) continue;
    CUkernelNodeAttrValue attr{};
    driver(cuGraphKernelNodeGetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_COOPERATIVE, &attr));
    int regs = 0;
    driver(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn));
    require(attr.cooperative && par.gridDimX == 32 && par.blockDimX == 256,
            "wrong captured cooperative AOT");
    if (observing->encoded)
      require(regs == (observing->prebound ? 135 : 214) &&
                  par.sharedMemBytes == unsigned(observing->prebound ? 68608 : 69632),
              "wrong paired encoded AOT in eager graph");
    ++observing->captured_nodes;
  }
  return status;
}
std::vector<int32_t> routes(int pass) {
  std::vector<int32_t> ids(T * K);
  for (size_t j = 0; j < ids.size(); ++j) {
    int id = (j + 17 * pass) % Hot;
    if (pass >= 2 && (id == 1 || id == 2)) id = Hot + id - 1;
    ids[j] = id;
  }
  require(std::set<int32_t>(ids.begin(), ids.end()).size() == Hot, "distinct target routes");
  return ids;
}
struct Inputs {
  Device<uint16_t> hidden{T * H}, out{T * H}, router{E * H};
  Device<float> bias{E}, scale{size_t(I / 128) * (H / 128)};
  Device<uint8_t> shared{size_t(H) * I};
  Device<int32_t> table{T * K};
  Device<int64_t> token{T};
  std::vector<GlmFp4Matrix> matrices = std::vector<GlmFp4Matrix>(E * 3);
  GlmMoeWeights weights{};
  GlmMoeConfig cfg{};
  Inputs() {
    std::vector<uint16_t> r(size_t(E) * H);
    for (int e = 0; e < E; ++e) r[size_t(e) * H + 5 * e] = 0x3c00 + (e % 7) * 64;
    router.upload(r);
    bias.upload(std::vector<float>(E));
    shared.upload(std::vector<uint8_t>(H * I, 0x38));
    scale.upload(std::vector<float>(size_t(I / 128) * (H / 128), 1.f / 2048.f));
    std::vector<int64_t> tokens(T);
    std::iota(tokens.begin(), tokens.end(), 0);
    token.upload(tokens);
    for (size_t j = 0; j < matrices.size(); ++j) {
      auto& m = matrices[j];
      m.rows = j % 3 == 2 ? H : I;
      m.cols = j % 3 == 2 ? I : H;
      m.scale_group = 32;
    }
    weights.router_gate = router.ptr;
    weights.router_bias = bias.ptr;
    weights.experts_fp4 = matrices.data();
    for (int j = 0; j < 3; ++j) {
      auto& m = weights.shared[j];
      m.payload = shared.ptr;
      m.scales = scale.ptr;
      m.rows = j == 2 ? H : I;
      m.cols = j == 2 ? I : H;
    }
    cfg.hidden = H;
    cfg.inter = I;
    cfg.n_experts = E;
    cfg.top_k = K;
    cfg.mx_packed_scales = true;
    cfg.shared_run_lane = true;
    cfg.shared_run_lane_min_rows = 1;
    cfg.router_mode = MoeRouterMode::SqrtSoftplusBias;
  }
  void set(int pass, const std::vector<int32_t>& ids) {
    std::vector<uint16_t> x(T * H);
    uint32_t v = 9127 + pass;
    for (auto& e : x) {
      v = 1664525u * v + 1013904223u;
      e = ((v >> 16) & 0x8000) | (0x3d80 + (v >> 23));
    }
    hidden.upload(x);
    table.upload(ids);
  }
};
template <class V>
void compare(const fs::path& path, bool stock, const std::vector<V>& v) {
  const auto bytes = v.size() * sizeof(V);
  if (stock) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f.write(reinterpret_cast<const char*>(v.data()), bytes)), "write native output");
  } else {
    require(fs::file_size(path) == bytes, "native output size");
    std::vector<V> other(v.size());
    std::ifstream f(path, std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(other.data()), bytes)), "read native output");
    if (std::memcmp(v.data(), other.data(), bytes))
      throw std::runtime_error("native bit mismatch in " + path.filename().string());
  }
}
std::vector<PacketSource> sources(ExpertCache& cache, std::span<const size_t> all) {
  std::vector<PacketSource> result(all.size());
  cache.packet_bindings(all, result);
  return result;
}
void run(int rank, std::string mode, const fs::path& dir) {
  const bool stock = mode == "stock", grouped = mode == "grouped";
  require(stock || grouped || mode == "bounded", "expected stock, bounded or grouped");
  auto native = ExpertStore::open_repack_source((dir / "rank.native-mx").string());
  auto id = native.identity();
  require(id.rank == unsigned(rank) && id.world == 2 && native.records().size() == E,
          "rank fixture geometry");
  id.mx_packet = id.mx_direct_tiles = !stock;
  auto store = std::make_shared<ExpertStore>(
      (dir / (stock ? "rank.native-mx" : "rank.native-mx.mxpacket.direct")).string(), id, E,
      IoMode::kDirect, true);
  CacheConfig cfg;
  cfg.packed_fp4 = cfg.reads.require_mx_nibbles = true;
  cfg.packet_direct = stock ? PacketDirect::kOff : PacketDirect::kB12x;
  cfg.packet_size_classes = !stock;
  cfg.execution_slots = Slots;
  cfg.reads.buffers = 15;
  cfg.reads.workers = 8;
  cfg.reads.max_pending = 256;
  cfg.planner.minimum_fraction = 0;
  cfg.planner.cooldown_routes = 0;
  cfg.planner.learn_load_cost = false;
  cfg.planner.decay_routes = 1e12;
  cfg.planner.budget_bytes = cfg.reads.staging_budget_bytes = UINT64_MAX;
  auto mem = expert_cache_memory(id, cfg, store->packet_sizes());
  const auto pool =
      stock ? (Hot + 2) * mem.cache_slot_bytes
            : plan_packet_pool(store->packet_sizes().sorted_blob_bytes, UINT64_MAX, Hot).bytes();
  cfg.planner.budget_bytes =
      mem.staging_bytes + mem.execution_slots * mem.execution_slot_bytes + pool;
  Stream stream;
  Inputs in;
  ExpertCache cache(store, cfg, cuda_cache_storage(id, stream.s, true));
  cache.initialize();
  require(cache.memory().cache_slots == size_t(stock ? Hot + 2 : Hot) &&
              cache.memory().execution_slots == Slots,
          "fixture slot budget");
  std::vector<size_t> mapping(E);
  std::iota(mapping.begin(), mapping.end(), 0);
  for (int e = 0; e < (stock ? Hot + 2 : Hot); ++e) {
    const std::array<size_t, 1> one{size_t(e)};
    cache.observe(one);
    if (stock)
      cache.acquire(e).release();
    else
      cache.execute_ready(
          one,
          [](auto, auto leases) { require(leases.front().packet_source().data, "seed packet"); },
          nullptr, {}, false, false, ReadyGrouping::kAvailable, PacketDirect::kB12x);
  }
  // Keep the two small victims cold. The large misses must be admitted even
  // if the two outstanding reads complete in opposite orders on the ranks.
  for (int i = 0; i < 40; ++i)
    for (size_t e = 0; e < Hot + 2; ++e)
      if (e != 1 && e != 2) cache.observe(std::array{e});
  in.cfg.packet_direct = cfg.packet_direct;
  GlmMoeLayer layer(in.weights, in.cfg, T, T);
  layer.set_hash_routing(in.table.ptr, in.token.ptr, T);
  cudaGraphExec_t hot_graph = nullptr;
  std::vector<PacketSource> previous;
  for (int pass = 0; pass < 4; ++pass) {
    const bool mixed = pass == 2;
    const auto ids = routes(pass);
    in.set(pass, ids);
    if (!stock) {
      previous = sources(cache, mapping);
      std::set<const void*> distinct;
      unsigned missing = 0;
      for (int e : std::set<int>(ids.begin(), ids.end())) {
        if (previous[e].data)
          distinct.insert(previous[e].data);
        else
          ++missing;
      }
      require(missing == (mixed ? 2u : 0u) && distinct.size() == Hot - missing,
              "routed physical pool population");
    }
    DGPP_CUDA_OK(cudaMemsetAsync(const_cast<float*>(layer.decode_slot_down()), 0xff,
                                 T * (K + 1) * H * 4, stream.s));
    DGPP_CUDA_OK(cudaMemsetAsync(in.out.ptr, 0xff, T * H * 2, stream.s));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream.s));
    const auto before = cache.telemetry();
    const auto observations = cache.observations();
    Calls calls;
    calls.encoded = !stock;
    calls.prebound = !stock && mx_direct::flat_prebound_requested();
    observing = &calls;
    const auto start = Clock::now();
    layer.enqueue_paged(in.hidden.ptr, in.out.ptr, T, cache, mapping, stream.s,
                        MoeExpertKernel::kGemv);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream.s));
    const auto us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    observing = nullptr;
    const auto after = cache.telemetry();
    const auto& a = after.cache;
    const auto& b = before.cache;
    const int launches = calls.eager + calls.graph_launches;
    require(calls.uploads == launches && launches > 0 && calls.capture_aot == calls.captured_nodes,
            "physical launch/upload attribution");
    if (stock || (grouped && !mixed)) {
      require(
          calls.graph_launches == 1 && calls.eager == 0 && calls.captured_nodes == int(pass == 0),
          "all-resident eager capture/replay");
      if (!pass) hot_graph = calls.exec;
      require(hot_graph && calls.exec == hot_graph, "eager graph handle changed on replay");
    } else {
      require(!calls.graph_launches && !calls.capture_aot, "unexpected eager graph");
      if (grouped)
        require(launches >= 2 && launches <= 3, "resident subgroup and two cold records");
      else
        require(mixed ? launches >= 7 && launches <= 9 : launches == 7,
                "bounded route launch count");
    }
    require(cache.observations() - observations == T * K && a.requests - b.requests == Hot,
            "policy observation or request count");
    if (!stock) {
      const unsigned misses = mixed ? 2 : 0;
      require(
          a.full_hits - b.full_hits == Hot - misses &&
              a.chunk_hits - b.chunk_hits == Hot - misses &&
              a.packet_direct_decode_experts - b.packet_direct_decode_experts == Hot &&
              a.packet_direct_decode_rows - b.packet_direct_decode_rows == T * K &&
              a.packet_direct_resident_experts - b.packet_direct_resident_experts == Hot - misses &&
              a.packet_direct_mapped_experts - b.packet_direct_mapped_experts == misses,
          "backing or policy accounting");
      require(a.packet_eager_decode_groups - b.packet_eager_decode_groups == unsigned(launches) &&
                  a.packet_eager_resident_groups - b.packet_eager_resident_groups ==
                      unsigned(grouped) &&
                  a.packet_eager_resident_experts - b.packet_eager_resident_experts ==
                      (grouped ? Hot - misses : 0) &&
                  a.packet_eager_graph_captures - b.packet_eager_graph_captures ==
                      unsigned(grouped && !pass) &&
                  a.packet_eager_graph_replays - b.packet_eager_graph_replays ==
                      unsigned(grouped && pass && !mixed),
              "eager dispatch telemetry");
      const auto path = unsigned(FlatDispatch::kEagerDecode);
      require(a.flat_prebound[path].waves - b.flat_prebound[path].waves ==
                      unsigned(calls.prebound ? launches : 0) &&
                  a.packet_direct_service_rows == b.packet_direct_service_rows &&
                  a.packet_direct_graph_rows == b.packet_direct_graph_rows &&
                  a.packet_direct_prefill_rows == b.packet_direct_prefill_rows &&
                  a.packet_decode_records == b.packet_decode_records && !a.active_execution_slots &&
                  !a.active_native_leases,
              "wrong serving path, expansion or leaked lease");
      const auto expected_bytes = mixed ? store->records()[80].layout.record_bytes +
                                              store->records()[81].layout.record_bytes
                                        : 0;
      require(after.file.returned_bytes - before.file.returned_bytes == expected_bytes,
              "unexpected file bytes");
      if (mixed) {
        const auto now = sources(cache, mapping);
        require(!now[1].data && !now[2].data && now[80].data && now[81].data &&
                    a.evictions - b.evictions == 2,
                "mapped admission did not evict the two small victims");
        require(after.packet_pool_usage.relocations - before.packet_pool_usage.relocations == 2 &&
                    now[78].data != previous[78].data && now[79].data != previous[79].data,
                "live compact borrowers did not relocate");
      }
    }
    require(layer.last_ids() == ids, "fixed hash router order");
    const auto w = layer.last_weights();
    const auto slot = download(layer.decode_slot_down(), T * (K + 1) * H);
    const auto folded = download(in.out.ptr, T * H);
    require(std::all_of(slot.begin(), slot.end(), [](float v) { return std::isfinite(v); }),
            "unwritten FP32 slot");
    require(std::all_of(folded.begin(), folded.end(),
                        [](uint16_t v) { return (v & 0x7f80) != 0x7f80; }),
            "nonfinite BF16 fold");
    for (int row = 0; row < T; ++row)
      for (int h = 0; h < H; ++h) {
        float sum = 0;
        for (int k = 0; k <= K; ++k)
          sum = std::fma(k == K ? 1.f : w[row * K + k], slot[(row * (K + 1) + k) * H + h], sum);
        require(float_to_bf16_bits(sum) == folded[row * H + h],
                "ordered FP32 slots do not reproduce the BF16 fold");
      }
    const auto prefix = (dir / ("stock-" + std::to_string(pass))).string();
    compare(prefix + ".ids", stock, layer.last_ids());
    compare(prefix + ".weights", stock, w);
    compare(prefix + ".slots", stock, slot);
    compare(prefix + ".fold", stock, folded);
    std::printf(
        "EAGER_T48 rank=%d mode=%s prebound=%d pass=%d distinct=80 capacity=12 resident=%d "
        "mapped=%d launches=%d uploads=%d upload_bytes=%zu graph=%d capture=%d relocations=%lu "
        "dependent_us=%.3f exact=1\n",
        rank, mode.c_str(), calls.prebound, pass, stock || !mixed ? 80 : 78,
        stock || !mixed ? 0 : 2, launches, calls.uploads, host_packet_bytes * calls.uploads,
        calls.graph_launches, calls.captured_nodes,
        after.packet_pool_usage.relocations - before.packet_pool_usage.relocations, us);
  }
}
}  // namespace
int main(int argc, char** argv) try {
  require(
      argc == 4 || argc == 5,
      "usage: mx_packet_eager_decode_test RANK prepare BANK DIR | RANK stock|bounded|grouped DIR");
  const int rank = std::stoi(argv[1]);
  require(rank == 0 || rank == 1, "rank");
  if (argc == 5) {
    require(std::string_view(argv[2]) == "prepare", "expected prepare with rank bank");
    eager::prepare(rank, argv[3], argv[4]);
  } else
    run(rank, argv[2], argv[3]);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "EAGER_T48_FAIL %s\n", e.what());
  return 1;
}
