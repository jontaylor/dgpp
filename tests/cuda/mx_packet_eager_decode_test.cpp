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
#include "mx_packet_eager_decode_fixture.hpp"
#include "mx_packet_decode_test_support.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::expert;
using namespace mx_test;
constexpr int T = 48;
const size_t host_packet_bytes = Sm12xMoe::pinned_bytes();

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
void run(int rank, std::string mode, const fs::path& dir) {
  const bool stock = mode == "stock", grouped = mode == "grouped";
  require(stock || grouped || mode == "bounded", "expected stock, bounded or grouped");
  const auto store = eager::open_store(rank, dir, !stock);
  const auto& id = store->identity();
  const auto cfg = eager::cache_config(*store);
  Stream stream;
  Inputs in(T);
  ExpertCache cache(store, cfg, cuda_cache_storage(id, stream.s, true));
  eager::prepare_cache(cache);
  std::vector<size_t> mapping(E);
  std::iota(mapping.begin(), mapping.end(), 0);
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
    if (!pass) {
      std::printf(
          "EAGER_LAYER_READY rank=%d mode=%s prebound=%d format=%s resident=%d direct_io=1 T=48\n",
          rank, mode.c_str(), calls.prebound, stock ? "native_v2" : "mxf1", stock ? 82 : 80);
      std::fflush(stdout);
    }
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
