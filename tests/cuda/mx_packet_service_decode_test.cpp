// Exercise the real one-layer target graph, paused service stream and directory
// publisher without loading a full language model. PagedGraphs is private and
// defined in the model TU. Only this diagnostic compiles with private access.
#include <cmath>
#include <set>

#include "models/dsv41/model.cpp"
#include "mx_packet_decode_test_support.hpp"
#include "mx_packet_eager_decode_fixture.hpp"

namespace {
using namespace mx_test;
using Paging = Dsv41Model::PagedGraphs;
using Mapping = std::vector<std::vector<size_t>>;
using namespace std::chrono_literals;

struct Calls {
  cudaStream_t stream;
  int rows;
  bool grouped, prebound;
  const std::vector<int32_t>& route;
  const std::vector<PacketSource>& before;
  const ExpertStore& store;
  uint32_t* snapshot;
  std::set<int> seen, first;
  unsigned prepared = 0, launched = 0, uploads = 0;
};
thread_local Calls* counting = nullptr;
#define PREP                                                        \
  "_ZN4dgpp8Sm12xMoe7prepareESt4spanIKiLm18446744073709551615EES1_" \
  "IKPKhLm18446744073709551615EEiP11CUstream_stS3_S1_IKNS_"         \
  "6expert12PacketSourceELm18446744073709551615EE"
#define RUN "_ZN4dgpp8Sm12xMoe3runEPKtPKiPKfPfiP11CUstream_stPKmNS_6expert16ExpertProjectionEPKhb"
using Prepare = void(Sm12xMoe*, std::span<const int32_t>, std::span<const uint8_t* const>, int,
                     cudaStream_t, std::span<const int>, std::span<const PacketSource>);
extern "C" Prepare real_prepare asm("__real_" PREP);
extern "C" Prepare wrapped_prepare asm("__wrap_" PREP);
void wrapped_prepare(Sm12xMoe* self, std::span<const int32_t> route,
                     std::span<const uint8_t* const> addresses, int rows, cudaStream_t stream,
                     std::span<const int> ids, std::span<const PacketSource> packets) {
  if (auto* c = counting) {
    require(stream == c->stream && rows == c->rows && addresses.empty() && packets.size() == E &&
                std::ranges::equal(route, c->route) && !ids.empty() && c->prepared == c->launched,
            "service route, stream or binding ABI");
    const bool bulk = c->grouped && !c->launched;
    for (int e : ids) {
      require(e >= 0 && e < E && c->seen.insert(e).second && packets[e].data &&
                  packets[e].bytes == c->store.records()[e].layout.allocation_bytes,
              "duplicate/missing/short operand");
      if (!c->launched) c->first.insert(e);
      if (bulk)
        require(packets[e].data == c->before[e].data, "group used a stale resident address");
    }
    if (bulk) {
      std::set<int> resident;
      for (int e : route)
        if (c->before[e].data) resident.insert(e);
      require(c->first == resident, "first group did not cover exactly the live resident subset");
    } else
      require(ids.size() <= Slots, "bounded wave exceeded the execution slots");
    ++c->prepared;
  }
  real_prepare(self, route, addresses, rows, stream, ids, packets);
}
using Run = bool(Sm12xMoe*, const uint16_t*, const int32_t*, const float*, float*, int,
                 cudaStream_t, const uint64_t*, ExpertProjection, const uint8_t*, bool);
extern "C" Run real_run asm("__real_" RUN);
extern "C" Run wrapped_run asm("__wrap_" RUN);
bool wrapped_run(Sm12xMoe* self, const uint16_t* x, const int32_t* ids, const float* w,
                 float* slots, int rows, cudaStream_t stream, const uint64_t* bindings,
                 ExpertProjection part, const uint8_t* verify, bool encoded) {
  const bool prebound =
      real_run(self, x, ids, w, slots, rows, stream, bindings, part, verify, encoded);
  if (auto* c = counting) {
    require(stream == c->stream && rows == c->rows && encoded && !bindings && !verify &&
                part == ExpertProjection::kAll && prebound == c->prebound &&
                c->prepared == c->launched + 1,
            "wrong paused-service W4A16 launch");
    if (!c->launched) {
      // The shared slots belong to the outer graph and may still be in flight.
      const size_t width = K * H * sizeof(float);
      DGPP_CUDA_OK(cudaMemcpy2DAsync(c->snapshot, width, slots, (K + 1) * H * sizeof(float), width,
                                     rows, cudaMemcpyDeviceToDevice, stream));
    }
    ++c->launched;
  }
  return prebound;
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind,
                                              cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t s) {
  auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, s);
  if (counting && status == cudaSuccess && kind == cudaMemcpyHostToDevice &&
      bytes == Sm12xMoe::pinned_bytes()) {
    require(s == counting->stream, "binding upload on wrong stream");
    ++counting->uploads;
  }
  return status;
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t s) {
  require(!counting, "nested eager graph launch during paused service");
  return __real_cudaGraphLaunch(g, s);
}
extern "C" cudaError_t __real_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);
extern "C" cudaError_t __wrap_cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode m) {
  require(!counting, "nested eager graph capture during paused service");
  return __real_cudaStreamBeginCapture(s, m);
}

std::vector<int32_t> routes(int rows, int pass) {
  const int distinct = 2 * rows + 6;
  std::vector<int32_t> ids(rows * K);
  for (size_t j = 0; j < ids.size(); ++j) {
    int e = (j + 7 * pass) % distinct;
    if (e >= distinct - 2) e = 78 + e - (distinct - 2);
    if (pass && (e == 1 || e == 2)) e = Hot + e - 1;
    ids[j] = e;
  }
  return ids;
}
struct OuterGraph {
  cudaGraphExec_t exec{};
  OuterGraph(GlmMoeLayer& layer, Inputs& in, Paging& p, cudaStream_t s, bool encoded,
             bool prebound) {
    require(p.release_mailboxes && p.device_completed_layers && !p.pending_layer,
            "mapped service/commit mailbox");
    layer.set_hash_routing(in.table.ptr, in.token.ptr, in.rows);
    DGPP_CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    DGPP_CUDA_OK(cudaMemsetAsync(const_cast<float*>(layer.decode_slot_down()), 0xff,
                                 in.rows * (K + 1) * H * 4, s));
    DGPP_CUDA_OK(cudaMemsetAsync(in.out.ptr, 0xff, in.rows * H * 2, s));
    bool actual_prebound = false;
    const bool actual_encoded = layer.enqueue_paged_device(
        in.hidden.ptr, in.out.ptr, in.rows, p.tables, p.release_mailboxes, s, nullptr, nullptr,
        false, &actual_prebound);
    require(actual_encoded == encoded && actual_prebound == prebound, "outer graph dispatch ABI");
    launch_expert_hit_progress(p.device_completed_layers, 1, s);
    cudaGraph_t graph{};
    DGPP_CUDA_OK(cudaStreamEndCapture(s, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
  }
  ~OuterGraph() { cudaGraphExecDestroy(exec); }
};
// A graph is already live when a route assertion can fail. Open its one
// mailbox and drain it before any owned storage is destroyed on that path.
struct Replay {
  Paging& p;
  bool live = true;
  Replay(Paging& paging, cudaGraphExec_t exec, cudaStream_t main) : p(paging) {
    auto& d = p.demands[0];
    d.request = d.serviced = d.resident_done = 0;
    __atomic_store_n(p.completed_layers, 0u, __ATOMIC_RELEASE);
    DGPP_CUDA_OK(cudaGraphLaunch(exec, main));
    DGPP_CUDA_OK(cudaEventRecord(p.done, main));
  }
  void wait(bool service) {
    const auto deadline = Clock::now() + 15s;
    for (;;) {
      const auto status = cudaEventQuery(p.done);
      if (status != cudaErrorNotReady) {
        DGPP_CUDA_OK(status);
        require(!service, "graph completed without requesting service");
        live = false;
        return;
      }
      if (__atomic_load_n(&p.demands[0].request, __ATOMIC_ACQUIRE) == 1) {
        require(service, "unexpected outer graph miss");
        return;
      }
      require(Clock::now() < deadline, "outer graph timeout");
      std::this_thread::yield();
    }
  }
  ~Replay() {
    if (!live) return;
    const auto deadline = Clock::now() + 12s;
    while (cudaEventQuery(p.done) == cudaErrorNotReady && Clock::now() < deadline) {
      if (__atomic_load_n(&p.demands[0].request, __ATOMIC_ACQUIRE) == 1)
        __atomic_store_n(&p.demands[0].request, 2u, __ATOMIC_RELEASE);
      std::this_thread::yield();
    }
  }
};
// Withhold only the stable expert zero from the published GPU directory to
// force all-hot *service*. Restore its production binding before release.
// The two relocating borrowers remain completely owned by the real publisher.
void force_or_restore_hot(Paging& p, cudaStream_t stream, bool restore) {
  for (unsigned side : {0u, 1u}) {
    const auto at = side * 3 * E;
    if (restore)
      DGPP_CUDA_OK(
          cudaMemcpyAsync(p.tables + at, p.host_tables + at, 24, cudaMemcpyHostToDevice, stream));
    else
      DGPP_CUDA_OK(cudaMemsetAsync(p.tables + at, 0, 24, stream));
  }
}
void check_outputs(const fs::path& prefix, bool stock, Inputs& in, GlmMoeLayer& layer,
                   const std::vector<int32_t>& expected, const Calls& calls) {
  const auto ids = download(layer.decode_ids(), in.rows * K);
  const auto w = download(layer.decode_weights(), in.rows * K);
  auto slots = download(layer.decode_slot_down(), in.rows * (K + 1) * H);
  auto out = download(in.out.ptr, in.rows * H);
  require(ids == expected && std::ranges::all_of(slots, [](float x) { return std::isfinite(x); }),
          "routed order/unwritten slot");
  for (int t = 0; t < in.rows; ++t)
    for (int h = 0; h < H; ++h) {
      float sum = 0;
      for (int k = 0; k <= K; ++k)
        sum = std::fma(k == K ? 1.f : w[t * K + k], slots[(t * (K + 1) + k) * H + h], sum);
      require(std::isfinite(sum) && float_to_bf16_bits(sum) == out[t * H + h],
              "ordered fold mismatch");
    }
  if (calls.launched) {
    const auto snap = download(calls.snapshot, in.rows * K * H);
    for (int j = 0; j < in.rows * K; ++j) {
      const float* final = slots.data() + (j / K * (K + 1) + j % K) * H;
      const auto* first = snap.data() + j * H;
      if (calls.first.contains(ids[j]))
        require(!std::memcmp(first, final, 4 * H), "first wave changed on a later submission");
      else
        require(std::all_of(first, first + H, [](uint32_t v) { return v == UINT32_MAX; }),
                "first wave wrote another wave's slot");
    }
  }
  compare(prefix.string() + ".ids", stock, ids);
  compare(prefix.string() + ".weights", stock, w);
  compare(prefix.string() + ".slots", stock, slots);
  compare(prefix.string() + ".fold", stock, out);
}

void run(unsigned rank, const std::string& mode, const fs::path& dir, int rows) {
  const bool stock = mode == "stock", grouped = mode == "grouped";
  require(stock || grouped || mode == "bounded", "service arm");
  const bool prebound = !stock && mx_direct::flat_prebound_requested();
  const auto store = eager::open_store(rank, dir, !stock);
  const auto cfg = eager::cache_config(*store);
  Stream main;
  Paging p(1, rank, false);
  ExpertCache cache(store, cfg, cuda_cache_storage(store->identity(), main.s, true));
  eager::prepare_cache(cache);
  Mapping mapping(1, std::vector<size_t>(E));
  std::iota(mapping[0].begin(), mapping[0].end(), 0);
  Inputs in(rows);
  in.cfg.packet_direct = cfg.packet_direct;
  GlmMoeLayer layer(in.weights, in.cfg, rows, rows);
  OuterGraph graph(layer, in, p, main.s, !stock, prebound);
  Device<uint32_t> first_slots(rows * K * H);
  Device<uint16_t> before_fold(rows * H);
  std::printf("SERVICE_READY rank=%u mode=%s prebound=%d T=%d direct_io=1\n", rank, mode.c_str(),
              prebound, rows);
  for (int pass = 0; pass < 4; ++pass) {
    const bool service = !stock && pass < 3, mixed = service && pass == 1,
               forced = service && !mixed;
    const auto ids = routes(rows, pass);
    const std::set<int> unique(ids.begin(), ids.end());
    const size_t distinct = unique.size();
    require(distinct == size_t(2 * rows + 6) && distinct > Slots + 2,
            "distinct resident route pressure");
    in.set(pass, ids);
    DGPP_CUDA_OK(cudaStreamSynchronize(nullptr));
    const auto prior = stock ? std::vector<PacketSource>{} : sources(cache, mapping[0]);
    if (!stock)
      require(std::count_if(unique.begin(), unique.end(), [&](int e) { return !prior[e].data; }) ==
                  (mixed ? 2 : 0),
              "physical misses");
    if (stock) cache.set_execution_context(p.service);
    p.publish(cache, mapping, H, I, 32, false, !stock, stock ? nullptr : main.s, prebound);
    if (forced) force_or_restore_hot(p, main.s, false);
    cache.set_execution_context(p.service);
    const auto before = cache.telemetry();
    const auto observations = cache.observations();
    Calls calls{p.service, rows, grouped, prebound, ids, prior, *store, first_slots.ptr, {}, {}};
    const auto start = Clock::now();
    Replay replay(p, graph.exec, main.s);
    size_t primed = 0;
    if (service) {
      replay.wait(true);
      auto& d = p.demands[0];
      const std::span<const int32_t> supplied(d.ids, rows * K);
      // Match the first operation on the real mailbox IDs, ahead of bookkeeping.
      primed = cache.prime_demand(supplied, mapping[0]);
      require(primed == size_t(mixed ? 2 : 0) && std::ranges::equal(supplied, ids) &&
                  !__atomic_load_n(p.completed_layers, __ATOMIC_ACQUIRE),
              "first demand prime or premature commit");
      const GlmMoeLayer::ReadyRoutes ready{supplied, layer.decode_ids(), layer.decode_weights(),
                                           nullptr, nullptr};
      counting = &calls;
      try {
        layer.enqueue_paged(in.hidden.ptr, in.out.ptr, rows, cache, mapping[0], p.service,
                            MoeExpertKernel::kGemv, nullptr, &ready);
      } catch (...) {
        counting = nullptr;
        throw;
      }
      counting = nullptr;
      require(calls.seen == unique && calls.prepared == calls.launched &&
                  calls.uploads == calls.launched,
              "service slot coverage/uploads");
      require(layer.last_weights().empty(), "service unexpectedly rerouted");
      DGPP_CUDA_OK(cudaMemcpyAsync(before_fold.ptr, in.out.ptr, rows * H * 2,
                                   cudaMemcpyDeviceToDevice, p.service));
      p.publish(cache, mapping, H, I, 32, true, true, nullptr, prebound);
      if (forced) force_or_restore_hot(p, p.service, true);
      require(!__atomic_load_n(p.completed_layers, __ATOMIC_ACQUIRE),
              "commit before service release");
      driver(cuStreamWriteValue32(p.service,
                                  reinterpret_cast<CUdeviceptr>(&p.release_mailboxes->request), 2u,
                                  CU_STREAM_WRITE_VALUE_DEFAULT));
      // A queued release may still read 1 on the host until the stream reaches it.
      DGPP_CUDA_OK(cudaEventSynchronize(p.done));
      replay.live = false;
    } else {
      replay.wait(false);
      std::vector<size_t> selected(ids.begin(), ids.end());
      cache.record_native_hits(selected, !stock, prebound);
    }
    const auto us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    require(__atomic_load_n(p.completed_layers, __ATOMIC_ACQUIRE) == 1 &&
                p.demands[0].serviced == unsigned(service) &&
                p.demands[0].request == (service ? 2u : 0u),
            "outer graph release or commit");
    if (service) {
      const auto out = download(before_fold.ptr, rows * H);
      require(std::ranges::all_of(out, [](uint16_t v) { return v == UINT16_MAX; }),
              "service overwrote the outer fold");
    }
    cache.set_execution_context(main.s);
    const auto after = cache.telemetry();
    const auto &a = after.cache, &b = before.cache;
    const auto bulk = a.packet_service_resident_groups - b.packet_service_resident_groups;
    const auto bounded = a.packet_service_bounded_groups - b.packet_service_bounded_groups;
    const auto resident_experts =
        a.packet_service_resident_experts - b.packet_service_resident_experts;
    const auto bounded_experts =
        a.packet_service_bounded_experts - b.packet_service_bounded_experts;
    const auto moved = after.packet_pool_usage.relocations - before.packet_pool_usage.relocations;
    const auto file = after.file.returned_bytes - before.file.returned_bytes;
    const auto required_bytes =
        mixed ? store->records()[80].layout.record_bytes + store->records()[81].layout.record_bytes
              : 0;
    require(moved == (mixed ? 2u : 0u) && a.evictions - b.evictions == (mixed ? 2u : 0u) &&
                file == required_bytes,
            "file or pool changes");
    require(cache.observations() - observations == ids.size() &&
                a.requests - b.requests == distinct &&
                a.full_hits - b.full_hits == distinct - primed && !a.active_native_leases &&
                !a.active_execution_slots,
            "ownership or double-counted policy");
    require(
        resident_experts == (service && grouped ? distinct - primed : 0) &&
            bounded_experts == (service ? distinct - resident_experts : 0) &&
            bulk == unsigned(service && grouped) && bulk + bounded == calls.launched &&
            a.packet_eager_decode_groups == b.packet_eager_decode_groups &&
            a.packet_direct_service_rows - b.packet_direct_service_rows ==
                (service ? ids.size() : 0) &&
            a.packet_direct_graph_rows - b.packet_direct_graph_rows ==
                (!stock && !service ? ids.size() : 0) &&
            a.packet_direct_service_experts - b.packet_direct_service_experts ==
                (service ? distinct : 0) &&
            a.packet_direct_decode_experts - b.packet_direct_decode_experts ==
                (stock ? 0 : distinct) &&
            a.packet_direct_decode_rows - b.packet_direct_decode_rows == (stock ? 0 : ids.size()) &&
            a.packet_direct_mapped_experts - b.packet_direct_mapped_experts == primed &&
            a.packet_decode_records == b.packet_decode_records &&
            a.canonical_unpacks == b.canonical_unpacks,
        "incorrect dispatch, materialization or backing counters");
    if (mixed) {
      const auto now = sources(cache, mapping[0]);
      require(!now[1].data && !now[2].data && now[80].data && now[81].data,
              "evicted/admitted experts");
      for (int e : {78, 79})
        require(now[e].data && now[e].data != prior[e].data, "live borrower relocation");
    }
    check_outputs(dir / ("stock-" + std::to_string(rows) + "-" + std::to_string(pass)), stock, in,
                  layer, ids, calls);
    std::printf(
        "SERVICE_ROW rank=%u mode=%s prebound=%d T=%d pass=%d distinct=%zu service=%d forced=%d "
        "primed=%zu "
        "resident_groups=%lu resident_experts=%lu bounded_groups=%lu bounded_experts=%lu "
        "launches=%u uploads=%u "
        "mapped=%lu relocations=%lu file_bytes=%lu commit=1 exact=1 dependent_us=%.3f\n",
        rank, mode.c_str(), prebound, rows, pass, distinct, service, forced, primed, bulk,
        resident_experts, bounded, bounded_experts, calls.launched, calls.uploads,
        a.packet_direct_mapped_experts - b.packet_direct_mapped_experts, moved, file, us);
  }
}
}  // namespace
int main(int argc, char** argv) try {
  require(argc == 4 || argc == 5, "RANK prepare BANK DIR | RANK stock|grouped|bounded DIR");
  const int rank = std::stoi(argv[1]);
  require(rank == 0 || rank == 1, "rank");
  if (argc == 5) {
    require(std::string_view(argv[2]) == "prepare", "prepare argument");
    eager::prepare(rank, argv[3], argv[4]);
  } else {
    for (int rows : {12, 24}) run(rank, argv[2], argv[3], rows);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "SERVICE_FAIL %s\n", e.what());
  return 1;
}
