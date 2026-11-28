// Isolate the shipped b12x backend at equal row counts and expert reuse.
// Prepared weights exceed L2; preparation is outside captured execution.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/expert_demand.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/moe_fp4_pack.hpp"
#include "kernels/sm12x_moe.hpp"
using namespace dgpp;
void launch_mxfp4_weight_scan(const uint8_t* storage, size_t bytes, const int* experts,
                              int count, unsigned* checksums, size_t capacity, cudaStream_t stream);
template <class T>
T* alloc(size_t n) {
  T* p;
  DGPP_CUDA_OK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
// Each input line is one real four-row target pass at one layer (24 IDs).
static int replay(const char* path, bool weight_scan = false) {
  constexpr int H = 5120, I = 1152, E = 384, routes = 24, values = 4 * 7 * H;
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open routes");
  std::vector<std::array<int32_t, routes>> records;
  std::array<int32_t, routes> row;
  while (file >> row[0]) {
    for (int j = 1; j < routes; ++j)
      if (!(file >> row[j])) throw std::runtime_error("incomplete route group");
    for (int e : row)
      if (e < 0 || e >= E) throw std::runtime_error("invalid route");
    records.push_back(row);
  }
  if (records.empty()) throw std::runtime_error("empty route file");
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreate(&stream));
  auto* input = alloc<uint16_t>(4 * H);
  auto* ids = alloc<int32_t>(routes);
  auto* weights = alloc<float>(routes);
  auto* out = alloc<float>(values);
  std::mt19937 gen(17);
  std::vector<uint16_t> x(4 * H);
  for (auto& v : x) v = ((gen() & 1) << 15) | (0x3b80 + gen() % 1280);
  DGPP_CUDA_OK(cudaMemcpy(input, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  std::array<float, routes> prob;
  prob.fill(1.f / 6);
  DGPP_CUDA_OK(cudaMemcpy(weights, prob.data(), sizeof(prob), cudaMemcpyHostToDevice));
  const size_t bytes = moe_fp4_packed_bytes(H, I, 32);
  auto* storage = alloc<uint8_t>(bytes * E);
  std::vector<const uint8_t*> addresses;
  std::vector<uint8_t> data(bytes);
  for (auto& v : data) v = gen();
  // Distinct weights and scales at every matrix position. Rotate each expert's
  // source so mixing expert addresses or the order of K groups is observable.
  for (int e = 0; e < E; ++e) {
    auto* block = storage + bytes * e;
    addresses.push_back(block);
    auto v = moe_fp4_packed_view(block, H, I, 32);
    DGPP_CUDA_OK(cudaMemcpy(block, data.data(), bytes, cudaMemcpyHostToDevice));
    auto scales = [&](uint8_t* to, size_t n) {
      std::vector<uint8_t> exponents(n);
      for (auto& sc : exponents) sc = 115 + gen() % 11;
      DGPP_CUDA_OK(cudaMemcpy(to, exponents.data(), n, cudaMemcpyHostToDevice));
    };
    scales(v.s13, size_t(2 * I) * H / 32);
    scales(v.s2, size_t(H) * I / 32);
    std::rotate(data.begin(), data.begin() + 1024, data.end());
  }
  setenv("DGPP_MX_VERIFY_SINGLETONS", "0", 1);
  Sm12xMoe baseline(32);
  std::unique_ptr<Sm12xMoe> hybrid;
  if (!weight_scan) {
    setenv("DGPP_MX_VERIFY_SINGLETONS", "1", 1);
    hybrid = std::make_unique<Sm12xMoe>(32);
  }
  cudaEvent_t a, b;
  DGPP_CUDA_OK(cudaEventCreate(&a));
  DGPP_CUDA_OK(cudaEventCreate(&b));
  int* unique_ids = weight_scan ? alloc<int>(routes) : nullptr;
  std::puts(weight_scan ? "record,unique,weight_bytes,baseline_us,scan_us" :
            "record,singletons,reused,baseline_us,split_us,singleton_nrmse,reused_nrmse");
  const int samples = std::min<int>(records.size(), 32);
  std::vector<size_t> selected;
  for (int i = 0; i < samples; ++i)
    selected.push_back(samples > 1 ? size_t(i) * (records.size() - 1) / (samples - 1) : 0);
  // Include the least and most overlapping real calls even if uniform
  // temporal subsampling missed both ends of the distribution.
  auto unique = [](const auto& ids) {
    std::array<bool, E> present{};
    for (int e : ids) present[e] = true;
    return std::count(present.begin(), present.end(), true);
  };
  const auto extremes =
      std::minmax_element(records.begin(), records.end(),
                          [&](const auto& a, const auto& b) { return unique(a) < unique(b); });
  for (auto it : {extremes.first, extremes.second}) {
    const size_t index = it - records.begin();
    if (std::find(selected.begin(), selected.end(), index) == selected.end())
      selected.push_back(index);
  }
  auto timed_graph = [&](auto launch) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0, 0, 0));
    for (int k = 0; k < 4; ++k) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    DGPP_CUDA_OK(cudaEventRecord(a, stream));
    for (int k = 0; k < 32; ++k) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    DGPP_CUDA_OK(cudaEventRecord(b, stream));
    DGPP_CUDA_OK(cudaEventSynchronize(b));
    float ms;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
    return ms * 1000 / 32;
  };
  for (size_t i = 0; i < selected.size(); ++i) {
    const size_t record = selected[i];
    const auto& group = records[record];
    DGPP_CUDA_OK(cudaMemcpy(ids, group.data(), sizeof(group), cudaMemcpyHostToDevice));
    std::array<int, E> counts{};
    for (int e : group) ++counts[e];
    auto measure = [&](Sm12xMoe& moe, std::span<float> result = {}) {
      moe.prepare(group, addresses, 4, stream);
      DGPP_CUDA_OK(cudaMemsetAsync(out, 0xff, values * sizeof(float), stream));
      const float us = timed_graph([&] { moe.run(input, ids, weights, out, 4, stream); });
      if (!result.empty())
        DGPP_CUDA_OK(cudaMemcpy(result.data(), out, result.size_bytes(), cudaMemcpyDeviceToHost));
      return us;
    };
    if (weight_scan) {
      std::vector<int> experts;
      for (int e = 0; e < E; ++e)
        if (counts[e]) experts.push_back(e);
      DGPP_CUDA_OK(cudaMemcpy(unique_ids, experts.data(), experts.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
      auto scan = [&] {
        return timed_graph([&] {
          launch_mxfp4_weight_scan(storage, bytes, unique_ids, experts.size(),
                                   reinterpret_cast<unsigned*>(out), values, stream);
        });
      };
      float computation, read;
      if (i % 2) {
        read = scan();
        computation = measure(baseline);
      } else {
        computation = measure(baseline);
        read = scan();
      }
      std::printf("%zu,%zu,%zu,%.2f,%.2f\n", record, experts.size(), experts.size() * bytes,
                  computation, read);
      continue;
    }
    std::vector<float> ref(values), candidate(values);
    float base_us, split_us;
    if (i % 2) {
      split_us = measure(*hybrid, candidate);
      base_us = measure(baseline, ref);
    } else {
      base_us = measure(baseline, ref);
      split_us = measure(*hybrid, candidate);
    }
    // Splitting the same groups across residency waves must preserve every
    // output bit of the hybrid backend, including its shared-slot sentinel.
    std::vector<int> waves[2];
    int ordinal = 0;
    for (int e = 0; e < E; ++e)
      if (counts[e]) waves[(ordinal++) % 2].push_back(e);
    DGPP_CUDA_OK(cudaMemsetAsync(out, 0xff, values*sizeof(float), stream));
    for (const auto& wave : waves) {
      if (wave.empty()) continue;
      hybrid->prepare(group, addresses, 4, stream, wave);
      hybrid->run(input, ids, weights, out, 4, stream);
    }
    std::vector<float> combined(values);
    DGPP_CUDA_OK(cudaMemcpyAsync(combined.data(), out, values*sizeof(float), cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    if (std::memcmp(combined.data(),candidate.data(),values*sizeof(float)) != 0)
      throw std::runtime_error("masked waves differ from one resident invocation");
    double error[2]{}, norm[2]{};
    for (int slot = 0; slot < 28; ++slot) {
      for (int col = 0; col < H; ++col) {
        const int j = slot * H + col;
        if (slot % 7 == 6) {
          if (!std::isnan(candidate[j])) throw std::runtime_error("shared slot overwritten");
          continue;
        }
        if (!std::isfinite(candidate[j]) || !std::isfinite(ref[j]))
          throw std::runtime_error("missing routed output");
        const int multiple = counts[group[(slot / 7) * 6 + slot % 7]] > 1;
        const double diff = candidate[j] - ref[j];
        error[multiple] += diff * diff;
        norm[multiple] += double(ref[j]) * ref[j];
      }
    }
    double rms[2];
    for (int g = 0; g < 2; ++g) rms[g] = std::sqrt(error[g] / std::max(norm[g], 1.e-30));
    std::printf("%zu,%ld,%ld,%.2f,%.2f,%.6f,%.6f\n", record,
                std::count(counts.begin(), counts.end(), 1),
                std::count_if(counts.begin(), counts.end(), [](int n) { return n > 1; }), base_us,
                split_us, rms[0], rms[1]);
    std::fflush(stdout);
    if (std::max(rms[0], rms[1]) > .02)
      throw std::runtime_error("split verification numerical mismatch");
  }
  if (unique_ids) DGPP_CUDA_OK(cudaFree(unique_ids));
  DGPP_CUDA_OK(cudaFree(input));
  DGPP_CUDA_OK(cudaFree(ids));
  DGPP_CUDA_OK(cudaFree(out));
  DGPP_CUDA_OK(cudaFree(weights));
  DGPP_CUDA_OK(cudaFree(storage));
  DGPP_CUDA_OK(cudaEventDestroy(a));
  DGPP_CUDA_OK(cudaEventDestroy(b));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
  return 0;
}
// Variable-width, actual target routes, one forward's six IDs per token on each line.
static int compare_route_tiles(const char* path) {
  constexpr int H = 5120, I = 1152, E = 384, K = 6;
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open route file");
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreate(&stream));
  const size_t bytes = moe_fp4_packed_bytes(H, I, 32, true);
  auto* storage = alloc<uint8_t>(E * bytes);
  auto* input = alloc<uint16_t>(64 * H);
  auto* ids = alloc<int32_t>(64 * K);
  auto* weights = alloc<float>(64 * K);
  auto* output = alloc<float>(64 * (K+1) * H);
  std::mt19937 rng(17);
  std::vector<uint8_t> data(bytes);
  for (auto& x : data) x = rng();
  std::array<const uint8_t*, E> bindings;
  std::array<uint64_t, E * 6> host_table{};
  for (int e = 0; e < E; ++e) {
    auto packed = moe_fp4_packed_view(storage + e * bytes, H, I, 32, true);
    bindings[e] = storage + e * bytes;
    host_table[3*e] = reinterpret_cast<uintptr_t>(packed.w13);
    host_table[3*e+1] = reinterpret_cast<uintptr_t>(packed.s13);
    host_table[3*(E+e)] = reinterpret_cast<uintptr_t>(packed.w2);
    host_table[3*(E+e)+1] = reinterpret_cast<uintptr_t>(packed.s2);
    std::rotate(data.begin(), data.begin()+128, data.end());
    DGPP_CUDA_OK(cudaMemcpy(storage + e*bytes, data.data(), bytes, cudaMemcpyHostToDevice));
  }
  auto* table = alloc<uint64_t>(host_table.size());
  DGPP_CUDA_OK(cudaMemcpy(table, host_table.data(), sizeof(host_table), cudaMemcpyHostToDevice));
  auto* demand = alloc<ExpertDemand>(1);
  DGPP_CUDA_OK(cudaMemset(demand, 0, sizeof(ExpertDemand)));
  auto* sum = alloc<uint16_t>(64*H);
  std::vector<uint16_t> x(64*H);
  for (auto& v : x) v = ((rng() & 1) << 15) | (0x3b80 + rng() % 1280);
  DGPP_CUDA_OK(cudaMemcpy(input, x.data(), x.size()*2, cudaMemcpyHostToDevice));
  std::vector<float> w(64*K, 1.f/K);
  DGPP_CUDA_OK(cudaMemcpy(weights, w.data(), w.size()*4, cudaMemcpyHostToDevice));
  setenv("DGPP_MX_ROUTE_TILES", "grouped", 1);
  Sm12xMoe baseline(32, true);
  setenv("DGPP_MX_ROUTE_TILES", "adaptive", 1);
  Sm12xMoe candidate(32, true);
  cudaEvent_t start, stop;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&stop));
  std::puts("record,rows,unique,baseline_us,candidate_us,nrmse,bitwise_equal");
  std::string line;
  int record = 0;
  while (std::getline(file, line)) {
    std::istringstream in(line);
    std::vector<int> route;
    for (int e; in >> e;) route.push_back(e);
    if (route.empty() || route.size()%K || route.size()>64*K)
      throw std::runtime_error("invalid route width");
    const int rows = route.size()/K;
    DGPP_CUDA_OK(cudaMemcpy(ids, route.data(), route.size()*sizeof(int), cudaMemcpyHostToDevice));
    std::vector<int> unique(route);
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    std::vector<float> ref(rows*(K+1)*H), actual(ref.size()), masked(ref.size());
    auto reset_output = [&] {
      DGPP_CUDA_OK(cudaMemsetAsync(output, 0xff, ref.size()*sizeof(float), stream));
      // The shared expert contributes zero to the timed final reduction.
      DGPP_CUDA_OK(cudaMemset2DAsync(output + K*H, (K+1)*H*sizeof(float), 0,
                                     H*sizeof(float), rows, stream));
    };
    auto measure = [&](Sm12xMoe& moe, std::vector<float>& host) {
      reset_output();
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      moe.prepare_device(table, ids, demand, rows, stream, true);
      moe.run(input, ids, weights, output, rows, stream, table);
      launch_expert_resident_gate(demand, stream);
      launch_moe_slot_accum(sum, output, weights, rows, H, K, stream);
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0, 0, 0));
      DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      DGPP_CUDA_OK(cudaEventRecord(start, stream));
      for (int i = 0; i < 8; ++i) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      DGPP_CUDA_OK(cudaEventRecord(stop, stream));
      DGPP_CUDA_OK(cudaMemcpyAsync(host.data(), output, host.size()*4, cudaMemcpyDeviceToHost, stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      float ms;
      DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
      DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
      DGPP_CUDA_OK(cudaGraphDestroy(graph));
      return ms * 125;
    };
    float control_us, candidate_us;
    if (record % 2) {
      candidate_us = measure(candidate, actual);
      control_us = measure(baseline, ref);
    } else {
      control_us = measure(baseline, ref);
      candidate_us = measure(candidate, actual);
    }
    reset_output();
    std::vector<int> waves[2];
    for (size_t i = 0; i < unique.size(); ++i) waves[i%2].push_back(unique[i]);
    // Mirror the graph miss handoff: the GPU executes ready bindings, then
    // the service stream fills the remaining slots from its host packet.
    auto partial_table = host_table;
    for (const int e : waves[1]) partial_table[e*3] = 0;
    DGPP_CUDA_OK(cudaMemcpyAsync(table, partial_table.data(), sizeof(partial_table),
                                 cudaMemcpyHostToDevice, stream));
    candidate.prepare_device(table, ids, demand, rows, stream, true);
    candidate.run(input, ids, weights, output, rows, stream, table);
    if (!waves[1].empty()) {
      candidate.prepare(route, bindings, rows, stream, waves[1]);
      candidate.run(input, ids, weights, output, rows, stream);
    }
    DGPP_CUDA_OK(cudaMemcpyAsync(table, host_table.data(), sizeof(host_table),
                                 cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaMemsetAsync(demand, 0, sizeof(ExpertDemand), stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(masked.data(), output, masked.size()*4, cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    if (std::memcmp(masked.data(), actual.data(), actual.size()*4))
      throw std::runtime_error("wave partition changed results");
    double err = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      if (i / H % (K+1) == K) {
        if (actual[i] != 0.f) throw std::runtime_error("shared slot overwritten");
      } else {
        if (!std::isfinite(actual[i]) || !std::isfinite(ref[i]))
          throw std::runtime_error("missing or nonfinite routed output");
        const double d = double(actual[i]) - ref[i];
        err += d*d;
        norm += double(ref[i])*ref[i];
      }
    }
    const double rms = std::sqrt(err / std::max(norm, 1.e-30));
    std::printf("%d,%d,%zu,%.2f,%.2f,%.8f,%d\n", record++, rows, unique.size(), control_us, candidate_us, rms,
                std::memcmp(actual.data(), ref.data(), actual.size()*sizeof(float)) == 0);
    std::fflush(stdout);
    if (rms > .002) throw std::runtime_error("routed output mismatch");
  }
  DGPP_CUDA_OK(cudaEventDestroy(start));
  DGPP_CUDA_OK(cudaEventDestroy(stop));
  for (void* ptr : {static_cast<void*>(storage), static_cast<void*>(input), static_cast<void*>(ids),
                    static_cast<void*>(weights), static_cast<void*>(output), static_cast<void*>(table),
                    static_cast<void*>(demand), static_cast<void*>(sum)}) DGPP_CUDA_OK(cudaFree(ptr));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
  return record ? 0 : 1;
}
int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "--route-tiles") return compare_route_tiles(argv[2]);
  if (argc == 3 && std::string_view(argv[1]) == "--weight-scan") return replay(argv[2], true);
  if (argc == 2) return replay(argv[1]);
  if (argc != 1) throw std::invalid_argument("usage: mxfp4_backend_bench [--weight-scan] [four-row-route-file]");
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreate(&stream));
  constexpr int H = 5120, I = 1152, E = 384, K = 6;
  auto* input = alloc<uint16_t>(6 * H);
  auto* ids = alloc<int32_t>(36);
  auto* weights = alloc<float>(36);
  auto* slots = alloc<float>(6 * 7 * H);
  std::vector<uint16_t> x(6 * H, 0x3d80);
  std::vector<float> w(36, 1.f / 6);
  DGPP_CUDA_OK(cudaMemcpy(input, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(weights, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  std::puts("group,rows,unique,median_us");
  for (int group : {16, 32}) {
    const size_t bytes = moe_fp4_packed_bytes(H, I, group);
    auto* storage = alloc<uint8_t>(bytes * E);
    std::vector<const uint8_t*> addresses(E);
    for (int e = 0; e < E; e++) {
      addresses[e] = storage + e * bytes;
      auto v = moe_fp4_packed_view(storage + e * bytes, H, I, group);
      DGPP_CUDA_OK(cudaMemset(v.w13, 0x12, size_t(I) * H));
      DGPP_CUDA_OK(cudaMemset(v.w2, 0x12, size_t(H) * I / 2));
      DGPP_CUDA_OK(cudaMemset(v.s13, group == 32 ? 121 : 24, size_t(2 * I) * H / group));
      DGPP_CUDA_OK(cudaMemset(v.s2, group == 32 ? 121 : 24, size_t(H) * I / group));
      if (group == 16) {
        float g[2] = {1, 1};
        DGPP_CUDA_OK(cudaMemcpy(v.g13, g, 8, cudaMemcpyHostToDevice));
        DGPP_CUDA_OK(cudaMemcpy(v.g2, g, 4, cudaMemcpyHostToDevice));
      }
    }
    Sm12xMoe moe(group);
    for (int rows : {4, 6})
      for (int unique : {6, 7, 10, 14, 19, 22, 24, 29, 36}) {
        if (unique > rows * K) continue;
        std::vector<int32_t> routes(rows * K);
        // Unique within each row, repeat across rows only. Spread IDs across storage.
        for (int t = 0; t < rows; t++)
          for (int j = 0; j < K; j++) routes[t * K + j] = ((t * K + j) % unique) * 7;
        DGPP_CUDA_OK(cudaMemcpy(ids, routes.data(), routes.size() * 4, cudaMemcpyHostToDevice));
        moe.prepare(routes, addresses, rows, stream);
        auto run = [&] { moe.run(input, ids, weights, slots, rows, stream); };
        run();
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < 8; r++) run();
        DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
        DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0, 0, 0));
        for (int r = 0; r < 3; r++) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        std::vector<float> times;
        for (int r = 0; r < 5; r++) {
          cudaEventRecord(a, stream);
          for (int j = 0; j < 8; j++) cudaGraphLaunch(exec, stream);
          cudaEventRecord(b, stream);
          cudaEventSynchronize(b);
          float ms;
          cudaEventElapsedTime(&ms, a, b);
          times.push_back(ms * 1000 / 64);
        }
        std::sort(times.begin(), times.end());
        std::printf("%d,%d,%d,%.3f\n", group, rows, unique, times[2]);
        std::fflush(stdout);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
      }
    cudaFree(storage);
  }
  cudaFree(input);
  cudaFree(ids);
  cudaFree(weights);
  cudaFree(slots);
  cudaStreamDestroy(stream);
}
