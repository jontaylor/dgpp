#pragma once
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <vector>

#include <cuda.h>

#include "common/cuda_check.hpp"
#include "loaders/expert_cache.hpp"
#include "models/glm/moe_layer.hpp"

namespace mx_test {
using namespace dgpp;
using namespace dgpp::expert;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int H = 5120, I = 1152, E = 384, K = 6, Hot = 80, Slots = 12;
inline void require(bool value, const char* msg) {
  if (!value) throw std::runtime_error(msg);
}
inline void driver(CUresult status) {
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
struct Inputs {
  int rows;
  Device<uint16_t> hidden, out, router{E * H};
  Device<float> bias{E}, scale{size_t(I / 128) * (H / 128)};
  Device<uint8_t> shared{size_t(H) * I};
  Device<int32_t> table;
  Device<int64_t> token;
  std::vector<GlmFp4Matrix> matrices = std::vector<GlmFp4Matrix>(E * 3);
  GlmMoeWeights weights{};
  GlmMoeConfig cfg{};
  explicit Inputs(int n) : rows(n), hidden(n * H), out(n * H), table(n * K), token(n) {
    std::vector<uint16_t> r(size_t(E) * H);
    for (int e = 0; e < E; ++e) r[size_t(e) * H + 5 * e] = 0x3c00 + (e % 7) * 64;
    router.upload(r);
    bias.upload(std::vector<float>(E));
    shared.upload(std::vector<uint8_t>(H * I, 0x38));
    scale.upload(std::vector<float>(size_t(I / 128) * (H / 128), 1.f / 2048.f));
    std::vector<int64_t> tokens(rows);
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
    std::vector<uint16_t> x(rows * H);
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
inline std::vector<PacketSource> sources(ExpertCache& cache, std::span<const size_t> all) {
  std::vector<PacketSource> result(all.size());
  cache.packet_bindings(all, result);
  return result;
}
}  // namespace mx_test
