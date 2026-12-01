// Time a ready expert wave through the existing TP2 b12x FC1/SwiGLU/FC2.
// Inputs are matched, unpadded packet blobs and their native V2 records.
#include "common/cuda_check.hpp"
#include "core/streams.hpp"
#include "kernels/moe_fp4_pack.hpp"
#include "kernels/moe_mx_packet.hpp"
#include "kernels/sm12x_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <format>
#include <memory>
#include <utility>
#include <vector>

namespace {
using namespace dgpp;
constexpr int H = 5120, I = 1152, E = 384, K = 6;

struct Buffer {
  uint8_t* data = nullptr;
  explicit Buffer(size_t n) { DGPP_CUDA_OK(cudaMalloc(&data, n)); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template<class T> T* as() const { return reinterpret_cast<T*>(data); }
};

std::vector<uint8_t> read_bytes(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  const auto n = f.tellg();
  if (n <= 0 || n > UINT32_MAX) throw std::runtime_error(std::string("invalid fixture size: ") + path);
  std::vector<uint8_t> v(n);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(v.data()), n)) throw std::runtime_error(std::string("read failed: ") + path);
  return v;
}

int bench(int argc, char** argv) {
  if (argc < 4 || argc > 2 + 2*K || argc % 2)
    throw std::invalid_argument("usage: moe_mx_packet_b12x ITERATIONS BLOB NATIVE [BLOB NATIVE ...]");
  const int iterations = std::stoi(argv[1]);
  if (iterations <= 0) throw std::invalid_argument("positive iterations required");
  const int active = (argc - 2) / 2;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 2;
  cudaDeviceProp prop{};
  DGPP_CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 12 || prop.minor != 1) return 2;

  StreamPool streams;
  streams.init();
  const auto stream = streams.stream(StreamPool::Compute);
  const size_t native_bytes = moe_fp4_packed_bytes(H, I, 32, true);
  struct Record {
    Buffer blob, native, slot;
    std::vector<uint8_t> poison;
    Record(size_t b, size_t n) : blob(b), native(n), slot(n) {}
  };
  std::vector<std::unique_ptr<Record>> records;
  std::vector<MxPacketDecode> jobs;
  std::vector<const uint8_t*> original(E), expanded(E);
  for (int e = 0; e < active; ++e) {
    auto blob = read_bytes(argv[2 + e*2]);
    auto native = read_bytes(argv[3 + e*2]);
    if (native.size() != native_bytes && native.size() != ((native_bytes + 4095) & ~size_t(4095)))
      throw std::runtime_error("expected native H5120, local I1152, V2 bytes");
    auto& r = *records.emplace_back(std::make_unique<Record>(blob.size(), native_bytes));
    DGPP_CUDA_OK(cudaMemcpy(r.blob.data, blob.data(), blob.size(), cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(cudaMemcpy(r.native.data, native.data(), native_bytes, cudaMemcpyHostToDevice));
    native.resize(native_bytes);
    r.poison = std::move(native);
    for (auto& byte : r.poison) byte ^= 0xff;
    jobs.push_back({r.blob.data, blob.size(), r.slot.data});
    original[e] = r.native.data;
    expanded[e] = r.slot.data;
  }
  std::fill(original.begin() + active, original.end(), original.front());
  std::fill(expanded.begin() + active, expanded.end(), expanded.front());
  std::array<int32_t, K> routes{0, 1, 2, 3, 4, 5};
  std::array<float, K> weights;
  weights.fill(1.f / K);
  std::vector<uint16_t> hidden(H);
  for (int j = 0; j < H; ++j) hidden[j] = ((j % 3 == 0) << 15) | (0x3e80 + j*19 % 256);
  Buffer input(H * 2), ids(sizeof(routes)), scores(sizeof(weights)), output((K + 1) * H * 4);
  DGPP_CUDA_OK(cudaMemcpyAsync(input.data, hidden.data(), H*2, cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(ids.data, routes.data(), sizeof(routes), cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(scores.data, weights.data(), sizeof(weights), cudaMemcpyHostToDevice, stream));
  prepare_moe_mx_packet_decode();
  Sm12xMoe moe(32, true);
  cudaEvent_t start, stop;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&stop));
  const auto active_routes = std::span<const int>(routes).first(active);
  auto bind = [&](const std::vector<const uint8_t*>& bindings) {
    moe.prepare(routes, bindings, 1, stream, active_routes);
    DGPP_CUDA_OK(cudaMemsetAsync(output.data, 0, (K+1)*H*4, stream));
  };
  auto consume = [&] {
    moe.run(input.as<uint16_t>(), ids.as<int32_t>(), scores.as<float>(), output.as<float>(), 1, stream);
  };
  auto read_output = [&] {
    std::vector<float> result((K+1)*H);
    DGPP_CUDA_OK(cudaMemcpyAsync(result.data(), output.data, result.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    return result;
  };
  auto decode_packet = [&] { launch_moe_mx_packet_decode(jobs, H, I, stream); };
  auto measure = [&](const char* mode, const std::vector<const uint8_t*>& bindings, auto produce) {
    bind(bindings);
    auto run = [&] {
      produce();
      consume();
    };
    for (int j = 0; j < 3; ++j) run();
    DGPP_CUDA_OK(cudaEventRecord(start, stream));
    for (int j = 0; j < iterations; ++j) run();
    DGPP_CUDA_OK(cudaEventRecord(stop, stream));
    DGPP_CUDA_OK(cudaEventSynchronize(stop));
    float ms;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    std::printf("mode=%s rows=1 top_k=%d active=%d iterations=%d wave_ms=%.6f\n",
                mode, K, active, iterations, ms / iterations);
    return read_output();
  };
  const auto original_out = measure("native_b12x", original, [] {});
  const auto copied_out = measure("native_copy_b12x", expanded, [&] {
    for (const auto& r : records)
      DGPP_CUDA_OK(cudaMemcpyAsync(r->slot.data, r->native.data, native_bytes, cudaMemcpyDeviceToDevice, stream));
  });
  if (!std::all_of(original_out.begin(), original_out.end(), [](float v) { return std::isfinite(v); }) ||
      std::all_of(original_out.begin(), original_out.end(), [](float v) { return v == 0; }))
    throw std::runtime_error("invalid native b12x output");
  const size_t output_bytes = original_out.size() * sizeof(float);
  if (std::memcmp(original_out.data(), copied_out.data(), output_bytes))
    throw std::runtime_error("native copy b12x routed outputs differ");

  // The copy control just filled each slot with its exact expected bytes.
  // Force every byte to differ before the first packet decode and consumer.
  bind(expanded);
  for (const auto& r : records)
    DGPP_CUDA_OK(cudaMemcpyAsync(r->slot.data, r->poison.data(), native_bytes, cudaMemcpyHostToDevice, stream));
  decode_packet();
  consume();
  const auto cold_out = read_output();
  if (std::memcmp(original_out.data(), cold_out.data(), output_bytes))
    throw std::runtime_error("cold packet b12x routed outputs differ");
  std::vector<uint8_t> restored(native_bytes);
  for (size_t e = 0; e < records.size(); ++e) {
    const auto& r = *records[e];
    DGPP_CUDA_OK(cudaMemcpy(restored.data(), r.slot.data, native_bytes, cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < native_bytes; ++j)
      if (restored[j] != static_cast<uint8_t>(~r.poison[j]))
        throw std::runtime_error(std::format("cold packet expert {} differs at native byte {}", e, j));
  }
  std::printf("cold packet parity passed for %zu native bytes and %zu route-slot bytes\n",
              records.size() * native_bytes, output_bytes);

  const auto packet_out = measure("packet_decode_b12x", expanded, decode_packet);
  DGPP_CUDA_OK(cudaEventDestroy(stop));
  DGPP_CUDA_OK(cudaEventDestroy(start));
  if (std::memcmp(original_out.data(), packet_out.data(), output_bytes))
    throw std::runtime_error("timed packet b12x routed outputs differ");
  std::printf("one-row b12x route-slot outputs match across all three paths (%zu bytes)\n", original_out.size()*4);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try { return bench(argc, argv); }
  catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
