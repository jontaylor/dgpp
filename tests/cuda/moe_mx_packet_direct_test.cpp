// Controller oracle: g++ -DDGPP_MX_PACKET_DIRECT_HOST_ONLY -O3 -std=c++20
// -Isrc this.cpp src/loaders/mx_packet_codec.cpp. GPU helper additionally
// links moe_mx_packet_direct.cu, dgpp_sm12x_moe and CUDA::cudart.
#include "common/dtypes.hpp"
#include "loaders/mx_packet_codec.hpp"
#include "loaders/mx_packet_format.hpp"
#ifndef DGPP_MX_PACKET_DIRECT_HOST_ONLY
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
// The minimal SBSA cross toolkit exports both runtime functions but omits
// the optional profiler header.
#include <cuda_runtime_api.h>
extern "C" cudaError_t CUDARTAPI cudaProfilerStart();
extern "C" cudaError_t CUDARTAPI cudaProfilerStop();
#endif

#include "common/cuda_check.hpp"
#include "core/streams.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/moe_mx_packet.hpp"
#include "kernels/moe_mx_packet_direct.hpp"
#include "kernels/sm12x_moe.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace dgpp;
namespace mx = dgpp::mx_packet;
using Bytes = std::vector<uint8_t>;
constexpr int K = 6;
constexpr uint32_t sentinel = 0xa5a5a5a5;
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
struct Fixture {
  Bytes blob, native, mixed;
};
struct Shape {
  int h, i;
  size_t matrix() const { return size_t(h) * i; }
};

// Independent row/column gather from V2, in logical ascending K. The CUDA
// consumer uses the inverse word-lane mapping and hardware MMA fragments.
struct Matrix {
  size_t weights, scales;
  int rows, cols, native_rows, base;
  size_t word(int r, int k) const {
    const int n = r + base;
    return weights / 4 + ((size_t(k / 16) * (native_rows / 64) + n / 64) * 128) +
           ((n % 8) * 4 + (k % 8) / 2) * 4 + (n % 64) / 16;
  }
  int shift(int r, int k) const {
    const int j = ((r + base) % 16 >= 8 ? 4 : 0) + (k % 16 >= 8 ? 2 : 0) + (k & 1);
    return 4 * ((j & 1) * 4 + j / 2);
  }
  std::pair<size_t, int> scale(int r, int k) const {
    int n = r + base, j = (n % 8) * 8 + (n % 64) / 8;
    j = (j & ~3) | ((j & 1) << 1) | ((j & 2) >> 1);
    return {scales + (size_t(k / 32) * native_rows + (n / 64) * 64) / 2 + (j / 8) * 4 + j % 4,
            j & 4};
  }
};
Matrix matrix(Shape s, int p) {
  const size_t m = s.matrix(), w2 = m + m / 32;
  if (p == 2) return {w2, w2 + m / 2, s.h, s.i, s.h, 0};
  return {0, m, s.i, s.h, 2 * s.i, p == 1 ? s.i : 0};
}
void nibble(Bytes& bytes, size_t offset, int shift, unsigned v) {
  bytes[offset] = (bytes[offset] & ~(15 << shift)) | (v << shift);
}
float weight(const Bytes& bytes, const Matrix& m, int n, int k) {
  const int sh = m.shift(n, k);
  const unsigned code = (bytes[4 * m.word(n, k) + sh / 8] >> (sh % 8)) & 15;
  const auto [at, shift] = m.scale(n, k);
  const int exp = ((bytes[at] >> shift) & 15) - 15;
  constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return std::ldexp((code & 8) ? -mag[code & 7] : mag[code & 7], exp);
}
Bytes read_file(const char* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  const auto n = f.tellg();
  if (n <= 0 || n > UINT32_MAX) throw std::runtime_error(std::string("invalid file ") + path);
  Bytes b(n);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(b.data()), n)) throw std::runtime_error(path);
  return b;
}
mx::PacketCounts verify_blob(const Fixture& f, Shape s) {
  Bytes decoded(f.native.size(), 0xa5);
  auto counts = mx::decode(f.blob, s.h, s.i, decoded);
  require(decoded == f.native, "blob does not match independent native fixture");
  return counts;
}

// Reframe two packets per real projection with verbatim weights, once with
// the original indexed scales and once with native literal scales. Preserve
// all other archive packets and compare every decoded V2 byte independently.
Bytes fallback_blob(const Fixture& f, Shape s) {
  mx::BlobHeader header;
  std::memcpy(&header, f.blob.data(), sizeof(header));
  Bytes result(sizeof(header));
  auto append = [&](const uint8_t* source, size_t bytes) {
    result.insert(result.end(), source, source + bytes);
  };
  auto offset = [&](size_t at) {
    const uint32_t end = result.size();
    std::memcpy(result.data() + at, &end, sizeof(end));
  };
  for (int p = 0; p < 3; ++p) {
    auto& desc = header.projection[p];
    const auto old = desc;
    const auto m = matrix(s, p);
    constexpr size_t lut_bytes = 4 * 256 * sizeof(uint32_t);
    desc.table_offset = result.size();
    append(f.blob.data() + old.table_offset, lut_bytes);
    desc.directory_offset = result.size();
    result.resize((result.size() + (desc.packets + 1) * 4 + 15) & ~size_t(15));
    bool raw_done = false, literal_done = false;
    for (unsigned j = 0; j < desc.packets; ++j) {
      offset(desc.directory_offset + 4 * j);
      std::array<uint32_t, 2> bounds;
      std::memcpy(bounds.data(), f.blob.data() + old.directory_offset + 4 * j, sizeof(bounds));
      const uint8_t* src = f.blob.data() + bounds[0];
      mx::PacketHeader ph;
      std::memcpy(&ph, src, sizeof(ph));
      const bool indexed = !raw_done && !(ph.flags & mx::kLiteralScales);
      if (!indexed && literal_done) {
        append(src, bounds[1] - bounds[0]);
        continue;
      }
      const unsigned first = j * 16, count = std::min(16u, desc.tiles - first);
      raw_done |= indexed;
      literal_done |= !indexed;
      ph.flags = indexed ? mx::kRawWeights : mx::kRawWeights | mx::kLiteralScales;
      ph.code_bytes = count * 1024;
      append(reinterpret_cast<const uint8_t*>(&ph), sizeof(ph));
      if (indexed)
        append(src + sizeof(ph), count * 16);
      else
        for (unsigned t = first; t < first + count; ++t) {
          const unsigned kg = t / (m.rows / 64), nt = t % (m.rows / 64);
          append(f.native.data() + m.scales + (kg * m.native_rows + m.base + nt * 64) / 2, 32);
        }
      for (unsigned t = first; t < first + count; ++t) {
        const unsigned kg = t / (m.rows / 64), nt = t % (m.rows / 64);
        for (unsigned half = 0; half < 2; ++half) {
          const size_t slab = (2 * kg + half) * (m.native_rows / 64) + m.base / 64 + nt;
          append(f.native.data() + m.weights + slab * 512, 512);
        }
      }
    }
    offset(desc.directory_offset + 4 * desc.packets);
  }
  header.blob_bytes = result.size();
  std::memcpy(result.data(), &header, sizeof(header));
  Bytes decoded(f.native.size());
  auto counts = mx::decode(result, s.h, s.i, decoded);
  require(decoded == f.native, "fallback control changed V2 bytes");
  std::printf("real_fallback rans=%llu raw_indexed=%llu literal=%llu\n",
              (unsigned long long)(counts.packets - counts.raw_weights),
              (unsigned long long)(counts.raw_weights - counts.literal_scales),
              (unsigned long long)counts.literal_scales);
  return result;
}
Fixture synthetic(Shape s, int kind) {
  Fixture f;
  f.native.resize((s.matrix() / 64 * 99 + 4095) & ~size_t(4095));
  unsigned seed = 123 + kind;
  for (int p = 0; p < 3; ++p) {
    const auto m = matrix(s, p);
    for (int n = 0; n < m.rows; ++n)
      for (int k = 0; k < m.cols; ++k) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        unsigned code = kind == 0 && (seed & 7) < 6 ? 0 : (seed >> 8) & 15;
        // Only two intermediate coordinates have nonzero up dots for this
        // sparse input. They are in different K32 groups in the down matrix.
        if (p < 2 && k % 32 == 5) code = (n == 7 || n == 39) ? (p == 0 ? 2 : n == 7 ? 4 : 10) : 0;
        const int sh = m.shift(n, k);
        nibble(f.native, 4 * m.word(n, k) + sh / 8, sh % 8, code);
        if (k % 32 == 0) {
          unsigned exp = kind == 0 ? 10 + (n + k / 32) % 4 : kind == 1 ? 13 : 8 + (n + k / 32) % 8;
          if (p < 2 && (n == 7 || n == 39)) exp = 13;
          const auto [at, shift] = m.scale(n, k);
          nibble(f.native, at, shift, exp);
        }
      }
  }
  mx::encode(f.native, s.h, s.i, f.blob);
  const auto c = verify_blob(f, s);
  require(kind == 0   ? c.raw_weights == 0
          : kind == 1 ? c.raw_weights > c.literal_scales
                      : c.literal_scales == c.packets,
          "missing synthetic packet mode");
  std::printf("fixture=%d packets=%llu rans=%llu raw_indexed=%llu literal=%llu\n", kind,
              (unsigned long long)c.packets, (unsigned long long)(c.packets - c.raw_weights),
              (unsigned long long)(c.raw_weights - c.literal_scales),
              (unsigned long long)c.literal_scales);
  return f;
}
struct Wave {
  int rows;
  std::vector<int> ids, native_ids;
  std::vector<uint16_t> input;
};
Wave wave(Shape s, int rows, int experts, bool small) {
  Wave w{rows, {}, {}, {}};
  for (int t = 0; t < rows; ++t) {
    for (int j = 0; j < K; ++j) {
      const int e = j < experts ? (j + t) % experts : j;
      w.native_ids.push_back(e);
      w.ids.push_back(j < experts ? e : -1);
    }
    for (int k = 0; k < s.h; ++k) {
      float x = small ? (k % 32 == 5 ? (t % 2 ? -.5f : 1.f) / (1 + t / 2) : 0.f)
                      : float((unsigned(k * 137 + t * 817 + 5) % 509) - 254.0) / 256.f;
      w.input.push_back(float_to_bf16_bits(x));
    }
  }
  return w;
}
uint16_t activate(float g, float u) {
  g = std::min(10.f, bf16_bits_to_float(float_to_bf16_bits(g)));
  u = std::clamp(bf16_bits_to_float(float_to_bf16_bits(u)), -10.f, 10.f);
  const auto silu = float_to_bf16_bits(g * (1.f / (1.f + std::exp(-g))));
  return float_to_bf16_bits(bf16_bits_to_float(silu) * u);
}
struct Reference {
  std::vector<float> out;
  std::vector<uint16_t> act;
};
Reference reference(const std::vector<Fixture>& fs, Shape s, const Wave& w, bool split) {
  const size_t routes = w.ids.size();
  Reference ref{std::vector<float>(size_t(w.rows) * 7 * s.h, std::bit_cast<float>(sentinel)),
                std::vector<uint16_t>(routes * s.i, 0xa5a5)};
  for (size_t e = 0; e < fs.size(); ++e) {
    std::vector<int> active;
    for (size_t r = 0; r < routes; ++r)
      if (w.ids[r] == int(e)) active.push_back(r);
    std::vector<float> gate(routes * s.i);
    for (int p = 0; p < 3; ++p) {
      const auto m = matrix(s, p);
      std::vector<float> weights(m.cols);
      for (int n = 0; n < m.rows; ++n) {
        for (int k = 0; k < m.cols; ++k) weights[k] = weight(fs[e].native, m, n, k);
        for (int r : active) {
          const auto* x =
              p == 2 ? ref.act.data() + size_t(r) * s.i : w.input.data() + size_t(r / K) * s.h;
          float total = 0.f;
          if (split) {
            for (int base = 0; base < m.cols; base += 32) {
              float subtotal = 0.f;
              for (int k = base; k < base + 32; ++k)
                subtotal += weights[k] * bf16_bits_to_float(x[k]);
              total += subtotal;
            }
          } else {
            double acc = 0;
            for (int k = 0; k < m.cols; ++k) acc += double(weights[k]) * bf16_bits_to_float(x[k]);
            total = float(acc);
          }
          if (p == 0)
            gate[size_t(r) * s.i + n] = total;
          else if (p == 1)
            ref.act[size_t(r) * s.i + n] = activate(gate[size_t(r) * s.i + n], total);
          else
            ref.out[size_t(r + r / K) * s.h + n] = total;
        }
      }
    }
  }
  return ref;
}
size_t compare(const char* label, const std::vector<float>& a, const std::vector<float>& b, Shape s,
               const Wave& w) {
  size_t bad = 0, active = 0;
  double sq = 0, den = 0, maxerr = 0;
  for (size_t j = 0; j < a.size(); ++j) {
    const size_t slot = j / s.h, t = slot / 7, r = slot % 7;
    if (r == 6 || w.ids[t * K + r] < 0) {
      require(
          std::bit_cast<uint32_t>(a[j]) == sentinel && std::bit_cast<uint32_t>(b[j]) == sentinel,
          "masked/shared slot was written");
      continue;
    }
    require(std::isfinite(a[j]) && std::isfinite(b[j]) && std::bit_cast<uint32_t>(b[j]) != sentinel,
            "nonfinite or unwritten active route");
    ++active;
    bad += std::bit_cast<uint32_t>(a[j]) != std::bit_cast<uint32_t>(b[j]);
    const double d = double(b[j]) - a[j];
    sq += d * d;
    den += double(a[j]) * a[j];
    maxerr = std::max(maxerr, std::abs(d));
  }
  require(!active || den > 0, "all active reference outputs zero");
  std::printf("compare=%s T=%d active_values=%zu unequal_bits_values=%zu max_abs=%.9g nrmse=%.9g\n",
              label, w.rows, active, bad, maxerr, std::sqrt(sq / std::max(den, 1e-30)));
  return bad;
}

#ifndef DGPP_MX_PACKET_DIRECT_HOST_ONLY
struct Buffer {
  uint8_t *p = nullptr, *host = nullptr;
  Buffer(size_t n, bool mapped = false) {
    if (mapped) {
      DGPP_CUDA_OK(cudaHostAlloc(&host, n, cudaHostAllocMapped));
      DGPP_CUDA_OK(cudaHostGetDevicePointer(&p, host, 0));
    } else
      DGPP_CUDA_OK(cudaMalloc(&p, n));
  }
  ~Buffer() {
    if (host)
      cudaFreeHost(host);
    else
      cudaFree(p);
  }
  Buffer(const Buffer&) = delete;
  template <class T>
  T* as() const {
    return reinterpret_cast<T*>(p);
  }
  void set(const void* from, size_t n) {
    if (host)
      std::memcpy(host, from, n);
    else
      DGPP_CUDA_OK(cudaMemcpy(p, from, n, cudaMemcpyHostToDevice));
  }
};
template <class F>
double timed(F run, int iterations, cudaStream_t stream) {
  cudaEvent_t a, b;
  DGPP_CUDA_OK(cudaEventCreate(&a));
  DGPP_CUDA_OK(cudaEventCreate(&b));
  for (int j = 0; j < 3; ++j) run();
  DGPP_CUDA_OK(cudaEventRecord(a, stream));
  for (int j = 0; j < iterations; ++j) run();
  DGPP_CUDA_OK(cudaEventRecord(b, stream));
  DGPP_CUDA_OK(cudaEventSynchronize(b));
  float ms;
  DGPP_CUDA_OK(cudaEventElapsedTime(&ms, a, b));
  DGPP_CUDA_OK(cudaEventDestroy(a));
  DGPP_CUDA_OK(cudaEventDestroy(b));
  return ms / iterations;
}
size_t device_wave(const std::vector<Fixture>& fs, Shape s, const Wave& w, const Reference& gold,
                   bool real, int iterations, cudaStream_t stream, const std::string& profile) {
  constexpr int E = 384;
  const size_t m = s.matrix(), ws = moe_mx_packet_direct_workspace_bytes(w.rows, s.h, s.i);
  Buffer input(w.input.size() * 2), ids(w.ids.size() * 4), table(E * 6 * 8),
      out(gold.out.size() * 4), work(ws);
  input.set(w.input.data(), w.input.size() * 2);
  ids.set(w.ids.data(), w.ids.size() * 4);
  std::vector<std::unique_ptr<Buffer>> blobs, natives;
  std::vector<uint64_t> binding(E * 6);
  std::vector<const uint8_t*> native(E);
  for (size_t e = 0; e < fs.size(); ++e) {
    // Alternate mapped cold staging and device input in the small parity test.
    const size_t capacity = std::max(fs[e].blob.size(), fs[e].mixed.size());
    auto& blob =
        *blobs.emplace_back(std::make_unique<Buffer>(capacity, !real && ((e + w.rows) & 1)));
    blob.set(fs[e].blob.data(), fs[e].blob.size());
    binding[3 * e] = reinterpret_cast<uintptr_t>(blob.p);
    binding[3 * e + 1] = fs[e].blob.size();
    if (real) {
      auto& nr = *natives.emplace_back(std::make_unique<Buffer>(m / 64 * 99));
      nr.set(fs[e].native.data(), m / 64 * 99);
      native[e] = nr.p;
    }
  }
  table.set(binding.data(), binding.size() * 8);
  auto direct = [&](const cudaEvent_t* events = nullptr) {
    launch_moe_mx_packet_direct(input.as<uint16_t>(), ids.as<int>(), table.as<uint64_t>(),
                                out.as<float>(), w.rows, s.h, s.i, E, work.p, ws, stream, events);
  };
  auto poison = [&] {
    DGPP_CUDA_OK(cudaMemsetAsync(out.p, 0xa5, gold.out.size() * 4, stream));
    DGPP_CUDA_OK(cudaMemsetAsync(work.p, 0xa5, ws, stream));
  };
  auto read = [&] {
    std::vector<float> v(gold.out.size());
    DGPP_CUDA_OK(cudaMemcpyAsync(v.data(), out.p, v.size() * 4, cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    return v;
  };
  poison();
  direct();
  auto result = read();
  const auto oracle_bad = compare("FP64_native_oracle_to_direct", gold.out, result, s, w);
  if (!real) {
    std::vector<uint16_t> act(gold.act.size());
    DGPP_CUDA_OK(cudaMemcpy(act.data(), work.p, act.size() * 2, cudaMemcpyDeviceToHost));
    require(!oracle_bad && act == gold.act, "small exact activation or route-slot oracle mismatch");
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    direct();
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    // A replay with all routes masked must leave every destination byte alone.
    DGPP_CUDA_OK(cudaMemsetAsync(ids.p, 0xff, w.ids.size() * 4, stream));
    poison();
    DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    const auto masked = read();
    for (float v : masked)
      require(std::bit_cast<uint32_t>(v) == sentinel, "empty graph replay wrote an output");
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
    return 0;
  }
  std::fill(native.begin() + fs.size(), native.end(), native.front());
  Buffer raw_ids(w.ids.size() * 4), scores(w.ids.size() * 4), folded(size_t(w.rows) * s.h * 2);
  std::vector<float> prob(w.ids.size());
  for (size_t j = 0; j < prob.size(); ++j)
    prob[j] = w.ids[j] < 0 ? 0.f : float(1 + (j + j / K) % K) / 21.f;
  raw_ids.set(w.native_ids.data(), w.native_ids.size() * 4);
  scores.set(prob.data(), prob.size() * 4);
  Sm12xMoe moe(32, true);
  std::vector<int> active;
  for (int e = 0; e < int(fs.size()); ++e) active.push_back(e);
  moe.prepare(w.native_ids, native, w.rows, stream, active);
  auto b12x = [&] {
    moe.run(input.as<uint16_t>(), raw_ids.as<int>(), scores.as<float>(), out.as<float>(), w.rows,
            stream);
  };
  auto fold = [&] {
    launch_moe_slot_accum(folded.as<uint16_t>(), out.as<float>(), scores.as<float>(), w.rows, s.h,
                          K, stream);
  };
  auto read_fold = [&] {
    std::vector<uint16_t> values(size_t(w.rows) * s.h);
    DGPP_CUDA_OK(cudaMemcpyAsync(values.data(), folded.p, values.size() * 2, cudaMemcpyDeviceToHost,
                                 stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    for (auto value : values) require((value & 0x7f80) != 0x7f80, "nonfinite BF16 fold output");
    return values;
  };
  poison();
  b12x();
  fold();
  auto ref = read();
  const auto gold_fold = read_fold();
  const auto bad = compare("shipped_b12x_to_direct", ref, result, s, w);
  const auto native_ms = timed(b12x, iterations, stream);
  std::vector<std::unique_ptr<Buffer>> scratch;
  std::vector<const uint8_t*> prepared(E);
  std::vector<MxPacketDecode> decode;
  for (size_t e = 0; e < fs.size(); ++e) {
    const size_t useful = m / 64 * 99;
    auto& dst = *scratch.emplace_back(std::make_unique<Buffer>(useful));
    Bytes complement(useful);
    std::transform(fs[e].native.begin(), fs[e].native.begin() + useful, complement.begin(),
                   [](uint8_t v) { return uint8_t(~v); });
    dst.set(complement.data(), useful);
    decode.push_back({blobs[e]->p, fs[e].blob.size(), dst.p});
    prepared[e] = dst.p;
  }
  std::fill(prepared.begin() + fs.size(), prepared.end(), prepared.front());
  moe.prepare(w.native_ids, prepared, w.rows, stream, active);
  auto expand = [&] {
    launch_moe_mx_packet_decode(decode, s.h, s.i, stream);
    b12x();
  };
  poison();
  expand();
  fold();
  require(!compare("shipped_b12x_to_expansion", ref, read(), s, w) && read_fold() == gold_fold,
          "cold expansion changed stock outputs");
  Bytes decoded(m / 64 * 99);
  for (size_t e = 0; e < fs.size(); ++e) {
    DGPP_CUDA_OK(cudaMemcpy(decoded.data(), scratch[e]->p, decoded.size(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(decoded.data(), fs[e].native.data(), decoded.size()),
            "incomplete V2 expansion");
  }
  const auto expand_ms = timed(expand, iterations, stream);
  const auto direct_ms = timed([&] { direct(); }, iterations, stream);
  fold();
  const auto direct_fold = read_fold();
  size_t fold_bad = 0;
  for (size_t j = 0; j < gold_fold.size(); ++j) fold_bad += gold_fold[j] != direct_fold[j];
  std::printf("compare=shipped_b12x_to_direct_fold T=%d BF16_values=%zu unequal_bits_values=%zu\n",
              w.rows, gold_fold.size(), fold_bad);
  std::array<cudaEvent_t, 6> events;
  for (auto& e : events) DGPP_CUDA_OK(cudaEventCreate(&e));
  std::array<double, 5> phases{};
  for (int j = 0; j < iterations; ++j) {
    direct(events.data());
    DGPP_CUDA_OK(cudaEventSynchronize(events.back()));
    for (int k = 0; k < 5; ++k) {
      float ms;
      DGPP_CUDA_OK(cudaEventElapsedTime(&ms, events[k], events[k + 1]));
      phases[k] += ms;
    }
  }
  for (auto& e : events) DGPP_CUDA_OK(cudaEventDestroy(e));
  for (auto& v : phases) v /= iterations;
  const size_t routes = std::count_if(w.ids.begin(), w.ids.end(), [](int e) { return e >= 0; });
  std::printf(
      "T=%d active_routes=%zu iters=%d native_ms=%.6f expand_b12x_ms=%.6f direct_ms=%.6f "
      "group_ms=%.6f "
      "gate_up_dot_ms=%.6f gate_up_reduce_swiglu_ms=%.6f down_dot_ms=%.6f down_reduce_ms=%.6f "
      "partial_f32_per_projection=%zu total_partial_write_B=%zu total_partial_read_B=%zu "
      "workspace_B=%zu\n",
      w.rows, routes, iterations, native_ms, expand_ms, direct_ms, phases[0], phases[1], phases[2],
      phases[3], phases[4], routes * m / 32, routes * m / 32 * 12, routes * m / 32 * 12, ws);
  if (!profile.empty()) {
    if (profile == "native") moe.prepare(w.native_ids, native, w.rows, stream, active);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (profile == "v1fused")
      direct();
    else if (profile == "v1")
      expand();
    else
      b12x();
    fold();
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    size_t nodes = 0;
    DGPP_CUDA_OK(cudaGraphGetNodes(graph, nullptr, &nodes));
    for (int warm = 0; warm < 3; ++warm) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    std::printf("COUNTER_RANGE arm=%s T=%d nodes=%zu waves=1 includes=consumer_and_fold\n",
                profile.c_str(), w.rows, nodes);
    DGPP_CUDA_OK(cudaProfilerStart());
    DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    DGPP_CUDA_OK(cudaProfilerStop());
    require(read_fold() == (profile == "v1fused" ? direct_fold : gold_fold),
            "profiled fold changed");
    require(!compare("eager_to_profiled", profile == "v1fused" ? result : ref, read(), s, w),
            "profiled slots changed");
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
  }
  for (size_t e = 0; e < fs.size(); ++e) {
    blobs[e]->set(fs[e].mixed.data(), fs[e].mixed.size());
    binding[e * 3 + 1] = fs[e].mixed.size();
  }
  table.set(binding.data(), binding.size() * 8);
  poison();
  direct();
  const auto fallback = read();
  require(!compare("archived_to_mixed_fallback_direct", result, fallback, s, w),
          "fallback changed direct output bits");
  compare("shipped_b12x_to_mixed_fallback_direct", ref, fallback, s, w);
  return bad + fold_bad;
}
#endif

int test(int argc, char** argv) {
  bool host = false;
  int iterations = 10, first = 1, only_rows = 0;
  std::string profile;
  while (first < argc && std::string_view(argv[first]).starts_with("--")) {
    const std::string flag = argv[first++];
    if (flag == "--host") {
      host = true;
      continue;
    }
    require(first < argc, "missing option value");
    if (flag == "--iterations")
      iterations = std::stoi(argv[first++]);
    else if (flag == "--rows")
      only_rows = std::stoi(argv[first++]);
    else if (flag == "--profile")
      profile = argv[first++];
    else
      throw std::invalid_argument("unknown option " + flag);
  }
  require(
      iterations > 0 && (argc - first) % 2 == 0 && argc - first <= 12 &&
          (only_rows == 0 || only_rows == 1 || only_rows == 4) &&
          (profile.empty() || (!host && only_rows && first < argc &&
                               (profile == "native" || profile == "v1" || profile == "v1fused"))),
      "usage: moe_mx_packet_direct_test [--host] [--iterations N] [--rows 1|4 --profile "
      "native|v1|v1fused] [BLOB NATIVE ...]");
#ifdef DGPP_MX_PACKET_DIRECT_HOST_ONLY
  require(host, "controller helper requires --host");
#else
  StreamPool streams;
  if (!host) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 2;
    cudaDeviceProp prop{};
    DGPP_CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) return 2;
    streams.init();
    prepare_moe_mx_packet_direct();
    prepare_moe_mx_packet_decode();
  }
#endif
  size_t divergence = 0;
  auto run = [&](const std::vector<Fixture>& fs, Shape s, bool real) {
    for (int rows : {1, 4, 8}) {
      if (real && (rows == 8 || (only_rows && rows != only_rows))) continue;
      auto w = wave(s, rows, fs.size(), !real);
      if (rows == 8)
        for (size_t j = 0; j < w.ids.size(); ++j) w.ids[j] = (j % 5 == 0) ? -1 : 0;
      auto gold = reference(fs, s, w, false);
      if (host) {
        const auto split = reference(fs, s, w, true);
        auto diffs = compare("FP64_to_CPU_K32_order", gold.out, split.out, s, w);
        if (!real)
          require(!diffs && gold.act == split.act, "small oracle is not exact across K32 splits");
      }
#ifndef DGPP_MX_PACKET_DIRECT_HOST_ONLY
      else
        divergence += device_wave(fs, s, w, gold, real, iterations,
                                  streams.stream(StreamPool::Compute), profile);
#endif
    }
  };
  const Shape small{192, 64};
  std::vector<Fixture> synthetic_records;
  for (int mode = 0; mode < 3; ++mode) synthetic_records.push_back(synthetic(small, mode));
  run(synthetic_records, small, false);
  if (first < argc) {
    const Shape s{5120, 1152};
    std::vector<Fixture> records;
    for (int k = first; k < argc; k += 2) {
      Fixture f{read_file(argv[k]), read_file(argv[k + 1]), {}};
      const size_t useful = s.matrix() / 64 * 99, padded = (useful + 4095) & ~size_t(4095);
      require(f.native.size() == useful || f.native.size() == padded, "native record length");
      f.native.resize(padded);
      auto c = verify_blob(f, s);
      f.mixed = fallback_blob(f, s);
      std::printf("real_record=%zu blob_B=%zu rans=%llu raw=%llu literal=%llu\n", records.size(),
                  f.blob.size(), (unsigned long long)(c.packets - c.raw_weights),
                  (unsigned long long)c.raw_weights, (unsigned long long)c.literal_scales);
      records.push_back(std::move(f));
    }
    run(records, s, true);
  }
  if (divergence) {
    std::puts("native b12x route-slot bit parity FAILED; direct serving unqualified");
    return 3;
  }
  std::puts(host ? "controller arithmetic oracle passed" : "direct device comparison passed");
  return 0;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    return test(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
