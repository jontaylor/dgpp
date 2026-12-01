#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/moe_mxfp4_native.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/sm12x_moe.hpp"
#include "loaders/mx_direct_codec.hpp"
#include "loaders/mx_direct_format.hpp"

using namespace dgpp;
namespace {
using Bytes = std::vector<uint8_t>;
constexpr int H = 5120, I = 1152, experts = 2, rows = 165, stride = H + 8;
constexpr size_t matrix = size_t(H) * I, execution = 3 * matrix * 33 / 64;
constexpr size_t page = (execution + 4095) & ~size_t(4095);

template <class T>
struct Device {
  T* p;
  size_t count;
  explicit Device(size_t n) : count(n) { DGPP_CUDA_OK(cudaMalloc(&p, count * sizeof(T))); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(p); }
  void write(const std::vector<T>& v, cudaStream_t stream) {
    if (v.size() != count) throw std::logic_error("fixture upload size");
    DGPP_CUDA_OK(cudaMemcpyAsync(p, v.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
  }
  std::vector<T> read() const {
    std::vector<T> v(count);
    DGPP_CUDA_OK(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void fill(int byte, cudaStream_t stream) {
    DGPP_CUDA_OK(cudaMemsetAsync(p, byte, count * sizeof(T), stream));
  }
};

struct Fixture { Bytes native, blob, alternate_mxd1; };

mx_direct::Header header(const Fixture& f) {
  if (f.blob.size() < sizeof(mx_direct::Header)) throw std::runtime_error("truncated direct fixture");
  mx_direct::Header h;
  std::memcpy(&h, f.blob.data(), sizeof(h));
  return h;
}

Bytes read_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("cannot read ") + path);
  return Bytes(std::istreambuf_iterator<char>(f), {});
}

Fixture synthetic(unsigned seed, bool flat) {
  Fixture f{Bytes(page), {}, {}};
  std::mt19937 rng(seed);
  for (int down : {0, 1}) {
    const size_t size = down ? matrix / 2 : matrix;
    uint8_t* w = f.native.data() + (down ? matrix + matrix / 32 : 0);
    for (size_t b = 0; b < size; ++b) {
      const uint8_t byte = rng();
      w[b] = (b / 512) % 4 == 0 ? byte : uint8_t(byte & 0x99);
    }
    for (size_t b = 0; b < size / 32; ++b) {
      const uint8_t byte = rng();
      if (flat)
        w[size + b] = (7 + (byte & 3)) | ((7 + ((byte >> 4) & 3)) << 4);
      else
        w[size + b] = b % 4093 == 0 ? 0xc7 : uint8_t((byte & 0x33) | 0x88);
    }
    // A single outlier in the last word forces opposite ordinary projections.
    if (flat && down == int(seed % 2)) w[size + size / 32 - 1] = down ? 0xf7 : 0xa0;
  }
  if (flat) {
    mx_direct::encode_flat(f.native, H, I, f.blob);
    mx_direct::encode(f.native, H, I, f.alternate_mxd1);
  } else {
    mx_direct::encode(f.native, H, I, f.blob);
  }
  return f;
}

void verify_fixture(const Fixture& f) {
  if (f.native.size() != page) throw std::runtime_error("expected a complete V2 page");
  Bytes decoded(page);
  mx_direct::decode(f.blob, H, I, decoded);
  if (decoded != f.native) throw std::runtime_error("CPU direct decode differs from native fixture");
  const auto h = header(f);
  size_t native_offset = 0;
  for (const auto& m : h.matrix) {
    if (h.magic == mx_direct::kFlatMagic) {
      const size_t weights = size_t(m.rows) * m.cols / 2;
      const auto scales = f.native.begin() + native_offset + weights;
      const bool compact = std::all_of(scales, scales + weights / 32, [](uint8_t byte) {
        return (byte & 15) >= 7 && (byte & 15) <= 10 && (byte >> 4) >= 7 && (byte >> 4) <= 10;
      });
      if (m.reserved != unsigned(compact)) throw std::runtime_error("wrong MXF1 scale form");
      std::printf(" MXF1=%ux%u scales=%s", m.rows, m.cols, compact ? "compact" : "ordinary");
      native_offset += weights + weights / 32;
      continue;
    }
    const auto* dir = reinterpret_cast<const uint32_t*>(f.blob.data() + m.directory);
    const int slabs = (m.rows / 64) * (m.cols / 16);
    const int coded = std::count_if(dir, dir + slabs, [](auto v) { return !(v & mx_direct::kRaw); });
    if (!coded) throw std::runtime_error("fixture does not exercise compressed weight codes");
    std::printf(" projection=%ux%u coded_slabs=%d/%d literal_scale_units=%u", m.rows, m.cols,
                coded, slabs, m.literal_count);
  }
  std::printf(" blob_bytes=%zu\n", f.blob.size());
}

template <class T>
void compare_rows(const Device<T>& ref, const Device<T>& got, const std::vector<MoeSegment>& segments,
                  int width, int pitch, const char* name) {
  const auto a = ref.read(), b = got.read();
  std::array<bool, rows> live{};
  for (auto s : segments) std::fill_n(live.begin() + s.row0, s.rows, true);
  T ref_poison, test_poison;
  std::memset(&ref_poison, 0xa5, sizeof(T));
  std::memset(&test_poison, 0x5a, sizeof(T));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < pitch; ++c) {
      const size_t i = size_t(r) * pitch + c;
      const bool active = live[r] && c < width;
      bool equal = active ? std::memcmp(&a[i], &b[i], sizeof(T)) == 0
                          : std::memcmp(&a[i], &ref_poison, sizeof(T)) == 0 &&
                            std::memcmp(&b[i], &test_poison, sizeof(T)) == 0;
      if constexpr (std::is_same_v<T, float>)
        if (active && !std::isfinite(a[i])) equal = false;
      if (!equal) throw std::runtime_error(std::string(name) + " mismatch row=" +
          std::to_string(r) + " col=" + std::to_string(c) + (active ? " live" : " guard"));
    }
  }
}

struct Outputs {
  Device<uint8_t> codes{rows * I}, scales{rows * I / 32};
  Device<float> down{rows * stride};
  void poison(int byte, cudaStream_t stream) {
    codes.fill(byte, stream);
    scales.fill(byte, stream);
    down.fill(byte, stream);
  }
};

// Replay the actual two-GEMM hit graph after changing only the flat code
// planes. The stock reference, capture, bindings and both scale planes stay live.
void force_flat_reads(cudaGraph_t graph, cudaGraphExec_t exec, const std::array<Fixture, experts>& f,
                      const std::array<uint8_t*, experts>& blobs, uint8_t* blob_base,
                      uint8_t* mapped_host, const std::vector<MoeSegment>& segs, const Outputs& ref,
                      Outputs& got, cudaStream_t stream) {
  size_t count = 0;
  DGPP_CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
  if (count != 2) throw std::runtime_error("expected exactly two kernels in the forced MXF1 hit graph");
  std::array<cudaGraphNode_t, 2> nodes;
  DGPP_CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
  for (auto node : nodes) {
    cudaKernelNodeParams params{};
    const char* name = nullptr;
    DGPP_CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
    DGPP_CUDA_OK(cudaFuncGetName(&name, params.func));
    if (!name || !std::strstr(name, "mxfp8_gemm_kernel"))
      throw std::runtime_error("unexpected kernel in the forced MXF1 hit graph");
  }
  auto change_planes = [&](bool zero) {
    for (int e = 0; e < experts; ++e) {
      const auto m = header(f[e]).matrix[e];  // W13 in expert 0, W2 in expert 1
      const size_t size = size_t(m.rows) * m.cols / 2;
      auto* dst = blobs[e] + m.directory;
      const auto* src = f[e].blob.data() + m.directory;
      if (mapped_host) {
        auto* ptr = mapped_host + (dst - blob_base);
        if (zero) std::memset(ptr, 0, size);
        else std::memcpy(ptr, src, size);
      } else if (zero) {
        DGPP_CUDA_OK(cudaMemsetAsync(dst, 0, size, stream));
      } else {
        DGPP_CUDA_OK(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream));
      }
    }
  };
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  change_planes(true);
  DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  const auto codes = got.codes.read(), expected = ref.codes.read();
  const auto scales = got.scales.read(), expected_scales = ref.scales.read();
  const auto down = got.down.read(), expected_down = ref.down.read();
  for (const auto s : segs) {
    if (!s.rows) continue;
    bool nonzero_codes = false, nonzero_down = false;
    for (int r = s.row0; r < s.row0 + s.rows; ++r) {
      for (int col = 0; col < I; ++col) {
        const int at = r * I + col;
        nonzero_codes |= (expected[at] & 127) != 0;
        if (s.expert ? codes[at] != expected[at] : (codes[at] & 127) != 0)
          throw std::runtime_error("W13 flat code mutation did not reach SwiGLU");
      }
      for (int col = 0; col < I / 32; ++col) {
        const int at = r * (I / 32) + col;
        if (scales[at] != (s.expert ? expected_scales[at] : 0))
          throw std::runtime_error("W13 flat code mutation did not reach activation scales");
      }
      for (int col = 0; col < H; ++col) {
        const int at = r * stride + col;
        nonzero_down |= expected_down[at] != 0.f;
        if (down[at] != 0.f) throw std::runtime_error("flat code mutation did not reach FP32 down");
      }
    }
    if (!nonzero_codes || !nonzero_down) throw std::runtime_error("degenerate forced MXF1 reference");
  }
  change_planes(false);
  got.poison(0x5a, stream);
}

void check(const std::array<Fixture, experts>& f, bool mapped, Sm12xMoe* runtime) {
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Device<uint8_t> native(experts * page);
  size_t blob_bytes = 0;
  for (const auto& fixture : f) blob_bytes += fixture.blob.size() + fixture.alternate_mxd1.size();
  const bool flat = std::all_of(f.begin(), f.end(), [](const Fixture& fixture) {
    return header(fixture).magic == mx_direct::kFlatMagic;
  });
  const bool mixed_magic = !f[0].alternate_mxd1.empty() && !f[1].alternate_mxd1.empty();
  uint8_t *blob_base{}, *mapped_host{};
  if (mapped) {
    DGPP_CUDA_OK(cudaHostAlloc(&mapped_host, blob_bytes, cudaHostAllocMapped));
    DGPP_CUDA_OK(cudaHostGetDevicePointer(&blob_base, mapped_host, 0));
  } else {
    DGPP_CUDA_OK(cudaMalloc(&blob_base, blob_bytes));
  }
  std::vector<MoeExpertView> host_views(experts * 3);
  std::array<uint8_t*, experts> blobs{}, alternates{};
  // Only the separate fallback check writes a global prepared weight.
  {
    Device<uint8_t> expanded(page + 16);
    size_t offset = 0;
    for (int e = 0; e < experts; ++e) {
      auto* v2 = native.p + e * page;
      DGPP_CUDA_OK(cudaMemcpyAsync(v2, f[e].native.data(), page, cudaMemcpyHostToDevice, stream));
      auto upload = [&](const Bytes& bytes) {
        auto* dest = blob_base + offset;
        if (mapped) std::memcpy(mapped_host + offset, bytes.data(), bytes.size());
        else DGPP_CUDA_OK(cudaMemcpyAsync(dest, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
        offset += bytes.size();
        return dest;
      };
      blobs[e] = upload(f[e].blob);
      if (mixed_magic) alternates[e] = upload(f[e].alternate_mxd1);
      for (int m = 0; m < 3; ++m) {
        auto& view = host_views[e * 3 + m];
        view.payload = v2 + (m == 2 ? matrix + matrix / 32 : 0);
        view.fp4_scales = view.payload + (m == 2 ? matrix / 2 : matrix);
        view.fp4_packed_rows = m == 2 ? H : 2 * I;
        view.fp4_packed_row0 = m == 1 ? I : 0;
        view.fp4_mx_nibbles = true;
      }
      for (size_t size : {execution, page}) {
        expanded.fill(0xa5, stream);
        launch_moe_mxfp4_direct_materialize(blobs[e], f[e].blob.size(), expanded.p, size, H, I, stream);
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        const auto got = expanded.read();
        if (!std::equal(got.begin(), got.begin() + size, f[e].native.begin()) ||
            !std::all_of(got.begin() + size, got.end(), [](auto b) { return b == 0xa5; }))
          throw std::runtime_error("GPU V2 fallback or its write bound differs from the native record");
      }
    }
  }
  Device<MoeExpertView> views(host_views.size());
  views.write(host_views, stream);
  Device<uint64_t> table(2 * experts * 3);
  Device<MoeSegment> segments(3);
  Device<int32_t> map(rows), tile_count(1);
  Device<MoeTile> tiles(moe_tile_list_capacity(segments.count, rows, 64));
  std::vector<int32_t> gather(rows);
  for (int r = 0; r < rows; ++r) gather[r] = (13 * r + 7) % 79;
  map.write(gather, stream);
  Device<uint16_t> hidden(79 * H);
  std::mt19937 rng(3197);
  std::vector<uint16_t> values(hidden.count);
  for (auto& v : values) v = float_to_bf16_bits((int(rng() % 4097) - 2048) / 1024.f);
  hidden.write(values, stream);
  Device<uint8_t> a(hidden.count), as(hidden.count / 32);
  launch_mxfp8_quantize_rows(hidden.p, H, 79, H, a.p, as.p, stream);
  Outputs ref, got, ref_separate;
  constexpr int bf_stride = I + 8;
  Device<uint16_t> ref_gate(rows * bf_stride), ref_up(rows * bf_stride), gate(rows * bf_stride),
      up(rows * bf_stride), activation(rows * bf_stride);
  for (int max_rows : {137, 16}) {
    const std::vector<MoeSegment> segs{{3, max_rows, 1}, {145, 7, 0}, {155, 0, -1}};
    segments.write(segs, stream);
    auto quantize_separate = [&](const uint16_t* g, const uint16_t* u, Outputs& out) {
      launch_moe_swiglu_segments(g, u, activation.p, segments.p, segs.size(), max_rows, bf_stride, 10.f, stream);
      launch_moe_tile_list(segments.p, segs.size(), 64, tiles.p, tile_count.p, stream);
      launch_moe_mxfp8_quantize_tiles(activation.p, bf_stride, I, out.codes.p, out.scales.p,
                                      segments.p, tiles.p, tile_count.p, stream);
    };
    ref.poison(0xa5, stream);
    launch_moe_mxfp4_packed_gate_up(a.p, as.p, segments.p, segs.size(), max_rows, views.p,
        I, H, map.p, 10.f, ref.codes.p, ref.scales.p, stream);
    launch_moe_mxfp4_native_f32(ref.codes.p, ref.scales.p, segments.p, segs.size(), max_rows,
        views.p, 2, ref.down.p, stride, H, I, stream);
    for (int which = 0; which < 2; ++which) {
      auto& projection = which ? ref_up : ref_gate;
      projection.fill(0xa5, stream);
      launch_moe_mxfp4_native_bf16(a.p, as.p, segments.p, segs.size(), max_rows, views.p,
          which, projection.p, bf_stride, I, H, stream, map.p);
    }
    ref_separate.poison(0xa5, stream);
    quantize_separate(ref_gate.p, ref_up.p, ref_separate);
    launch_moe_mxfp4_native_f32(ref_separate.codes.p, ref_separate.scales.p, segments.p, segs.size(),
        max_rows, views.p, 2, ref_separate.down.p, stride, H, I, stream);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    // Test compressed only, native only and opposite projection tags on the same two experts.
    for (int mode = 0; mode < (mixed_magic ? 4 : 3); ++mode) {
      std::vector<uint64_t> bindings(table.count);
      for (int down : {0, 1}) for (int e = 0; e < experts; ++e) {
        const bool encoded = mode == 0 || mode == 3 || (mode == 2 && e == down);
        const bool alternate = mode == 3 && e == down;
        const auto& v = host_views[e * 3 + (down ? 2 : 0)];
        auto* triple = bindings.data() + (down * experts + e) * 3;
        triple[0] = reinterpret_cast<uint64_t>(encoded ? (alternate ? alternates[e] : blobs[e]) : v.payload);
        triple[1] = encoded ? (alternate ? f[e].alternate_mxd1 : f[e].blob).size() :
                              reinterpret_cast<uint64_t>(v.fp4_scales);
        triple[2] = encoded;
      }
      table.write(bindings, stream);
      const uint64_t* w13 = table.p;
      const uint64_t* w2 = table.p + experts * 3;
      if (runtime && mode == 0) {
        constexpr int routed = 384;
        std::array<expert::PacketSource, routed> sources{};
        for (int e = 0; e < experts; ++e) sources[e] = {blobs[e], f[e].blob.size()};
        const auto bound = runtime->upload_packet_bindings(sources, stream);
        if (bound.size() != routed * 6) throw std::runtime_error("wrong production W4A8 directory extent");
        w13 = bound.data(); w2 = bound.data() + routed * 3;
      }
      for (int which = 0; which < 2; ++which) {
        auto& separate = which ? up : gate;
        separate.fill(0x5a, stream);
        launch_moe_mxfp4_direct_bf16(a.p, as.p, segments.p, segs.size(), max_rows, w13,
            which, separate.p, bf_stride, I, H, stream, map.p);
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        compare_rows(which ? ref_up : ref_gate, separate, segs, I, bf_stride, which ? "up BF16" : "gate BF16");
      }
      got.poison(0x5a, stream);
      quantize_separate(gate.p, up.p, got);
      launch_moe_mxfp4_direct_down(got.codes.p, got.scales.p, segments.p, segs.size(), max_rows,
          w2, got.down.p, stride, H, I, stream);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      compare_rows(ref_separate.codes, got.codes, segs, I, I, "separate SwiGLU E4M3");
      compare_rows(ref_separate.scales, got.scales, segs, I / 32, I / 32, "separate SwiGLU E8M0");
      compare_rows(ref_separate.down, got.down, segs, H, stride, "separate chain down FP32");
      for (int capacity : {0, int(tiles.count)}) {
        if (capacity && max_rows <= 16) continue;
        got.poison(0x5a, stream);
        auto launch = [&] {
          launch_moe_mxfp4_direct_gate_up(a.p, as.p, segments.p, segs.size(), max_rows, w13,
              I, H, map.p, 10.f, got.codes.p, got.scales.p, stream);
          launch_moe_mxfp4_direct_down(got.codes.p, got.scales.p, segments.p, segs.size(), max_rows,
              w2, got.down.p, stride, H, I, stream, nullptr,
              tiles.p, tile_count.p, capacity);
        };
        // Capture the compact mixed path too, to exercise leases through replay.
        const bool force_flat = flat && mode == 0 && capacity == 0;
        if (force_flat || (mode == 2 && capacity)) {
          cudaGraph_t graph;
          cudaGraphExec_t exec;
          DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          launch();
          DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
          DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
          if (force_flat)
            force_flat_reads(graph, exec, f, blobs, blob_base, mapped_host, segs, ref, got, stream);
          DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
          DGPP_CUDA_OK(cudaStreamSynchronize(stream));
          DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
          DGPP_CUDA_OK(cudaGraphDestroy(graph));
        } else {
          launch();
          DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        }
        if (capacity && tile_count.read()[0] != 3) throw std::runtime_error("wrong compact tile count");
        compare_rows(ref.codes, got.codes, segs, I, I, "SwiGLU E4M3");
        compare_rows(ref.scales, got.scales, segs, I / 32, I / 32, "SwiGLU E8M0");
        compare_rows(ref.down, got.down, segs, H, stride, "down FP32");
        if (force_flat)
          std::printf("ACTUAL_FLAT_PATH_PASS backing=%s M=%d kernels=2 W13_and_W2_mutation=observed restored=exact\n",
                      mapped ? "mapped" : "device", max_rows <= 16 ? 16 : 128);
        if (force_flat && runtime)
          std::printf("PRODUCTION_W4A8_TABLE_PASS backing=%s M=%d tag=1 projections=2\n",
                      mapped ? "mapped" : "device", max_rows <= 16 ? 16 : 128);
      }

    }
  }
  if (mapped) DGPP_CUDA_OK(cudaFreeHost(mapped_host));
  else DGPP_CUDA_OK(cudaFree(blob_base));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
  std::printf("NUMERICAL_PARITY_PASS backing=%s magic=%08x/%08x grouped+compact M16/M128 "
              "gate/up_BF16 SwiGLU_E4M3/E8M0 down_FP32 V2_execution_and_page guards mixed_tags mixed_magic=%d\n",
              mapped ? "mapped" : "device", header(f[0]).magic, header(f[1]).magic, mixed_magic);
}
}  // namespace

int main(int argc, char** argv) try {
  const bool production = argc > 1 && std::strcmp(argv[1], "--prebound-runtime") == 0;
  const bool require_flat = production || (argc > 1 && std::strcmp(argv[1], "--require-flat") == 0);
  const int first = require_flat ? 2 : 1;
  if (argc != first && argc != first + 4)
    throw std::invalid_argument("usage: moe_mxfp4_prefill_direct_test [--require-flat|--prebound-runtime] [native0 blob0 native1 blob1]");
  int devices = 0;
  const cudaError_t status = cudaGetDeviceCount(&devices);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      (status == cudaSuccess && !devices)) return 2;
  DGPP_CUDA_OK(status);
  cudaDeviceProp prop{};
  DGPP_CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 12 || prop.minor != 1) return 2;
  setenv("DGPP_MOE_MX_NATIVE_TILE_ROWS", "128", 1);
  setenv("DGPP_MOE_MX_NATIVE_STAGES", "2", 1);
  setenv("DGPP_MOE_MX_NATIVE_TAIL_SKIP", "1", 1);
  prepare_moe_mxfp4_direct_materialize();
  std::unique_ptr<Sm12xMoe> runtime;
  if (production) {
    setenv("DGPP_MX_PACKET_FLAT_PREBOUND", "1", 1);
    runtime = std::make_unique<Sm12xMoe>(32, true, expert::PacketDirect::kB12x);
  }
  auto run = [&](bool flat) {
    std::array<Fixture, experts> fixtures;
    for (int e = 0; e < experts; ++e) {
      fixtures[e] = argc == first ? synthetic(53 + e, flat) :
          Fixture{read_file(argv[first + e * 2]), read_file(argv[first + e * 2 + 1]), {}};
      if (require_flat && header(fixtures[e]).magic != mx_direct::kFlatMagic)
        throw std::runtime_error("--require-flat requires MXF1 on every live expert");
      verify_fixture(fixtures[e]);
    }
    for (bool mapped : {false, true}) check(fixtures, mapped, runtime.get());
  };
  if (argc == first && !require_flat) run(false);
  run(true);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL %s\n", e.what());
  return 1;
}
