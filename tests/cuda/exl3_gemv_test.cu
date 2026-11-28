// Parity tests for the EXL3 streaming decode GEMM (kernels/exl3_gemv.hpp,
// docs/deepseek_v41_flash_exl3_plan.md §5): the launcher against the host
// oracle (models/exl3_matrix.hpp exl3_oracle_row: the kernel's A rounding,
// exact products in double, the rotations in double) at the pack's shapes
// and bit widths, m = 1..64, split and unsplit; the row-count invariance
// bitwise; the f32 epilogue as the unrounded bf16; the shape contract.
//
// Budget: the kernel differs from the oracle by its fp32 accumulation
// order (up to 5,120 terms) and the fp32 rotation — the strict suite's 2
// bf16 ulps with a 1e-3 cancellation floor, zero mismatches.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "models/exl3_matrix.hpp"
#include "scale_gemm_test_helpers.hpp"

namespace {

using namespace scale_gemm_test;
using dgpp::Exl3HostMatrix;
using dgpp::Exl3Matrix;

struct Shape {
  int n, k, bits;
  const char* what;
};
const Shape kShapes[] = {
    {1280, 5120, 6, "wq_a"},          {512, 5120, 6, "wkv"},          {8192, 1280, 6, "wq_b slice"},
    {5120, 2048, 6, "wo_b slice"},    {1024, 4096, 6, "wo_a group"},   {4096, 1280, 6, "indexer wq_b"},
    {640, 5120, 4, "expert gate 640"}, {5120, 640, 4, "expert down 640"}, {512, 5120, 3, "expert gate 512 (3b)"},
    {5120, 512, 3, "expert down 512 (3b)"}, {128, 512, 8, "indexer wk"}, {256, 128, 3, "tiny"},
    {1024, 256, 4, "small"},
};

struct Device {
  uint8_t* tiles = nullptr;
  uint16_t* suh = nullptr;
  uint16_t* svh = nullptr;
  uint16_t* act = nullptr;
  uint16_t* out_bf16 = nullptr;
  float* out_f32 = nullptr;
  void* ws = nullptr;  // the parity test's shapes share one (owns_ws false): a layer's sites share theirs
  size_t ws_bytes = 0;
  bool owns_ws = true;
  ~Device() {
    cudaFree(tiles);
    cudaFree(suh);
    cudaFree(svh);
    cudaFree(act);
    cudaFree(out_bf16);
    cudaFree(out_f32);
    if (owns_ws) cudaFree(ws);
  }
};

template <typename T>
T* upload(const std::vector<T>& v) {
  T* d = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&d, v.size() * sizeof(T) + 16));
  DGPP_CUDA_OK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

Exl3Matrix view_of(const Exl3HostMatrix& h, const Device& d) {
  Exl3Matrix m = h.view();
  m.tiles = d.tiles;
  m.suh = d.suh;
  m.svh = d.svh;
  return m;
}

// Activations: rows of N(0, 1)-ish bf16 values scaled by `scale`, a few
// rows with large magnitudes (the fp16 range of the rotated row).
std::vector<uint16_t> make_act(Rng& rng, int m, int k, size_t stride, float scale) {
  std::vector<uint16_t> a(static_cast<size_t>(m) * stride, 0);
  for (int r = 0; r < m; ++r) {
    const float s = (r % 7 == 3) ? scale * 50.0f : scale;
    for (int c = 0; c < k; ++c)
      a[static_cast<size_t>(r) * stride + c] =
          dgpp::float_to_bf16_bits(static_cast<float>(rng.unit() + rng.unit() + rng.unit()) * s);
  }
  return a;
}

std::vector<double> oracle(const Exl3HostMatrix& h, const std::vector<double>& inner, const std::vector<uint16_t>& act,
                           size_t stride, int m) {
  std::vector<double> y;
  std::vector<double> all(static_cast<size_t>(m) * h.rows);
  for (int r = 0; r < m; ++r) {
    dgpp::exl3_oracle_row(h, inner, act.data() + static_cast<size_t>(r) * stride, y);
    std::copy(y.begin(), y.end(), all.begin() + static_cast<size_t>(r) * h.rows);
  }
  return all;
}

void test_parity() {
  Rng rng(0x5eed);
  // One workspace for every shape, zeroed once (the contract): a layer's
  // sites of different widths share theirs the same way, so a shape's
  // launch must leave the counters as it found them for the next shape.
  size_t shared_ws_bytes = 0;
  for (const Shape& s : kShapes) shared_ws_bytes = std::max(shared_ws_bytes, dgpp::exl3_gemm_ws_bytes(s.n, s.k, 16));
  void* shared_ws = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&shared_ws, shared_ws_bytes));
  DGPP_CUDA_OK(cudaMemset(shared_ws, 0, shared_ws_bytes));
  for (const Shape& s : kShapes) {
    Exl3HostMatrix h = dgpp::exl3_random_matrix(rng, s.n, s.k, s.bits, 0.03f, 1.0f);
    const std::vector<double> inner = dgpp::exl3_inner_weights(h);
    Device d;
    d.tiles = upload(h.tiles);
    d.suh = upload(h.suh);
    d.svh = upload(h.svh);
    d.ws = shared_ws;
    d.ws_bytes = shared_ws_bytes;
    d.owns_ws = false;
    const Exl3Matrix w = view_of(h, d);
    const int splits = dgpp::exl3_gemm_splits(s.n, s.k, d.ws, d.ws_bytes);
    const size_t stride = static_cast<size_t>(s.k) + 8;  // a padded stride (16-byte multiple)
    for (int m : {1, 3, 16, 17, 32, 33, 64, 65, 70, 100, 128, 129, 200, 260}) {  // 65-128: the 128-row tile; past 128: the groups
      const std::vector<uint16_t> act = make_act(rng, m, s.k, stride, 1.0f);
      const std::vector<double> ref = oracle(h, inner, act, stride, m);
      uint16_t* dact = upload(act);
      std::vector<uint16_t> got(static_cast<size_t>(m) * s.n);
      std::vector<float> got32(got.size());
      uint16_t* dout = upload(got);
      float* dout32 = upload(got32);
      for (int pass = 0; pass < 2; ++pass) {  // split (the full workspace) and unsplit (room for xh alone)
        const size_t wsb = pass == 0 ? d.ws_bytes : dgpp::exl3_gemm_ws_bytes(s.n, s.k, 1);
        dgpp::launch_exl3_gemm_bf16(dact, stride, w, dout, m, s.n, s.k, 0, nullptr, d.ws, wsb);
        dgpp::launch_exl3_gemm_f32(dact, stride, w, dout32, m, s.n, s.k, 0, nullptr, d.ws, wsb);
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        DGPP_CUDA_OK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
        DGPP_CUDA_OK(cudaMemcpy(got32.data(), dout32, got32.size() * 4, cudaMemcpyDeviceToHost));
        const CompareReport rep = compare_bf16_vs_oracle(got.data(), ref, 2.0, 1e-3);
        if (rep.mismatches != 0 || rep.nan_pattern_errors != 0)
          throw std::runtime_error(std::string("parity ") + s.what + " m=" + std::to_string(m) +
                                   (pass == 0 ? " split" : " unsplit") + ": " + std::to_string(rep.mismatches) +
                                   " mismatches, l2 " + std::to_string(rep.l2_rel));
        for (size_t i = 0; i < got.size(); ++i)
          if (dgpp::float_to_bf16_bits(got32[i]) != got[i])
            throw std::runtime_error(std::string("f32 epilogue ") + s.what + ": bf16(out_f32) != out_bf16 at " +
                                     std::to_string(i));
        if (pass == 0 && m == 1)
          std::printf("  %-24s n=%5d k=%5d bits=%d splits=%2d  l2_rel %.3e\n", s.what, s.n, s.k, s.bits, splits,
                      rep.l2_rel);
        // The same launch again is bitwise the first (the split form's
        // arrival counters left at zero; nothing in the chain is racy).
        std::vector<uint16_t> again(got.size());
        dgpp::launch_exl3_gemm_bf16(dact, stride, w, dout, m, s.n, s.k, 0, nullptr, d.ws, wsb);
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        DGPP_CUDA_OK(cudaMemcpy(again.data(), dout, again.size() * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(again.data(), got.data(), got.size() * 2) != 0)
          throw std::runtime_error(std::string("repeat ") + s.what + " m=" + std::to_string(m) +
                                   (pass == 0 ? " split" : " unsplit") + ": the second launch is not bitwise the first");
      }
      // Row-count invariance (the split form): every row of the m-row
      // launch bitwise the row alone.
      {
        std::vector<uint16_t> one(static_cast<size_t>(s.n));
        uint16_t* done = upload(one);
        dgpp::launch_exl3_gemm_bf16(dact, stride, w, dout, m, s.n, s.k, 0, nullptr, d.ws, d.ws_bytes);
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        DGPP_CUDA_OK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < m; r += (m > 8 ? 7 : 1)) {
          dgpp::launch_exl3_gemm_bf16(dact + static_cast<size_t>(r) * stride, stride, w, done, 1, s.n, s.k, 0, nullptr,
                                      d.ws, d.ws_bytes);
          DGPP_CUDA_OK(cudaDeviceSynchronize());
          DGPP_CUDA_OK(cudaMemcpy(one.data(), done, one.size() * 2, cudaMemcpyDeviceToHost));
          if (std::memcmp(one.data(), got.data() + static_cast<size_t>(r) * s.n, one.size() * 2) != 0)
            throw std::runtime_error(std::string("row invariance ") + s.what + " m=" + std::to_string(m) + " row " +
                                     std::to_string(r));
        }
        cudaFree(done);
      }
      cudaFree(dact);
      cudaFree(dout);
      cudaFree(dout32);
    }
  }
  cudaFree(shared_ws);
}

void test_contract() {
  Rng rng(9);
  Exl3HostMatrix h = dgpp::exl3_random_matrix(rng, 256, 256, 4, 0.03f, 1.0f);
  Device d;
  d.tiles = upload(h.tiles);
  d.suh = upload(h.suh);
  d.svh = upload(h.svh);
  std::vector<uint16_t> act(256 + 8, 0);
  uint16_t* dact = upload(act);
  const Exl3Matrix w = view_of(h, d);
  require(dgpp::exl3_gemm_shape_ok(w, dact, 264, 1, 256, 256), "the contract shape is accepted");
  require(!dgpp::exl3_gemm_shape_ok(w, dact, 264, 1, 128, 256), "n != rows is refused");
  require(!dgpp::exl3_gemm_shape_ok(w, dact, 263, 1, 256, 256), "an odd-16-byte stride is refused");
  Exl3Matrix bad = w;
  bad.bits = 5;
  require(!dgpp::exl3_gemm_shape_ok(bad, dact, 264, 1, 256, 256), "an uncompiled width is refused");
  void* ws = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&ws, dgpp::exl3_gemm_ws_bytes(256, 256, 16)));
  DGPP_CUDA_OK(cudaMemset(ws, 0, dgpp::exl3_gemm_ws_bytes(256, 256, 16)));
  bool threw = false;
  try {
    dgpp::launch_exl3_gemm_bf16(dact, 264, bad, nullptr, 1, 256, 256, 0, nullptr, ws, dgpp::exl3_gemm_ws_bytes(256, 256, 16));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "the launcher throws on the contract");
  threw = false;
  try {
    dgpp::launch_exl3_gemm_bf16(dact, 264, w, nullptr, 1, 256, 256, 0, nullptr, nullptr, 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "no workspace is refused");
  require(dgpp::exl3_gemm_splits(1280, 5120, d.tiles, 1 << 30) > 1, "a narrow matrix splits with a workspace");
  require(dgpp::exl3_gemm_splits(1280, 5120, d.tiles, dgpp::exl3_gemm_ws_bytes(1280, 5120, 1)) == 1,
          "a workspace without room for partials does not split");
  require(dgpp::exl3_gemm_splits(32768, 1280, d.tiles, 1 << 30) == 1, "a wide matrix does not split");
  cudaFree(ws);
  cudaFree(dact);
}

void test_compact_moe_tiles() {
  constexpr int width = 256;
  constexpr int rows = 239;
  constexpr int longest = 129;
  using namespace dgpp;
  Rng rng(0xc0de);
  const auto weights = exl3_random_matrix(rng, width, width, 4, 0.03f, 1.0f);
  Device d;
  d.tiles = upload(weights.tiles);
  d.suh = upload(weights.suh);
  d.svh = upload(weights.svh);
  d.act = upload(make_act(rng, rows, width, width, 1.0f));
  const auto view = MoeExpertView::of(view_of(weights, d));
  const std::vector<MoeSegment> segments{{11, 129, 2}, {0, 0, 0}, {0, 11, 1},
                                         {140, 17, 0}, {157, 33, 1}, {190, 49, 2}};
  const int n_segs = static_cast<int>(segments.size());
  const int capacity = moe_tile_list_capacity(n_segs, rows, kExl3GroupedRows);
  const size_t elements = size_t(rows) * width;
  auto* segs = upload(segments);
  auto* views = upload(std::vector<MoeExpertView>(9, view));
  auto* tiles = upload(std::vector<MoeTile>(capacity));
  auto* count = upload(std::vector<int32_t>(1));
  std::vector<int32_t> reverse(rows);
  for (int row = 0; row < rows; ++row) reverse[row] = rows - 1 - row;
  auto* input_rows = upload(reverse);
  auto* gate = upload(std::vector<uint16_t>(elements));
  auto* up = upload(std::vector<uint16_t>(elements));
  auto* down = upload(std::vector<uint16_t>(elements));
  auto* activated = upload(std::vector<uint16_t>(elements));
  auto* bf16 = upload(std::vector<uint16_t>(elements));
  auto* f32 = upload(std::vector<float>(elements));
  std::vector<uint16_t> gate_host[4], up_host[4], down_host[4], bf16_host[4];
  std::vector<float> f32_host[4];
  launch_moe_tile_list(segs, n_segs, kExl3GroupedRows, tiles, count, nullptr);
  for (int pass = 0; pass < 4; ++pass) {
    const Exl3GroupedTiles list = pass ? Exl3GroupedTiles{tiles, count, capacity} : Exl3GroupedTiles{};
    launch_exl3_moe_rotate_segments(d.act, width, segs, n_segs, longest, views, 0, width,
                                   gate, up, width, nullptr, input_rows, list);
    launch_exl3_moe_grouped_bf16(gate, width, segs, n_segs, longest, views, 0, 4,
                                 bf16, width, width, width, nullptr, list);
    constexpr float limit = 0.8f;
    if (pass == 2) {
      launch_exl3_moe_swiglu_rotate(bf16, d.act, width, segs, views, width, down, limit, nullptr, list);
    } else {
      const auto activation_tiles = pass == 3 ? list : Exl3GroupedTiles{};
      DGPP_CUDA_OK(cudaMemset(activated, 0xff, elements * sizeof(*activated)));
      launch_moe_swiglu_segments(bf16, d.act, activated, segs, n_segs, longest, width, limit, nullptr,
                                 activation_tiles.tiles, activation_tiles.count, activation_tiles.capacity,
                                 kExl3GroupedRows);
      launch_exl3_moe_rotate_segments(activated, width, segs, n_segs, longest, views, 2, width,
                                     down, nullptr, width, nullptr, nullptr, list);
    }
    launch_exl3_moe_grouped_f32(down, width, segs, n_segs, longest, views, 2, 4,
                                f32, width, width, width, nullptr, list);
    const auto copy = [elements](auto* source, auto& target) {
      target.resize(elements);
      DGPP_CUDA_OK(cudaMemcpy(target.data(), source, elements * sizeof(*source), cudaMemcpyDeviceToHost));
      // Poison the buffers so an uncovered tile in the next pass cannot pass parity.
      DGPP_CUDA_OK(cudaMemset(source, 0xff, elements * sizeof(*source)));
    };
    copy(gate, gate_host[pass]);
    copy(up, up_host[pass]);
    copy(down, down_host[pass]);
    copy(bf16, bf16_host[pass]);
    copy(f32, f32_host[pass]);
  }
  cudaFree(f32);
  cudaFree(bf16);
  cudaFree(activated);
  cudaFree(down);
  cudaFree(up);
  cudaFree(gate);
  cudaFree(input_rows);
  cudaFree(count);
  cudaFree(tiles);
  cudaFree(views);
  cudaFree(segs);
  require(gate_host[0] == gate_host[1], "compact gate rotation bits");
  require(up_host[0] == up_host[1], "compact up rotation bits");
  require(down_host[0] == down_host[1], "compact down rotation bits");
  require(bf16_host[0] == bf16_host[1], "compact grouped BF16 bits");
  require(std::memcmp(f32_host[0].data(), f32_host[1].data(), elements * sizeof(float)) == 0,
          "compact grouped FP32 bits");
  require(down_host[1] == down_host[2], "fused SwiGLU and down rotation bits");
  require(std::memcmp(f32_host[1].data(), f32_host[2].data(), elements * sizeof(float)) == 0,
          "fused SwiGLU grouped FP32 bits");
  require(down_host[1] == down_host[3], "compact SwiGLU and down rotation bits");
  require(std::memcmp(f32_host[1].data(), f32_host[3].data(), elements * sizeof(float)) == 0,
          "compact SwiGLU grouped FP32 bits");
}

void test_short_moe_waves() {
  using namespace dgpp;
  constexpr int rows = 28;
  const std::vector<MoeSegment> segments{{0, 1, 0}, {3, 7, 1}, {12, 16, 2}};
  auto* segs = upload(segments);
  Rng rng(0x81a);
  for (const auto& [n, k, bits, name] : kShapes) {
    if (n < 512 || k < 512 || (bits != 3 && bits != 4)) continue;
    const size_t out_stride = n + 8;
    const size_t elements = rows * out_stride;
    Device d;
    const auto weights = exl3_random_matrix(rng, n, k, bits, 0.03f, 1.0f);
    d.tiles = upload(weights.tiles);
    d.suh = upload(weights.suh);
    d.svh = upload(weights.svh);
    d.act = upload(make_act(rng, rows, k, k, 1.0f));
    auto* rotated = upload(std::vector<uint16_t>(rows * k));
    auto* views = upload(std::vector<MoeExpertView>(9, MoeExpertView::of(view_of(weights, d))));
    DGPP_CUDA_OK(cudaMalloc(&d.out_bf16, elements * sizeof(uint16_t)));
    DGPP_CUDA_OK(cudaMalloc(&d.out_f32, elements * sizeof(float)));
    launch_exl3_moe_rotate_segments(d.act, k, segs, segments.size(), 16, views, 2, k,
                                    rotated, nullptr, k, nullptr);
    std::vector<uint16_t> base_bf16(elements), short_bf16(elements);
    std::vector<float> base_f32(elements), short_f32(elements);
    const auto run = [&](int max_rows, auto& bf16, auto& f32) {
      DGPP_CUDA_OK(cudaMemset(d.out_bf16, 0xdc, elements * sizeof(uint16_t)));
      DGPP_CUDA_OK(cudaMemset(d.out_f32, 0xdc, elements * sizeof(float)));
      launch_exl3_moe_grouped_bf16(rotated, k, segs, segments.size(), max_rows, views, 2, bits,
                                   d.out_bf16, out_stride, n, k, nullptr);
      launch_exl3_moe_grouped_f32(rotated, k, segs, segments.size(), max_rows, views, 2, bits,
                                  d.out_f32, out_stride, n, k, nullptr);
      DGPP_CUDA_OK(cudaMemcpy(bf16.data(), d.out_bf16, elements * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      DGPP_CUDA_OK(cudaMemcpy(f32.data(), d.out_f32, elements * sizeof(float), cudaMemcpyDeviceToHost));
    };
    run(64, base_bf16, base_f32);
    run(16, short_bf16, short_f32);
    cudaFree(views);
    cudaFree(rotated);
    require(base_bf16 == short_bf16, "short grouped BF16 bits");
    require(std::memcmp(base_f32.data(), short_f32.data(), elements * sizeof(float)) == 0,
            "short grouped FP32 bits");
    require(base_bf16[0] != 0xdcdc, "short grouped parity fixture performed work");
    std::printf("  short grouped parity: %s\n", name);
  }
  cudaFree(segs);
}

void test_woa_prefill_row_tiles() {
  constexpr int n = 1024, k = 4096, m = 1665;
  constexpr size_t x_stride = k + 8, out_stride = 4 * n;
  Rng rng(0x21b);
  const auto h = dgpp::exl3_random_matrix(rng, n, k, 6, 0.03f, 1.0f);
  Device d;
  d.tiles = upload(h.tiles);
  d.suh = upload(h.suh);
  d.svh = upload(h.svh);
  d.act = upload(make_act(rng, m, k, x_stride, 1.0f));
  d.ws_bytes = dgpp::exl3_gemm_ws_bytes_for(n, k);
  DGPP_CUDA_OK(cudaMalloc(&d.ws, d.ws_bytes));
  DGPP_CUDA_OK(cudaMemset(d.ws, 0, d.ws_bytes));
  require(dgpp::exl3_gemm_splits(n, k, d.ws, d.ws_bytes) > 1, "wo_a workspace must retain the split order");
  require(d.ws_bytes >= size_t{768} * k * 2 + 1024, "wo_a workspace must fit the row tiles");
  std::vector<uint16_t> control(size_t(m) * out_stride), candidate(control.size());
  DGPP_CUDA_OK(cudaMalloc(&d.out_bf16, control.size() * sizeof(uint16_t)));
  const auto w = view_of(h, d);
  const auto run = [&](bool row_tiles) {
    const int step = row_tiles ? m : dgpp::kExl3GemvSplitRows;
    for (int row = 0; row < m; row += step)
      dgpp::launch_exl3_gemm_bf16(d.act + size_t(row) * x_stride, x_stride, w, d.out_bf16 + size_t(row) * out_stride,
                                 std::min(step, m - row), n, k, out_stride, nullptr, d.ws, d.ws_bytes);
  };
  const auto check = [&](bool row_tiles, auto& output) {
    DGPP_CUDA_OK(cudaMemset(d.out_bf16, 0xdc, output.size() * sizeof(uint16_t)));
    run(row_tiles);
    DGPP_CUDA_OK(cudaMemcpy(output.data(), d.out_bf16, output.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  };
  check(false, control);
  check(true, candidate);
  require(control == candidate, "wo_a row tiles change the split-K result or output stride");
  check(false, candidate);
  require(control == candidate, "wo_a row tiles damage reusable split counters");

  cudaEvent_t start, end;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&end));
  for (const bool row_tiles : {false, true, false}) {
    DGPP_CUDA_OK(cudaEventRecord(start));
    for (int repeat = 0; repeat < 12; ++repeat) run(row_tiles);
    DGPP_CUDA_OK(cudaEventRecord(end));
    DGPP_CUDA_OK(cudaEventSynchronize(end));
    float ms = 0;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, end));
    std::printf("  wo_a %s %.3f ms per %d rows\n", row_tiles ? "row tiles" : "split K", ms / 12, m);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(end);
}

void test_qkv_pair() {
  constexpr int k = 5120, q = 1280, kv = 512, capacity = 64;
  constexpr size_t stride = k + 8;
  Rng rng(0x8d2);
  const auto q_host = dgpp::exl3_random_matrix(rng, q, k, 6, 0.03f, 1.0f);
  const auto kv_host = dgpp::exl3_random_matrix(rng, kv, k, 6, 0.03f, 1.0f);
  Device q_dev, kv_dev;
  q_dev.act = upload(make_act(rng, capacity, k, stride, 1.0f));
  q_dev.ws_bytes = std::max(dgpp::exl3_gemm_ws_bytes_for(q, k), dgpp::exl3_gemm_ws_bytes_for(kv, k));
  DGPP_CUDA_OK(cudaMalloc(&q_dev.ws, q_dev.ws_bytes));
  DGPP_CUDA_OK(cudaMemset(q_dev.ws, 0, q_dev.ws_bytes));
  const auto setup = [](const Exl3HostMatrix& host, Device& dev) {
    dev.tiles = upload(host.tiles);
    dev.suh = upload(host.suh);
    dev.svh = upload(host.svh);
    DGPP_CUDA_OK(cudaMalloc(&dev.out_bf16, size_t(capacity) * host.rows * sizeof(uint16_t)));
    return view_of(host, dev);
  };
  const auto qa = setup(q_host, q_dev);
  const auto wkv = setup(kv_host, kv_dev);
  require(dgpp::exl3_gemm_splits(q, k, q_dev.ws, q_dev.ws_bytes) !=
          dgpp::exl3_gemm_splits(kv, k, q_dev.ws, q_dev.ws_bytes), "fixture covers different split counts");

  cudaEvent_t start, stop;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&stop));
  for (int rows : {1, 4, 17, 24, 33, 48, 64}) {
    const auto run = [&](bool pair) {
      if (pair) {
        require(dgpp::try_launch_exl3_gemm_bf16_pair(q_dev.act, stride, rows, qa, q_dev.out_bf16,
            wkv, kv_dev.out_bf16, nullptr, q_dev.ws, q_dev.ws_bytes), "pair must use grouped dispatch");
      } else {
        dgpp::launch_exl3_gemm_bf16(q_dev.act, stride, qa, q_dev.out_bf16, rows, q, k, 0, nullptr,
                                   q_dev.ws, q_dev.ws_bytes);
        dgpp::launch_exl3_gemm_bf16(q_dev.act, stride, wkv, kv_dev.out_bf16, rows, kv, k, 0, nullptr,
                                   q_dev.ws, q_dev.ws_bytes);
      }
    };
    const auto read = [&](const Device& dev, int n) {
      std::vector<uint16_t> output(size_t(rows) * n);
      DGPP_CUDA_OK(cudaMemcpy(output.data(), dev.out_bf16, output.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      return output;
    };
    run(false);
    const auto q_ref = read(q_dev, q), kv_ref = read(kv_dev, kv);
    for (bool pair : {false, true, false}) {
      DGPP_CUDA_OK(cudaEventRecord(start));
      for (int i = 0; i < 48; ++i) run(pair);
      DGPP_CUDA_OK(cudaEventRecord(stop));
      DGPP_CUDA_OK(cudaEventSynchronize(stop));
      require(read(q_dev, q) == q_ref && read(kv_dev, kv) == kv_ref, "qkv output bits or reused counters differ");
      float ms = 0;
      DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
      std::printf("  qkv %s %d rows %.2f us per pair\n", pair ? "grouped" : "ordinary", rows, ms * 1000 / 48);
    }
  }
  require(!dgpp::try_launch_exl3_gemm_bf16_pair(q_dev.act, stride, capacity + 1, qa, q_dev.out_bf16,
      wkv, kv_dev.out_bf16, nullptr, q_dev.ws, q_dev.ws_bytes), "pair must reject oversized batches");
  require(!dgpp::try_launch_exl3_gemm_bf16_pair(q_dev.act, stride, 4, qa, q_dev.out_bf16,
      wkv, kv_dev.out_bf16, nullptr, q_dev.ws, 1024), "pair must reject short workspace");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

// The serving source is mapped, pinned scratch. Compare both copy paths on
// a working set larger than GB10 L2 and verify every byte of each projection.
void test_promotion_copy() {
  constexpr size_t bytes = 2'949'120, experts = 8;
  constexpr size_t total = experts * 3 * bytes;
  uint8_t *host, *source, *destination;
  DGPP_CUDA_OK(cudaHostAlloc(&host, total, cudaHostAllocMapped));
  DGPP_CUDA_OK(cudaHostGetDevicePointer(&source, host, 0));
  DGPP_CUDA_OK(cudaMalloc(&destination, total));
  Rng rng(0x4e81);
  for (size_t i = 0; i < total; ++i)
    host[i] = static_cast<uint8_t>((rng.unit() + 1.0) * 128.0);
  std::vector<uint8_t> readback(total);
  cudaEvent_t start, stop;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&stop));
  for (const bool batch : {false, true, false}) {
    std::vector<float> samples;
    for (int round = 0; round < 31; ++round) {
      DGPP_CUDA_OK(cudaMemset(destination, 0, total));
      DGPP_CUDA_OK(cudaEventRecord(start));
      for (size_t e = 0; e < experts; ++e) {
        dgpp::Exl3CopyBatch copy{};
        copy.count = 3;
        for (size_t p = 0; p < 3; ++p) {
          const size_t off = (e * 3 + p) * bytes;
          copy.ranges[p] = {source + off, destination + off, bytes};
        }
        if (batch) dgpp::launch_exl3_copy(copy, nullptr);
        else for (int p = 0; p < copy.count; ++p) {
          const auto& range = copy.ranges[p];
          DGPP_CUDA_OK(cudaMemcpyAsync(range.destination, range.source, range.bytes, cudaMemcpyDeviceToDevice));
        }
      }
      DGPP_CUDA_OK(cudaEventRecord(stop));
      DGPP_CUDA_OK(cudaEventSynchronize(stop));
      float elapsed;
      DGPP_CUDA_OK(cudaEventElapsedTime(&elapsed, start, stop));
      if (round) samples.push_back(elapsed);
    }
    DGPP_CUDA_OK(cudaMemcpy(readback.data(), destination, total, cudaMemcpyDeviceToHost));
    if (std::memcmp(readback.data(), host, total) != 0)
      throw std::runtime_error("promotion projection payload mismatch");
    std::sort(samples.begin(), samples.end());
    std::printf("promotion copy %s: %.2f us/expert, %zu bytes bitwise\n",
                batch ? "GPU batch" : "three copies", samples[samples.size() / 2] * 1000 / experts, total);
  }
  DGPP_CUDA_OK(cudaEventDestroy(start));
  DGPP_CUDA_OK(cudaEventDestroy(stop));
  DGPP_CUDA_OK(cudaFree(destination));
  DGPP_CUDA_OK(cudaFreeHost(host));
}

void replay_down_rotation(const char* filename) {
  constexpr int H = 5120, I = 1152, K = 6, E = 384;
  using Rotation = dgpp::Exl3DownRotation;
  std::ifstream cells(filename);
  require(bool(cells), "open route replay fixture");
  int cell_count = 0;
  for (std::string name; cells >> name;) {
    int width = 0, bits = 0, cold_count = 0;
    require(bool(cells >> width >> bits >> cold_count), "read route cell header");
    require(width >= 1 && width <= 48 && (bits == 3 || bits == 4) &&
            cold_count >= 0 && cold_count <= E, "route cell dimensions");
    std::vector<int32_t> routes(width * K);
    for (auto& route : routes)
      require(bool(cells >> route) && route >= 0 && route < E, "invalid route");
    std::vector<uint8_t> included(E, 0xff), requested(E, 0);
    for (int i = 0; i < cold_count; ++i) {
      int e = 0;
      require(bool(cells >> e) && e >= 0 && e < E && included[e], "invalid cold expert");
      included[e] = 0;
    }
    for (const int e : routes) requested[e] = 1;
    Rng rng(0x31A7);
    std::vector<dgpp::MoeExpertView> views((E + 1) * 3);
    std::vector<std::unique_ptr<Device>> weights;
    for (int expert = 0; expert <= E; ++expert) {
      if (expert != E && !(included[expert] && requested[expert])) continue;
      for (int p = 0; p < 3; ++p) {
        const bool down = p == 2;
        const auto w = dgpp::exl3_random_matrix(rng, down ? H : I, down ? I : H,
                                               expert == E ? 6 : bits, .03f, 1.f);
        auto d = std::make_unique<Device>();
        if (!down) d->tiles = upload(w.tiles);
        d->suh = upload(w.suh);
        d->svh = upload(w.svh);
        views[expert*3+p] = dgpp::MoeExpertView::of(view_of(w, *d));
        weights.push_back(std::move(d));
      }
    }
    const int slots = width * (K + 1);
    auto* dviews = upload(views);
    auto* ids = upload(routes);
    auto* mask = upload(included);
    auto* order = upload(std::vector<int32_t>(slots));
    auto* runs = upload(std::vector<int32_t>(slots + dgpp::moe_run_groups_max(slots)));
    auto* input = upload(make_act(rng, width, H, H, 1.f));
    auto* xg = upload(std::vector<uint16_t>(slots * H));
    auto* xu = upload(std::vector<uint16_t>(slots * H));
    const std::vector<uint16_t> sentinel(slots * I, 0x7F7F);
    auto* act = upload(sentinel);
    auto* rotated = upload(sentinel);

    cudaStream_t stream;
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    dgpp::launch_moe_slot_order(ids, order, slots, K, E, stream, false, runs);
    dgpp::launch_exl3_filter_order(order, ids, mask, slots, K, E, true, stream);
    dgpp::launch_exl3_moe_rotate_slots(input, H, ids, order, dviews, slots, K, H, E * 3, I,
                                      0, xg, xu, H, stream);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    auto produce = [&](Rotation mode) {
      const bool fused = mode != Rotation::Separate;
      dgpp::launch_exl3_moe_slot_gate_up_swiglu(xg, xu, H, ids, order, runs, dviews, I, H,
          bits, 6, fused ? rotated : act, I, slots, K, 10.f, E * 3, I, stream, mode);
      if (!fused)
        dgpp::launch_exl3_moe_rotate_slots(act, I, ids, order, dviews, slots, K, I, E * 3, I,
                                          2, rotated, nullptr, I, stream);
    };
    std::vector<uint16_t> expected, got(sentinel.size());
    cudaEvent_t start, stop;
    DGPP_CUDA_OK(cudaEventCreate(&start));
    DGPP_CUDA_OK(cudaEventCreate(&stop));
    for (auto mode : {Rotation::Separate, Rotation::Fused, Rotation::FusedParallel, Rotation::Separate}) {
      DGPP_CUDA_OK(cudaMemsetAsync(rotated, 0x7f, sentinel.size() * sizeof(uint16_t), stream));
      produce(mode);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      DGPP_CUDA_OK(cudaMemcpy(got.data(), rotated, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      if (expected.empty()) {
        require(got != sentinel, "no active down input");
        expected = got;
      } else require(expected == got, "down input parity across epilogues");

      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      produce(mode);
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
      DGPP_CUDA_OK(cudaGraphDestroy(graph));
      for (int pass = 0; pass < 6; ++pass) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      std::vector<float> times;
      for (int repeat = 0; repeat < 3; ++repeat) {
        DGPP_CUDA_OK(cudaEventRecord(start, stream));
        for (int pass = 0; pass < 24; ++pass) DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
        DGPP_CUDA_OK(cudaEventRecord(stop, stream));
        DGPP_CUDA_OK(cudaEventSynchronize(stop));
        float ms = 0;
        DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms * 1000.f / 24);
      }
      std::sort(times.begin(), times.end());
      std::printf("down-ready replay %s width=%d bits=%d mode=%d us=%.3f"
                  "\n",
                  name.c_str(), width, bits, int(mode), times[1]);
      DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    }
    DGPP_CUDA_OK(cudaEventDestroy(start));
    DGPP_CUDA_OK(cudaEventDestroy(stop));
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
    for (void* p : {static_cast<void*>(dviews), static_cast<void*>(ids), static_cast<void*>(mask),
                    static_cast<void*>(order), static_cast<void*>(runs), static_cast<void*>(input),
                    static_cast<void*>(xg), static_cast<void*>(xu), static_cast<void*>(act),
                    static_cast<void*>(rotated)}) DGPP_CUDA_OK(cudaFree(p));
    ++cell_count;
  }
  require(cell_count == 12 && cells.eof(), "expected 12 complete route cells");
}

}  // namespace

int main() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    std::printf("SKIP: no CUDA device\n");
    return 2;
  }
  const auto enabled = [](const char* name) {
    const char* value = std::getenv(name);
    return value && std::string_view(value) == "1";
  };
  if (const char* replay = std::getenv("DGPP_TEST_EXL3_DOWN_ROUTE_REPLAY")) {
    try {
      replay_down_rotation(replay);
      return 0;
    } catch (const std::exception& e) {
      std::printf("[FAIL] down rotation replay: %s\n", e.what());
      return 1;
    }
  }
  if (enabled("DGPP_TEST_EXL3_QKV_PAIR")) {
    try {
      test_qkv_pair();
      std::puts("[ OK ] qkv pair parity");
      return 0;
    } catch (const std::exception& e) {
      std::printf("[FAIL] qkv pair parity: %s\n", e.what());
      return 1;
    }
  }
  if (enabled("DGPP_EXL3_TEST_PROMOTION_COPY")) {
    try {
      test_promotion_copy();
      std::puts("[ OK ] promotion copy parity");
      return 0;
    } catch (const std::exception& e) {
      std::printf("[FAIL] promotion copy parity: %s\n", e.what());
      return 1;
    }
  }
  const bool woa = enabled("DGPP_EXL3_PREFILL_WOA_ROW_TILES");
  const bool trim = enabled("DGPP_EXL3_PREFILL_TRIM_ROW_TILES");
  const char* short_tiles = std::getenv("DGPP_EXL3_PREFILL_SHORT_TILES");
  const bool short_wave = short_tiles && (std::string_view(short_tiles) == "1" || std::string_view(short_tiles) == "2");
  if (woa || trim || short_wave) {
    try {
      if (short_wave) test_short_moe_waves();
      if (woa) test_woa_prefill_row_tiles();
      if (trim) test_compact_moe_tiles();
      std::puts("[ OK ] prefill row-tile parity");
      return 0;
    } catch (const std::exception& e) {
      std::printf("[FAIL] prefill row-tile parity: %s\n", e.what());
      return 1;
    }
  }
  struct Case {
    const char* name;
    void (*fn)();
  };
  const Case cases[] = {{"contract", test_contract}, {"parity + row invariance", test_parity},
                        {"compact MoE tiles", test_compact_moe_tiles}, {"qkv pair parity", test_qkv_pair}};
  int failed = 0;
  for (const Case& c : cases) {
    try {
      c.fn();
      std::printf("[ OK ] %s\n", c.name);
    } catch (const std::exception& e) {
      std::printf("[FAIL] %s: %s\n", c.name, e.what());
      ++failed;
    }
  }
  return failed ? 1 : 0;
}
