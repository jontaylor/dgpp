// The DSpark Markov bias (kernels/dsv41_dspark.hpp): the biased row is the base row plus the
// prev token's Markov dot — one fmaf chain in r order per vocab entry —
// and the kernel's coalesced form (rank a multiple of 8, aligned) and its
// per-thread form both match the host's chain bit for bit; a padding
// group (token -1) adds nothing; the block maxima are the rescore
// kernel's per-256-entry layout.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/test.hpp"
#include "kernels/dsv41_dspark.hpp"

namespace {

void require(bool c, const std::string& w) { if (!c) throw std::runtime_error(w); }

void check(int rank, int count, int vocab_begin, int vocab, int groups, int rows_out, dgpp::DsparkMarkovOrder order = dgpp::DsparkMarkovOrder::RowMajor,
           bool gate_groups = false) {
  std::mt19937 rng(static_cast<unsigned>(rank * 7 + count));
  std::normal_distribution<float> nd(0.f, 0.05f);
  std::vector<uint16_t> embed(static_cast<size_t>(vocab) * rank), head(static_cast<size_t>(vocab) * rank);
  for (auto& x : embed) x = dgpp::float_to_bf16_bits(nd(rng) * 10.f);
  for (auto& x : head) x = dgpp::float_to_bf16_bits(nd(rng));
  const int block_row = 1, block = 3;
  std::vector<float> base(static_cast<size_t>(groups) * block * count);
  for (auto& x : base) x = nd(rng) * 100.f;
  std::vector<int64_t> tok(static_cast<size_t>(groups));
  for (int g = 0; g < groups; ++g)
    tok[static_cast<size_t>(g)] = groups > 1 && g == groups - 1 ? -1 : static_cast<int64_t>(rng() % static_cast<unsigned>(vocab));
  uint16_t* de; uint16_t* dh; float* dbase; int64_t* dtok; float* dout; float* dmax;
  DGPP_CUDA_OK(cudaMalloc(&de, embed.size() * 2)); DGPP_CUDA_OK(cudaMemcpy(de, embed.data(), embed.size() * 2, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMalloc(&dh, head.size() * 2)); DGPP_CUDA_OK(cudaMemcpy(dh, head.data(), head.size() * 2, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMalloc(&dbase, base.size() * 4)); DGPP_CUDA_OK(cudaMemcpy(dbase, base.data(), base.size() * 4, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMalloc(&dtok, tok.size() * 8)); DGPP_CUDA_OK(cudaMemcpy(dtok, tok.data(), tok.size() * 8, cudaMemcpyHostToDevice));
  const size_t out_n = static_cast<size_t>(groups) * rows_out * count;
  DGPP_CUDA_OK(cudaMalloc(&dout, out_n * 4)); DGPP_CUDA_OK(cudaMemset(dout, 0x7F, out_n * 4));
  const int blocks = (count + 255) / 256;
  DGPP_CUDA_OK(cudaMalloc(&dmax, static_cast<size_t>(groups) * blocks * 4));
  uint16_t* packed = nullptr;
  if (order == dgpp::DsparkMarkovOrder::Packed || order == dgpp::DsparkMarkovOrder::PackedReverseOdd) {
    DGPP_CUDA_OK(cudaMalloc(&packed, dgpp::dsv41_markov_packed_bytes(count, rank)));
    dgpp::dsv41_pack_markov_head(dh + size_t(vocab_begin) * rank, packed, count, rank, nullptr);
  }
  dgpp::DsparkMarkovScoreGate gate;
  float* confidence = nullptr;
  if (gate_groups) {
    require(groups == 4, "confidence fixture needs four groups");
    std::vector<float> logits(groups * block, 99.f);
    logits[block_row] = 1.f;              // exceeds its bound
    logits[block + block_row] = -1.f;     // equals its bound, so rejection is safe
    logits[2 * block + block_row] = -9.f; // ungated grammar-equivalent group
    DGPP_CUDA_OK(cudaMalloc(&confidence, logits.size() * sizeof(float)));
    DGPP_CUDA_OK(cudaMemcpy(confidence, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    gate.confidence = confidence + block_row;
    gate.stride = block;
    gate.rejected_logit[0] = 0.f;
    gate.rejected_logit[1] = -1.f;
    gate.rejected_logit[2] = NAN;
    gate.rejected_logit[3] = NAN;  // the existing -1 padding path
  }
  dgpp::dsv41_dspark_markov_bias(dbase, static_cast<int64_t>(block) * count, block_row, de, packed ? packed : dh, rank, vocab_begin, count, dtok, 1,
                                 groups, dout, static_cast<int64_t>(rows_out) * count, rows_out, nullptr, dmax, order, {}, gate);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  std::vector<float> got(out_n), gmax(static_cast<size_t>(groups) * blocks);
  DGPP_CUDA_OK(cudaMemcpy(got.data(), dout, out_n * 4, cudaMemcpyDeviceToHost));
  DGPP_CUDA_OK(cudaMemcpy(gmax.data(), dmax, gmax.size() * 4, cudaMemcpyDeviceToHost));
  for (int g = 0; g < groups; ++g) {
    const int64_t t = gate_groups && g == 1 ? -1 : tok[static_cast<size_t>(g)];
    std::vector<float> bmax(static_cast<size_t>(blocks), -INFINITY);
    for (int v = 0; v < count; ++v) {
      float acc = 0.f;
      if (t >= 0)
        for (int r = 0; r < rank; ++r)
          acc = std::fmaf(dgpp::bf16_bits_to_float(embed[static_cast<size_t>(t) * rank + r]),
                          dgpp::bf16_bits_to_float(head[(static_cast<size_t>(vocab_begin) + v) * rank + r]), acc);
      const float want = base[(static_cast<size_t>(g) * block + block_row) * count + v] + acc;
      for (int j = 0; j < rows_out; ++j) {
        const float have = got[(static_cast<size_t>(g) * rows_out + j) * count + v];
        require(std::memcmp(&have, &want, 4) == 0, "bias differs at group " + std::to_string(g) + " entry " + std::to_string(v) +
                                                       " rank " + std::to_string(rank) + ": " + std::to_string(have) + " vs " + std::to_string(want));
      }
      bmax[static_cast<size_t>(v / 256)] = std::fmax(bmax[static_cast<size_t>(v / 256)], want);
    }
    for (int x = 0; x < blocks; ++x)
      require(gmax[static_cast<size_t>(g) * blocks + x] == bmax[static_cast<size_t>(x)], "block maximum differs at block " + std::to_string(x));
  }
  cudaFree(confidence);
  cudaFree(packed);
  cudaFree(de); cudaFree(dh); cudaFree(dbase); cudaFree(dtok); cudaFree(dout); cudaFree(dmax);
}

DGPP_TEST(markov_bias_rank_256_coalesced_is_the_host_chain) { check(256, 32320, 32320, 64640, 2, 3); }
DGPP_TEST(markov_bias_rank_64_short_slice) { check(64, 1000, 8, 2000, 3, 1); }
DGPP_TEST(markov_bias_rank_512_two_units_a_lane) { check(512, 700, 0, 700, 2, 2); }
DGPP_TEST(markov_bias_alternate_traversal_and_packing_preserve_logits_and_maxima) {
  for (auto order : {dgpp::DsparkMarkovOrder::ReverseOdd, dgpp::DsparkMarkovOrder::Packed,
                     dgpp::DsparkMarkovOrder::PackedReverseOdd}) {
    check(256, 997, 5, 1100, 2, 3, order);
    check(128, 513, 0, 521, 1, 1, order);
    check(72, 71, 7, 80, 3, 2, order);
  }
}
DGPP_TEST(markov_confidence_gate_preserves_active_logits_and_maxima) {
  check(256, 997, 16, 1100, 4, 1, dgpp::DsparkMarkovOrder::ReverseOdd, true);
  check(512, 513, 0, 600, 4, 1, dgpp::DsparkMarkovOrder::RowMajor, true);
}
DGPP_TEST(markov_bias_cache_preserves_hits_replacements_and_partial_tiles) {
  constexpr int count = 531, begin = 13, vocab = begin + count, rank = 128, tiles = (count + 255) / 256;
  std::vector<uint16_t> weights(vocab * rank);
  std::mt19937 rng(47);
  for (auto& v : weights) v = dgpp::float_to_bf16_bits(float(int(rng() % 257) - 128) / 91);
  std::vector<float> base(2 * count);
  for (auto& v : base) v = float(int(rng() % 129) - 64) / 39;
  uint16_t* w; float *b, *out, *max; int64_t* token;
  DGPP_CUDA_OK(cudaMalloc(&w, weights.size() * 2));
  DGPP_CUDA_OK(cudaMalloc(&b, base.size() * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&out, count * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&max, tiles * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&token, sizeof(int64_t)));
  DGPP_CUDA_OK(cudaMemcpy(w, weights.data(), weights.size() * 2, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(b, base.data(), base.size() * sizeof(float), cudaMemcpyHostToDevice));
  dgpp::DsparkMarkovCache cache{2};
  DGPP_CUDA_OK(cudaMalloc(&cache.biases, 2 * count * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&cache.keys, 2 * tiles * sizeof(int32_t)));
  DGPP_CUDA_OK(cudaMemset(cache.keys, 0xff, 2 * tiles * sizeof(int32_t)));
  int row = 0;
  for (const int64_t id : {3, 3, 5, 2, 3, 2, -1}) {
    DGPP_CUDA_OK(cudaMemcpy(token, &id, sizeof(id), cudaMemcpyHostToDevice));
    auto run = [&](dgpp::DsparkMarkovCache view) {
      dgpp::dsv41_dspark_markov_bias(b, 2 * count, row, w, w, rank, begin, count, token, 1, 1, out,
                                     count, 1, nullptr, max, dgpp::DsparkMarkovOrder::ReverseOdd, view);
      std::vector<float> result(count + tiles);
      DGPP_CUDA_OK(cudaMemcpy(result.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost));
      DGPP_CUDA_OK(cudaMemcpy(result.data() + count, max, tiles * sizeof(float), cudaMemcpyDeviceToHost));
      return result;
    };
    require(run(cache) == run({}), "cached and direct biased logits and tile maxima agree exactly");
    row ^= 1;
  }
  cudaFree(cache.keys); cudaFree(cache.biases); cudaFree(token);
  cudaFree(max); cudaFree(out); cudaFree(b); cudaFree(w);
}

DGPP_TEST(markov_bias_rank_252_per_thread_form) { check(252, 600, 100, 800, 2, 1); }

DGPP_TEST(verify_head_rescores_close_tokens_across_tiles) {
  constexpr int rows = 2, hidden = 264, count = 1031, begin = 64640;
  constexpr int tiles = dgpp::dsv41_verify_tiles(count);
  std::vector<float> approx(rows * count, -10.f);
  std::vector<uint16_t> h(rows * hidden, 0), w(count * hidden, 0);
  h[hidden - 1] = h[hidden] = dgpp::float_to_bf16_bits(1.f);
  // The approximate winner is in the first tile. Two other candidates tie
  // above it in BF16, including one in the short last tile.
  approx[7] = 10.f; approx[37] = approx[1028] = 9.f;
  w[7 * hidden + hidden - 1] = dgpp::float_to_bf16_bits(8.f);
  w[37 * hidden + hidden - 1] = w[1028 * hidden + hidden - 1] = dgpp::float_to_bf16_bits(11.f);
  approx[count + 1030] = 20.f;
  w[1030 * hidden] = dgpp::float_to_bf16_bits(21.f);
  auto upload = []<class T>(const std::vector<T>& values) {
    T* d = nullptr;
    DGPP_CUDA_OK(cudaMalloc(&d, values.size() * sizeof(T)));
    DGPP_CUDA_OK(cudaMemcpy(d, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
  };
  auto* scores = upload(approx);
  auto* x = upload(h);
  auto* head = upload(w);
  dgpp::sample::Candidate result[rows * tiles], *scratch = nullptr, *out = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&scratch, sizeof(result)));
  DGPP_CUDA_OK(cudaMalloc(&out, sizeof(result)));
  dgpp::dsv41_rescore_verify_tiles(scores, x, head, hidden, rows, count, begin, scratch, out, nullptr);
  DGPP_CUDA_OK(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
  require(result[0].id == begin + 37 && result[0].logit == 11.f, "BF16 reverses approximate ranking");
  require(result[1].id == begin + 1028 && result[1].logit == 11.f, "partial tile and rank offset");
  require(result[2].logit == -INFINITY && result[3].id == begin + 1030 && result[3].logit == 21.f,
          "independent row hidden and shortlist");
  cudaFree(out); cudaFree(scratch); cudaFree(head); cudaFree(x); cudaFree(scores);
}

DGPP_TEST(verify_tile_max_preserves_ties_offsets_and_partial_tiles) {
  constexpr int count = 2 * dgpp::kVerifyLogitTile + 3, begin = 64640;
  constexpr int rows = 4, tiles = dgpp::dsv41_verify_tiles(count);
  std::vector<float> logits(rows * count, -INFINITY);
  logits[17] = logits[731] = logits[count - 1] = 9.f;
  logits[count + 1402] = -2.f;
  logits[2 * count - 2] = -1.f;
  logits[3 * count] = NAN;
  float* device_logits = nullptr;
  dgpp::sample::Candidate *host = nullptr, *mapped = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&device_logits, logits.size() * sizeof(float)));
  DGPP_CUDA_OK(cudaMemcpy(device_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaHostAlloc(&host, rows * tiles * sizeof(*host), cudaHostAllocMapped));
  DGPP_CUDA_OK(cudaHostGetDevicePointer(&mapped, host, 0));
  dgpp::dsv41_verify_tile_max(device_logits, rows, count, begin, mapped, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  for (int r = 0; r < rows; ++r) {
    for (int t = 0; t < tiles; ++t) {
      const int start = t * dgpp::kVerifyLogitTile;
      int best = start;
      for (int i = start + 1; i < std::min(count, start + dgpp::kVerifyLogitTile); ++i)
        if (logits[r * count + i] > logits[r * count + best]) best = i;
      require(host[r * tiles + t].id == begin + best, "tile winner and lowest id");
      require(!std::memcmp(&host[r * tiles + t].logit, &logits[r * count + best], sizeof(float)), "exact tile score");
    }
  }
  cudaFree(device_logits);
  cudaFreeHost(host);
}

}  // namespace

int main() {
  int devices = 0;
  const cudaError_t err = cudaGetDeviceCount(&devices);
  if (err != cudaSuccess || devices < 1) return 2;  // ctest: skip, no GPU
  return dgpp::test::run_all();
}
