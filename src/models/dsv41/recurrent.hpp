#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace dgpp {
struct Dsv41TextConfig;
struct Dsv41MoeResident;

// The encoder owns the long-context KV. Each additional visit to the
// consumer core owns its own positional ring after the stock draft rings.
struct Dsv41LoopVisit {
  int layer, ring;
  bool entry, adapted;
};
inline Dsv41LoopVisit dsv41_loop_visit(int step, int stock_rings, bool enabled, bool control) {
  if (control) return {step, step, false, step >= 24 && step < 40};
  if (!enabled || step < 36) return {step, step, false, false};
  const int layer = step - 12;
  return {layer, step < 48 ? stock_rings + layer - 24 : layer, step == 36, true};
}

struct LoopFactor {
  const float *a = nullptr, *b = nullptr;  // contiguous [input,rank], [rank,output]
  int input = 0, output = 0;
};
struct LoopLayerFactors {
  LoopFactor qa, qb, kv, ob, gate, up, down;
  std::vector<LoopFactor> oa;
};

struct LoopEntry {
  const float *a, *b, *gs, *gm;
};
struct LoopWorkspace {
  float* partial;
  float* norms;
};
size_t loop_partial_floats(int hidden, int max_input);
void loop_lora(const LoopFactor&, const uint16_t* input, int xs, uint16_t* output, int ys, int rows,
               float scale, LoopWorkspace work, cudaStream_t stream);
void loop_enter(const LoopEntry&, const uint16_t* anchor, uint16_t* state, int rows, int streams,
                int hidden, LoopWorkspace work, cudaStream_t stream);
void loop_contrast(uint16_t* state, const uint16_t* previous, int rows, int hidden, float omega,
                   cudaStream_t);
void loop_combine(const float* routed, const uint16_t* shared, uint16_t* output, size_t n,
                  cudaStream_t);

struct Dsv41LoopManifest {
  std::string sha256;
  bool control = false;
};
Dsv41LoopManifest dsv41_loop_identity(const std::string& dir);
class Dsv41Recurrent {
 public:
  Dsv41Recurrent(const Dsv41TextConfig&, int rank, int world, int max_rows);
  static size_t planned_bytes(const Dsv41TextConfig&, int world, int max_rows);
  const LoopLayerFactors& factors(int layer) const { return factors_.at(layer - 24); }
  void save_anchor(const uint16_t*, const float*, int rows, cudaStream_t);
  void enter(uint16_t*, float*, int rows, cudaStream_t);
  void contrast(uint16_t*, int rows, cudaStream_t);
  void shared(const Dsv41MoeResident&, const LoopLayerFactors&, const uint16_t*, int rows,
              bool decode, void* workspace, size_t bytes, cudaStream_t);
  float scale = 0;
  LoopWorkspace work{};
  uint16_t* shared_out = nullptr;
  float* routed = nullptr;

 private:
  struct Free {
    void operator()(void* p) const { cudaFree(p); }
  };
  std::vector<std::unique_ptr<void, Free>> buffers_;
  void* allocate(size_t bytes);
  std::array<LoopLayerFactors, 16> factors_;
  LoopEntry entry_{};
  int hidden_, streams_, inter_;
  float omega_, limit_;
  uint16_t *anchor_, *previous_, *gate_, *up_;
  float* pre_;
};
}  // namespace dgpp
