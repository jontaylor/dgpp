#pragma once

#include <array>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "loaders/safetensors.hpp"
#include "models/qwen/config.hpp"

namespace dgpp {

using QwenNativeLookup = std::function<const TensorInfo&(std::string_view)>;

// A rank-local matrix in an immutable mapped tensor. A down projection
// keeps its source stride while exposing only this rank's input columns.
// The checkpoint owner must outlive all returned views.
struct QwenNativeRows {
  const TensorInfo* tensor = nullptr;
  size_t byte_offset = 0;
  size_t row_bytes = 0;
  size_t stride_bytes = 0;
  int64_t rows = 0;

  std::span<const uint8_t> row(int64_t index) const;
};

struct QwenNativeProjection {
  QwenNativeRows values;
  QwenNativeRows scales;
  const TensorInfo* global = nullptr;
  int64_t global_index = 0;

  float global_scale() const;
  // A single BF16 operand as used by the ScaleSweep reference. The
  // packed code and its scale are multiplied; the global is a multiplier.
  uint16_t bf16_at(int64_t row, int64_t col) const;
};

// In gate, up, down order. Storage is either fused BF16 or the three
// native ScaleSweep projections. No allocation or requantization occurs.
std::array<QwenNativeProjection, 3> qwen_bind_native_expert(
    const QwenTextConfig& cfg, int layer, int expert, int rank, int world,
    const QwenNativeLookup& lookup);

struct QwenNativePleShard {
  int shard;
  int64_t table_row;
  QwenNativeRows weights;
};

std::vector<QwenNativePleShard> qwen_bind_native_ple(
    const QwenTextConfig& cfg, int rank, int world, const QwenNativeLookup& lookup);

}  // namespace dgpp
