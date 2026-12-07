#include "models/qwen/native_binding.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "kernels/latent_format.hpp"
#include "models/qwen/binding.hpp"

namespace dgpp {
namespace {

constexpr int kScaleGroup = 16;

const TensorInfo* expect(const QwenNativeLookup& lookup, const std::string& name, DType type,
                         std::vector<int64_t> shape) {
  const TensorInfo& source = lookup(name);
  if (source.name != name || source.dtype != type || source.shape != shape || !source.data)
    throw std::runtime_error("Qwen4 native tensor binding differs: " + name);
  return &source;
}

QwenNativeRows matrix(const TensorInfo& source, int64_t expert, int64_t row_begin,
                      int64_t rows, int64_t col_begin, int64_t cols) {
  const int64_t full_rows = source.shape.at(source.shape.size() - 2);
  const int64_t full_cols = source.shape.back();
  if (rows <= 0 || cols <= 0 || row_begin < 0 || col_begin < 0
      || rows > full_rows - row_begin || cols > full_cols - col_begin)
    throw std::invalid_argument("Qwen4 native slice outside tensor: " + source.name);
  const size_t width = dtype_size(source.dtype);
  const size_t base = ((static_cast<size_t>(expert) * full_rows + row_begin) * full_cols + col_begin) * width;
  const size_t stride = static_cast<size_t>(full_cols) * width;
  const size_t count = static_cast<size_t>(cols) * width;
  if (base + (rows - 1) * stride + count > source.nbytes())
    throw std::runtime_error("Qwen4 native slice exceeds payload: " + source.name);
  return {&source, base, count, stride, rows};
}

void expect_geometry(const QwenNativeLookup& lookup, const std::string& name,
                     const std::vector<int64_t>& values) {
  const TensorInfo* source = expect(lookup, name, DType::I64, {static_cast<int64_t>(values.size())});
  if (std::memcmp(source->data, values.data(), values.size() * sizeof(int64_t)) != 0)
    throw std::runtime_error("Qwen4 native PLE geometry differs: " + name);
}

}  // namespace

std::span<const uint8_t> QwenNativeRows::row(int64_t index) const {
  if (!tensor || index < 0 || index >= rows) throw std::out_of_range("Qwen4 native row");
  return {static_cast<const uint8_t*>(tensor->data) + byte_offset + index * stride_bytes, row_bytes};
}

float QwenNativeProjection::global_scale() const {
  if (!global) throw std::logic_error("Qwen4 BF16 projection has no scale");
  float value;
  std::memcpy(&value, static_cast<const uint8_t*>(global->data) + global_index * sizeof(float), sizeof(float));
  if (!std::isfinite(value) || value <= 0.0f)
    throw std::runtime_error("Qwen4 ScaleSweep global must be positive and finite");
  return value;
}

uint16_t QwenNativeProjection::bf16_at(int64_t row, int64_t col) const {
  const auto bytes = values.row(row);
  const size_t columns = global ? bytes.size() * 2 : bytes.size() / sizeof(uint16_t);
  if (col < 0 || static_cast<size_t>(col) >= columns) throw std::out_of_range("Qwen4 native column");
  if (!global) {
    uint16_t bits;
    std::memcpy(&bits, bytes.data() + col * sizeof(uint16_t), sizeof(uint16_t));
    return bits;
  }
  const uint8_t code = (bytes[col / 2] >> (4 * (col % 2))) & 15;
  const uint8_t scale = scales.row(row)[col / kScaleGroup];
  if (scale == 0 || scale >= 127) throw std::runtime_error("Qwen4 ScaleSweep block scale is outside its legal grid");
  const float effective = fp8_e4m3_bits_to_float(scale) * global_scale();
  return float_to_bf16_bits(fp4_e2m1_bits_to_float(code) * effective);
}

std::array<QwenNativeProjection, 3> qwen_bind_native_expert(
    const QwenTextConfig& cfg, int layer, int expert, int rank, int world,
    const QwenNativeLookup& lookup) {
  if (!cfg.qwen4_native_experts || layer < 0
      || (layer >= cfg.num_hidden_layers && layer != cfg.mtp_layer())
      || expert < 0 || expert >= cfg.num_experts)
    throw std::invalid_argument("Qwen4 native expert selection outside checkpoint");

  const int64_t I = cfg.moe_intermediate_size, H = cfg.hidden_size, E = cfg.num_experts;
  if (world <= 0 || rank < 0 || rank >= world || I % world != 0)
    throw std::invalid_argument("Qwen4 native expert rank/world geometry");
  const int64_t local = I / world, start = rank * local;
  if (*cfg.qwen4_native_experts == Qwen4NativeExperts::ScaleSweepV1
      && (local % kScaleGroup != 0 || H % kScaleGroup != 0))
    throw std::invalid_argument("Qwen4 ScaleSweep split must preserve whole scale blocks");
  const std::string prefix = qwen_layer_prefix(cfg, layer) + "mlp.experts.";
  std::array<QwenNativeProjection, 3> result;
  if (*cfg.qwen4_native_experts == Qwen4NativeExperts::FusedBf16 || layer == cfg.mtp_layer()) {
    const auto* gate_up = expect(lookup, prefix + "gate_up_proj", DType::BF16, {E, 2 * I, H});
    const auto* down = expect(lookup, prefix + "down_proj", DType::BF16, {E, H, I});
    result[0].values = matrix(*gate_up, expert, start, local, 0, H);
    result[1].values = matrix(*gate_up, expert, I + start, local, 0, H);
    result[2].values = matrix(*down, expert, 0, H, start, local);
  } else {
    auto bind = [&](const std::string& base, int64_t rows, int64_t cols, int64_t row_start,
                    int64_t row_count, int64_t col_start, int64_t col_count) {
      const auto* codes = expect(lookup, base + ".packed", DType::U8, {E, rows, cols / 2});
      const auto* scales = expect(lookup, base + ".scale", DType::F8_E4M3, {E, rows, cols / kScaleGroup});
      const auto* global = expect(lookup, base + ".global", DType::F32, {E});
      return QwenNativeProjection{
          matrix(*codes, expert, row_start, row_count, col_start / 2, col_count / 2),
          matrix(*scales, expert, row_start, row_count, col_start / kScaleGroup, col_count / kScaleGroup),
          global, expert};
    };
    result[0] = bind(prefix + "gate_up_proj.gate", I, H, start, local, 0, H);
    result[1] = bind(prefix + "gate_up_proj.up", I, H, start, local, 0, H);
    result[2] = bind(prefix + "down_proj.down", H, I, 0, H, start, local);
  }
  return result;
}

std::vector<QwenNativePleShard> qwen_bind_native_ple(
    const QwenTextConfig& cfg, int rank, int world, const QwenNativeLookup& lookup) {
  if (!cfg.qwen4_native_experts) throw std::invalid_argument("Qwen4 native PLE format required");
  const auto [first, end] = qwen_tp_ple_rows(cfg, rank, world);
  if (first == end) return {};
  const auto geometry = cfg.ngram_geometry();
  const std::string prefix = qwen_layer_prefix(cfg, cfg.ple_layer()) + "ple.ple_embedding.";
  expect_geometry(lookup, prefix + "layer_multipliers", geometry.multipliers);
  expect_geometry(lookup, prefix + "ngram_heads_offsets", geometry.head_offset);
  expect_geometry(lookup, prefix + "ngram_heads_vocab_sizes", geometry.head_vocab);

  const int64_t capacity = qwen_ngram_shard_capacity(cfg);
  std::vector<QwenNativePleShard> parts;
  int64_t bound = first;
  for (int shard = 0; shard < cfg.split_ngram_parts; ++shard) {
    const int64_t start = shard * capacity;
    const int64_t size = qwen_ngram_shard_rows(cfg, shard);
    const int64_t low = std::max(first, start), high = std::min(end, start + size);
    if (low >= high) continue;
    const auto* weights = expect(lookup, prefix + "ngram_embedding.shard_" + std::to_string(shard) + ".weight",
                                 DType::BF16, {size, geometry.head_dim});
    if (low != bound) throw std::runtime_error("Gap in Qwen4 native PLE rows");
    parts.push_back({shard, low, matrix(*weights, 0, low - start, high - low, 0, geometry.head_dim)});
    bound = high;
  }
  if (bound != end) throw std::runtime_error("Incomplete Qwen4 native PLE rows");
  return parts;
}

}  // namespace dgpp
