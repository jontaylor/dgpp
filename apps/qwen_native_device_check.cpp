// Bounded rank-local operand diagnostic, independent of service scheduling.
// Run only on reviewed, allocated GB10 hardware against the pinned sources.
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/qwen_native_moe.hpp"
#include "kernels/qwen_ple.hpp"
#include "models/qwen/loader.hpp"
#include "models/qwen/native_binding.hpp"

namespace {
using namespace dgpp;

template<class T>
class Device {
 public:
  explicit Device(size_t size = 0) : size_(size) {
    if (size_) DGPP_CUDA_OK(cudaMalloc(&data_, size_ * sizeof(T)));
  }
  ~Device() { if (data_) cudaFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  T* data() const { return data_; }
  void upload(const std::vector<T>& source) const {
    if (source.size() != size_) throw std::invalid_argument("upload size mismatch");
    DGPP_CUDA_OK(cudaMemcpy(data_, source.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> result(size_);
    DGPP_CUDA_OK(cudaMemcpy(result.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
  }
 private:
  size_t size_;
  T* data_ = nullptr;
};

class ProbeStream : public QwenLayerStream {
 public:
  ProbeStream(const QwenTextConfig& cfg, const std::string& path, int rank)
      : QwenLayerStream(cfg, path, rank, 2, QwenResidency::Streaming,
                        QwenHeadSharding::VocabSharded, false) {}
  const TensorInfo& lookup(std::string_view name) const { return *tensors_.at(std::string(name)); }
};

void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

void check_ple(const QwenTextConfig& cfg, const QwenNativeLookup& lookup, int rank) {
  const auto shards = qwen_bind_native_ple(cfg, rank, 2, lookup);
  const auto& part = shards.front();
  const int head_dim = cfg.ngram_geometry().head_dim;
  const size_t elements = static_cast<size_t>(head_dim) * 2;
  std::vector<uint16_t> table(elements), reversed(elements);
  for (int row = 0; row < 2; ++row) {
    const auto data = part.weights.row(row);
    std::memcpy(table.data() + row * head_dim, data.data(), data.size());
    std::memcpy(reversed.data() + (1 - row) * head_dim, data.data(), data.size());
  }
  std::vector<int32_t> ids(4, -1);
  const int32_t first = static_cast<int32_t>(part.table_row);
  ids[rank] = first + 1;
  ids[2 + rank] = first;
  Device<uint16_t> source(elements), staged(elements), result(elements);
  Device<int32_t> indices(ids.size());
  source.upload(table);
  staged.upload(reversed);
  indices.upload(ids);
  qwen_ple_gather_raw_bf16(source.data(), first, 2, indices.data(), 2, 2, rank, 1, head_dim,
                          result.data(), nullptr);
  check(result.download() == reversed, "resident raw BF16 PLE bytes differ");
  qwen_ple_gather_staged_raw_bf16(reinterpret_cast<uint8_t*>(staged.data()), 2, 1, head_dim,
                                 result.data(), nullptr);
  check(result.download() == reversed, "staged raw BF16 PLE bytes differ");
}

void check_expert(const QwenNativeDeviceExpert& actual,
                  const std::array<QwenNativeProjection, 3>& host) {
  const int H = actual[0].columns, I = actual[0].rows;
  const size_t elements = static_cast<size_t>(H) * I;
  const bool packed = actual[0].scales != nullptr;
  Device<uint16_t> unpacked(elements), ref_gate(elements), ref_up(elements), ref_down(elements);
  const std::array<Device<uint16_t>*, 3> references{&ref_gate, &ref_up, &ref_down};
  QwenNativeDeviceExpert reference;
  for (size_t part = 0; part < actual.size(); ++part) {
    const int rows = part == 2 ? H : I, cols = part == 2 ? I : H;
    check(actual[part].rows == rows && actual[part].columns == cols, "resident expert shape differs");
    std::vector<uint16_t> expected(elements);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c)
        expected[static_cast<size_t>(r) * cols + c] = host[part].bf16_at(r, c);
    if (packed) {
      qwen_scalesweep_unpack_bf16(actual[part], unpacked.data(), nullptr);
      check(unpacked.download() == expected, "ScaleSweep device unpack differs from host BF16 operands");
    } else {
      std::vector<uint16_t> copied(elements);
      DGPP_CUDA_OK(cudaMemcpy(copied.data(), actual[part].values, elements * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost));
      check(copied == expected, "resident fused BF16 expert operand differs");
    }
    references[part]->upload(expected);
    reference[part] = {reinterpret_cast<uint8_t*>(references[part]->data()), nullptr, nullptr, rows, cols};
  }

  constexpr int rows = 2;
  std::vector<uint16_t> activations(rows * H);
  for (size_t i = 0; i < activations.size(); ++i)
    activations[i] = float_to_bf16_bits((static_cast<int>(i % 31) - 15) / 64.0f);
  Device<uint16_t> hidden(activations.size()), gate(rows * I), up(rows * I), mid(rows * I), out(rows * H);
  hidden.upload(activations);
  CublasLtGemm gemm;
  const size_t work_bytes = std::max(gemm.query_workspace_bytes(rows, I, H, DType::BF16),
                                     gemm.query_workspace_bytes(rows, H, I, DType::BF16));
  Device<uint8_t> work(work_bytes);
  auto run = [&](const QwenNativeDeviceExpert& experts) {
    qwen_native_expert_enqueue(experts, gemm, hidden.data(), rows, gate.data(), up.data(), mid.data(),
                               out.data(), unpacked.data(), elements, work.data(), work_bytes, nullptr);
    return std::array{gate.download(), up.download(), mid.download(), out.download()};
  };
  const auto direct = run(reference);
  check(run(actual) == direct, "device selected-expert outputs differ from BF16 operand replay");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 || (std::string_view(argv[1]) != "bf16" && std::string_view(argv[1]) != "scalesweep")
      || (std::string_view(argv[3]) != "0" && std::string_view(argv[3]) != "1")) {
    std::cerr << "Usage: qwen_native_device_check bf16|scalesweep CHECKPOINT RANK(0|1)\n";
    return 2;
  }
  try {
    const bool packed = std::string_view(argv[1]) == "scalesweep";
    const int rank = argv[3][0] - '0';
    const auto config = std::filesystem::path(argv[2]) / "config.json";
    const auto cfg = QwenTextConfig::for_native_binding(
        config.string(), packed ? Qwen4NativeExperts::ScaleSweepV1 : Qwen4NativeExperts::FusedBf16);
    ProbeStream stream(cfg, argv[2], rank);
    const QwenNativeLookup lookup = [&](std::string_view key) -> const TensorInfo& { return stream.lookup(key); };
    constexpr int layer = 0, expert = 127;
    const auto source = qwen_bind_native_expert(cfg, layer, expert, rank, 2, lookup);
    const auto& resident = stream.load_layer(layer).moe.native_experts.at(expert);
    check_expert(resident, source);
    check_ple(cfg, lookup, rank);
    std::cout << argv[1] << " rank " << rank << " layer 0 expert 127 and raw PLE device parity passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
