#include "kernels/qwen_native_moe.hpp"

#include <limits>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

__global__ void unpack_scalesweep(const uint8_t* values, const uint8_t* scales,
                                  const float* multiplier, uint16_t* out, int64_t elements) {
  dgpp_pdl_wait();
  const int64_t element = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= elements) return;
  const auto code = static_cast<uint8_t>((values[element / 2] >> (4 * (element % 2))) & 15);
  const float scale = fp8_e4m3_bits_to_float(scales[element / 16]);
  const float effective = __fmul_rn(scale, *multiplier);
  out[element] = float_to_bf16_bits(__fmul_rn(fp4_e2m1_bits_to_float(code), effective));
}

}  // namespace

void qwen_scalesweep_unpack_bf16(const QwenNativeDeviceMatrix& m, uint16_t* unpacked,
                                cudaStream_t stream) {
  if (!m.values || !m.scales || !m.multiplier || !unpacked || m.rows <= 0 || m.columns <= 0 || m.columns % 16)
    throw std::invalid_argument("Qwen ScaleSweep unpack has invalid resident matrix");
  constexpr int threads = 256;
  const int64_t elements = static_cast<int64_t>(m.rows) * m.columns;
  const int64_t blocks = (elements + threads - 1) / threads;
  if (blocks > std::numeric_limits<int>::max())
    throw std::invalid_argument("Qwen ScaleSweep unpack grid too large");
  unpack_scalesweep<<<static_cast<int>(blocks), threads, 0, stream>>>(m.values, m.scales, m.multiplier,
                                                                     unpacked, elements);
  DGPP_CUDA_OK(cudaGetLastError());
}

void qwen_native_expert_enqueue(const QwenNativeDeviceExpert& w, IGemm& gemm,
                                const uint16_t* hidden, int tokens, uint16_t* gate,
                                uint16_t* up, uint16_t* activated, uint16_t* output,
                                uint16_t* unpacked, size_t unpacked_elements,
                                void* workspace, size_t workspace_bytes, cudaStream_t stream) {
  if (tokens <= 0 || !hidden || !gate || !up || !activated || !output)
    throw std::invalid_argument("Qwen native expert has invalid input or scratch");
  const int inter = w[0].rows, hidden_width = w[0].columns;
  if (inter <= 0 || hidden_width <= 0 || w[1].rows != inter || w[1].columns != hidden_width
      || w[2].rows != hidden_width || w[2].columns != inter)
    throw std::invalid_argument("Qwen native expert has mismatched projection shapes");
  const bool packed = w[0].scales != nullptr;
  for (const auto& matrix : w) {
    if (!matrix.values || (matrix.scales != nullptr) != packed || (matrix.multiplier != nullptr) != packed)
      throw std::invalid_argument("Qwen native expert mixes resident formats");
  }
  if (packed && (!unpacked || unpacked_elements < static_cast<size_t>(inter) * hidden_width))
    throw std::invalid_argument("Qwen native expert has insufficient BF16 unpack scratch");

  auto project = [&](const QwenNativeDeviceMatrix& matrix, const uint16_t* input, uint16_t* result) {
    const void* operand = matrix.values;
    if (packed) {
      qwen_scalesweep_unpack_bf16(matrix, unpacked, stream);
      operand = unpacked;
    }
    gemm.matmul(input, operand, result, tokens, matrix.rows, matrix.columns, DType::BF16,
                GemmOut::BF16, static_cast<size_t>(matrix.columns), workspace, workspace_bytes, stream);
  };
  project(w[0], hidden, gate);
  project(w[1], hidden, up);
  launch_moe_swiglu_clamp(gate, up, activated, static_cast<int64_t>(tokens) * inter,
                         std::numeric_limits<float>::infinity(), stream);
  project(w[2], activated, output);
}

}  // namespace dgpp
