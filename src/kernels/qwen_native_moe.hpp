#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/gemm.hpp"

namespace dgpp {

struct MoeSegment;
struct MoeTile;

// Compact, row-major resident matrices. ScaleSweep stores one device float
// multiplier per expert and projection. It is not a ModelOpt divisor.
struct QwenNativeDeviceMatrix {
  const uint8_t* values = nullptr;
  const uint8_t* scales = nullptr;
  const float* multiplier = nullptr;
  int rows = 0;
  int columns = 0;
};

using QwenNativeDeviceExpert = std::array<QwenNativeDeviceMatrix, 3>;

void qwen_scalesweep_unpack_bf16(const QwenNativeDeviceMatrix& matrix,
                                uint16_t* unpacked, cudaStream_t stream);

// The selected expert seam for a single rank. Hidden rows already belong
// to this expert. It does not select, weight or combine expert routes.
void qwen_native_expert_enqueue(const QwenNativeDeviceExpert& expert, IGemm& gemm,
                                const uint16_t* hidden, int tokens, uint16_t* gate,
                                uint16_t* up, uint16_t* activated, uint16_t* output,
                                uint16_t* unpacked, size_t unpacked_elements,
                                void* gemm_workspace, size_t gemm_workspace_bytes,
                                cudaStream_t stream);

// The loader lays out each projection as one contiguous plane over experts.
// A first matrix plus its geometry addresses every expert on this rank.
void qwen_native_grouped(const QwenNativeDeviceExpert& planes, const uint16_t* hidden,
                         int inter, const int32_t* rows,
                         const MoeSegment* segments, const MoeTile* tiles, const int32_t* tile_count,
                         int tile_capacity, int routed_rows, uint16_t* gate, uint16_t* up,
                         uint16_t* activated, float* down, cudaStream_t stream);

void qwen_native_slots(const QwenNativeDeviceExpert& planes, const uint16_t* hidden,
                       int hidden_width, int inter, const int32_t* ids, const int64_t* positions,
                       int tokens, int top_k, uint16_t* activated, float* down,
                       cudaStream_t stream);

// The Qwen softmax router already emits ascending expert IDs.
void qwen_native_fold(float* output, const float* down, const int32_t* slot_rows,
                      const float* weights, int tokens, int hidden, int top_k, cudaStream_t stream);

inline constexpr int kQwenNativePrefillTileRows = 64;

}  // namespace dgpp
