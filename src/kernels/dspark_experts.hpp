#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace dgpp {
struct MoeExpertView;

// Canonical MXFP4 draft experts at TP2: five BF16 hidden rows of width 5120,
// top-three routes, local intermediate width 1152. Scratch holds 15 ints.
// Both projections scatter directly into the caller's [5, 4, width] slots.
void launch_dspark_mx_experts(const uint16_t* hidden, const int32_t* ids,
                              const MoeExpertView* views, int32_t* groups,
                              uint16_t* act, float* down, float limit, cudaStream_t stream);
}  // namespace dgpp
