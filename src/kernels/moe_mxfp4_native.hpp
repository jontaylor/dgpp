#pragma once
#include "kernels/glm_moe_launch.hpp"
namespace dgpp {
// Small TP2 target waves over live b12x bindings, with nibble-packed MX scales.
// x and intermediate each contain FP8 rows followed by their block-32 scales.
void launch_moe_mxfp4_verify(const uint8_t* x, uint8_t* intermediate, float* slots,
                             const uint64_t* bindings, const int32_t* packet,
                             int rows, cudaStream_t stream);
void launch_moe_mxfp8_quantize_tiles(const uint16_t*, size_t, int, uint8_t*, uint8_t*,
                                     const MoeSegment*, const MoeTile*, const int32_t*,
                                     cudaStream_t);
void launch_moe_mxfp8_swiglu_tiles(const uint16_t* gate, const uint16_t* up, float limit, size_t stride, int k,
                                   uint8_t* codes, uint8_t* scales, const MoeSegment* segs,
                                   const MoeTile* tiles, const int32_t* count, cudaStream_t stream, int blocks = 96);
// Gate and up must share one prepared W13 with the up rows starting at n.
void launch_moe_mxfp4_packed_gate_up(const uint8_t* a, const uint8_t* as, const MoeSegment* segs,
                                     int count, int rows, const MoeExpertView* views, int n, int k,
                                     const int32_t* map, float limit, uint8_t* codes,
                                     uint8_t* scales, cudaStream_t stream);
// Quantized E4M3/E8M0 activations and raw MXFP4 expert views. Supports canonical,
// prepared K16/N64, and exact chunk-direct views. Output strides are elements.
void launch_moe_mxfp4_native_bf16(const uint8_t*, const uint8_t*, const MoeSegment*, int, int,
                                  const MoeExpertView*, int, uint16_t*, size_t, int, int,
                                  cudaStream_t, const int32_t* = nullptr);
// Optional writable tile-list scratch serves skewed 128-row down waves.
// A positive capacity must bound the live tiles and fit the supplied buffer.
void launch_moe_mxfp4_native_f32(const uint8_t*, const uint8_t*, const MoeSegment*, int, int,
                                 const MoeExpertView*, int, float*, size_t, int, int, cudaStream_t,
                                 const int32_t* = nullptr, MoeTile* tiles = nullptr,
                                 int32_t* tile_count = nullptr, int capacity = 0);

// TP2 target prefill (H=5120, local I=1152), native two-stage W4A8 schedule.
// Each table is the selected projection's [expert][3] slice. A live entry is
// {validated MX direct blob, exact blob bytes, 1} or {V2 codes, nibble scales, 0}.
// Sources may be device or CUDA-mapped host memory, leased through stream completion.
// These launches allocate no scratch. Inputs and outputs use the stock grouped layout.
void launch_moe_mxfp4_direct_gate_up(const uint8_t* a, const uint8_t* as, const MoeSegment* segs,
                                     int count, int rows, const uint64_t* w13, int n, int k,
                                     const int32_t* map, float limit, uint8_t* codes,
                                     uint8_t* scales, cudaStream_t stream);
// Separate native BF16 gate/up projections for prefill configurations that
// perform activation outside the GEMM. which is 0 for gate and 1 for up.
void launch_moe_mxfp4_direct_bf16(const uint8_t* a, const uint8_t* as, const MoeSegment* segs,
                                  int count, int rows, const uint64_t* w13, int which,
                                  uint16_t* out, size_t stride, int n, int k, cudaStream_t stream,
                                  const int32_t* map = nullptr);
void launch_moe_mxfp4_direct_down(const uint8_t* a, const uint8_t* as, const MoeSegment* segs,
                                  int count, int rows, const uint64_t* w2, float* out,
                                  size_t stride, int n, int k, cudaStream_t stream,
                                  const int32_t* map = nullptr, MoeTile* tiles = nullptr,
                                  int32_t* tile_count = nullptr, int capacity = 0);

// Separate fallback for consumers of the prepared V2 layout. Destination is
// disjoint and holds either the execution bytes or the full zero-tailed V2 record.
void prepare_moe_mxfp4_direct_materialize();
void launch_moe_mxfp4_direct_materialize(const uint8_t* blob, size_t bytes, uint8_t* native,
                                         size_t native_bytes, int hidden, int inter,
                                         cudaStream_t stream);
}  // namespace dgpp
