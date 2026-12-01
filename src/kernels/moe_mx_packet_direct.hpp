#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace dgpp {

// Independent SM121 arithmetic control for verified MXB1 v1 weight packets. Supports
// BF16 [rows,H], 1..8 rows, top six, H and rank-local I multiples of 64.
// Mask a route with -1. bindings[3*expert + {0,1}] holds the GPU-readable
// blob address (device or mapped host) and its exact unpadded byte length.
// Slots are unweighted FP32 [rows,7,H]. Masked slots and slot 6 are untouched.
// This control uses K32 MMA partials and an ascending FP32 K reduction; a
// different b12x split-K order can change route-slot bits. Keep unqualified
// arithmetic and unsupported shapes on their existing serving path.
size_t moe_mx_packet_direct_workspace_bytes(int rows, int hidden, int local_intermediate);
void prepare_moe_mx_packet_direct();

// All pointers are device-accessible and live through completion on stream.
// Workspace must be 16-byte aligned and exclusive through the final reduction.
// Its first rows*6*local_intermediate BF16 words hold the routed activations.
// Each active route writes H*I/32 FP32 partials per projection and reads
// them once. Gate and up coexist until activation; down reuses their storage.
// No allocations, host reads of routing, native weight slots or CPU waits.
// Optional diagnostic events delimit grouping, FC1 dots, reduction/SwiGLU,
// FC2 dots and final reduction. Supply six precreated timing events.
void launch_moe_mx_packet_direct(const uint16_t* input, const int32_t* ids,
                                 const uint64_t* bindings, float* slots, int rows, int hidden,
                                 int local_intermediate, int experts, void* workspace,
                                 size_t workspace_bytes, cudaStream_t stream,
                                 const cudaEvent_t* six_events = nullptr);

}  // namespace dgpp
