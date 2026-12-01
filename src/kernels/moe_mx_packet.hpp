#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include <cuda_runtime_api.h>

namespace dgpp {

// One complete rank-local packet record and its native V2 execution slot.
// Both pointers must be 16-byte aligned, GPU-addressable and live through
// stream completion. source may be mapped host memory. source_bytes is the
// length of the encoded blob, excluding disk or arena padding. destination
// holds moe_fp4_packed_bytes(hidden, local_intermediate, 32, true) bytes.
struct MxPacketDecode {
  const uint8_t* source;
  size_t source_bytes;
  uint8_t* destination;
};

// Resolve the kernel before starting a persistent demand gate or graph capture.
void prepare_moe_mx_packet_decode();

// Enqueue disjoint outputs on stream. The host descriptor span is consumed
// before return. No device allocations, metadata transfers or synchronization.
// A malformed blob sets a caller-zeroed device error flag to 1 if supplied,
// otherwise it raises an asynchronous CUDA execution error. A flagged output
// must be discarded. Multiple records can share the same flag.
void launch_moe_mx_packet_decode(std::span<const MxPacketDecode> records,
                                 int hidden, int local_intermediate, cudaStream_t stream,
                                 uint32_t* device_error = nullptr);

inline void launch_moe_mx_packet_decode(const MxPacketDecode& record,
                                       int hidden, int local_intermediate, cudaStream_t stream,
                                       uint32_t* device_error = nullptr) {
  launch_moe_mx_packet_decode(std::span(&record, 1), hidden, local_intermediate, stream, device_error);
}

// Microbenchmark control for the same packet ABI and stream contract.
// Preloads renormalization bytes into warp registers for the next 2–3 rounds.
void launch_moe_mx_packet_register_refill_bench(std::span<const MxPacketDecode> records,
                                                int hidden, int local_intermediate, cudaStream_t stream,
                                                uint32_t* device_error = nullptr);

}  // namespace dgpp
