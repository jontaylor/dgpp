#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace dgpp {
// Mapped, system-coherent mailbox. Only the GPU publishes request=1; only
// the engine thread publishes completion=2 (or failure=3). Reset when idle.
struct alignas(64) ExpertDemand {
  static constexpr int max_packed_rows = 96;
  static constexpr int ids_per_row = 6;
  uint32_t request = 0;
  uint32_t serviced = 0;
  int32_t ids[max_packed_rows * ids_per_row]{};
  // A serial paged walk may publish misses from every layer to one word.
  // The layer-local request still carries the host's completion or abort.
  uint32_t* pending_layer = nullptr;
  uint32_t layer_plus_one = 0;
  uint32_t resident_done = 0;  // GPU releases the published bindings after its resident wave
};
// Opt-in graph-compatible diagnostic; timestamps use the GPU nanosecond clock.
void launch_expert_layer_stamp(uint64_t* stamp, cudaStream_t stream);
// Publish that the graph has finished using the route records through this layer.
void launch_expert_hit_progress(uint32_t* progress, uint32_t layers, cudaStream_t stream);
void launch_expert_route_packet(int32_t* routes, const uint64_t* table,
                               const int32_t* ids, ExpertDemand* demand,
                               int rows, cudaStream_t stream, bool resident_wave = false, bool direct = false);
// Publish 1..96 packed rows of six original router IDs. Each ID must index resident
// (one byte per routed expert). A miss wakes the host before the resident wave.
void launch_exl3_route_packet(const int32_t* ids, const uint8_t* resident, ExpertDemand* demand,
                              int rows, cudaStream_t stream);
void launch_expert_resident_gate(ExpertDemand* demand, cudaStream_t stream);
}  // namespace dgpp
