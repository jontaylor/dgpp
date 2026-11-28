#pragma once
// Engine-thread cache ownership. File workers never call the storage backend.
// Both native cache bindings and reconstructed slots use existing full-expert
// kernels. Lease retirement protects payload readers through backend ordering.
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

#include "loaders/expert_read_queue.hpp"
#include "loaders/expert_pressure.hpp"

namespace dgpp::expert {
// Diagnostic A/B escape hatch; enabled by default.
bool early_demand_enabled();
// Opt-in: 1 keeps a polling reader; 2 prefers bounded ARM WFET waits.
bool ready_worker_enabled();
bool group_reads_enabled();
struct CacheConfig {
  bool operator==(const CacheConfig&) const = default;
  PlannerConfig planner;
  ReadQueueConfig reads;
  size_t execution_slots = 1;
  // Internal execution layout, selected before memory preflight. The second
  // half of each execution slot is charged conversion space for miss waves.
  bool packed_fp4 = false;
  bool mapped_native_decode = false;
};
struct PagingOptions {
  bool operator==(const PagingOptions&) const = default;
  std::string image_directory;
  CacheConfig cache;
  uint64_t chunk_intermediate = 64;
  uint64_t adapt_every_routes = 1024;
  IoMode io_mode = IoMode::kDirect;
  bool native_mx_image = false;
};
struct CacheMemory {
  uint64_t budget_bytes = 0, cache_slot_bytes = 0, cache_slots = 0;
  uint64_t execution_slot_bytes = 0, execution_slots = 0;
  uint64_t staging_bytes = 0, unallocated_bytes = 0;
  uint64_t chunk_scratch_bytes = 0;  // one raw MX chunk for partial-residency migrations
  bool native_mx_image = false;
  bool mx_packed_scales() const { return native_mx_image || chunk_scratch_bytes != 0; }
  uint64_t allocated_bytes() const;
  bool operator==(const CacheMemory&) const = default;
};
// Shared preflight formula, before allocating device or staging slabs.
CacheMemory expert_cache_memory(const StoreIdentity&, const CacheConfig&);

struct CachedExpert {
  uint32_t layer = 0, expert = 0;
  bool draft = false;
  std::vector<size_t> records;  // ordered intermediate chunks, complete TP slice
};

// The backend must allocate exactly the reported slabs at startup, must not
// allocate payload/staging scratch during calls, and must fence all submitted
// reads/copies/kernels in finish(). The caller owns its execution stream.
class ExpertCacheStorage {
 public:
  struct Assembly {
    size_t execution_slot;
    const StoreRecord* record;
    std::optional<size_t> cache_slot;
    std::span<const uint8_t> host_bytes;
  };
  virtual ~ExpertCacheStorage() = default;
  virtual const CacheMemory& memory() const = 0;
  virtual void retain(size_t slot, std::span<const uint8_t> bytes) = 0;
  // Every successful reconstruction assembles all chunks before publication.
  // Backends may leave scratch untouched when their consumers read only the
  // fully overwritten tensor ranges, rather than allocation padding.
  virtual void begin_execution(size_t slot) = 0;
  virtual uint64_t execution_zero_bytes_per_begin() const { return memory().execution_slot_bytes; }
  virtual void assemble(size_t execution_slot, const StoreRecord& record,
      std::optional<size_t> cache_slot, std::span<const uint8_t> host_bytes) = 0;
  // Only already-ready records are batched. Source owners retain their leases
  // until staging_complete() observes the final reader of every source.
  virtual void assemble_many(std::span<const Assembly> ready) {
    for (const auto& a : ready) assemble(a.execution_slot, *a.record, a.cache_slot, a.host_bytes);
  }
  virtual bool supports_projection_reads() const { return false; }
  // Assemble and pack one projection for this expert, ordering the execution
  // stream behind its copies. The other projection can be read concurrently.
  virtual const uint8_t* prepare_projection(size_t, std::span<const Assembly>, ExpertProjection) {
    throw std::logic_error("projection reads unsupported");
  }
  virtual const uint8_t* execution_data(size_t slot) const = 0;
  virtual const uint8_t* packed_execution_data(size_t) {
    throw std::logic_error("packed NVFP4 execution unsupported");
  }
  // Optional native-layout reuse within the SAME cache slab. These operations
  // use a caller-owned execution slot as bounded packing/unpacking scratch.
  // Returning null disables native reuse for reference backends.
  virtual const uint8_t* cache_data(size_t) const { return nullptr; }
  // Metadata only. A layer-ordered graph can publish this address before
  // retention finishes when its next payload read is in the following pass.
  virtual const uint8_t* cache_binding(size_t slot) const { return cache_data(slot); }
  virtual void join_cache_transfers() { finish(); }
  virtual void move_cache_slot(size_t, size_t) { throw std::logic_error("native cache unsupported"); }
  virtual void native_to_execution(size_t, size_t) { throw std::logic_error("native cache unsupported"); }
  virtual void execution_to_native(size_t, size_t) { throw std::logic_error("native cache unsupported"); }
  // Copy an already prepared execution payload to a native cache extent.
  // Return false without mutation when the backend lacks this operation.
  virtual bool packed_execution_to_native(size_t, size_t) { return false; }
  virtual void unpack_native_chunk(size_t, const StoreRecord&, size_t) { throw std::logic_error("native cache unsupported"); }
  virtual bool accepts_execution_context(const void*) const { return false; }
  virtual uint64_t completion_wait_ns() const { return 0; }
  // Caller must quiesce all payload readers before switching. A paused GPU
  // demand gate is quiescent: it reads metadata only, never expert payloads.
  virtual void set_execution_context(void*) { throw std::logic_error("cache stream switching unsupported"); }
  // Retire native readers. A backend with one ordered execution/transfer
  // stream may release host leases without draining it: all future writes
  // are ordered after these readers. Other backends retain the full fence.
  virtual void retire_native() { finish(); }
  // The same ordering rule applies to reconstruction scratch. Staging leases
  // remain owned by the cache until their individual copy fences complete.
  // A backend may reuse the slot through ordered GPU submissions.
  virtual void retire_execution(size_t) { finish(); }
  // Fence a specific native extent; bulk graph readers may use retire_native().
  virtual void retire_native_extent(size_t, size_t) { retire_native(); }
  virtual void retire_native_extents(std::span<const std::pair<size_t, size_t>>) { retire_native(); }
  // Order storage mutations without requiring host completion.
  virtual void order_mutations() { finish(); }
  // A staging lease may be released only after its last device reader.
  virtual bool staging_complete(std::span<const uint8_t>, bool /*wait*/) {
    finish();
    return true;
  }
  virtual bool supports_mapped_native() const { return false; }
  virtual bool supports_chunk_direct() const { return false; }
  virtual const uint8_t* staging_data(std::span<const uint8_t>) const { throw std::logic_error("chunk-direct unsupported"); }
  virtual void bind_chunk_sources(size_t, std::span<const uint8_t* const>) { throw std::logic_error("chunk-direct unsupported"); }
  virtual void retire_staging_reader(std::span<const uint8_t>) { finish(); }
  virtual void finish() = 0;
};
using CacheStorageFactory = std::function<std::unique_ptr<ExpertCacheStorage>(
    const CacheMemory&, std::span<const std::span<uint8_t>>)>;

struct ExpertCacheState;
class ExpertExecutionLease {
 public:
  ExpertExecutionLease() = default;
  ~ExpertExecutionLease();
  ExpertExecutionLease(ExpertExecutionLease&&) noexcept;
  ExpertExecutionLease& operator=(ExpertExecutionLease&&) noexcept;
  ExpertExecutionLease(const ExpertExecutionLease&) = delete;
  ExpertExecutionLease& operator=(const ExpertExecutionLease&) = delete;
  const uint8_t* data() const;
  bool chunked() const { return chunked_; }
  const uint8_t* const* chunk_sources() const;
  // Prepared native hits already have this layout; reconstructed misses are
  // converted into their separately charged execution-slot region.
  const uint8_t* packed_data() const;
  // Retire readers before reuse, by stream ordering or a backend fence.
  // Explicit release reports failures; destructor failures poison the cache.
  void release();
  explicit operator bool() const { return state_ != nullptr; }
 private:
  friend class ExpertCache;
  ExpertExecutionLease(std::shared_ptr<ExpertCacheState>, size_t, bool chunked = false);
  ExpertExecutionLease(std::shared_ptr<ExpertCacheState>, size_t, const uint8_t*);
  void release_noexcept() noexcept;
  std::shared_ptr<ExpertCacheState> state_;
  size_t slot_ = 0;
  const uint8_t* native_data_ = nullptr;
  std::optional<size_t> mapped_record_;  // complete native image owned by direct_reads[slot_]
  std::optional<size_t> prepared_extent_;  // admitted extent, fenced after the ready callback
  bool chunked_ = false;
};
struct CacheStats {
  uint64_t requests = 0, full_hits = 0, partial_hits = 0, chunk_lookups = 0, chunk_hits = 0;
  uint64_t demand_bytes = 0, retained_bytes = 0;
  uint64_t mapped_native_first_uses = 0;
  uint64_t native_admission_waves = 0;
  uint64_t chunk_direct_executions = 0, chunk_direct_bytes = 0;
  uint64_t read_wait_ns = 0;  // engine wait on file tickets; not device I/O time
  // Successful reconstruction only. Wall time excludes the file-ticket waits
  // above, but includes engine CPU work and backend completion fences.
  uint64_t reconstruction_wall_ns = 0;
  uint64_t cached_copy_bytes = 0, staged_copy_bytes = 0, execution_zero_bytes = 0;
  uint64_t native_hits = 0, native_packs = 0, native_unpacks = 0;
  uint64_t direct_native_packed_copies = 0;
  uint64_t direct_native_hits = 0, canonical_unpacks = 0, canonical_unpack_bytes = 0;
  uint64_t canonical_unpack_enqueue_ns = 0, completion_wait_ns = 0;
  uint64_t native_layout_wall_ns = 0, native_layout_copy_bytes = 0;
  uint64_t active_native_leases = 0;
  uint64_t promotions = 0, demotions = 0, evictions = 0;
  uint64_t promotion_bytes = 0, demotion_bytes = 0;
  uint64_t demand_admissions = 0, demand_admission_bytes = 0;
  uint64_t active_execution_slots = 0, peak_execution_slots = 0;
  uint64_t backpressure = 0;
  uint64_t adaptations_deferred = 0, prefetches_deferred = 0;
  bool initialized = false, poisoned = false;
};
struct CacheTelemetry {
  Policy policy = Policy::kWholeExpert;
  IoMode io_mode = IoMode::kBuffered;
  CacheStats cache;
  ReadQueueStats queue;
  ReadStats file;
  CacheMemory memory;
  uint64_t resident_bytes = 0, resident_chunks = 0, total_chunks = 0;
  ResourcePressure pressure;
};

struct ProjectionReads {
  std::vector<size_t> experts;
  std::vector<std::shared_ptr<ReadTicket>> tickets;
  std::chrono::steady_clock::time_point queued;
  bool delay_gate = false;
  bool down_pending_at_gate = false;
};
using ExecuteProjection = std::function<void(std::span<const uint8_t* const>, ExpertProjection)>;
class ExpertCache {
 public:
  // Validates the complete population/floor/budget before invoking factory.
  // Cache slots charge the largest chunk allocation even for smaller tails.
  ExpertCache(std::shared_ptr<const ExpertStore>, CacheConfig, CacheStorageFactory,
              ResourcePressureSampler = {});
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;
  const CacheMemory& memory() const;
  uint64_t binding_identity() const;
  const ChunkLayout& execution_layout() const;
  const std::vector<CachedExpert>& experts() const;
  // Classification of the latest successfully read chunks. Exact is returned
  // only when every chunk was scanned and supported; unknown and unsupported
  // must both use the existing uncompressed path.
  ScaleCompactibility scale_compactibility(size_t expert) const;
  // Completes mandatory fractional population before making any expert usable.
  void initialize();
  void observe(std::span<const size_t> selected, bool prefill = false);
  // Transitions outside running kernels. A failed transition poisons the cache;
  // a partially loaded/evicted population can never be executed or committed.
  void adapt();
  const ResidencyPlan& residency() const;
  uint64_t observations() const;
  // nullptr-style empty lease means bounded execution-slot backpressure.
  // Demand reads wait for completion, using queued prefetch tickets if present.
  ExpertExecutionLease acquire(size_t expert, bool canonical = false, bool chunk_direct = false);
  const ChunkLayout& chunk_layout() const;
  // Reconstruct bounded waves, consuming file completions independently.
  // Callback indices address selected; leases stay valid through the callback.
  // Callback only enqueues consumers on the cache stream: it must not release
  // leases, mutate/reenter the cache, switch streams, or retain their addresses.
  // Admission follows execution submission and uses the reconstructed payload.
  void execute_ready(std::span<const size_t> selected,
      const std::function<void(std::span<const size_t>, std::span<const ExpertExecutionLease>)>& execute,
      ProjectionReads* projections = nullptr, const ExecuteProjection& execute_projection = {}, bool prefill = false,
      bool graph_layer = false);
  ProjectionReads prime_projections(std::span<const int32_t> ids, std::span<const size_t> mapping);
  bool packed_fp4() const;
  // Borrowed metadata, not a lease. Only usable by a quiescent engine-owned
  // walk that stops payload readers before any cache mutation. A revision
  // change invalidates the published table; null means not prepared.
  const uint8_t* prepared_address(size_t expert) const;
  // Same borrowed-pointer lifetime, with one ownership check for a whole
  // table walk. Validates all indices before writing any output addresses.
  void prepared_addresses(std::span<const size_t> experts,
                          std::span<const uint8_t*> addresses, bool servicing_graph_layer = false) const;
  uint64_t prepared_revision() const;
  // Last change of a native address in this image layer (target or draft).
  uint64_t prepared_layer_revision(uint32_t layer) const;
  void set_execution_context(void* context);
  // Account for GPU-executed native hits after the walk has completed.
  void record_native_hits(std::span<const size_t> selected);
  // Prepare a complete routed set before pinning any members. Returns false
  // without changing residency when a member is partial or backend is compact-only.
  bool prepare_resident(std::span<const size_t> experts);
  // Retire a grouped native chain using the backend's reader ordering.
  void release_native_leases(std::span<ExpertExecutionLease> leases);
  // Keeps at most buffers-1 speculative tickets, reserving staging for demand.
  // Returns number accepted/coalesced; never calls the device backend.
  size_t prefetch(size_t expert);
  // Already-routed upcoming work, not speculative background traffic. Uses
  // at most half of the existing staging slots and never changes residency.
  size_t lookahead_demand(size_t expert);
  // Submit the first complete missing-expert group before route bookkeeping.
  // Legacy control submits two experts; no observations/admissions.
  // Small layer populations only; larger populations keep the normal path.
  size_t prime_demand(std::span<const int32_t> ids, std::span<const size_t> mapping, bool prefill = false);
  // Reserve every missing record of the next execution group before queuing
  // it. Zero means no fresh records (already queued/resident or backpressure).
  size_t prime_group(std::span<const size_t> experts, bool prefill = false);
  // Bounded complete group, fitting half of staging and half of scratch.
  size_t demand_group_capacity() const;
  // Engine-owned scheduling hint only; no memory/cache ownership changes.
  void set_demand_window(bool active) noexcept;
  // Nonblocking observation only: every missing chunk has a completed ticket.
  // Read failures count as ready and are propagated by acquire(). Residency
  // can change on subsequent admissions; this is a scheduling hint, not a lease.
  bool demand_ready(size_t expert) const;
  CacheStats stats() const;
  ReadQueueStats read_stats() const;
  CacheTelemetry telemetry() const;
  void require_execution_context(const void*) const;
  // Explicit, quiescent handoff from model construction to the serving loop.
  // The old owner releases before the new thread binds; implicit stealing is
  // refused. No leases or operations may cross the handoff.
  void release_execution_thread();
  void bind_execution_thread();
 private:
  std::shared_ptr<ExpertCacheState> state_;
};
// Wake one reader before GPU routing; unwind the hint on every exit path.
class DemandReadWindow {
 public:
  explicit DemandReadWindow(ExpertCache* cache)
      : cache_(early_demand_enabled() && ready_worker_enabled() ? cache : nullptr) {
    if (cache_) cache_->set_demand_window(true);
  }
  ~DemandReadWindow() { end(); }
  DemandReadWindow(const DemandReadWindow&) = delete;
  DemandReadWindow& operator=(const DemandReadWindow&) = delete;
  void end() noexcept {
    if (cache_) cache_->set_demand_window(false);
    cache_ = nullptr;
  }
 private:
  ExpertCache* cache_;
};
}  // namespace dgpp::expert
