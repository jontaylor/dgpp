#include "loaders/expert_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <unistd.h>

namespace dgpp::expert {
namespace {
uint64_t add(uint64_t a, uint64_t b) {
  if (b > UINT64_MAX - a) throw std::overflow_error("expert cache: byte count overflow");
  return a + b;
}
uint64_t mul(uint64_t a, uint64_t b) {
  if (a && b > UINT64_MAX / a) throw std::overflow_error("expert cache: byte count overflow");
  return a * b;
}
std::atomic<uint64_t> next_binding_identity{1};
constexpr size_t absent = std::numeric_limits<size_t>::max();
constexpr std::array flat_paths{"graph_hit", "graph_service", "eager_decode", "eager_prefill"};
}
uint64_t CacheMemory::cache_pool_bytes() const {
  return packet_pool.enabled() ? packet_pool.bytes() : mul(cache_slot_bytes, cache_slots);
}
void CacheMemory::set_planner_budget(PlannerConfig& planner) const {
  // Keep the old uniform record price for all ranking, migration budgets
  // and admission decisions. Exactly K nominal records can be resident.
  const uint64_t nominal = mul(cache_slot_bytes, cache_slots);
  planner.budget_bytes = std::max(budget_bytes, nominal);
  planner.reserved_bytes = planner.budget_bytes - nominal;
}
uint64_t CacheMemory::allocated_bytes() const {
  return add(add(cache_pool_bytes(), mul(execution_slot_bytes, execution_slots)),
             add(staging_bytes, chunk_scratch_bytes));
}

CacheMemory expert_cache_memory(const StoreIdentity& id, const CacheConfig& cfg, const MxPacketSizes& packets) {
  if (!cfg.execution_slots || cfg.planner.reserved_bytes)
    throw std::invalid_argument("expert cache: invalid execution reservation");
  if (cfg.packet_native_admission && !id.mx_packet)
    throw std::invalid_argument("expert cache: native packet admission requires a packet image");
  if ((cfg.packet_direct != PacketDirect::kOff && (!id.mx_packet || cfg.packet_native_admission)) ||
      id.mx_direct_tiles != (cfg.packet_direct == PacketDirect::kB12x))
    throw std::invalid_argument("expert cache: direct consumer and compressed archive layout disagree");
  if (cfg.packet_size_classes && (!id.mx_packet || cfg.packet_native_admission ||
      packets.sorted_blob_bytes.empty() || packets.sorted_blob_bytes.size() != packets.records ||
      packets.sorted_blob_bytes.back() != packets.max_blob_bytes))
    throw std::invalid_argument("expert cache: compressed size classes require the complete packet size distribution");
  if (id.mx_packet && (!id.native_mx || !packets.max_blob_bytes || !packets.records ||
      packets.max_read_bytes < packets.max_blob_bytes || packets.max_read_bytes % 4096))
    throw std::invalid_argument("expert cache: invalid MX packet reservation");
  const auto chunks = partition(id.hidden, id.intermediate, id.world, id.rank, id.chunk_intermediate, id.format);
  const auto full = partition(id.hidden, id.intermediate, id.world, id.rank, id.intermediate / id.world, id.format).front();
  CacheMemory m;
  m.packet_direct = cfg.packet_direct;
  m.budget_bytes = cfg.planner.budget_bytes;
  m.execution_slot_bytes = full.allocation_bytes;
  if (cfg.packed_fp4) {
    m.execution_slot_bytes = mul(m.execution_slot_bytes, 2);
  }
  m.execution_slots = cfg.execution_slots;
  uint64_t record_bytes = 0;
  for (const auto& c : chunks) {
    m.cache_slot_bytes = std::max(m.cache_slot_bytes, c.allocation_bytes);
    record_bytes = std::max(record_bytes, c.record_bytes);
  }
  if (id.native_mx) {
    if (!cfg.packed_fp4 || !cfg.reads.require_mx_nibbles || cfg.planner.policy != Policy::kWholeExpert)
      throw std::invalid_argument("native MX images require whole-expert packed MX execution");
    const auto record = native_mx_record(id);
    m.native_mx_image = true;
    m.cache_slot_bytes = record.allocation_bytes;
    record_bytes = record.record_bytes;
    if (id.mx_packet) {
      // The GPU decoder accepts aligned records; direct-I/O sector padding
      // is only paid in staging. Both output layouts live in wave scratch.
      m.packet_native_admission = cfg.packet_native_admission;
      if (!m.packet_native_admission) m.cache_slot_bytes = add(packets.max_blob_bytes, 15) / 16 * 16;
      record_bytes = packets.staging_slot_bytes();
      m.packet_native_bytes = record.allocation_bytes;
      m.execution_slot_bytes = add(full.allocation_bytes, m.packet_native_bytes);
    }
  } else if (cfg.reads.require_mx_nibbles) {
    if (!cfg.packed_fp4 || id.format != Format::kMxfp4)
      throw std::invalid_argument("MX scale packing requires native MXFP4 expert execution");
    const auto payload = chunks.front().gate.payload_bytes;
    const auto scales = payload / 16;
    for (const auto& c : chunks) {
      uint64_t offset = 0;
      for (const auto* matrix : {&c.gate, &c.up, &c.down}) {
        if (matrix->payload_offset != offset || matrix->payload_bytes != payload ||
            matrix->scales_offset != offset + payload || matrix->scales_bytes != scales)
          throw std::invalid_argument("MX scale packing requires uniform contiguous chunks");
        offset += payload + scales;
      }
      if (payload % 512 || c.allocation_bytes != offset)
        throw std::invalid_argument("MX scale packing requires aligned chunks without padding");
    }
    m.chunk_scratch_bytes = m.cache_slot_bytes;
    m.cache_slot_bytes -= 3 * scales / 2;
  }
  m.staging_bytes = mul(record_bytes, cfg.reads.buffers);
  if (!cfg.reads.buffers || !cfg.reads.workers || cfg.reads.workers > cfg.reads.buffers ||
      cfg.reads.workers > cfg.reads.max_pending || cfg.reads.max_pending < cfg.reads.buffers ||
      m.staging_bytes > cfg.reads.staging_budget_bytes)
    throw std::invalid_argument("expert cache: invalid bounded read capacity");
  const uint64_t reserved = add(add(m.staging_bytes, m.chunk_scratch_bytes), mul(m.execution_slot_bytes, m.execution_slots));
  if (reserved > m.budget_bytes) throw std::invalid_argument("expert cache: staging/execution exceed budget");
  m.cache_slots = (m.budget_bytes - reserved) / m.cache_slot_bytes;
  if (id.mx_packet) m.cache_slots = std::min(m.cache_slots, packets.records);
  if (cfg.packet_size_classes) {
    m.packet_pool = plan_packet_pool(packets.sorted_blob_bytes, m.budget_bytes - reserved);
    m.cache_slots = m.packet_pool.slots();
  }
  m.unallocated_bytes = m.budget_bytes - reserved - m.cache_pool_bytes();
  if (m.cache_slots > std::numeric_limits<size_t>::max() ||
      m.allocated_bytes() > std::numeric_limits<size_t>::max())
    throw std::overflow_error("expert cache: reservation exceeds address space");
  return m;
}

struct ExpertCacheState {
  const uint64_t binding_identity = next_binding_identity.fetch_add(1, std::memory_order_relaxed);
  // Destruction order matters: device backend unregisters staging before the
  // read queue frees its aligned pool. Leases retain this whole state.
  std::shared_ptr<const ExpertStore> store;
  std::unique_ptr<ExpertReadQueue> reads;
  std::shared_ptr<const ReadLease> pending_copy;  // retained across a failed device fence
  std::vector<std::shared_ptr<const ReadLease>> pending_copies;
  // A failed reader-event recording can leave a lease here. Drain the
  // storage before returning these pages to the still-running read queue.
  std::vector<std::vector<std::shared_ptr<const ReadLease>>> direct_reads;
  std::unique_ptr<ExpertCacheStorage> storage;
  std::unique_ptr<ResidencyPlanner> planner;
  CacheConfig config;
  CacheMemory memory;
  ChunkLayout full;
  std::vector<CachedExpert> experts;
  std::vector<size_t> slots, free_slots;
  std::vector<size_t> slot_records, native_start, native_holes, free_positions;
  std::vector<size_t> record_owner;
  std::vector<uint64_t> native_hit_bits;
  // Allocated only when the opt-in read scan is enabled. The store is
  // immutable and these results survive eviction, but every later read
  // replaces the result for its record before a caller can use it.
  std::vector<ScaleCompactibility> record_scale_compactibility;
  std::vector<uint64_t> expert_record_bytes;
  std::vector<bool> execution_busy, execution_packed;
  size_t next_execution_slot = 0;
  bool graph_retention_pending = false;
  size_t direct_staging_count() const {
    size_t count = 0;
    for (const auto& reads : direct_reads) count += reads.size();
    return count;
  }
  struct QueuedRead {
    std::shared_ptr<ReadTicket> ticket;
    std::chrono::steady_clock::time_point demanded_at{};
  };
  std::map<size_t, QueuedRead> prefetched;
  CacheStats counters;
  uint64_t prepared_revision = 1;
  uint64_t packet_resident_payload_bytes = 0;
  uint64_t initial_packet_slot_bytes = 0, nondemand_packet_slot_bytes = 0;
  std::map<uint32_t, uint64_t> prepared_layer_revisions;
  uint64_t packet_moves = 0, packet_move_revision = 0;
  void packet_changed(size_t expert) {
    if (memory.packet_direct != PacketDirect::kOff)
      prepared_layer_revisions.at(experts[expert].layer) = ++prepared_revision;
  }
  void retain_payload(size_t record, size_t slot, std::span<const uint8_t> bytes) {
    storage->retain(slot, bytes);
    if (memory.packet_direct == PacketDirect::kOff) return;
    packet_changed(record_owner[record]);
    if (memory.packet_pool.enabled()) {
      const auto moves = storage->packet_pool()->usage().relocations;
      if (moves != packet_moves) {
        // The borrower can belong to a different layer than either demand or victim.
        packet_move_revision = prepared_revision;
        packet_moves = moves;
      }
    }
  }
  PacketSource resident_packet(size_t record) const {
    if (slots[record] == absent) return {};
    const auto bytes = store->records()[record].layout.allocation_bytes;
    return {storage->packet_binding(slots[record], bytes), bytes};
  }
  void set_native_start(size_t expert, size_t start) {
    native_start[expert] = start;
    prepared_layer_revisions.at(experts[expert].layer) = ++prepared_revision;
  }
  // Optional diagnostics. The engine thread owns this stream; it is never
  // touched by I/O workers or allocated in the normal serving configuration.
  std::unique_ptr<std::ofstream> demand_trace;
  bool demand_trace_header = false;
  std::unique_ptr<std::ofstream> residency_trace;
  std::vector<size_t> traced_residency;
  uint64_t demand_sequence = 0;
  // Diagnostic only: rank absent upcoming experts without submitting I/O or
  // changing admission. Histories contain only observations already seen.
  std::unique_ptr<std::ofstream> prefetch_shadow;
  std::vector<std::vector<size_t>> shadow_layers;
  std::vector<uint64_t> shadow_all, shadow_decode;
  uint64_t shadow_sequence = 0;
  bool observed_for_adaptation = false;
  bool all_observed_full = true;
  ResourcePressureSampler resource_sampler;
  ResourcePressure pressure;
  mutable std::mutex owner_mutex;
  std::thread::id owner = std::this_thread::get_id();

  void check_thread() const {
    std::lock_guard lock(owner_mutex);
    if (owner != std::this_thread::get_id())
      throw std::logic_error("expert cache: calls and lease release belong to the engine thread");
  }
  void check(bool initialized = true) const {
    check_thread();
    if (counters.poisoned) throw std::runtime_error("expert cache: poisoned by an earlier failure");
    if (initialized && !counters.initialized) throw std::logic_error("expert cache: not initialized");
  }
  void expert_index(size_t e) const {
    if (e >= experts.size()) throw std::out_of_range("expert cache: expert index");
  }
  void trace_demand(std::span<const size_t> selected, bool prefill) {
    if (!demand_trace) return;
    auto& out = *demand_trace;
    auto word = [&](uint64_t value) {
      out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    if (!demand_trace_header) {
      // Little-endian 64-bit words: magic, version, capacity in cache slots,
      // expert count, then (draft, layer, expert, chunk count, resident chunks,
      // record bytes) per expert. Slots have a uniform charge in this cache.
      word(0x31444e414d454744ULL); // DGEMAND1 in little endian
      word(1); word(memory.cache_slots); word(experts.size());
      const auto& resident = planner->current().chunks;
      for (size_t e = 0; e < experts.size(); ++e) {
        word(experts[e].draft); word(experts[e].layer); word(experts[e].expert);
        word(experts[e].records.size()); word(resident[e]); word(expert_record_bytes[e]);
      }
      demand_trace_header = true;
    }
    // Each event is one layer/batch observation, including cache hits and
    // repeated routed selections. The reader groups IDs for fetch accounting.
    const auto timestamp = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    word(prefill); word(selected.size()); word(timestamp);
    for (const auto e : selected) word(e);
    out.flush();
    if (!out) throw std::runtime_error("expert cache: failed to write demand trace");
    if (residency_trace) {
      auto& trace = *residency_trace;
      auto value = [&](uint64_t v) { trace.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
      const auto& resident = planner->current().chunks;
      if (traced_residency.empty()) {
        trace.write("DGRSIDE1", 8);
        value(1); value(experts.size()); value(memory.cache_slots);
        for (auto chunks : resident) value(chunks);
        traced_residency.assign(resident.begin(), resident.end());
      }
      size_t changes = 0;
      for (size_t e = 0; e < resident.size(); ++e) changes += resident[e] != traced_residency[e];
      value(demand_sequence); value(timestamp); value(changes);
      for (size_t e = 0; e < resident.size(); ++e) {
        if (resident[e] == traced_residency[e]) continue;
        value(e); value(resident[e]); traced_residency[e] = resident[e];
      }
      trace.flush();
      if (!trace) throw std::runtime_error("expert cache: failed to write residency trace");
    }
    ++demand_sequence;
  }
  void trace_prefetch_shadow(std::span<const size_t> selected, bool prefill) {
    if (!prefetch_shadow) return;
    ++shadow_sequence;
    if (selected.empty()) return;
    const auto layer = experts[selected.front()].layer;
    for (auto e : selected) {
      if (experts[e].draft || experts[e].layer != layer) return;
    }
    for (auto e : selected) {
      ++shadow_all[e];
      if (!prefill) ++shadow_decode[e];
    }
    const auto timestamp = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    const auto& resident = planner->current().chunks;
    for (const unsigned distance : {1u, 2u, 4u}) {
      const auto target = static_cast<size_t>(layer) + distance;
      if (target >= shadow_layers.size()) continue;
      for (unsigned mode = 0; mode < 2; ++mode) {
        const auto& history = mode ? shadow_decode : shadow_all;
        std::array<size_t, 3> best{absent, absent, absent};
        auto better = [&](size_t a, size_t b) {
          return b == absent || history[a] > history[b] ||
              (history[a] == history[b] && experts[a].expert < experts[b].expert);
        };
        for (const auto e : shadow_layers[target]) {
          if (!history[e] || resident[e] == experts[e].records.size()) continue;
          // Already queued reads are not new speculative opportunities.
          if (std::any_of(experts[e].records.begin(), experts[e].records.end(),
                          [&](size_t r) { return prefetched.contains(r); })) continue;
          for (size_t rank = 0; rank < best.size(); ++rank) {
            if (!better(e, best[rank])) continue;
            for (size_t j = best.size() - 1; j > rank; --j) best[j] = best[j-1];
            best[rank] = e;
            break;
          }
        }
        for (size_t rank = 0; rank < best.size() && best[rank] != absent; ++rank) {
          const auto e = best[rank];
          // Ten little-endian u64 fields, one record per offered expert.
          const uint64_t record[]{timestamp, shadow_sequence, layer, target, distance,
                                  mode, rank + 1, experts[e].expert, history[e], uint64_t(prefill)};
          prefetch_shadow->write(reinterpret_cast<const char*>(record), sizeof(record));
        }
      }
    }
    prefetch_shadow->flush();
    if (!*prefetch_shadow) throw std::runtime_error("expert cache: failed to write prefetch shadow trace");
  }
  bool background_allowed() {
    if (resource_sampler) pressure = resource_sampler();
    return pressure.background_allowed();
  }
  // A bounded prefetch group can own the entire staging pool. Packet hits
  // still need scratch, so eviction or a reordered prefill wave can turn an
  // earlier selection into an unqueued miss. Retire one completed lookahead
  // before waiting for demand that would otherwise have no possible buffer.
  void give_packet_demand_credit(size_t record) {
    if (!memory.packet_native_bytes || prefetched.size() < config.reads.buffers || prefetched.contains(record)) return;
    std::vector<std::shared_ptr<ReadTicket>> tickets;
    for (const auto& [r, queued] : prefetched) tickets.push_back(queued.ticket);
    const auto start = std::chrono::steady_clock::now();
    const auto index = reads->wait_any(tickets);
    (void)tickets[index]->wait();
    counters.read_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    prefetched.erase(std::next(prefetched.begin(), index));
  }
  // Only the engine accesses prefetched tickets. Retained completed reads use
  // at most buffers-1 leases; one full staging slot is always left for demand.
  std::shared_ptr<const ReadLease> read(size_t record,
      std::shared_ptr<ReadTicket> queued_ticket = {},
      std::chrono::steady_clock::time_point queued = {}) {
    if (!queued_ticket) give_packet_demand_credit(record);
    const auto started = std::chrono::steady_clock::now();
    const bool ahead = static_cast<bool>(queued_ticket);
    if (!ahead) queued = {};
    bool speculative = false;
    std::shared_ptr<ReadTicket> ticket = std::move(queued_ticket);
    if (auto it = prefetched.find(record); it != prefetched.end()) {
      speculative = it->second.demanded_at == std::chrono::steady_clock::time_point{};
      if (!speculative) queued = it->second.demanded_at;
      if (!ticket) ticket = std::move(it->second.ticket);
      prefetched.erase(it);
      // A look-ahead already promoted this ticket. Preserve its original
      // result, including errors, rather than retrying a failed queued read.
      if (!ahead) (void)reads->request(record, ReadPriority::kDemand);
    } else if (!ticket) ticket = reads->request(record, ReadPriority::kDemand);
    if (!ticket) {
      // Pending speculation is ours. Releasing it lets workers cancel queued
      // jobs, but request refusal is still explicit bounded backpressure.
      prefetched.clear();
      ++counters.backpressure;
      throw std::runtime_error("expert cache: read queue capacity exhausted");
    }
    auto lease = ticket->wait();
    if (!record_scale_compactibility.empty())
      record_scale_compactibility[record] = lease->scale_compactibility();
    const auto completed = std::chrono::steady_clock::now();
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(completed - started).count();
    counters.read_wait_ns += static_cast<uint64_t>(std::max<int64_t>(elapsed, 0));
    if (!speculative) {
      const size_t expert = record_owner[record];
      // A completed look-ahead must not look like zero-cost storage just
      // because its I/O overlapped the previous chunk's device transfer.
      const auto load_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(completed -
          (queued == std::chrono::steady_clock::time_point{} ? started : queued)).count();
      const double full_ms = static_cast<double>(std::max<int64_t>(load_ns, 1)) / 1e6 *
          static_cast<double>(expert_record_bytes[expert]) / store->records()[record].layout.record_bytes;
      planner->observe_load(expert, full_ms);
    }
    return lease;
  }
  void add_free_slot(size_t slot) {
    if (slot_records[slot] != absent || free_positions[slot] != absent)
      throw std::logic_error("expert cache: duplicate or occupied free slot");
    free_positions[slot] = free_slots.size();
    free_slots.push_back(slot);
  }
  void remove_free_slot(size_t slot) {
    const size_t at = free_positions[slot];
    if (at == absent || at >= free_slots.size() || free_slots[at] != slot)
      throw std::logic_error("expert cache: missing free slot index");
    const size_t last = free_slots.back();
    free_slots[at] = last;
    free_positions[last] = at;
    free_slots.pop_back();
    free_positions[slot] = absent;
  }
  size_t free_execution_slot() {
    for (size_t i = 0; i < execution_busy.size(); ++i) {
      const size_t slot = (next_execution_slot + i) % execution_busy.size();
      if (!execution_busy[slot]) {
        next_execution_slot = (slot + 1) % execution_busy.size();
        return slot;
      }
    }
    return absent;
  }
  void reap_copies(bool wait_one = false) {
    try {
      // Retire a completed prefix once. Chunk-direct waves can keep hundreds
      // of sources live: repeatedly scanning and erasing that whole vector
      // for every incoming chunk turns bounded bookkeeping into quadratic work.
      // Waiting for the oldest consumer is safe; it never depends on a future
      // acquisition, and later completed sources may remain owned meanwhile.
      size_t completed = 0;
      while (completed < pending_copies.size() &&
             storage->staging_complete(pending_copies[completed]->bytes(), wait_one && completed == 0))
        ++completed;
      pending_copies.erase(pending_copies.begin(), pending_copies.begin() + completed);
    } catch (...) { counters.poisoned = true; throw; }
  }
  void retain(size_t record) {
    if (free_slots.empty()) throw std::logic_error("expert cache: no free slot in validated transition");
    reap_copies(true);
    pending_copy = read(record);
    const auto size = store->records()[record].layout.allocation_bytes;
    const auto slot = free_slots.back();
    retain_payload(record, slot, pending_copy->bytes().first(size));
    storage->staging_complete(pending_copy->bytes(), true);
    if (memory.packet_pool.enabled()) nondemand_packet_slot_bytes += storage->packet_pool()->live_stride(slot);
    pending_copy.reset();
    remove_free_slot(slot);
    slots[record] = slot;
    slot_records[slot] = record;
    counters.retained_bytes += memory.packet_native_admission ? memory.packet_native_bytes : size;
    if (memory.compressed_packet_pool()) packet_resident_payload_bytes += size;
    else if (memory.native_mx_image) set_native_start(record_owner[record], slot);
  }
  void retain_mapped(size_t execution_slot, size_t destination, bool graph_layer) {
    const auto bytes = direct_reads[execution_slot].front()->bytes().first(memory.cache_slot_bytes);
    if (graph_layer) {
      // The new binding belongs to the layer that just ran. Its next payload
      // read is in the following pass, which joins outstanding transfers.
      storage->retire_native_extent(destination, 1);
      graph_retention_pending = true;
    }
    storage->retain(destination, bytes);
    counters.staged_copy_bytes += bytes.size();
  }
  void unpack_native(size_t expert, size_t scratch) {
    const auto started = std::chrono::steady_clock::now();
    storage->native_to_execution(scratch, native_start[expert]);
    for (const auto r : experts[expert].records)
      storage->unpack_native_chunk(scratch, store->records()[r], slots[r]);
    storage->order_mutations();
    set_native_start(expert, absent);
    ++counters.native_unpacks;
    counters.native_layout_copy_bytes += full.allocation_bytes;
    for (const auto r : experts[expert].records)
      counters.native_layout_copy_bytes += store->records()[r].layout.useful_bytes;
    counters.native_layout_wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count();
  }
  // One-time layout conversion inside the already allocated cache slab. The
  // demanded expert's compact chunks become holes after gathering to scratch.
  // Foreign occupants of the chosen run move into holes outside that run.
  // No resident payload is duplicated outside the existing execution scratch.
  void pack_native(size_t expert, size_t scratch) {
    const auto started = std::chrono::steady_clock::now();
    const auto nested_before = counters.native_layout_wall_ns;
    const auto& records = experts[expert].records;
    if (memory.native_mx_image) {
      const auto slot = slots.at(records.front());
      if (slot == absent) throw std::logic_error("native MX expert has no resident slot");
      set_native_start(expert, slot);
      return;
    }
    // All experts in an image have the same TP geometry. Aligned runs keep
    // existing native groups stable: packing another full resident cannot
    // repeatedly unpack and rebuild its hot neighbors.
    // A complete expert has more chunks than the incomplete slab tail can
    // hold. At least one of its own chunks therefore belongs to a full run.
    // Native runs occupy complete aligned groups, so that owned run cannot
    // contain a foreign native binding. A maximum-ownership run is among
    // these candidates; zero-ownership runs cannot improve it.
    native_holes.clear();
    for (const auto r : records) {
      if (slots[r] == absent) throw std::logic_error("expert cache: native source chunk absent");
      const size_t begin = slots[r] / records.size() * records.size();
      if (begin + records.size() <= slot_records.size()) native_holes.push_back(begin);
    }
    std::sort(native_holes.begin(), native_holes.end());
    native_holes.erase(std::unique(native_holes.begin(), native_holes.end()), native_holes.end());
    size_t first = absent, best = 0;
    for (const size_t begin : native_holes) {
      size_t own = 0;
      bool blocked = false;
      for (size_t slot = begin; slot < begin + records.size(); ++slot) {
        const auto r = slot_records[slot];
        if (r == absent) continue;
        const auto other = record_owner[r];
        if (native_start[other] != absent) { blocked = true; break; }
        own += other == expert;
      }
      if (!blocked && (first == absent || own > best)) { first = begin; best = own; }
      if (best == records.size()) break;
    }
    if (first == absent) throw std::logic_error("expert cache: no native run for complete resident expert");
    const size_t end = first + records.size();
    for (size_t slot = first; slot < end; ++slot) {
      if (slot_records[slot] == absent) continue;
      const auto other = record_owner[slot_records[slot]];
      if (native_start[other] != absent) unpack_native(other, scratch);
    }
    storage->begin_execution(scratch);
    for (const auto r : records)
      storage->assemble(scratch, store->records()[r], slots[r], {});
    storage->order_mutations();
    native_holes.clear();
    for (const auto r : records) {
      const size_t slot = slots[r];
      slot_records[slot] = absent;
      if (slot < first || slot >= end) native_holes.push_back(slot);
    }
    // Vacating this expert provides enough outside holes for every foreign
    // occupant of the target run, even if the cache was completely full.
    for (size_t slot = first; slot < end; ++slot) {
      const auto r = slot_records[slot];
      if (r == absent) continue;
      if (native_holes.empty()) throw std::logic_error("expert cache: native layout has no relocation hole");
      const auto dest = native_holes.back();
      native_holes.pop_back();
      storage->move_cache_slot(dest, slot);
      counters.native_layout_copy_bytes += memory.cache_slot_bytes;
      slots[r] = dest;
      slot_records[dest] = r;
      slot_records[slot] = absent;
    }
    storage->execution_to_native(scratch, first);
    storage->order_mutations();
    for (size_t c = 0; c < records.size(); ++c) {
      if (free_positions[first + c] != absent) remove_free_slot(first + c);
      slots[records[c]] = first + c;
      slot_records[first + c] = records[c];
    }
    for (const size_t slot : native_holes) add_free_slot(slot);
    set_native_start(expert, first);
    ++counters.native_packs;
    counters.native_layout_copy_bytes += full.allocation_bytes;
    for (const auto r : records) counters.native_layout_copy_bytes += store->records()[r].layout.useful_bytes;
    const auto wall = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count());
    const auto nested = counters.native_layout_wall_ns - nested_before;
    counters.native_layout_wall_ns += wall > nested ? wall - nested : 0;
  }
  size_t free_native_extent(size_t chunks) const {
    for (const size_t first : free_slots) {
      if (first % chunks || chunks > slot_records.size() - first) continue;
      const auto slots = std::span(free_positions).subspan(first, chunks);
      if (std::find(slots.begin(), slots.end(), absent) == slots.end()) return first;
    }
    return absent;
  }
  void evict(const ResidencyPlan& plan, size_t scratch = 0) {
    if (!memory.compressed_packet_pool()) ++prepared_revision;
    const auto& previous = planner->current().chunks;
    for (size_t e = 0; e < experts.size(); ++e) {
      if (plan.chunks[e] < previous[e] && native_start[e] != absent) {
        if (plan.chunks[e]) unpack_native(e, scratch);
        else set_native_start(e, absent);
      }
      for (size_t c = plan.chunks[e]; c < previous[e]; ++c) {
        const auto r = experts[e].records[c];
        if (slots[r] == absent) throw std::logic_error("expert cache: missing committed chunk");
        if (memory.compressed_packet_pool()) {
          packet_resident_payload_bytes -= store->records()[r].layout.allocation_bytes;
          packet_changed(e);
        }
        if (memory.packet_pool.enabled()) storage->packet_pool()->release(slots[r]);
        slot_records[slots[r]] = absent;
        add_free_slot(slots[r]);
        slots[r] = absent;
      }
    }
  }
  void count_transition(const ResidencyPlan& plan, const std::vector<size_t>& previous) {
    for (size_t e = 0; e < previous.size(); ++e) {
      if (plan.chunks[e] > previous[e]) ++counters.promotions;
      if (plan.chunks[e] < previous[e]) ++counters.demotions;
      if (previous[e] && !plan.chunks[e]) ++counters.evictions;
    }
    counters.promotion_bytes += plan.load_bytes;
    counters.demotion_bytes += plan.release_bytes;
  }
  // A packet cannot be recovered from the decoded execution slot. Make the
  // admission decision while the original staging lease is still owned.
  void admit_packet(size_t expert, std::span<const uint8_t> bytes) {
    const size_t record = experts[expert].records.front();
    if (slots[record] != absent) return;
    const auto plan = planner->propose_admission(expert);
    if (!plan.chunks[expert]) return;
    const auto previous = planner->current().chunks;
    storage->order_mutations();
    evict(plan);
    if (free_slots.empty()) throw std::logic_error("expert cache: packet admission has no slot");
    const auto slot = free_slots.back();
    retain_payload(record, slot, bytes);
    remove_free_slot(slot);
    slots[record] = slot;
    slot_records[slot] = record;
    packet_resident_payload_bytes += bytes.size();
    counters.retained_bytes += bytes.size();
    planner->commit_admission(expert, plan);
    count_transition(plan, previous);
    ++counters.demand_admissions;
    counters.demand_admission_bytes += plan.load_bytes;
  }
  void release_execution(size_t slot, bool used_scratch) {
    check_thread();
    // Backends either fence readers or guarantee that all subsequent writes
    // to this scratch slot are ordered after them on the execution stream.
    try {
      if (used_scratch) storage->retire_execution(slot);
      for (auto& read : direct_reads[slot]) {
        storage->retire_staging_reader(read->bytes());
        pending_copies.push_back(std::move(read));
      }
      direct_reads[slot].clear();
    }
    catch (...) { counters.poisoned = true; throw; }
    execution_busy[slot] = false;
    --counters.active_execution_slots;
  }
  void release_native(size_t expert) {
    check_thread();
    try { storage->retire_native_extent(native_start[expert], experts[expert].records.size()); }
    catch (...) { counters.poisoned = true; throw; }
    --counters.active_native_leases;
  }
};

ExpertCache::ExpertCache(std::shared_ptr<const ExpertStore> source, CacheConfig cfg, CacheStorageFactory factory,
                        ResourcePressureSampler resource_sampler)
    : state_(std::make_shared<ExpertCacheState>()) {
  auto& s = *state_;
  if (!source || !factory || !cfg.execution_slots || cfg.planner.reserved_bytes)
    throw std::invalid_argument("expert cache: invalid source, factory or execution reservation");
  s.store = std::move(source);
  s.config = cfg;
  s.resource_sampler = std::move(resource_sampler);
  const auto& id = s.store->identity();
  const auto chunks = partition(id.hidden, id.intermediate, id.world, id.rank, id.chunk_intermediate, id.format);
  s.full = partition(id.hidden, id.intermediate, id.world, id.rank, id.intermediate / id.world, id.format).front();
  s.memory = expert_cache_memory(id, cfg, s.store->packet_sizes());
  const auto& m = s.memory;
  std::map<std::tuple<bool, uint32_t, uint32_t>, size_t> groups;
  s.slots.assign(s.store->records().size(), absent);
  if (cfg.reads.scan_nvfp4_scales)
    s.record_scale_compactibility.assign(s.store->records().size(), ScaleCompactibility::kUnknown);
  s.record_owner.resize(s.store->records().size());
  for (size_t r = 0; r < s.store->records().size(); ++r) {
    const auto& key = s.store->records()[r].key;
    auto [it, inserted] = groups.emplace(std::tuple{key.draft, key.layer, key.expert}, s.experts.size());
    if (inserted) s.experts.push_back({key.layer, key.expert, key.draft, std::vector<size_t>(chunks.size(), absent)});
    auto& records = s.experts[it->second].records;
    if (key.chunk >= records.size() || records[key.chunk] != absent)
      throw std::invalid_argument("expert cache: invalid chunk population");
    records[key.chunk] = r;
    s.record_owner[r] = it->second;
  }
  std::vector<ExpertSpec> specs;
  for (const auto& e : s.experts) {
    if (std::find(e.records.begin(), e.records.end(), absent) != e.records.end())
      throw std::invalid_argument("expert cache: incomplete TP expert population");
    specs.push_back({std::vector<uint64_t>(chunks.size(), m.cache_slot_bytes), 1.0,
                     uint64_t{e.layer} * 2 + static_cast<uint64_t>(e.draft)});
    uint64_t bytes = 0;
    for (const auto r : e.records) bytes = add(bytes, s.store->records()[r].layout.record_bytes);
    s.expert_record_bytes.push_back(bytes);
  }
  m.set_planner_budget(cfg.planner);
  s.planner = std::make_unique<ResidencyPlanner>(cfg.planner, std::move(specs));
  s.free_slots.reserve(static_cast<size_t>(m.cache_slots));
  s.slot_records.assign(static_cast<size_t>(m.cache_slots), absent);
  s.free_positions.assign(static_cast<size_t>(m.cache_slots), absent);
  s.native_holes.reserve(chunks.size());
  s.native_start.assign(s.experts.size(), absent);
  s.native_hit_bits.resize((s.experts.size() + 63) / 64);
  for (const auto& expert : s.experts) s.prepared_layer_revisions.try_emplace(expert.layer, 0);
  for (size_t slot = 0; slot < m.cache_slots; ++slot) s.add_free_slot(slot);
  s.execution_busy.resize(cfg.execution_slots, false);
  s.execution_packed.resize(cfg.execution_slots, false);
  s.direct_reads.resize(cfg.execution_slots);
  for (auto& reads : s.direct_reads) reads.reserve(chunks.size());
  s.pending_copies.reserve(cfg.reads.buffers);
  s.reads = std::make_unique<ExpertReadQueue>(s.store, cfg.reads);
  auto spans = s.reads->staging_spans();
  s.storage = factory(m, spans);
  if (!s.storage || s.storage->memory() != m)
    throw std::invalid_argument("expert cache: backend reservation disagrees with the memory plan");
  if (m.packet_pool.enabled() && (!s.storage->packet_pool() || s.storage->packet_pool()->layout() != m.packet_pool))
    throw std::invalid_argument("expert cache: missing physical packet slot map");
  if (const char* prefix = std::getenv("DGPP_EXPERT_DEMAND_TRACE"); prefix && *prefix) {
    const auto path = std::string(prefix) + ".r" + std::to_string(id.rank) +
        ".p" + std::to_string(::getpid()) + ".c" + std::to_string(s.binding_identity) + ".bin";
    s.demand_trace = std::make_unique<std::ofstream>(path, std::ios::binary | std::ios::trunc);
    if (!*s.demand_trace) throw std::runtime_error("expert cache: cannot open demand trace");
  }
  if (const char* prefix = std::getenv("DGPP_EXPERT_RESIDENCY_TRACE"); prefix && *prefix) {
    if (!s.demand_trace)
      throw std::invalid_argument("expert cache: residency trace requires demand trace");
    const auto path = std::string(prefix) + ".r" + std::to_string(id.rank) +
        ".p" + std::to_string(::getpid()) + ".c" + std::to_string(s.binding_identity) + ".bin";
    s.residency_trace = std::make_unique<std::ofstream>(path, std::ios::binary | std::ios::trunc);
    if (!*s.residency_trace) throw std::runtime_error("expert cache: cannot open residency trace");
  }
  if (const char* prefix = std::getenv("DGPP_EXPERT_PREFETCH_SHADOW"); prefix && *prefix) {
    const auto path = std::string(prefix) + ".r" + std::to_string(id.rank) +
        ".p" + std::to_string(::getpid()) + ".bin";
    s.prefetch_shadow = std::make_unique<std::ofstream>(path, std::ios::binary | std::ios::trunc);
    if (!*s.prefetch_shadow) throw std::runtime_error("expert cache: cannot open prefetch shadow trace");
    s.shadow_all.resize(s.experts.size());
    s.shadow_decode.resize(s.experts.size());
    for (size_t e = 0; e < s.experts.size(); ++e) {
      if (s.experts[e].draft) continue;
      if (s.shadow_layers.size() <= s.experts[e].layer) s.shadow_layers.resize(s.experts[e].layer + 1);
      s.shadow_layers[s.experts[e].layer].push_back(e);
    }
  }
}
ExpertCache::~ExpertCache() {
  const auto& c = state_->counters;
  for (size_t i = 0; i < c.flat_prebound.size(); ++i) {
    const auto& count = c.flat_prebound[i];
    if (count.waves)
      std::fprintf(stderr, "MXF1_PREBOUND_TOTAL rank=%u path=%s waves=%" PRIu64 " experts=%" PRIu64
          " routed_rows=%" PRIu64 " decoded_weight_scratch_bytes=0 fallback_decode=%" PRIu64 " fallback_prefill=%" PRIu64
          " store_materialized_records=%" PRIu64 "\n",
          state_->store->identity().rank, flat_paths[i], count.waves, count.experts, count.routed_rows,
          c.packet_fallback_decode_expansions, c.packet_fallback_prefill_expansions, state_->storage->packet_decode_records());
  }
}
const CacheMemory& ExpertCache::memory() const { return state_->memory; }
uint64_t ExpertCache::binding_identity() const { return state_->binding_identity; }
const ChunkLayout& ExpertCache::execution_layout() const { return state_->full; }
const std::vector<CachedExpert>& ExpertCache::experts() const { return state_->experts; }
ScaleCompactibility ExpertCache::scale_compactibility(size_t expert) const {
  const auto& s = *state_;
  s.check(); s.expert_index(expert);
  if (s.record_scale_compactibility.empty()) return ScaleCompactibility::kUnknown;
  auto result = ScaleCompactibility::kExact;
  for (const auto record : s.experts[expert].records) {
    const auto value = s.record_scale_compactibility[record];
    if (value == ScaleCompactibility::kUnsupported) return value;
    if (value == ScaleCompactibility::kUnknown) result = value;
  }
  return result;
}
void ExpertCache::initialize() {
  auto& s = *state_;
  s.check(false);
  if (s.counters.initialized) return;
  try {
    const auto& counts = s.planner->current().chunks;
    for (size_t e = 0; e < s.experts.size(); ++e)
      for (size_t c = 0; c < counts[e]; ++c) s.retain(s.experts[e].records[c]);
    s.initial_packet_slot_bytes = s.nondemand_packet_slot_bytes;
    s.counters.initialized = true;
  } catch (...) { s.counters.poisoned = true; throw; }
}
void ExpertCache::observe(std::span<const size_t> selected, bool prefill) {
  auto& s = *state_;
  s.check();
  s.planner->observe(selected, prefill);
  s.trace_demand(selected, prefill);
  s.trace_prefetch_shadow(selected, prefill);
  s.observed_for_adaptation |= !selected.empty();
  for (const auto e : selected)
    s.all_observed_full &= s.planner->current().chunks[e] == s.experts[e].records.size();
}
const ResidencyPlan& ExpertCache::residency() const { state_->check(); return state_->planner->current(); }
uint64_t ExpertCache::observations() const { state_->check(); return state_->planner->observations(); }
void ExpertCache::adapt() {
  auto& s = *state_;
  s.check();
  // Host leases must be retired before adaptation; the backend orders slot
  // writes against the corresponding device readers.
  if (s.counters.active_execution_slots || s.counters.active_native_leases)
    throw std::logic_error("expert cache: release execution leases before adapting");
  if (!s.background_allowed()) { ++s.counters.adaptations_deferred; return; }
  // Full coverage of every observed route already has zero missing-weight
  // cost. Keep collecting frequency/recency, but defer population-wide
  // rescoring until a partial expert is used. Explicit idle adaptation (no
  // observations) retains its existing behavior.
  if (s.observed_for_adaptation && s.all_observed_full) {
    s.observed_for_adaptation = false;
    return;
  }
  const auto plan = s.planner->propose();
  const auto previous = s.planner->current().chunks;
  try {
    s.storage->order_mutations();
    s.evict(plan);
    for (size_t e = 0; e < s.experts.size(); ++e)
      for (size_t c = previous[e]; c < plan.chunks[e]; ++c) s.retain(s.experts[e].records[c]);
    s.planner->commit(plan);  // publication only after all transfers succeed
    s.count_transition(plan, previous);
    s.observed_for_adaptation = false;
    s.all_observed_full = true;
  } catch (...) { s.counters.poisoned = true; throw; }
}
bool ExpertCache::packed_fp4() const { return state_->config.packed_fp4; }
const uint8_t* ExpertCache::prepared_address(size_t expert) const {
  const auto& s = *state_;
  s.check(); s.expert_index(expert);
  return s.native_start[expert] == absent ? nullptr : s.storage->cache_data(s.native_start[expert]);
}
uint64_t ExpertCache::prepared_revision() const { state_->check(); return state_->prepared_revision; }
uint64_t ExpertCache::prepared_layer_revision(uint32_t layer) const {
  state_->check();
  return std::max(state_->prepared_layer_revisions.at(layer), state_->packet_move_revision);
}
void ExpertCache::packet_bindings(std::span<const size_t> experts, std::span<PacketSource> bindings) const {
  const auto& s = *state_;
  s.check();
  if (s.memory.packet_direct == PacketDirect::kOff || experts.size() != bindings.size())
    throw std::invalid_argument("expert cache: invalid direct binding request");
  for (size_t i = 0; i < experts.size(); ++i)
    bindings[i] = s.resident_packet(s.experts.at(experts[i]).records.front());
}
void ExpertCache::join_packet_transfers() const {
  state_->check();
  state_->storage->join_cache_transfers();
}
size_t ExpertCache::staging_slots() const { return state_->config.reads.buffers; }
void ExpertCache::prepared_addresses(std::span<const size_t> experts,
                                    std::span<const uint8_t*> addresses, bool servicing_graph_layer) const {
  const auto& s = *state_;
  s.check();
  if (experts.size() != addresses.size())
    throw std::invalid_argument("expert cache: prepared address span sizes differ");
  for (const auto e : experts) s.expert_index(e);
  for (size_t i = 0; i < experts.size(); ++i) {
    const auto slot = s.native_start[experts[i]];
    if (slot == absent) addresses[i] = nullptr;
    else if (servicing_graph_layer && s.graph_retention_pending) addresses[i] = s.storage->cache_binding(slot);
    else addresses[i] = s.storage->cache_data(slot);
  }
}
void ExpertCache::set_execution_context(void* context) {
  auto& s = *state_; s.check();
  if (s.counters.active_execution_slots || s.counters.active_native_leases)
    throw std::logic_error("expert cache: stream handoff with live leases");
  s.storage->set_execution_context(context);
  if (s.graph_retention_pending) {
    // The next graph/eager walk can read an admitted expert immediately.
    s.storage->join_cache_transfers();
    s.graph_retention_pending = false;
  }
}
void ExpertCache::record_native_hits(std::span<const size_t> selected, bool packet_consumer, bool flat_prebound) {
  auto& s = *state_; s.check();
  if (!selected.empty() && (packet_consumer ? s.memory.packet_direct == PacketDirect::kOff :
                                             s.memory.compressed_packet_pool()))
    throw std::logic_error("expert cache: graph hit reported for an incompatible binding format");
  observe(selected);
  // observe validates every ID and records repeated assignments in route order.
  // The execution counters count each expert once per layer visit.
  uint64_t experts = 0, chunks = 0;
  for (size_t e : selected) {
    auto& word = s.native_hit_bits[e / 64];
    const uint64_t bit = uint64_t{1} << (e % 64);
    if (word & bit) continue;
    word |= bit;
    ++experts;
    chunks += s.experts[e].records.size();
  }
  for (size_t e : selected) s.native_hit_bits[e / 64] = 0;
  s.counters.requests += experts;
  s.counters.full_hits += experts;
  if (packet_consumer) {
    if (flat_prebound) record_flat_dispatch(FlatDispatch::kGraphHit, experts, selected.size());
    s.counters.packet_direct_graph_experts += experts;
    s.counters.packet_direct_graph_rows += selected.size();
    s.counters.packet_direct_resident_experts += experts;
    record_packet_dispatch(false, experts, selected.size());
  } else {
    s.counters.native_hits += experts;
    s.counters.direct_native_hits += experts;
  }
  s.counters.chunk_lookups += chunks;
  s.counters.chunk_hits += chunks;
}
void ExpertCache::record_flat_dispatch(FlatDispatch path, size_t experts, size_t routed_rows) {
  const auto i = static_cast<unsigned>(path);
  auto& c = state_->counters.flat_prebound.at(i);
  if (++c.waves == 1)
    std::fprintf(stderr, "MXF1_PREBOUND_DISPATCH rank=%u path=%s experts=%zu routed_rows=%zu decoded_weight_scratch_bytes=0\n",
                 state_->store->identity().rank, flat_paths[i], experts, routed_rows);
  c.experts += experts;
  c.routed_rows += routed_rows;
}
void ExpertCache::record_packet_dispatch(bool prefill, size_t experts, size_t routed_rows, bool graph_service) {
  auto& c = state_->counters;
  (prefill ? c.packet_direct_prefill_experts : c.packet_direct_decode_experts) += experts;
  (prefill ? c.packet_direct_prefill_rows : c.packet_direct_decode_rows) += routed_rows;
  if (graph_service) {
    c.packet_direct_service_experts += experts;
    c.packet_direct_service_rows += routed_rows;
  }
}
void ExpertCache::record_eager_packet_group(EagerPacketGroup group, size_t experts) {
  auto& c = state_->counters;
  ++c.packet_eager_decode_groups;
  if (group == EagerPacketGroup::kBounded) return;
  ++c.packet_eager_resident_groups;
  c.packet_eager_resident_experts += experts;
  c.packet_eager_graph_captures += group == EagerPacketGroup::kGraphCapture;
  c.packet_eager_graph_replays += group == EagerPacketGroup::kGraphReplay;
}
void ExpertCache::record_service_packet_group(bool resident_group, size_t experts) {
  auto& c = state_->counters;
  if (resident_group) {
    ++c.packet_service_resident_groups;
    c.packet_service_resident_experts += experts;
  } else {
    ++c.packet_service_bounded_groups;
    c.packet_service_bounded_experts += experts;
  }
}
void ExpertCache::record_packet_prefill_w4a8(size_t experts, size_t rows, bool bulk,
                                            size_t binding_bytes, size_t view_bytes) {
  record_packet_dispatch(true, experts, rows);
  auto& c = state_->counters;
  ++c.packet_prefill_w4a8_groups;
  c.packet_prefill_w4a8_experts += experts;
  c.packet_prefill_w4a8_rows += rows;
  if (bulk) {
    ++c.packet_prefill_w4a8_bulk_groups;
    c.packet_prefill_w4a8_bulk_experts += experts;
  }
  c.packet_prefill_w4a8_binding_bytes += binding_bytes;
  c.packet_prefill_w4a8_view_bytes += view_bytes;
}
void ExpertCache::record_packet_wide_verify_w4a8(size_t experts, size_t rows, bool bulk,
                                            size_t binding_bytes, size_t view_bytes) {
  record_packet_dispatch(false, experts, rows);
  auto& c = state_->counters;
  ++c.packet_wide_verify_w4a8_groups;
  c.packet_wide_verify_w4a8_experts += experts;
  c.packet_wide_verify_w4a8_rows += rows;
  if (bulk) {
    ++c.packet_wide_verify_w4a8_bulk_groups;
    c.packet_wide_verify_w4a8_bulk_experts += experts;
  }
  c.packet_wide_verify_w4a8_binding_bytes += binding_bytes;
  c.packet_wide_verify_w4a8_view_bytes += view_bytes;
}
const ChunkLayout& ExpertCache::chunk_layout() const { return state_->store->records().front().layout; }
ExpertExecutionLease ExpertCache::acquire(size_t expert, bool canonical, bool chunk_direct, bool prefill) {
  auto& s = *state_;
  s.check();
  s.expert_index(expert);
  const auto& e = s.experts[expert];
  const bool direct_store = s.memory.packet_direct != PacketDirect::kOff;
  const auto expansions_before = direct_store ? s.storage->packet_decode_records() : 0;
  if (s.native_start[expert] != absent) {
    ++s.counters.requests;
    ++s.counters.full_hits;
    s.counters.chunk_lookups += e.records.size();
    s.counters.chunk_hits += e.records.size();
    ++s.counters.native_hits;
    if (canonical && s.config.packed_fp4) {
      const size_t slot = s.free_execution_slot();
      if (slot == absent) { ++s.counters.backpressure; return {}; }
      const auto started = std::chrono::steady_clock::now();
      try { s.storage->native_to_execution(slot, s.native_start[expert]); }
      catch (...) { s.counters.poisoned = true; throw; }
      if (!s.memory.native_mx_image) {
        ++s.counters.canonical_unpacks;
        s.counters.canonical_unpack_bytes += s.full.useful_bytes;
        s.counters.canonical_unpack_enqueue_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
      }
      s.execution_busy[slot] = true;
      ++s.counters.active_execution_slots;
      s.counters.peak_execution_slots = std::max(s.counters.peak_execution_slots, s.counters.active_execution_slots);
      return ExpertExecutionLease(state_, slot);
    }
    ++s.counters.direct_native_hits;
    ++s.counters.active_native_leases;
    return ExpertExecutionLease(state_, expert, s.storage->cache_data(s.native_start[expert]));
  }
  const size_t slot = s.free_execution_slot();
  if (slot == absent) { ++s.counters.backpressure; return {}; }
  size_t hits = 0;
  for (const auto r : e.records) hits += s.slots[r] != absent;
  // Initial support covers complete misses. Partial cache views continue to
  // use reconstruction so later admissions cannot invalidate their sources.
  const auto& chunk = chunk_layout();
  chunk_direct &= hits == 0 && s.storage->supports_chunk_direct() &&
      chunk.intermediate_size % 64 == 0 &&
      (chunk.intermediate_size & (chunk.intermediate_size-1)) == 0 && s.full.intermediate_size % chunk.intermediate_size == 0 &&
      e.records.size() <= s.config.reads.buffers / 2;
  std::vector<const uint8_t*> chunk_sources;
  if (chunk_direct) chunk_sources.reserve(e.records.size());
  if (hits < e.records.size()) s.all_observed_full = false;
  ++s.counters.requests;
  s.counters.chunk_lookups += e.records.size();
  s.counters.chunk_hits += hits;
  if (hits == e.records.size()) ++s.counters.full_hits;
  else if (hits) ++s.counters.partial_hits;
  const auto reconstruction_started = std::chrono::steady_clock::now();
  const auto wait_before = s.counters.read_wait_ns;
  uint64_t cached_bytes = 0, staged_bytes = 0;
  try {
    if (hits == e.records.size() && !s.memory.compressed_packet_pool() && !s.counters.active_native_leases && s.storage->cache_data(0) &&
        !(canonical && s.config.packed_fp4)) {
      s.pack_native(expert, slot);
      ++s.counters.native_hits;
      ++s.counters.direct_native_hits;
      ++s.counters.active_native_leases;
      return ExpertExecutionLease(state_, expert, s.storage->cache_data(s.native_start[expert]));
    }
    std::optional<ResidencyPlan> admission;
    std::vector<size_t> previous;
    if (hits < e.records.size() && !s.counters.active_native_leases) {
      auto plan = s.planner->propose_admission(expert);
      if (plan.chunks[expert] > s.planner->current().chunks[expert]) {
        previous = s.planner->current().chunks;
        admission = std::move(plan);
        // Earlier executions own independent reconstruction slots. The backend
        // orders writes after readers of the persistent slots being reused.
        s.storage->order_mutations();
        s.evict(*admission, slot);
      }
    }
    s.storage->begin_execution(slot);
    // Keep a bounded window of missing chunks in flight. Staging leases remain
    // live until their individual copy fences complete, even across acquire().
    // Wait for one buffer only when the read window cannot make progress.
    struct PendingRead {
      size_t chunk;
      std::shared_ptr<ReadTicket> ticket;
      std::chrono::steady_clock::time_point started;
    };
    std::deque<PendingRead> pending_reads;
    size_t next_chunk = 0;
    const auto drain_copies = [&] {
      s.reap_copies(true);
    };
    const auto fill_window = [&] {
      s.reap_copies();
      const size_t reserved = s.prefetched.size() + s.pending_copies.size() + s.direct_staging_count();
      const size_t ahead = s.config.reads.buffers > reserved ? s.config.reads.buffers - reserved : 0;
      size_t fresh = 0;
      for (const auto& pending : pending_reads)
        fresh += !s.prefetched.contains(e.records[pending.chunk]);
      while (next_chunk < e.records.size()) {
        if (s.slots[e.records[next_chunk]] != absent) { ++next_chunk; continue; }
        // Coalescing a speculative ticket needs no additional staging.
        const bool shared = s.prefetched.contains(e.records[next_chunk]);
        if (!shared && fresh >= ahead) break;
        const auto started = std::chrono::steady_clock::now();
        auto ticket = s.reads->request(e.records[next_chunk], ReadPriority::kDemand);
        if (!ticket) break;
        pending_reads.push_back({next_chunk++, std::move(ticket), started});
        fresh += !shared;
      }
    };
    for (size_t chunk = 0; chunk < e.records.size(); ++chunk) {
      const size_t r = e.records[chunk];
      const auto& record = s.store->records()[r];
      if (s.slots[r] != absent) {
        s.storage->assemble(slot, record, s.slots[r], {});
        cached_bytes += record.layout.useful_bytes;
      } else {
        fill_window();
        if (pending_reads.empty() && !s.pending_copies.empty()) {
          drain_copies();
          fill_window();
        }
        std::shared_ptr<ReadTicket> queued;
        std::chrono::steady_clock::time_point queued_at;
        if (!pending_reads.empty() && pending_reads.front().chunk == chunk) {
          queued = std::move(pending_reads.front().ticket);
          queued_at = pending_reads.front().started;
          pending_reads.pop_front();
        }
        s.reap_copies();
        s.pending_copy = s.read(r, std::move(queued), queued_at);
        auto& readers = chunk_direct ? s.direct_reads[slot] : s.pending_copies;
        readers.push_back(std::move(s.pending_copy));
        next_chunk = std::max(next_chunk, chunk + 1);
        const auto bytes = readers.back()->bytes().first(record.layout.allocation_bytes);
        if (chunk_direct) chunk_sources.push_back(s.storage->staging_data(bytes));
        else s.storage->assemble(slot, record, std::nullopt, bytes);
        const bool retain_demand = admission && record.key.chunk < admission->chunks[expert];
        if (retain_demand) {
          if (s.free_slots.empty()) throw std::logic_error("expert cache: demand admission has no validated slot");
          const auto destination = s.free_slots.back();
          if (s.memory.packet_native_admission) s.storage->execution_to_native(slot, destination);
          else s.retain_payload(r, destination, bytes);
          // Reserve each destination immediately, but do not publish the
          // planner's new residency until every copy has been ordered below.
          s.remove_free_slot(destination);
          s.slots[r] = destination;
          s.slot_records[destination] = r;
          if (s.memory.compressed_packet_pool()) s.packet_resident_payload_bytes += bytes.size();
          else if (s.memory.native_mx_image) s.set_native_start(expert, destination);
          s.counters.retained_bytes += s.memory.packet_native_admission ? s.memory.packet_native_bytes : bytes.size();
        }
        s.counters.demand_bytes += record.layout.record_bytes;
        staged_bytes += record.layout.useful_bytes;
      }
    }
    if (chunk_direct) s.storage->bind_chunk_sources(slot, chunk_sources);
    s.reap_copies();
    if (admission) {
      // Publish the admitted prefix after all demand copies are ordered; the
      // backend fences consumers before they can read these addresses,
      // without a second storage read. Whole policy remains all-or-nothing.
      s.planner->commit_admission(expert, *admission);
      s.count_transition(*admission, previous);
      ++s.counters.demand_admissions;
      s.counters.demand_admission_bytes += admission->load_bytes;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - reconstruction_started).count();
    const auto waited = s.counters.read_wait_ns - wait_before;
    const auto wall_ns = static_cast<uint64_t>(std::max<int64_t>(elapsed, 0));
    s.counters.reconstruction_wall_ns += wall_ns > waited ? wall_ns - waited : 0;
    s.counters.cached_copy_bytes += cached_bytes;
    if (s.memory.packet_native_bytes) {
      if (hits) ++s.counters.packet_hit_decodes;
      else ++s.counters.packet_miss_decodes;
    }
    if (direct_store)
      (prefill ? s.counters.packet_fallback_prefill_expansions : s.counters.packet_fallback_decode_expansions)
          += s.storage->packet_decode_records() - expansions_before;
    if (chunk_direct) {
      ++s.counters.chunk_direct_executions;
      s.counters.chunk_direct_bytes += staged_bytes;
    } else s.counters.staged_copy_bytes += staged_bytes;
    s.counters.execution_zero_bytes += s.storage->execution_zero_bytes_per_begin();
    s.execution_busy[slot] = true;
    ++s.counters.active_execution_slots;
    s.counters.peak_execution_slots = std::max(s.counters.peak_execution_slots, s.counters.active_execution_slots);
    return ExpertExecutionLease(state_, slot, chunk_direct);
  } catch (...) { s.counters.poisoned = true; throw; }
}
size_t ExpertCache::packet_prefill_group_size(std::span<const size_t> remaining, size_t wave_capacity,
    size_t resident_prefix, bool ready_groups, bool ready_prefill) const {
  if (resident_prefix > remaining.size() || !wave_capacity)
    throw std::invalid_argument("expert cache: invalid packet prefill group bounds");
  if (resident_prefix) return resident_prefix;
  const size_t limit = std::min(wave_capacity, remaining.size());
  if (!limit || (!ready_groups && !ready_prefill)) return limit;
  // Ready groups wait for the head alone if it is late. Normal ready-prefill
  // includes the head and any ready successors. Neither skips a cold demand.
  const auto scan = remaining.first(ready_groups ? limit + std::min(limit, remaining.size()-limit) : limit);
  const auto first = scan.begin() + (ready_groups ? 0 : 1);
  const auto end = std::find_if_not(first, scan.end(), [&](size_t e) { return demand_ready(e); });
  return std::clamp<size_t>(end - scan.begin(), 1, limit);
}
void ExpertCache::execute_resident_packets(std::span<const size_t> selected,
    const std::function<void(std::span<const PacketSource>)>& execute) {
  auto& s = *state_;
  s.check();
  if (s.memory.packet_direct != PacketDirect::kB12x)
    throw std::invalid_argument("expert cache: resident packet group requires direct b12x");
  if (s.counters.active_execution_slots || s.counters.active_native_leases)
    throw std::logic_error("expert cache: resident packet group requires quiescent leases");
  if (selected.empty()) return;
  std::vector<PacketSource> sources;
  sources.reserve(selected.size());
  for (const size_t e : selected) {
    const auto& records = s.experts.at(e).records;
    if (s.planner->current().chunks[e] != 1 || records.size() != 1)
      throw std::logic_error("expert cache: incomplete resident packet group");
    sources.push_back(s.resident_packet(records.front()));
    if (!sources.back().data) throw std::logic_error("expert cache: missing committed packet binding");
  }
  s.counters.active_native_leases = selected.size();
  try {
    s.storage->join_cache_transfers();
    try { execute(sources); }
    catch (...) {
      // The callback can throw after submitting W13 or W2.
      s.storage->retire_native();
      throw;
    }
    s.storage->retire_native();
  } catch (...) {
    s.counters.active_native_leases = 0;
    s.counters.poisoned = true;
    throw;
  }
  s.counters.active_native_leases = 0;
  s.counters.requests += selected.size();
  s.counters.full_hits += selected.size();
  s.counters.chunk_lookups += selected.size();
  s.counters.chunk_hits += selected.size();
  s.counters.packet_direct_resident_experts += selected.size();
}
void ExpertCache::execute_ready(std::span<const size_t> selected,
    const std::function<void(std::span<const size_t>, std::span<const ExpertExecutionLease>)>& execute,
    ProjectionReads* projections, const ExecuteProjection& execute_projection, bool prefill, bool graph_layer,
    ReadyGrouping grouping, PacketDirect consumer) {
  auto& s = *state_;
  s.check();
  if (s.counters.active_execution_slots || s.counters.active_native_leases)
    throw std::logic_error("expert cache: ready batch requires quiescent leases");
  for (auto e : selected) s.expert_index(e);
  // A partial eviction may unpack a native donor. Give it independent scratch
  // so it cannot overwrite an expert which is awaiting admission below.
  const bool fractional = s.config.planner.policy == Policy::kAdaptiveFractional;
  const size_t capacity = s.memory.execution_slots - (fractional ? 1 : 0);
  const bool packets = s.memory.compressed_packet_pool();
  const bool complete_wave = grouping == ReadyGrouping::kCompletePacketWave;
  const bool encoded = consumer != PacketDirect::kOff;
  if (encoded && (s.memory.packet_direct != consumer || projections ||
      (complete_wave && selected.size() > s.config.reads.buffers)))
    throw std::invalid_argument("expert cache: invalid direct packet wave");
  if (complete_wave && (!packets || graph_layer || projections || selected.size() > capacity))
    throw std::invalid_argument("expert cache: complete packet wave requires independent scratch for every input");
  if (projections && (!execute_projection || selected.size() > capacity ||
      !std::equal(selected.begin(), selected.end(), projections->experts.begin(), projections->experts.end())))
    throw std::logic_error("expert cache: projection reservation no longer matches the missing experts");
  if (!capacity) {
    for (size_t i = 0; i < selected.size(); ++i) {
      auto lease = acquire(selected[i], true, false, prefill);
      execute(std::span<const size_t>(&i, 1), std::span<const ExpertExecutionLease>(&lease, 1));
    }
    return;
  }
  static const int direct_native_admission = [] {
    const char* value = std::getenv("DGPP_EXPERT_DIRECT_NATIVE_ADMISSION");
    return value ? std::atoi(value) : 0;
  }();
  struct Job { size_t input, expert, slot, remaining = 0; bool launched = false; size_t extent = absent; };
  struct Read { size_t job, record; std::shared_ptr<ReadTicket> ticket;
    std::chrono::steady_clock::time_point started; };
  const auto started = std::chrono::steady_clock::now();
  const auto waited_before = s.counters.read_wait_ns;
  const bool count_fallbacks = s.memory.packet_direct != PacketDirect::kOff && !encoded;
  const auto expansions_before = count_fallbacks ? s.storage->packet_decode_records() : 0;
  // Decode all original hits before an earlier miss can evict one from a
  // later scratch wave. Misses keep their original demand order. Callbacks
  // still receive indices into the caller's selection.
  std::vector<size_t> input_order, ordered_experts;
  const auto resident = [&](size_t e) { return s.slots[s.experts[e].records.front()] != absent; };
  if (packets && selected.size() > capacity && !std::is_partitioned(selected.begin(), selected.end(), resident)) {
    input_order.resize(selected.size());
    std::iota(input_order.begin(), input_order.end(), size_t{0});
    std::stable_partition(input_order.begin(), input_order.end(), [&](size_t i) { return resident(selected[i]); });
    ordered_experts.reserve(selected.size());
    for (const auto i : input_order) ordered_experts.push_back(selected[i]);
    selected = ordered_experts;
  }
  try {
    for (size_t base = 0; base < selected.size(); base += capacity) {
      const size_t count = std::min(capacity, selected.size() - base);
      std::vector<Job> jobs;
      std::vector<ExpertExecutionLease> leases;
      std::vector<std::pair<size_t, size_t>> missing;
      std::vector<ExpertCacheStorage::Assembly> packet_hits;
      jobs.reserve(count); leases.reserve(count);
      if (!projections && group_reads_enabled()) (void)prime_group(selected.subspan(base, count), prefill);
      // Snapshot every resident source before any admission can evict it.
      for (size_t j = 0; j < count; ++j) {
        const size_t e = selected[base+j];
        const size_t slot = complete_wave ? s.free_execution_slot() : j;
        jobs.push_back({input_order.empty() ? base+j : input_order[base+j], e, slot});
        PacketSource source;
        s.execution_packed[slot] = false;
        if (!encoded) {
          s.storage->begin_execution(slot);
          s.counters.execution_zero_bytes += s.storage->execution_zero_bytes_per_begin();
        }
        size_t hits = 0;
        if (s.native_start[e] != absent) {
          s.storage->native_to_execution(slot, s.native_start[e]);
          hits = s.experts[e].records.size();
          ++s.counters.native_hits;
          if (!s.memory.native_mx_image) {
            ++s.counters.canonical_unpacks;
            s.counters.canonical_unpack_bytes += s.full.useful_bytes;
          }
        } else for (const auto r : s.experts[e].records) {
          if (s.slots[r] != absent) {
            if (encoded) source = s.resident_packet(r);
            else if (packets) packet_hits.push_back({slot, &s.store->records()[r], s.slots[r], {}});
            else s.storage->assemble(slot, s.store->records()[r], s.slots[r], {});
            if (!encoded) s.counters.cached_copy_bytes += s.store->records()[r].layout.useful_bytes;
            ++hits;
          } else {
            missing.emplace_back(j, r);
            ++jobs.back().remaining;
          }
        }
        ++s.counters.requests;
        s.counters.chunk_lookups += s.experts[e].records.size();
        s.counters.chunk_hits += hits;
        if (hits == s.experts[e].records.size()) ++s.counters.full_hits;
        else { s.all_observed_full = false; if (hits) ++s.counters.partial_hits; }
        s.execution_busy[slot] = true;
        ++s.counters.active_execution_slots;
        s.counters.peak_execution_slots = std::max(s.counters.peak_execution_slots, s.counters.active_execution_slots);
        leases.push_back(ExpertExecutionLease(state_, slot));
        leases.back().packet_ = source;
      }
      if (!packet_hits.empty()) {
        s.storage->assemble_many(packet_hits);
        s.counters.packet_hit_decodes += packet_hits.size();
      }
      if (encoded && complete_wave) {
        // A grouped consumer needs every mapped source simultaneously. Reclaim
        // unrelated tickets only when they occupy a required staging credit.
        const auto unrelated_ticket = [&](const auto& item) {
          return std::none_of(missing.begin(), missing.end(), [&](auto m) { return item.first == m.second; });
        };
        size_t unrelated = std::count_if(s.prefetched.begin(), s.prefetched.end(), unrelated_ticket);
        for (auto it = s.prefetched.begin(); missing.size() + unrelated > s.config.reads.buffers;) {
          if (unrelated_ticket(*it)) {
            it = s.prefetched.erase(it);
            --unrelated;
          } else ++it;
        }
      }
      // The prefill caller also primes experts beyond this one segment group.
      // Keep those tickets through resident work. Demand reclaims one credit
      // only when a later reservation would otherwise obstruct its read.
      for (auto it = s.prefetched.begin(); !complete_wave && it != s.prefetched.end();) {
        if (std::none_of(missing.begin(), missing.end(), [&](const auto& m) { return m.second == it->first; }) &&
            !(group_reads_enabled() && std::any_of(selected.begin()+base+count, selected.end(), [&](size_t e) {
              return std::find(s.experts[e].records.begin(), s.experts[e].records.end(), it->first) != s.experts[e].records.end();
            })))
          it = s.prefetched.erase(it);
        else ++it;
      }
      // Keep each mapped source through its callback and retention decision.
      // A rolling wave that cannot hold all of these sources still uses scratch.
      const bool eligible = !packets && s.config.mapped_native_decode && s.memory.native_mx_image &&
          !prefill && !projections && s.storage->supports_mapped_native();
      const bool map_wave = eligible && s.prefetched.size() +
          std::count_if(missing.begin(), missing.end(), [&](const auto& item) {
            return !s.prefetched.contains(item.second);
          }) <= s.config.reads.buffers;
      std::vector<Read> pending;
      std::vector<ExpertCacheStorage::Assembly> ready_assemblies;
      ready_assemblies.reserve(s.config.reads.buffers);
      size_t next = 0, launched = 0, next_packet_admission = 0;
      std::optional<ResidencyPlan> early_plan;
      std::optional<ResidencyPlanner::AdmissionWave> wave_plan;
      size_t early_extent = absent;
      bool try_wave = direct_native_admission == 2 && s.memory.native_mx_image && !prefill &&
          !projections && count > 1 && missing.size() == count;
      const bool plan_during_read = !packets && direct_native_admission == 2 && !prefill && !projections &&
          !fractional && !s.config.planner.learn_load_cost && s.config.packed_fp4 &&
          selected.size() == 1 && jobs.front().remaining == s.experts[jobs.front().expert].records.size();
      const auto drain = [&] { s.reap_copies(true); };
      const auto launch_ready = [&] {
        if (complete_wave && std::any_of(jobs.begin(), jobs.end(), [](const Job& j) { return j.remaining; })) return;
        // Contiguous completed runs need no additional lease ownership.
        for (size_t j = 0; j < jobs.size();) {
          if (jobs[j].remaining || jobs[j].launched) { ++j; continue; }
          const size_t first = j;
          std::vector<size_t> inputs;
          while (j < jobs.size() && !jobs[j].remaining && !jobs[j].launched) {
            inputs.push_back(jobs[j].input); jobs[j++].launched = true; ++launched;
          }
          for (size_t k = first; !packets && !map_wave && k < j; ++k)
            if (jobs[k].extent != absent) {
              if (!s.memory.native_mx_image) s.storage->execution_to_native(k, jobs[k].extent);
              leases[k].prepared_extent_ = jobs[k].extent;
              if (!s.storage->cache_data(jobs[k].extent))
                throw std::logic_error("expert cache: missing packed admission destination");
            }
          bool reads_pool = false;
          if (encoded) {
            for (size_t k = first; k < j; ++k) reads_pool |= s.direct_reads[jobs[k].slot].empty();
            if (reads_pool) s.storage->join_cache_transfers();
          }
          execute(inputs, std::span<const ExpertExecutionLease>(leases).subspan(first, j-first));
          if (encoded) {
            if (reads_pool) s.storage->retire_native();
            for (size_t k = first; k < j; ++k) {
              const auto& owners = s.direct_reads[jobs[k].slot];
              if (owners.empty()) ++s.counters.packet_direct_resident_experts;
              else {
                s.storage->retire_staging_reader(owners.front()->bytes());
                ++s.counters.packet_direct_mapped_experts;
              }
            }
          }
          for (size_t k = first; !packets && !map_wave && k < j; ++k)
            if (jobs[k].extent != absent)
              s.storage->retire_native_extent(jobs[k].extent, s.experts[jobs[k].expert].records.size());
        }
      };
      if (projections) {
        if (projections->tickets.size() != 2 * missing.size())
          throw std::logic_error("expert cache: projection reservation size changed");
        std::vector<const uint8_t*> addresses(count);
        for (auto part : {ExpertProjection::kGateUp, ExpertProjection::kDown}) {
          const bool gate = part == ExpertProjection::kGateUp;
          size_t idx = 0;
          for (auto& job : jobs) {
            ready_assemblies.clear();
            for (const size_t r : s.experts[job.expert].records) {
              const auto& record = s.store->records()[r];
              auto ticket = std::move(projections->tickets[(gate ? 0 : missing.size()) + idx++]);
              if (gate) {
                const auto wait = std::chrono::steady_clock::now();
                s.pending_copies.push_back(ticket->wait());
                s.counters.read_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wait).count();
              } else {
                s.pending_copies.push_back(s.read(r, std::move(ticket), projections->queued));
                s.counters.demand_bytes += record.layout.record_bytes;
                s.counters.staged_copy_bytes += record.layout.useful_bytes;
              }
              ready_assemblies.push_back({job.slot, &record, std::nullopt,
                  s.pending_copies.back()->bytes().first(record.layout.allocation_bytes)});
            }
            addresses[job.slot] = s.storage->prepare_projection(job.slot, ready_assemblies, part);
            if (!gate) s.execution_packed[job.slot] = true;
          }
          if (gate) {
            const auto down = std::span(projections->tickets).subspan(missing.size());
            if (projections->delay_gate) {
              const auto wait = std::chrono::steady_clock::now();
              for (const auto& ticket : down) (void)ticket->wait();
              s.counters.read_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - wait).count();
            }
            projections->down_pending_at_gate = std::any_of(down.begin(), down.end(),
                [](const auto& t) { return !t->ready(); });
          }
          execute_projection(addresses, part);
        }
        launched = count;
      }
      while (launched < jobs.size()) {
        while (next < missing.size()) {
          const auto [j, r] = missing[next];
          if (s.memory.packet_native_bytes && pending.empty() && s.pending_copies.empty()) s.give_packet_demand_credit(r);
          const auto pref = s.prefetched.find(r);
          // Out-of-order packet completions retain their staging credit until
          // every earlier miss has made its admission decision.
          const size_t outstanding = packets ? next - next_packet_admission : pending.size();
          if (pref == s.prefetched.end() &&
              outstanding + s.pending_copies.size() + s.prefetched.size() >= s.config.reads.buffers) break;
          const auto queued = std::chrono::steady_clock::now();
          auto ticket = s.reads->request(r, ReadPriority::kDemand);
          if (pref != s.prefetched.end()) { ticket = std::move(pref->second.ticket); s.prefetched.erase(pref); }
          if (!ticket) break;
          pending.push_back({j, r, std::move(ticket), queued}); ++next;
        }
        // Submit demand I/O first. Fixed-cost decisions can then reserve
        // final destinations while the workers fill staging buffers.
        if (try_wave) {
          try_wave = false;
          if (next == missing.size())
            wave_plan = s.planner->propose_record_wave(selected.subspan(base, count));
          if (wave_plan) {
            if (!packets) ++s.counters.native_admission_waves;
            size_t free = s.free_slots.size();
            for (const auto& change : wave_plan->changes) {
              auto& job = jobs[change.input];
              if (change.victim) job.extent = s.slots[s.experts[*change.victim].records.front()];
              else if (free) job.extent = s.free_slots[--free];
              if (job.extent == absent) throw std::logic_error("expert cache: missing wave destination");
            }
          }
        }
        if (plan_during_read && !early_plan && next == missing.size()) {
          const auto e = jobs.front().expert;
          early_plan = s.planner->propose_admission(e);
          if (early_plan->chunks[e]) {
            s.evict(*early_plan);
            early_extent = s.free_native_extent(s.experts[e].records.size());
            jobs.front().extent = early_extent;
          }
        }
        bool consumed = false;
        ready_assemblies.clear();
        for (size_t i = 0; i < pending.size();) {
          if (!pending[i].ticket->ready()) { ++i; continue; }
          auto read = std::move(pending[i]);
          pending.erase(pending.begin()+i);
          const auto& record = s.store->records()[read.record];
          s.pending_copy = s.read(read.record, std::move(read.ticket), read.started);
          const size_t slot = jobs[read.job].slot;
          if (map_wave) {
            s.direct_reads[slot].push_back(std::move(s.pending_copy));
            leases[slot].mapped_record_ = read.record;
            ++s.counters.mapped_native_first_uses;
          } else {
            auto& owners = packets ? s.direct_reads[slot] : s.pending_copies;
            owners.push_back(std::move(s.pending_copy));
            const auto bytes = owners.back()->bytes().first(record.layout.allocation_bytes);
            if (encoded) leases[read.job].packet_ = {s.storage->staging_data(bytes), bytes.size()};
            else if (!packets && s.memory.native_mx_image && jobs[read.job].extent != absent)
              s.storage->retain(jobs[read.job].extent, bytes);
            else
              ready_assemblies.push_back({slot, &record, std::nullopt, bytes});
            if (!encoded) s.counters.staged_copy_bytes += record.layout.useful_bytes;
          }
          s.counters.demand_bytes += record.layout.record_bytes;
          if (!encoded && s.memory.packet_native_bytes) ++s.counters.packet_miss_decodes;
          --jobs[read.job].remaining;
          consumed = true;
        }
        s.storage->assemble_many(ready_assemblies);
        if (packets) {
          launch_ready();
          // Compute may start on any completed miss. Residency decisions,
          // including tied victims and cooldown, belong to demand order.
          // A complete group with all reads in flight can publish its first
          // consumer before retaining. A rolling read still releases credits.
          while ((!complete_wave || launched || (!encoded && next < missing.size())) && next_packet_admission < missing.size()) {
            const auto [j, r] = missing[next_packet_admission];
            const auto& job = jobs[j];
            auto& owners = s.direct_reads[job.slot];
            if (owners.empty()) break;
            const auto bytes = owners.front()->bytes().first(s.store->records()[r].layout.allocation_bytes);
            if (!wave_plan) s.admit_packet(job.expert, bytes);
            else if (job.extent != absent) s.retain_payload(r, job.extent, bytes);
            s.pending_copies.push_back(std::move(owners.front()));
            owners.clear();
            ++next_packet_admission;
          }
        }
        if (group_reads_enabled() && next == missing.size() && base+count < selected.size()) {
          const auto following = selected.subspan(base+count, std::min(capacity, selected.size()-base-count));
          size_t fresh = 0;
          for (const auto e : following) for (const auto r : s.experts[e].records)
            fresh += s.slots[r] == absent && !s.prefetched.contains(r);
          // Current rolling reads may be queued without destinations. Leave
          // credits for all of them, not just buffers already held physically.
          const size_t promised = pending.size() + s.pending_copies.size() +
              s.direct_staging_count() + s.prefetched.size();
          if (promised <= s.config.reads.buffers && fresh <= s.config.reads.buffers-promised)
            (void)prime_group(following, prefill);
        }
        if (!packets) launch_ready();
        if (launched == jobs.size()) break;
        if (consumed) continue;
        if (!s.pending_copies.empty()) { drain(); continue; }
        if (pending.empty()) throw std::runtime_error("expert cache: ready batch read backpressure");
        std::vector<std::shared_ptr<ReadTicket>> tickets;
        for (const auto& r : pending) tickets.push_back(r.ticket);
        const auto wait = std::chrono::steady_clock::now();
        (void)s.reads->wait_any(tickets);
        s.counters.read_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wait).count();
      }
      s.reap_copies();
      if (wave_plan) {
        // Donor readers were retired before the wave; retain() orders reuse
        // of the physical destination. Publish only after all first uses and
        // payload writes have been submitted. No second residency scan.
        for (const auto& change : wave_plan->changes) {
          const auto& job = jobs[change.input];
          const auto slot = job.extent;
          if (map_wave) s.retain_mapped(job.slot, slot, graph_layer);
          if (change.victim) {
            const auto victim = s.experts[*change.victim].records.front();
            s.slots[victim] = absent;
            if (packets) {
              s.packet_resident_payload_bytes -= s.store->records()[victim].layout.allocation_bytes;
              s.packet_changed(*change.victim);
            }
            else s.set_native_start(*change.victim, absent);
            ++s.counters.demotions;
            ++s.counters.evictions;
            s.counters.demotion_bytes += s.memory.cache_slot_bytes;
          } else s.remove_free_slot(slot);
          const auto record = s.experts[job.expert].records.front();
          s.slots[record] = slot;
          s.slot_records[slot] = record;
          const auto retained = s.memory.packet_native_admission ? s.memory.packet_native_bytes :
              s.store->records()[record].layout.allocation_bytes;
          if (packets) s.packet_resident_payload_bytes += retained;
          else s.set_native_start(job.expert, slot);
          ++s.counters.promotions;
          ++s.counters.demand_admissions;
          s.counters.retained_bytes += retained;
          s.counters.promotion_bytes += s.memory.cache_slot_bytes;
          s.counters.demand_admission_bytes += s.memory.cache_slot_bytes;
        }
        s.storage->order_mutations();
        s.planner->commit_record_wave(*wave_plan);
        continue;
      }
      if (packets) continue;
      // Publish the reserved extent or retain from the complete scratch after
      // execution has been submitted. Both paths reuse the demand reads.
      for (const auto& job : jobs) {
        auto plan = early_plan ? std::move(*early_plan) : s.planner->propose_admission(job.expert);
        const auto previous = s.planner->current().chunks;
        if (plan.chunks[job.expert] <= previous[job.expert]) continue;
        if (!early_plan) s.evict(plan, fractional ? capacity : job.slot);
        // A wholly missing expert can be retained directly in the prepared
        // layout when eviction freed an aligned whole-expert extent. Its
        // canonical reconstruction is still live in this execution slot.
        // Fall back to independent chunk retention for fragmented space and
        // for all partial-residency admissions.
        const auto& records = s.experts[job.expert].records;
        size_t native_first = early_extent;
        const bool mapped = leases[job.slot].mapped_record_.has_value();
        if (mapped) {
          if (s.free_slots.empty()) throw std::logic_error("native admission has no free slot");
          if (native_first == absent) native_first = s.free_slots.back();
          s.retain_mapped(job.slot, native_first, graph_layer);
        } else if (!early_plan && direct_native_admission && s.config.packed_fp4 && !fractional &&
            previous[job.expert] == 0 && plan.chunks[job.expert] == records.size())
          native_first = s.free_native_extent(records.size());
        if (native_first != absent) {
          if (!mapped && early_extent == absent) {
            if (s.execution_packed[job.slot] &&
                s.storage->packed_execution_to_native(job.slot, native_first))
              ++s.counters.direct_native_packed_copies;
            else
              s.storage->execution_to_native(job.slot, native_first);
          }
          s.storage->order_mutations();
          for (size_t c = 0; c < records.size(); ++c) {
            const auto r = records[c];
            const size_t slot = native_first + c;
            s.remove_free_slot(slot); s.slots[r] = slot; s.slot_records[slot] = r;
            s.counters.retained_bytes += s.memory.packet_native_admission ? s.memory.packet_native_bytes :
                s.store->records()[r].layout.allocation_bytes;
          }
          s.set_native_start(job.expert, native_first);
          if (!s.memory.native_mx_image) {
            ++s.counters.native_packs;
            s.counters.native_layout_copy_bytes += s.full.allocation_bytes;
          } else if (!mapped && early_extent == absent) {
            s.counters.native_layout_copy_bytes += s.memory.cache_slot_bytes;
          }
        } else {
          for (size_t c = previous[job.expert]; c < plan.chunks[job.expert]; ++c) {
            const auto r = records[c];
            if (s.free_slots.empty()) throw std::logic_error("expert cache: ready admission slot missing");
            const size_t slot = s.free_slots.back();
            s.storage->unpack_native_chunk(job.slot, s.store->records()[r], slot);
            if (s.memory.native_mx_image) s.set_native_start(job.expert, slot);
            s.remove_free_slot(slot); s.slots[r] = slot; s.slot_records[slot] = r;
            s.counters.retained_bytes += s.memory.packet_native_admission ? s.memory.packet_native_bytes :
                s.store->records()[r].layout.allocation_bytes;
          }
          s.storage->order_mutations();
        }
        s.planner->commit_admission(job.expert, plan);
        s.count_transition(plan, previous);
        ++s.counters.demand_admissions;
        s.counters.demand_admission_bytes += plan.load_bytes;
      }
    }
    if (count_fallbacks) {
      const auto records = s.storage->packet_decode_records() - expansions_before;
      (prefill ? s.counters.packet_fallback_prefill_expansions : s.counters.packet_fallback_decode_expansions)
          += records;
      if (graph_layer) s.counters.packet_fallback_service_expansions += records;
    }
    const auto wall = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count());
    const auto waited = s.counters.read_wait_ns - waited_before;
    s.counters.reconstruction_wall_ns += wall > waited ? wall - waited : 0;
  } catch (...) { s.counters.poisoned = true; throw; }
}
bool ExpertCache::prepare_resident(std::span<const size_t> experts) {
  auto& s = *state_;
  s.check();
  if (s.counters.active_execution_slots || s.counters.active_native_leases)
    throw std::logic_error("expert cache: native preparation requires quiescent readers");
  if (s.memory.compressed_packet_pool()) return false;
  for (const auto e : experts) {
    s.expert_index(e);
    if (s.planner->current().chunks[e] != s.experts[e].records.size()) return false;
  }
  if (experts.empty() || !s.storage->cache_data(0)) return false;
  try {
    for (const auto e : experts) if (s.native_start[e] == absent) s.pack_native(e, 0);
  } catch (...) { s.counters.poisoned = true; throw; }
  return true;
}
void ExpertCache::release_native_leases(std::span<ExpertExecutionLease> leases) {
  auto& s = *state_;
  s.check_thread();
  for (const auto& lease : leases)
    if (lease.state_.get() != state_.get() || !lease.native_data_)
      throw std::invalid_argument("expert cache: grouped release requires this cache's native leases");
  if (leases.empty()) return;
  try {
    std::vector<std::pair<size_t, size_t>> extents;
    extents.reserve(leases.size());
    for (const auto& lease : leases)
      extents.emplace_back(s.native_start[lease.slot_], s.experts[lease.slot_].records.size());
    s.storage->retire_native_extents(extents);
  }
  catch (...) { s.counters.poisoned = true; throw; }
  for (auto& lease : leases) { lease.state_.reset(); lease.native_data_ = nullptr; }
  s.counters.active_native_leases -= leases.size();
}
size_t ExpertCache::prefetch(size_t expert) {
  auto& s = *state_;
  s.check();
  s.expert_index(expert);
  if (!s.background_allowed()) { ++s.counters.prefetches_deferred; return 0; }
  size_t accepted = 0;
  for (auto record : s.experts[expert].records) {
    if (s.slots[record] != absent || s.prefetched.contains(record)) continue;
    if (s.prefetched.size() >= s.config.reads.buffers - 1) break;
    auto ticket = s.reads->request(record, ReadPriority::kPrefetch);
    if (!ticket) break;
    s.prefetched.emplace(record, ExpertCacheState::QueuedRead{std::move(ticket), {}});
    ++accepted;
  }
  return accepted;
}
bool early_demand_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_EXPERT_EARLY_DEMAND");
    return !value || std::atoi(value) != 0;
  }();
  return enabled;
}
bool ready_worker_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_EXPERT_READY_WORKER");
    return value && std::atoi(value) != 0;
  }();
  return enabled;
}
void ExpertCache::set_demand_window(bool active) noexcept {
  state_->reads->set_demand_window(active);
}
bool group_reads_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_EXPERT_GROUP_READS");
    return !value || std::atoi(value) != 0;
  }();
  return enabled;
}
size_t ExpertCache::demand_group_capacity() const {
  const auto& s = *state_;
  const size_t chunks = std::max<size_t>(1, s.experts.front().records.size());
  return std::max<size_t>(1, std::min(s.memory.execution_slots / 2,
                                    s.config.reads.buffers / (2*chunks)));
}
ProjectionReads ExpertCache::prime_projections(std::span<const int32_t> ids,
    std::span<const size_t> mapping) {
  auto& s = *state_;
  s.check();
  if (s.config.planner.policy != Policy::kWholeExpert || !s.storage->supports_projection_reads()) return {};
  std::array<bool, 384> selected{};
  if (mapping.size() > selected.size()) return {};
  for (const int id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= mapping.size())
      throw std::out_of_range("expert cache: projection route ID");
    selected[id] = true;
  }
  ProjectionReads result;
  std::vector<size_t> records;
  for (size_t id = 0; id < mapping.size(); ++id) {
    if (!selected[id]) continue;
    const auto e = mapping[id];
    s.expert_index(e);
    const auto& chunks = s.experts[e].records;
    const size_t resident = s.planner->current().chunks[e];
    if (resident == chunks.size()) continue;
    if (resident || result.experts.size() == s.memory.execution_slots ||
        records.size() + chunks.size() > s.config.reads.buffers / 2) return {};
    for (const auto r : chunks)
      if (s.slots[r] != absent || s.prefetched.contains(r)) return {};
    result.experts.push_back(e);
    records.insert(records.end(), chunks.begin(), chunks.end());
  }
  if (records.empty()) return {};
  s.reap_copies();
  result.queued = std::chrono::steady_clock::now();
  result.tickets = s.reads->reserve_projections(records);
  if (result.tickets.empty()) return {};
  return result;
}
size_t ExpertCache::prime_group(std::span<const size_t> selected, bool prefill) {
  auto& s = *state_;
  s.check();
  s.reap_copies();
  std::vector<size_t> records;
  for (size_t i = 0; i < selected.size(); ++i) {
    const auto e = selected[i];
    s.expert_index(e);
    if (std::find(selected.begin(), selected.begin()+i, e) != selected.begin()+i) continue;
    for (const auto r : s.experts[e].records)
      if (s.slots[r] == absent) records.push_back(r);
  }
  if (records.empty()) return 0;
  auto tickets = s.reads->reserve_demand(records, prefill);
  if (tickets.empty()) return 0;
  const auto started = std::chrono::steady_clock::now();
  size_t fresh = 0;
  for (size_t j = 0; j < records.size(); ++j) {
    const auto [it, added] = s.prefetched.try_emplace(records[j],
        ExpertCacheState::QueuedRead{std::move(tickets[j]), started});
    fresh += added;
    if (!added && it->second.demanded_at == std::chrono::steady_clock::time_point{})
      it->second.demanded_at = started;
  }
  return fresh;
}
size_t ExpertCache::prime_demand(std::span<const int32_t> ids, std::span<const size_t> mapping, bool prefill) {
  auto& s = *state_;
  s.check();
  std::array<bool,384> selected{};
  if (mapping.size() > selected.size()) return 0;
  for (const auto id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= mapping.size())
      throw std::out_of_range("expert cache: early route ID");
    selected[id] = true;
  }
  if (group_reads_enabled()) {
    std::array<size_t,384> group{};
    size_t count = 0;
    const size_t capacity = demand_group_capacity();
    for (size_t id = 0; id < mapping.size() && count < capacity; ++id) {
      if (!selected[id]) continue;
      const auto e = mapping[id];
      s.expert_index(e);
      if (s.planner->current().chunks[e] != s.experts[e].records.size()) group[count++] = e;
    }
    return prime_group(std::span<const size_t>(group).first(count), prefill);
  }
  size_t accepted = 0, issued_experts = 0;
  for (size_t id = 0; id < mapping.size() && issued_experts < 2; ++id) {
    if (!selected[id]) continue;
    const auto e = mapping[id];
    s.expert_index(e);
    if (s.planner->current().chunks[e] == s.experts[e].records.size()) continue;
    const size_t count = lookahead_demand(e);
    accepted += count;
    if (count) ++issued_experts;
    if (s.prefetched.size() + s.pending_copies.size() + s.direct_staging_count() >= s.config.reads.buffers / 2)
      break;
  }
  return accepted;
}
bool ExpertCache::demand_ready(size_t expert) const {
  const auto& s = *state_;
  s.check();
  s.expert_index(expert);
  if (s.native_start[expert] != absent) return true;
  for (auto record : s.experts[expert].records) {
    if (s.slots[record] != absent) continue;
    const auto it = s.prefetched.find(record);
    if (it == s.prefetched.end() || !it->second.ticket->ready()) return false;
  }
  return true;
}
size_t ExpertCache::lookahead_demand(size_t expert) {
  auto& s = *state_;
  s.check();
  s.expert_index(expert);
  s.reap_copies();
  const size_t limit = s.config.reads.buffers / 2;
  size_t accepted = 0;
  for (auto record : s.experts[expert].records) {
    if (s.slots[record] != absent || s.prefetched.contains(record)) continue;
    if (s.prefetched.size() + s.pending_copies.size() + s.direct_staging_count() >= limit) break;
    const auto started = std::chrono::steady_clock::now();
    auto ticket = s.reads->request(record, ReadPriority::kDemand);
    if (!ticket) break;
    s.prefetched.emplace(record, ExpertCacheState::QueuedRead{std::move(ticket), started});
    ++accepted;
  }
  return accepted;
}
CacheStats ExpertCache::stats() const {
  state_->check_thread();
  auto result = state_->counters;
  result.completion_wait_ns = state_->storage->completion_wait_ns();
  result.packet_decode_records = state_->storage->packet_decode_records();
  if (state_->memory.packet_pool.enabled()) {
    const auto usage = state_->storage->packet_pool()->usage();
    result.promotion_bytes = usage.placed_slot_bytes - state_->initial_packet_slot_bytes;
    result.demotion_bytes = usage.released_slot_bytes;
    result.demand_admission_bytes = usage.placed_slot_bytes - state_->nondemand_packet_slot_bytes;
  }
  return result;
}
ReadQueueStats ExpertCache::read_stats() const { return state_->reads->stats(); }
CacheTelemetry ExpertCache::telemetry() const {
  state_->check_thread();
  const auto& s = *state_;
  CacheTelemetry result;
  result.policy = s.config.planner.policy;
  result.io_mode = s.store->io_mode();
  result.cache = stats();
  result.queue = s.reads->stats();
  result.file = s.store->stats();
  result.memory = s.memory;
  result.pressure = s.pressure;
  // Each retained record occupies one pool slot, including chunks packed
  // into native expert extents. Only the execution thread mutates the pool.
  result.resident_chunks = s.memory.cache_slots - s.free_slots.size();
  result.resident_bytes = result.resident_chunks * s.memory.cache_slot_bytes;
  if (s.memory.packet_pool.enabled()) {
    result.packet_pool_usage = s.storage->packet_pool()->usage();
    result.resident_bytes = result.packet_pool_usage.resident_bytes;
  }
  result.packet_resident_payload_bytes = s.packet_resident_payload_bytes;
  result.packet_resident_native_bytes = result.resident_chunks * s.memory.packet_native_bytes;
  result.total_chunks = s.slots.size();
  return result;
}
void ExpertCache::require_execution_context(const void* context) const {
  state_->check();
  if (!state_->storage->accepts_execution_context(context))
    throw std::invalid_argument("expert cache: executor context differs from storage completion context");
}
void ExpertCache::release_execution_thread() {
  auto& s = *state_;
  s.check_thread();
  std::lock_guard lock(s.owner_mutex);
  if (s.counters.active_execution_slots || s.counters.active_native_leases || s.pending_copy)
    throw std::logic_error("expert cache: cannot hand off live execution leases or copies");
  try { s.storage->finish(); }
  catch (...) { s.counters.poisoned = true; throw; }
  s.pending_copies.clear();
  s.owner = {};
}
void ExpertCache::bind_execution_thread() {
  auto& s = *state_;
  std::lock_guard lock(s.owner_mutex);
  const auto current = std::this_thread::get_id();
  if (s.owner != std::thread::id{} && s.owner != current)
    throw std::logic_error("expert cache: previous execution thread must release ownership first");
  s.owner = current;
}
ExpertExecutionLease::ExpertExecutionLease(std::shared_ptr<ExpertCacheState> state, size_t slot, bool chunked)
    : state_(std::move(state)), slot_(slot), chunked_(chunked) {}
ExpertExecutionLease::ExpertExecutionLease(std::shared_ptr<ExpertCacheState> state, size_t expert, const uint8_t* data)
    : state_(std::move(state)), slot_(expert), native_data_(data) {}
ExpertExecutionLease::~ExpertExecutionLease() { release_noexcept(); }
ExpertExecutionLease::ExpertExecutionLease(ExpertExecutionLease&& other) noexcept
    : state_(std::move(other.state_)), slot_(other.slot_), native_data_(other.native_data_),
      mapped_record_(other.mapped_record_), prepared_extent_(other.prepared_extent_), packet_(other.packet_), chunked_(other.chunked_) {}
ExpertExecutionLease& ExpertExecutionLease::operator=(ExpertExecutionLease&& other) noexcept {
  if (this != &other) {
    release_noexcept();
    state_ = std::move(other.state_);
    slot_ = other.slot_;
    native_data_ = other.native_data_;
    mapped_record_ = other.mapped_record_;
    prepared_extent_ = other.prepared_extent_;
    packet_ = other.packet_;
    chunked_ = other.chunked_;
  }
  return *this;
}
const uint8_t* const* ExpertExecutionLease::chunk_sources() const {
  if (!state_ || !chunked_) throw std::logic_error("expert cache: not a chunk-direct lease");
  state_->check();
  return reinterpret_cast<const uint8_t* const*>(state_->storage->execution_data(slot_));
}
const uint8_t* ExpertExecutionLease::data() const {
  if (packet_.data) throw std::logic_error("expert cache: encoded lease requires a direct consumer");
  if (chunked_) throw std::logic_error("expert cache: chunk-direct lease has no contiguous payload");
  if (!state_) throw std::logic_error("expert cache: empty execution lease");
  state_->check();
  if (mapped_record_) {
    const auto& record = state_->store->records().at(*mapped_record_);
    const auto bytes = state_->direct_reads[slot_].front()->bytes().first(record.layout.allocation_bytes);
    state_->storage->assemble(slot_, record, std::nullopt, bytes);
  } else if (prepared_extent_ && state_->memory.native_mx_image)
    state_->storage->native_to_execution(slot_, *prepared_extent_);
  if (native_data_) return native_data_;
  if (!state_->memory.native_mx_image) return state_->storage->execution_data(slot_);
  const auto start = std::chrono::steady_clock::now();
  const auto* canonical = state_->storage->execution_data(slot_);
  ++state_->counters.canonical_unpacks;
  state_->counters.canonical_unpack_bytes += state_->full.useful_bytes;
  state_->counters.canonical_unpack_enqueue_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count();
  return canonical;
}
const uint8_t* ExpertExecutionLease::packed_data() const {
  if (packet_.data) throw std::logic_error("expert cache: encoded lease has no prepared weights");
  if (chunked_) throw std::logic_error("expert cache: chunk-direct lease has no packed payload");
  if (!state_) throw std::logic_error("expert cache: empty execution lease");
  state_->check();
  if (!state_->config.packed_fp4) throw std::logic_error("expert cache: packed layout is disabled");
  if (native_data_) return native_data_;
  if (mapped_record_) return state_->storage->staging_data(state_->direct_reads[slot_].front()->bytes());
  if (prepared_extent_) return state_->storage->cache_data(*prepared_extent_);
  try {
    const auto* data = state_->storage->packed_execution_data(slot_);
    state_->execution_packed[slot_] = true;
    return data;
  }
  catch (...) { state_->counters.poisoned = true; throw; }
}
PacketSource ExpertExecutionLease::packet_source() const {
  if (!state_ || !packet_.data || !packet_.bytes) throw std::logic_error("expert cache: not an encoded lease");
  state_->check();
  return packet_;
}
void ExpertExecutionLease::release() {
  if (!state_) return;
  auto state = state_;  // retain storage through the completion fence
  if (native_data_) state->release_native(slot_);
  else state->release_execution(slot_, packet_.data == nullptr);
  state_.reset();
}
void ExpertExecutionLease::release_noexcept() noexcept {
  if (!state_) return;
  try { release(); }
  catch (...) { state_->counters.poisoned = true; state_.reset(); }
}
}  // namespace dgpp::expert
