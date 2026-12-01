// Runtime integration probe: supply a native V2 image and its verified packet archive.
// The optional host reference exercises the same cache, I/O and lease ownership.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>

#include "loaders/expert_cache.hpp"
#include "loaders/mx_packet_format.hpp"
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
#include "loaders/mx_packet_codec.hpp"
#include "loaders/mx_direct_codec.hpp"
#else
#include "common/cuda_check.hpp"
#include "kernels/moe_mx_packet.hpp"
#include "kernels/moe_mxfp4_native.hpp"
#include "loaders/expert_cache_cuda.hpp"
#endif

// Force an inverted file completion in this executable only. Release the
// earlier read when the later expert's compute callback actually runs.
namespace {
std::atomic<off_t> held_read{-1};
std::mutex read_mutex;
std::condition_variable read_gate;
std::atomic<bool> read_timed_out{false};
void release_read() {
  { std::lock_guard lock(read_mutex); held_read.store(-1); }
  read_gate.notify_all();
}
}
extern "C" ssize_t pread(int fd, void* data, size_t size, off_t offset) {
  if (offset >= 0 && offset == held_read.load(std::memory_order_relaxed)) {
    std::unique_lock lock(read_mutex);
    if (!read_gate.wait_for(lock, std::chrono::seconds(5), [=] { return offset != held_read.load(); }))
      read_timed_out.store(true);
  }
  return ::syscall(SYS_pread64, fd, data, size, offset);
}

namespace {
using namespace dgpp;
using namespace dgpp::expert;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void prime_ready(ExpertCache& cache, std::span<const size_t> cold) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  do {
    cache.prime_group(cold, true);
    if (std::all_of(cold.begin(), cold.end(), [&](auto e) { return cache.demand_ready(e); })) return;
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline);
  throw std::runtime_error("prefill lookahead did not complete");
}

#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
struct ReferenceActivity {
  size_t max_resident_batch = 0, retentions = 0, staging_readers = 0, pool_readers = 0;
};
class ReferenceStorage final : public ExpertCacheStorage {
 public:
  ReferenceStorage(const StoreIdentity& id, CacheMemory memory, ReferenceActivity& activity)
      : id_(id), memory_(memory), activity_(activity), pool_(memory.cache_pool_bytes()),
        scratch_(memory.execution_slots * memory.execution_slot_bytes) {
    if (memory.packet_pool.enabled()) slots_.emplace(memory.packet_pool);
  }
  const CacheMemory& memory() const override { return memory_; }
  PacketPoolMap* packet_pool() override { return slots_ ? &*slots_ : nullptr; }
  const uint8_t* packet_binding(size_t slot, size_t n) const override {
    return pool_.data() + (slots_ ? slots_->source(slot, n) : slot * memory_.cache_slot_bytes);
  }
  const uint8_t* staging_data(std::span<const uint8_t> bytes) const override { return bytes.data(); }
  void retire_staging_reader(std::span<const uint8_t>) override { ++activity_.staging_readers; }
  void retire_native() override { ++activity_.pool_readers; }
  void retain(size_t slot, std::span<const uint8_t> bytes) override {
    ++activity_.retentions;
    require(slot < memory_.cache_slots, "retention outside pool");
    if (slots_) {
      slots_->retain(slot, bytes.size(), [&](uint64_t to, uint64_t from, uint32_t n) {
        std::memcpy(pool_.data()+to, pool_.data()+from, n);
      }, [&](uint64_t to) { std::memcpy(pool_.data()+to, bytes.data(), bytes.size()); });
      return;
    }
    auto* to = pool_.data() + slot * memory_.cache_slot_bytes;
    if (memory_.packet_native_admission) decode(bytes, to);
    else {
      require(bytes.size() <= memory_.cache_slot_bytes, "encoded pool overrun");
      std::copy(bytes.begin(), bytes.end(), to);
    }
  }
  void assemble(size_t slot, const StoreRecord& record, std::optional<size_t> resident,
                std::span<const uint8_t> bytes) override {
    if (resident && memory_.packet_native_admission) {
      native_to_execution(slot, *resident);
      return;
    }
    if (resident) {
      const auto n = record.layout.allocation_bytes;
      const auto offset = slots_ ? slots_->source(*resident, n) : *resident * memory_.cache_slot_bytes;
      bytes = std::span(pool_).subspan(offset, n);
    }
    decode(bytes, packed_slot(slot));
  }
  void assemble_many(std::span<const Assembly> ready) override {
    if (std::all_of(ready.begin(), ready.end(), [](const auto& a) { return a.cache_slot.has_value(); }))
      activity_.max_resident_batch = std::max(activity_.max_resident_batch, ready.size());
    ExpertCacheStorage::assemble_many(ready);
  }
  const uint8_t* cache_data(size_t slot) const override {
    return memory_.packet_native_admission ? pool_.data() + slot * memory_.cache_slot_bytes : nullptr;
  }
  void native_to_execution(size_t slot, size_t from) override {
    std::copy_n(cache_data(from), memory_.packet_native_bytes, packed_slot(slot));
  }
  void execution_to_native(size_t slot, size_t dest) override {
    std::copy_n(packed_slot(slot), memory_.packet_native_bytes, pool_.data() + dest * memory_.cache_slot_bytes);
  }
  bool packed_execution_to_native(size_t slot, size_t dest) override {
    execution_to_native(slot, dest);
    return true;
  }
  void unpack_native_chunk(size_t slot, const StoreRecord&, size_t dest) override {
    execution_to_native(slot, dest);
  }
  const uint8_t* execution_data(size_t slot) const override { return scratch_.data() + slot * memory_.execution_slot_bytes; }
  const uint8_t* packed_execution_data(size_t slot) override { return packed_slot(slot); }
  void begin_execution(size_t) override {}
  void set_execution_context(void*) override {}
  uint64_t packet_decode_records() const override { return decodes_; }
  void finish() override {}
 private:
  uint8_t* packed_slot(size_t slot) {
    require(slot < memory_.execution_slots, "execution slot overrun");
    return scratch_.data() + (slot+1) * memory_.execution_slot_bytes - memory_.packet_native_bytes;
  }
  void decode(std::span<const uint8_t> bytes, uint8_t* to) {
    const auto page_bytes = native_mx_record(id_).record_bytes;
    require(page_bytes <= memory_.execution_slot_bytes-memory_.packet_native_bytes, "host reference needs a V2 page");
    // The CPU verifier also writes the disk-page tail. Borrow the unused
    // canonical half, then publish only the exact V2 kernel bytes.
    auto page = std::span(scratch_).first(page_bytes);
    if (id_.mx_direct_tiles) mx_direct::decode(bytes, id_.hidden, id_.chunk_intermediate, page);
    else mx_packet::decode(bytes, id_.hidden, id_.chunk_intermediate, page);
    ++decodes_;
    std::copy_n(scratch_.data(), memory_.packet_native_bytes, to);
  }
  StoreIdentity id_;
  CacheMemory memory_;
  ReferenceActivity& activity_;
  std::optional<PacketPoolMap> slots_;
  std::vector<uint8_t> pool_, scratch_;
  uint64_t decodes_ = 0;
};
#endif

class Probe {
 public:
  explicit Probe(size_t bytes) : bytes_(bytes) {
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    host_.resize(4 * bytes_);
    results_ = host_.data();
#else
    for (auto& s : streams_) DGPP_CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    DGPP_CUDA_OK(cudaMallocHost(&results_, 4 * bytes_));
#endif
  }
  ~Probe() {
#ifndef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    if (packet_output_) (void)cudaFree(packet_output_);
    for (auto s : streams_) if (s) (void)cudaStreamDestroy(s);
    if (results_) (void)cudaFreeHost(results_);
#endif
  }
  CacheStorageFactory factory(const StoreIdentity& id) {
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    return [this, id](const CacheMemory& memory, auto) { return std::make_unique<ReferenceStorage>(id, memory, activity); };
#else
    return cuda_cache_storage(id, streams_[0], true);
#endif
  }
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  ReferenceActivity activity;
#endif
  void switch_stream(ExpertCache& cache) {
#ifndef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    stream_ ^= 1;
    cache.set_execution_context(streams_[stream_]);
#else
    cache.set_execution_context(this);
#endif
  }
  void capture(size_t output, const ExpertExecutionLease& lease) {
    auto* to = results_ + output * bytes_;
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    std::memcpy(to, lease.packed_data(), bytes_);
#else
    DGPP_CUDA_OK(cudaMemcpyAsync(to, lease.packed_data(), bytes_, cudaMemcpyDeviceToHost, streams_[stream_]));
#endif
  }
  void prepare_packet_capture() {
#ifndef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    DGPP_CUDA_OK(cudaMalloc(&packet_output_, 4 * bytes_));
#endif
  }
  // This independent reader verifies the leased bytes. Its output and decoder
  // are private to the test, outside the cache's expansion accounting.
  void capture_packet(size_t output, PacketSource source, const StoreIdentity& id) {
    require(source.data && source.bytes && output < 4, "invalid packet capture");
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    std::vector<uint8_t> page(native_mx_record(id).record_bytes);
    if (id.mx_direct_tiles) mx_direct::decode({source.data, source.bytes}, id.hidden, id.chunk_intermediate, page);
    else mx_packet::decode({source.data, source.bytes}, id.hidden, id.chunk_intermediate, page);
    std::memcpy(results_ + output * bytes_, page.data(), bytes_);
#else
    auto* native = packet_output_ + output * bytes_;
    if (id.mx_direct_tiles)
      launch_moe_mxfp4_direct_materialize(source.data, source.bytes, native, bytes_, id.hidden,
                                          id.chunk_intermediate, streams_[stream_]);
    else launch_moe_mx_packet_decode({source.data, source.bytes, native}, id.hidden, id.chunk_intermediate, streams_[stream_]);
    DGPP_CUDA_OK(cudaMemcpyAsync(results_ + output * bytes_, native, bytes_, cudaMemcpyDeviceToHost, streams_[stream_]));
#endif
  }
  void check(std::span<const size_t> experts, const std::array<std::vector<uint8_t>, 4>& expected) {
#ifndef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
    DGPP_CUDA_OK(cudaStreamSynchronize(streams_[stream_]));
#endif
    for (size_t i = 0; i < experts.size(); ++i)
      require(std::memcmp(results_ + i * bytes_, expected[experts[i]].data(), bytes_) == 0,
              "execution lease differs from native V2");
  }
#ifndef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  std::vector<uint8_t> canonical(const ExpertExecutionLease& lease, size_t bytes) {
    std::vector<uint8_t> result(bytes);
    DGPP_CUDA_OK(cudaMemcpyAsync(result.data(), lease.data(), bytes, cudaMemcpyDeviceToHost, streams_[stream_]));
    DGPP_CUDA_OK(cudaStreamSynchronize(streams_[stream_]));
    return result;
  }
#endif
 private:
  size_t bytes_;
  uint8_t* results_ = nullptr;
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  std::vector<uint8_t> host_;
#else
  cudaStream_t streams_[2]{};
  uint8_t* packet_output_ = nullptr;
  int stream_ = 0;
#endif
};

void exercise(const std::string& native_path, const std::string& packet_path, bool native_admit) {
  mx_packet::ArchiveHeader header{};
  require(bool(std::ifstream(packet_path, std::ios::binary).read(reinterpret_cast<char*>(&header), sizeof(header))),
          "cannot read packet header");
  require(header.world && header.record_count >= 4, "test requires at least four complete records");
  StoreIdentity id;
  id.native_mx = true;
  id.rank = header.rank; id.world = header.world; id.hidden = header.hidden;
  id.chunk_intermediate = header.intermediate;
  id.intermediate = id.chunk_intermediate * id.world;
  std::copy_n(header.checkpoint_sha256, id.checkpoint_sha256.size(), id.checkpoint_sha256.begin());
  auto native = std::make_shared<ExpertStore>(native_path, id, header.record_count, IoMode::kBuffered);
  const auto layout = native_mx_record(id);
  std::array<std::vector<uint8_t>, 4> gold;
  for (size_t i = 0; i < gold.size(); ++i) {
    gold[i].resize(layout.record_bytes);
    native->read(i, gold[i]);
  }

  id.mx_packet = true;
  auto store = std::make_shared<ExpertStore>(packet_path, id, header.record_count, IoMode::kDirect, false);
  auto wrong_source = id;
  wrong_source.checkpoint_sha256[0] ^= 1;
  bool rejected = false;
  try { ExpertStore bad(packet_path, wrong_source, header.record_count, IoMode::kBuffered); }
  catch (const std::runtime_error&) { rejected = true; }
  require(rejected, "packet archive accepted the wrong checkpoint");
  const auto sizes = ExpertStore::plan_packet_sizes(packet_path, id, header.record_count);
  CacheConfig config;
  config.packet_native_admission = native_admit;
  config.packed_fp4 = config.reads.require_mx_nibbles = config.mapped_native_decode = true;
  config.execution_slots = config.reads.buffers = config.reads.workers = 2;
  config.reads.adjacent_records = 2;
  config.reads.staging_budget_bytes = 2 * sizes.staging_slot_bytes();
  config.planner.learn_load_cost = false;
  config.planner.cooldown_routes = 1;
  config.planner.budget_bytes = UINT64_MAX;
  const auto plan = expert_cache_memory(id, config, sizes);
  const size_t scratch = plan.execution_slot_bytes * plan.execution_slots;
  config.planner.budget_bytes = scratch + plan.staging_bytes + 2 * plan.cache_slot_bytes;
  Probe probe(layout.allocation_bytes);
  ExpertCache cache(store, config, probe.factory(id));
  cache.initialize();
  require(cache.memory().cache_slots == 2 && cache.memory().allocated_bytes() == config.planner.budget_bytes,
          "pool must allocate exactly two compressed slots, two execution slots and pinned staging");
  auto check_pool = [&] {
    const auto info = cache.telemetry();
    uint64_t payload = 0;
    for (size_t i = 0; i < store->records().size(); ++i)
      if (cache.residency().chunks[i]) payload += store->records()[i].layout.allocation_bytes;
    require(info.packet_resident_payload_bytes == (native_admit ? 0 : payload) &&
            info.resident_bytes == info.resident_chunks * plan.cache_slot_bytes &&
            info.packet_resident_native_bytes == info.resident_chunks * layout.allocation_bytes, "resident byte ledger");
    std::array<size_t,4> ids{0,1,2,3};
    std::array<const uint8_t*,4> addresses{};
    cache.prepared_addresses(ids, addresses);
    for (size_t i = 0; i < ids.size(); ++i)
      require(bool(addresses[i]) == (native_admit && cache.residency().chunks[i]), "incorrect native graph binding");
  };
  auto wave = [&](std::span<const size_t> ids, bool prefill = false) {
    probe.switch_stream(cache);
    cache.observe(ids, prefill);
    std::array<bool,4> seen{};
    if (cache.prepare_resident(ids)) {
      std::vector<ExpertExecutionLease> leases;
      for (size_t i = 0; i < ids.size(); ++i) {
        leases.push_back(cache.acquire(ids[i]));
        require(leases.back().packed_data() == cache.prepared_address(ids[i]), "resident hit did not bind native extent");
        seen[i] = true;
        probe.capture(i, leases.back());
      }
      cache.release_native_leases(leases);
    } else cache.execute_ready(ids, [&](auto inputs, auto leases) {
      for (size_t i = 0; i < inputs.size(); ++i) {
        require(inputs[i] < ids.size() && !seen[inputs[i]], "duplicate wave output");
        seen[inputs[i]] = true;
        probe.capture(inputs[i], leases[i]);
      }
    }, nullptr, {}, prefill, !prefill);
    require(std::all_of(seen.begin(), seen.begin()+ids.size(), [](bool v){return v;}), "missing wave output");
    probe.check(ids, gold);
    check_pool();
  };
  wave(std::array<size_t,2>{0,1});
  const auto first = cache.telemetry();
  require(first.file.returned_bytes == store->records()[0].layout.record_bytes + store->records()[1].layout.record_bytes &&
          first.cache.packet_miss_decodes == 2, "first use must read exact compressed disk extents");
  wave(std::array<size_t,2>{1,0});
  const auto warm = cache.telemetry();
  require(warm.file.returned_bytes == first.file.returned_bytes && warm.cache.packet_hit_decodes == (native_admit ? 0 : 2) &&
          warm.cache.direct_native_hits == (native_admit ? 2 : 0), "resident wave did not use selected hit layout");
  for (int i = 0; i < 8; ++i) cache.observe(std::array<size_t,2>{2,3});
  wave(std::array<size_t,4>{0,2,1,3}, true);
  wave(std::array<size_t,4>{3,1,2,0});
  probe.switch_stream(cache);
  {
    auto a = cache.acquire(3, true);
    auto b = cache.acquire(0, true);
    require(a && b && !cache.acquire(1, true), "leased scratch reused before retirement");
    probe.capture(0, a); probe.capture(1, b);
  }
  probe.check(std::array<size_t,2>{3,0}, gold);
  check_pool();
  const auto t = cache.telemetry();
  require(t.cache.evictions && t.cache.peak_execution_slots == 2 && !t.cache.active_execution_slots &&
          !t.cache.active_native_leases && !t.cache.mapped_native_first_uses &&
          t.cache.packet_decode_records == t.cache.packet_hit_decodes + t.cache.packet_miss_decodes &&
          (native_admit ? !t.cache.packet_hit_decodes : !t.cache.direct_native_hits),
          "packet cache evictions, execution fences or native publication");
  if (!native_admit) {
    std::vector<size_t> hot, cold;
    for (size_t e = 0; e < 4; ++e) (cache.residency().chunks[e] ? hot : cold).push_back(e);
    require(hot.size() == 2 && cold.size() == 2, "prefill fixture requires matched resident and cold pairs");
    prime_ready(cache, cold);
    const auto primed_bytes = cache.telemetry().file.returned_bytes;
    for (const auto& pair : {hot, cold}) {
      const auto start = cache.telemetry();
      size_t callbacks = 0;
      probe.switch_stream(cache);
      for (int i = 0; i < (pair == cold ? 64 : 1); ++i) cache.observe(pair, true);
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
      probe.activity = {};
#endif
      cache.execute_ready(pair, [&](auto inputs, auto leases) {
        require(++callbacks == 1 && inputs.size() == 2 && inputs[0] == 0 && inputs[1] == 1,
                "prefill segment group was fragmented or reordered");
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
        require(pair != hot || probe.activity.max_resident_batch == 2, "resident prefill decoded serially");
        require(!probe.activity.retentions, "prefill waited for a retention copy");
#endif
        for (size_t i = 0; i < inputs.size(); ++i) probe.capture(i, leases[i]);
      }, nullptr, {}, true, false, ReadyGrouping::kCompletePacketWave);
      require(callbacks == 1, "missing prefill consumer");
      probe.check(pair, gold);
      require(cache.telemetry().file.returned_bytes == primed_bytes, "resident prefill discarded the next group's read");
      if (pair == cold) require(cache.stats().demand_admissions > start.cache.demand_admissions, "cold prefill did not retain");
    }
  }
  // Queue a later wave into every pinned slot, then demand different cold
  // records with a single resident slot. Both entry points must make progress.
  auto streamed_config = config;
  streamed_config.planner.budget_bytes = scratch + plan.staging_bytes + plan.cache_slot_bytes;
  {
    auto ordered = streamed_config;
    ordered.execution_slots = 3;
    ordered.reads.adjacent_records = ordered.reads.prefill_adjacent_records = 1;
    ordered.planner.budget_bytes += plan.execution_slot_bytes;
    ordered.planner.decay_routes = 1e30;
    ExpertCache mixed(store, ordered, probe.factory(id));
    mixed.initialize();
    probe.switch_stream(mixed);
    mixed.observe(std::array<size_t,1>{0});
    mixed.acquire(0, true).release();
    const std::array<size_t,3> ids{0,1,2};
    for (int i = 0; i < 8; ++i) mixed.observe(std::span(ids).subspan(1));
    mixed.observe(ids);
    require(mixed.residency().chunks[0] == 1, "mixed wave needs one resident hit");
    auto demand = std::span<const size_t>(ids);
    if (native_admit) {
      auto hit = mixed.acquire(0);
      probe.capture(0, hit);
      hit.release();
      demand = demand.subspan(1);
    }
    bool slow_seen = false, fast_first = false;
    read_timed_out.store(false);
    held_read.store(store->records()[1].file_offset);
    struct ReleaseGate { ~ReleaseGate() { release_read(); } } gate;
    mixed.execute_ready(demand, [&](auto inputs, auto leases) {
      for (size_t i = 0; i < inputs.size(); ++i) {
        const size_t e = demand[inputs[i]];
        probe.capture(e, leases[i]);
        if (e == 1) slow_seen = true;
        if (e == 2) { fast_first = !slow_seen; release_read(); }
      }
    });
    probe.check(ids, gold);
    require(fast_first && !read_timed_out.load(), "later ready expert waited for earlier I/O");
    const bool retained_first = mixed.residency().chunks[1] && !mixed.residency().chunks[2];
    const auto before_followup = mixed.telemetry();
    auto followup = mixed.acquire(1, true);
    probe.capture(0, followup);
    followup.release();
    probe.check(std::array<size_t,1>{1}, gold);
    const auto reread = mixed.telemetry().file.returned_bytes - before_followup.file.returned_bytes;
    if (reread) throw std::runtime_error("ordered mixed admission reread " + std::to_string(reread) + " bytes");
    require(retained_first, "wrong tied miss retained");
    std::cout << "mixed mode=" << (native_admit ? "admit" : "1")
              << " later_executed_first=1 retained_expert=1 followup_read_bytes=" << reread << '\n';
  }
  {
    ExpertCache streamed(store, streamed_config, probe.factory(id));
    streamed.initialize();
    probe.switch_stream(streamed);
    const std::array<size_t,4> all{0,1,2,3};
    prime_ready(streamed, std::array<size_t,2>{2,3});
    streamed.execute_ready(all, [&](auto inputs, auto leases) {
      for (size_t i = 0; i < inputs.size(); ++i) probe.capture(inputs[i], leases[i]);
    }, nullptr, {}, true);
    probe.check(all, gold);
    std::vector<size_t> cold;
    for (const auto e : all) if (!streamed.residency().chunks[e]) cold.push_back(e);
    require(cold.size() >= 3, "single-slot test lost its cold set");
    prime_ready(streamed, std::span(cold).first(2));
    auto held = streamed.acquire(cold[2], true);
    probe.capture(0, held);
    held.release();
    probe.check(std::array<size_t,1>{cold[2]}, gold);
    require(streamed.telemetry().resident_chunks == 1, "single-slot pool accounting");
    if (!native_admit) {
      cold.clear();
      size_t hot = 0;
      for (const auto e : all) {
        if (streamed.residency().chunks[e]) hot = e;
        else cold.push_back(e);
      }
      const std::array<size_t,3> routed{cold[0], cold[1], hot};
      for (int i = 0; i < 16; ++i) streamed.observe(std::span(routed).first(2));
      const auto before = streamed.stats();
      streamed.execute_ready(routed, [&](auto inputs, auto leases) {
        for (size_t i = 0; i < inputs.size(); ++i) probe.capture(inputs[i], leases[i]);
      });
      probe.check(routed, gold);
      require(streamed.stats().packet_miss_decodes == before.packet_miss_decodes + 2 &&
              streamed.stats().packet_hit_decodes == before.packet_hit_decodes + 1, "later-wave resident was evicted before use");
    }
  }
  if (!native_admit) {
    // A complete prefill group may exceed the number of pinned read slots.
    auto rolling = streamed_config;
    rolling.execution_slots = 4;
    rolling.planner.budget_bytes += 2 * plan.execution_slot_bytes;
    ExpertCache grouped(store, rolling, probe.factory(id));
    grouped.initialize();
    probe.switch_stream(grouped);
    const std::array<size_t,4> all{0,1,2,3};
    size_t callbacks = 0;
    grouped.execute_ready(all, [&](auto inputs, auto leases) {
      require(inputs.size() == all.size() && ++callbacks == 1, "rolling prefill split its consumer");
      for (size_t i = 0; i < inputs.size(); ++i) probe.capture(inputs[i], leases[i]);
    }, nullptr, {}, true, false, ReadyGrouping::kCompletePacketWave);
    probe.check(all, gold);
    require(callbacks == 1 && grouped.stats().packet_miss_decodes == 4, "rolling prefill lost a miss");
  }
#ifndef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  // Wide GEMV verification and the optional canonical prefill path call data().
  // Compare the exact tensor ranges with the ordinary V2 loader and unpacker.
  const auto& full = cache.execution_layout();
  auto baseline_config = config;
  baseline_config.packet_native_admission = false;
  baseline_config.reads.staging_budget_bytes = config.reads.buffers * layout.record_bytes;
  baseline_config.planner.budget_bytes = baseline_config.reads.staging_budget_bytes +
      2 * full.allocation_bytes * config.execution_slots + layout.allocation_bytes;
  ExpertCache baseline(native, baseline_config, probe.factory(native->identity()));
  baseline.initialize();
  probe.switch_stream(cache);
  for (const size_t e : {0, 3}) {
    auto packet_lease = cache.acquire(e, true);
    auto packet_tensor = probe.canonical(packet_lease, full.allocation_bytes);
    packet_lease.release();
    probe.switch_stream(baseline);
    auto native_lease = baseline.acquire(e, true);
    auto native_tensor = probe.canonical(native_lease, full.allocation_bytes);
    native_lease.release();
    for (const auto& m : {full.gate, full.up, full.down}) {
      require(!std::memcmp(packet_tensor.data()+m.payload_offset, native_tensor.data()+m.payload_offset,
                          m.payload_bytes), "canonical weight mismatch");
      require(!std::memcmp(packet_tensor.data()+m.scales_offset, native_tensor.data()+m.scales_offset,
                          m.scales_bytes), "canonical scale mismatch");
    }
    probe.switch_stream(cache);
  }
#endif
  std::cout << "mode=" << (native_admit ? "admit" : "1") << " rank=" << id.rank
            << " records=" << sizes.records << " pool_bytes=" << plan.cache_slot_bytes*2
            << " live_blob_bytes=" << t.packet_resident_payload_bytes << " live_native_equivalent=" << t.packet_resident_native_bytes
            << " wave_scratch_bytes=" << scratch << " pinned_staging_bytes=" << plan.staging_bytes
            << " hit_decodes=" << t.cache.packet_hit_decodes << " miss_decodes=" << t.cache.packet_miss_decodes
            << " decoder_records=" << t.cache.packet_decode_records
            << " native_hits=" << t.cache.direct_native_hits << " disk_bytes=" << t.file.returned_bytes
            << " evictions=" << t.cache.evictions << '\n';
}
#include "mx_packet_size_classes_fixture.hpp"
}
int main(int argc, char** argv) {
  const bool classes = argc > 1 && std::string_view(argv[1]) == "--size-classes";
  const bool direct = argc > 1 && std::string_view(argv[1]) == "--direct";
  const int first = classes || direct ? 2 : 1;
  if (argc != first+1 && argc != first+2) {
    std::cerr << "usage: mx_packet_cache_test [--size-classes|--direct] NATIVE_V2 [MXPACKET]\n";
    return 2;
  }
  try {
    const std::string native = argv[first];
    const std::string packets = argc == first+2 ? argv[first+1] : native + ".mxpacket";
    if (classes || direct) exercise_size_classes(native, packets, direct);
    else for (const bool native_admit : {false, true}) exercise(native, packets, native_admit);
  }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
