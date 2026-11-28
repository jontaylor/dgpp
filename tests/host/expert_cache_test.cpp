#include "loaders/expert_cache.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <functional>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "common/test.hpp"

namespace {
using namespace dgpp::expert;
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
template <typename F> void refuses(F f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  require(rejected, "invalid/failed cache operation must be refused");
}
struct Fixture {
  std::filesystem::path dir;
  std::string path;
  StoreIdentity identity;
  std::shared_ptr<ExpertStore> store;
  std::array<std::vector<uint8_t>, 3> codes, scales;
  std::array<MatrixSource, 3> sources;
  bool distinct;
  Fixture(Format format = Format::kMxfp4, bool distinct_experts = false) : distinct(distinct_experts) {
    std::string pattern = "/tmp/dgpp-expert-cache-XXXXXX";
    require(::mkdtemp(pattern.data()) != nullptr, "mkdtemp");
    dir = pattern;
    path = (dir / "experts.img").string();
    identity.checkpoint_sha256.fill(43);
    identity.format = format;
    identity.rank = 1;
    identity.world = 2;
    identity.hidden = 64;
    identity.intermediate = 256;
    identity.chunk_intermediate = 32;
    for (size_t i = 0; i < 3; ++i) {
      const uint64_t rows = i < 2 ? identity.intermediate : identity.hidden;
      const uint64_t cols = i < 2 ? identity.hidden : identity.intermediate;
      codes[i].resize(rows * cols / 2);
      scales[i].resize(rows * cols / (format == Format::kMxfp4 ? 32 : 16));
      for (size_t b = 0; b < codes[i].size(); ++b) codes[i][b] = static_cast<uint8_t>(b * 41 + i);
      for (size_t b = 0; b < scales[i].size(); ++b) scales[i][b] = static_cast<uint8_t>(b * 31 + i);
      sources[i] = {rows, cols, format, codes[i], scales[i], std::nullopt};
      if (format == Format::kNvfp4) sources[i].global = 1.5f + static_cast<float>(i);
    }
    std::vector<RecordKey> keys;
    for (uint32_t e = 0; e < 4; ++e)
      for (uint32_t c = 0; c < 4; ++c) keys.push_back({e / 2, e % 2, c, e >= 2});
    ExpertStoreBuilder builder(path, identity, keys);
    for (size_t i = 0; i < keys.size(); ++i)
      builder.write(i, pack_expert(keys[i].layer * 2 + keys[i].expert, 128 + keys[i].chunk * 32, 32));
    builder.finish();
    store = std::make_shared<ExpertStore>(path, identity, keys.size(), IoMode::kDirect);
  }
  ~Fixture() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
  CacheConfig config(Policy policy) const {
    const auto chunk = partition(64, 256, 2, 1, 32, identity.format).front();
    const auto full = pack_chunk(sources, 128, 128);
    CacheConfig cfg;
    cfg.execution_slots = 2;
    cfg.reads.buffers = 3;
    cfg.reads.workers = 1;
    cfg.reads.max_pending = 4;
    cfg.reads.staging_budget_bytes = 3 * chunk.record_bytes;
    cfg.reads.prefetch_bytes = 2 * chunk.record_bytes;
    cfg.planner.policy = policy;
    cfg.planner.budget_bytes = 8 * chunk.allocation_bytes + 2 * full.layout.allocation_bytes + cfg.reads.staging_budget_bytes + 17;
    cfg.planner.minimum_fraction = 0.25;
    cfg.planner.decay_routes = 4;
    cfg.planner.horizon_routes = 8192;
    cfg.planner.promotion_margin = 0;
    cfg.planner.cooldown_routes = 0;
    return cfg;
  }
  PackedChunk pack_expert(size_t expert, uint64_t begin, uint64_t width) const {
    if (!distinct) return pack_chunk(sources, begin, width);
    auto payloads = codes;
    auto unique = sources;
    for (size_t m = 0; m < 3; ++m) {
      for (auto& byte : payloads[m]) byte ^= static_cast<uint8_t>(expert * 17);
      unique[m].payload = payloads[m];
      if (unique[m].global) *unique[m].global += static_cast<float>(expert);
    }
    return pack_chunk(unique, begin, width);
  }
  std::vector<uint8_t> expected(size_t expert = 0) const { return pack_expert(expert, 128, 128).bytes; }
};
struct Control {
  size_t finishes = 0, retains = 0, staged_assemblies = 0, assembly_batches = 0;
  bool fail_copy = false, fail_finish = false, native = false;
  size_t staging_retires = 0, binding_lookups = 0, transfer_joins = 0;
  std::function<void()> before_finish;
};
// Host byte reference, with precisely the same bounded slabs as the CUDA
// backend. This validates the real cache/store/queue lifecycle, not GPU kernels.
class HostStorage final : public ExpertCacheStorage {
 public:
  HostStorage(CacheMemory memory, StoreIdentity identity, std::shared_ptr<Control> control)
      : memory_(memory), id_(identity), control_(std::move(control)),
        canonical_bytes_(partition(id_.hidden, id_.intermediate, id_.world, id_.rank,
            id_.intermediate / id_.world, id_.format).front().allocation_bytes),
        cache_(memory.cache_slots * memory.cache_slot_bytes),
        execution_(memory.execution_slots * memory.execution_slot_bytes) {}
  const CacheMemory& memory() const override { return memory_; }
  bool supports_mapped_native() const override { return id_.native_mx; }
  void set_execution_context(void*) override {}
  void join_cache_transfers() override { ++control_->transfer_joins; }
  const uint8_t* cache_binding(size_t slot) const override {
    ++control_->binding_lookups;
    return cache_data(slot);
  }
  const uint8_t* staging_data(std::span<const uint8_t> bytes) const override { return bytes.data(); }
  void retire_staging_reader(std::span<const uint8_t>) override { ++control_->staging_retires; }
  void retain(size_t slot, std::span<const uint8_t> bytes) override {
    ++control_->retains;
    if (control_->fail_copy) throw std::runtime_error("injected device copy failure");
    require(slot < memory_.cache_slots && bytes.size() <= memory_.cache_slot_bytes, "cache slab bound");
    std::memcpy(cache_.data() + slot * memory_.cache_slot_bytes, bytes.data(), bytes.size());
  }
  void begin_execution(size_t slot) override {
    auto span = execution(slot);
    std::fill(span.begin(), span.end(), 0);
  }
  void assemble(size_t slot, const StoreRecord& r, std::optional<size_t> cache_slot,
      std::span<const uint8_t> host_bytes) override {
    if (!cache_slot) ++control_->staged_assemblies;
    if (cache_slot) {
      require(*cache_slot < memory_.cache_slots, "source cache slab bound");
      host_bytes = std::span<const uint8_t>(cache_).subspan(*cache_slot * memory_.cache_slot_bytes, r.layout.allocation_bytes);
    }
    if (id_.native_mx) {
      std::copy(host_bytes.begin(), host_bytes.end(), execution(slot).begin());
      return;
    }
    scatter_chunk(r.layout, host_bytes, id_.hidden, id_.intermediate / id_.world, id_.format,
                  execution(slot), id_.rank * (id_.intermediate / id_.world));
  }
  void assemble_many(std::span<const Assembly> ready) override {
    if (!ready.empty()) ++control_->assembly_batches;
    ExpertCacheStorage::assemble_many(ready);
  }
  const uint8_t* execution_data(size_t slot) const override {
    require(slot < memory_.execution_slots, "execution pointer bound");
    return execution_.data() + slot * memory_.execution_slot_bytes;
  }
  const uint8_t* packed_execution_data(size_t slot) override {
    if (id_.native_mx) return execution(slot).data();
    return ExpertCacheStorage::packed_execution_data(slot);
  }
  const uint8_t* cache_data(size_t slot) const override {
    if (!control_->native) return nullptr;
    require(slot < memory_.cache_slots, "native cache pointer bound");
    return cache_.data() + slot * memory_.cache_slot_bytes;
  }
  void move_cache_slot(size_t dest, size_t source) override {
    require(dest < memory_.cache_slots && source < memory_.cache_slots, "native relocation bounds");
    std::memcpy(cache_.data() + dest * memory_.cache_slot_bytes,
                cache_.data() + source * memory_.cache_slot_bytes, memory_.cache_slot_bytes);
  }
  void native_to_execution(size_t slot, size_t first) override {
    require(first * memory_.cache_slot_bytes + canonical_bytes_ <= cache_.size(), "native read extent");
    std::memcpy(execution(slot).data(), cache_.data() + first * memory_.cache_slot_bytes, canonical_bytes_);
  }
  void execution_to_native(size_t slot, size_t first) override {
    require(first * memory_.cache_slot_bytes + canonical_bytes_ <= cache_.size(), "native write extent");
    if (control_->fail_copy) throw std::runtime_error("injected native pack failure");
    std::memcpy(cache_.data() + first * memory_.cache_slot_bytes, execution(slot).data(), canonical_bytes_);
  }
  void unpack_native_chunk(size_t slot, const StoreRecord& r, size_t cache_slot) override {
    require(cache_slot < memory_.cache_slots, "native unpack bound");
    auto* dest = cache_.data() + cache_slot * memory_.cache_slot_bytes;
    std::memset(dest, 0, memory_.cache_slot_bytes);
    const auto source = execution(slot);
    for (const auto& c : scatter_copies(r.layout, id_.hidden, id_.intermediate / id_.world,
                                      id_.format, id_.rank * (id_.intermediate / id_.world)))
      for (uint64_t row = 0; row < c.rows; ++row)
        std::memcpy(dest + c.source_offset + row * c.source_pitch,
                    source.data() + c.destination_offset + row * c.destination_pitch, c.row_bytes);
  }
  void finish() override {
    ++control_->finishes;
    if (control_->before_finish) control_->before_finish();
    if (control_->fail_finish) throw std::runtime_error("injected device fence failure");
  }
 private:
  std::span<uint8_t> execution(size_t slot) {
    require(slot < memory_.execution_slots, "execution slab bound");
    return std::span<uint8_t>(execution_).subspan(slot * memory_.execution_slot_bytes, canonical_bytes_);
  }
  CacheMemory memory_;
  StoreIdentity id_;
  std::shared_ptr<Control> control_;
  size_t canonical_bytes_;
  std::vector<uint8_t> cache_, execution_;
};
CacheStorageFactory host(const Fixture& f, std::shared_ptr<Control> control = std::make_shared<Control>()) {
  return [id = f.identity, control = std::move(control)](const CacheMemory& m, std::span<const std::span<uint8_t>> spans) {
    uint64_t staging = 0;
    for (const auto span : spans) staging += span.size();
    require(staging == m.staging_bytes, "complete staging reservation passed to backend");
    return std::make_unique<HostStorage>(m, id, control);
  };
}
void check_bytes(const ExpertExecutionLease& lease, const Fixture& f, size_t expert = 0) {
  const auto expected = f.expected(expert);
  require(lease && std::memcmp(lease.data(), expected.data(), expected.size()) == 0,
          "complete TP-local reconstruction exactly matches checkpoint bytes including padding/globals");
}
}

DGPP_TEST(expert_cache_aggregates_complete_scale_compatibility_across_reads) {
  Fixture f(Format::kNvfp4);
  for (auto& scales : f.scales) std::fill(scales.begin(),scales.end(),72);
  std::vector<RecordKey> keys;
  for (uint32_t e=0;e<4;++e)
    for (uint32_t c=0;c<4;++c) keys.push_back({e/2,e%2,c,e>=2});
  const auto path=(f.dir/"compactibility.img").string();
  ExpertStoreBuilder writer(path,f.identity,keys);
  for (size_t i=0;i<keys.size();++i) {
    const auto& key=keys[i];
    auto chunk=f.pack_expert(key.layer*2+key.expert,128+key.chunk*32,32);
    if (key.layer==0 && key.expert==1 && key.chunk==2)
      chunk.bytes[chunk.layout.down.scales_offset] |= 1;
    writer.write(i,chunk);
  }
  writer.finish();
  f.store=std::make_shared<ExpertStore>(path,f.identity,keys.size(),IoMode::kDirect);
  auto cfg=f.config(Policy::kWholeExpert);
  cfg.reads.scan_nvfp4_scales=true;
  ExpertCache cache(f.store,cfg,host(f)); cache.initialize();
  require(cache.scale_compactibility(0)==ScaleCompactibility::kUnknown,
          "unread expert cannot be considered compactible");
  { auto lease=cache.acquire(0); require(bool(lease),"first expert read"); }
  require(cache.scale_compactibility(0)==ScaleCompactibility::kExact,
          "all supported chunks establish exact compactibility");
  require(cache.scale_compactibility(1)==ScaleCompactibility::kUnknown,
          "reading a different expert cannot classify this expert");
  { auto lease=cache.acquire(1); require(bool(lease),"second expert read"); }
  require(cache.scale_compactibility(1)==ScaleCompactibility::kUnsupported,
          "one unsupported chunk rejects the complete expert");
  { auto lease=cache.acquire(2); require(bool(lease),"third expert read under pressure"); }
  require(cache.scale_compactibility(0)==ScaleCompactibility::kExact &&
          cache.scale_compactibility(1)==ScaleCompactibility::kUnsupported,
          "classification remains associated with immutable records through eviction");
  auto no_scan=cfg; no_scan.reads.scan_nvfp4_scales=false;
  ExpertCache control(f.store,no_scan,host(f)); control.initialize();
  { auto lease=control.acquire(0); require(bool(lease),"unscanned expert read"); }
  require(control.scale_compactibility(0)==ScaleCompactibility::kUnknown,
          "disabled scan never promotes unknown to exact");
  ExpertCache ready_cache(f.store,cfg,host(f)); ready_cache.initialize();
  const std::array<size_t,2> selected{0,1};
  ready_cache.execute_ready(selected,[](auto,auto) {});
  require(ready_cache.scale_compactibility(0)==ScaleCompactibility::kExact &&
          ready_cache.scale_compactibility(1)==ScaleCompactibility::kUnsupported,
          "independent read completion classifies both complete experts");
  auto partial_cfg=f.config(Policy::kAdaptiveFractional);
  partial_cfg.reads.scan_nvfp4_scales=true;
  ExpertCache partial(f.store,partial_cfg,host(f)); partial.initialize();
  require(partial.scale_compactibility(0)==ScaleCompactibility::kUnknown,
          "partially read expert stays unknown");
  { auto lease=partial.acquire(0); require(bool(lease),"complete partial expert"); }
  require(partial.scale_compactibility(0)==ScaleCompactibility::kExact,
          "partial and subsequent demand reads aggregate");
}

DGPP_TEST(expert_cache_fractional_floor_initialization_exact_reconstruction_and_budget) {
  for (auto format : {Format::kMxfp4, Format::kNvfp4}) {
    Fixture f(format);
    ExpertCache cache(f.store, f.config(Policy::kAdaptiveFractional), host(f));
    refuses([&] { (void)cache.acquire(0); });
    cache.initialize();
    require(cache.experts().size() == 4 && cache.experts()[2].draft, "global main/draft population");
    const auto& memory = cache.memory();
    require(memory.allocated_bytes() + memory.unallocated_bytes == memory.budget_bytes && memory.unallocated_bytes == 17,
            "staging, execution, chunk padding and unallocated tail reconcile to budget");
    const auto calls = f.store->stats().calls;
    require(calls == 8, "universal 50 percent coverage populated at startup");
    const auto initial = cache.telemetry();
    require(initial.total_chunks == 16 && initial.resident_chunks == 8 &&
            initial.resident_bytes == 8 * memory.cache_slot_bytes, "fractional resident occupancy");
    for (size_t e = 0; e < 4; ++e) {
      auto lease = cache.acquire(e);
      check_bytes(lease, f);
    }
    require(cache.stats().partial_hits == 4 && cache.stats().chunk_hits == 8, "first lookup hit denominator before reads");
    require(f.store->stats().calls == calls + 8, "only missing half read for executions");
    require(cache.stats().active_execution_slots == 0, "destructors fence and return slots");
    const auto stats = cache.stats();
    // NVFP4 globals are copied once per chunk, including repeated values.
    const auto useful_chunk = f.store->records().front().layout.useful_bytes;
    require(stats.cached_copy_bytes == 8 * useful_chunk &&
            stats.staged_copy_bytes == stats.cached_copy_bytes &&
            stats.execution_zero_bytes == 4 * memory.execution_slot_bytes,
            "reconstruction copy and zero traffic stay distinct from aligned file reads");
  }
}
DGPP_TEST(expert_cache_fractional_demand_retains_without_rereads_and_reaches_hot_set) {
  for (auto format : {Format::kMxfp4, Format::kNvfp4}) {
    Fixture f(format);
    auto cfg = f.config(Policy::kAdaptiveFractional);
    cfg.planner.minimum_fraction = 0;
    cfg.planner.adaptation_bytes = 0;
    ExpertCache cache(f.store, cfg, host(f));
    cache.initialize();
    for (size_t e : {size_t{0}, size_t{1}}) {
      cache.observe(std::array<size_t, 1>{e});
      const auto missing = 4 - cache.residency().chunks[e];
      const auto before = f.store->stats().calls;
      auto lease = cache.acquire(e);
      check_bytes(lease, f);
      lease.release();
      require(f.store->stats().calls == before + missing, "admission reuses demanded bytes without another file read");
    }
    require(cache.residency().chunks == std::vector<size_t>({4, 4, 0, 0}), "two hot experts fit exactly with zero cold floor");
    const auto reads = f.store->stats().calls;
    for (int repeat = 0; repeat < 4; ++repeat)
      for (size_t e : {size_t{0}, size_t{1}}) {
        cache.observe(std::array<size_t, 1>{e});
        auto lease = cache.acquire(e);
        check_bytes(lease, f);
      }
    require(f.store->stats().calls == reads && cache.stats().full_hits == 8 &&
                cache.stats().demand_admissions == 2, "hot repeats have no I/O without periodic adaptation");
    require(cache.memory().allocated_bytes() <= cfg.planner.budget_bytes, "shared reservation remains bounded");
  }
}

DGPP_TEST(expert_cache_native_hits_bind_same_slab_without_reconstruction_or_reads) {
  for (auto format : {Format::kMxfp4, Format::kNvfp4}) {
    for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
      Fixture f(format);
      auto control = std::make_shared<Control>();
      control->native = true;
      auto cfg = f.config(policy);
      cfg.planner.minimum_fraction = 0;
      ExpertCache cache(f.store, cfg, host(f, control));
      cache.initialize();
      cache.observe(std::array<size_t, 1>{0});
      { auto cold = cache.acquire(0); check_bytes(cold, f); }
      { auto packed = cache.acquire(0); check_bytes(packed, f); }
      const auto before = cache.stats();
      const auto reads = f.store->stats().calls;
      auto first = cache.acquire(0);
      auto second = cache.acquire(0);
      check_bytes(first, f);
      check_bytes(second, f);
      require(first.data() == second.data() && cache.stats().active_native_leases == 2,
              "native leases bind the same resident payload without consuming execution scratch");
      const auto after = cache.stats();
      require(after.native_packs == 1 && after.native_hits == before.native_hits + 2 &&
                  after.direct_native_hits == before.direct_native_hits + 2 &&
                  after.canonical_unpacks == before.canonical_unpacks &&
                  after.cached_copy_bytes == before.cached_copy_bytes &&
                  after.staged_copy_bytes == before.staged_copy_bytes &&
                  after.execution_zero_bytes == before.execution_zero_bytes &&
                  after.reconstruction_wall_ns == before.reconstruction_wall_ns &&
                  f.store->stats().calls == reads, "native hits perform no reconstruction, zeroing or storage reads");
      refuses([&] { cache.adapt(); });
      refuses([&] { cache.release_execution_thread(); });
      auto moved = std::move(first);
      moved.release(); second.release();
      require(cache.stats().active_native_leases == 0, "moved native leases release exactly once");
    }
  }
}

DGPP_TEST(expert_cache_native_fragmentation_demotion_and_pinned_readers_preserve_bytes) {
  for (auto format : {Format::kMxfp4, Format::kNvfp4}) {
    Fixture f(format, true);
    auto control = std::make_shared<Control>();
    control->native = true;
    ExpertCache cache(f.store, f.config(Policy::kAdaptiveFractional), host(f, control));
    cache.initialize();
    cache.observe(std::vector<size_t>(128, 0));
    { auto promoted = cache.acquire(0); check_bytes(promoted, f); }
    auto native = cache.acquire(0); check_bytes(native, f);
    cache.observe(std::vector<size_t>(256, 3));
    const auto old = cache.residency().chunks;
    { auto demand = cache.acquire(3); check_bytes(demand, f, 3); }
    require(cache.residency().chunks == old, "a native reader prevents all relocation and admission eviction");
    check_bytes(native, f);
    native.release();
    { auto demand = cache.acquire(3); check_bytes(demand, f, 3); }
    require(cache.stats().native_unpacks >= 1 && cache.residency().chunks[0] >= 1,
            "native-to-partial demotion restores independently owned chunks before eviction");
    for (size_t e = 0; e < 4; ++e) { auto lease = cache.acquire(e); check_bytes(lease, f, e); }
    require(cache.memory().allocated_bytes() <= cache.memory().budget_bytes, "layout conversion never adds a payload slab");
  }
}

DGPP_TEST(expert_cache_native_layouts_survive_repeated_random_admission_and_adaptation) {
  for (auto format : {Format::kMxfp4, Format::kNvfp4}) {
    for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
      for (const double floor : {0., .25}) {
        for (const size_t tail : {size_t{0}, size_t{3}}) {
          Fixture f(format, true);
          auto control = std::make_shared<Control>(); control->native = true;
          auto cfg = f.config(policy); cfg.planner.minimum_fraction = floor;
          // Four chunks per expert: exercise both an exact slab and a final
          // incomplete aligned run that must never host a native expert.
          cfg.planner.budget_bytes += tail * f.store->records().front().layout.allocation_bytes;
          ExpertCache cache(f.store, cfg, host(f, control));
          cache.initialize();
          std::mt19937 rng(1017);
          std::array<const uint8_t*, 4> prior_addresses{};
          uint64_t published = 0;
          for (int step = 0; step < 128; ++step) {
            const size_t e = rng() % 4;
            cache.observe(std::array<size_t, 1>{e});
            { auto lease = cache.acquire(e); check_bytes(lease, f, e); }
            { auto lease = cache.acquire(e); check_bytes(lease, f, e); }
            if (step % 17 == 0) cache.adapt();
            const std::array<size_t, 4> indices{3, 1, 0, 2};
            std::array<const uint8_t*, 4> addresses;
            cache.prepared_addresses(indices, addresses);
            for (size_t i = 0; i < indices.size(); ++i)
              require(addresses[i] == cache.prepared_address(indices[i]),
                      "bulk bindings match scalar bindings after packing, eviction and relocation");
            for (size_t i = 0; i < indices.size(); ++i) {
              const auto layer = cache.experts()[indices[i]].layer;
              require(prior_addresses[i] == addresses[i] || cache.prepared_layer_revision(layer) > published,
                      "binding creation, relocation and removal invalidate the layer");
            }
            prior_addresses = addresses;
            published = cache.prepared_revision();
            const auto& p = cache.residency();
            require(p.cache_bytes + p.reserved_bytes <= cfg.planner.budget_bytes, "native layout churn respects hard budget");
            for (size_t count : p.chunks)
              require(policy == Policy::kWholeExpert ? count == 0 || count == 4 : count >= (floor ? 1u : 0u),
                      "native layout churn preserves indivisibility or fractional floor");
          }
          require(cache.stats().native_packs > 0 && cache.stats().active_native_leases == 0,
                  "random transitions exercise native execution and retire all readers");
        }
      }
    }
  }
}

DGPP_TEST(expert_cache_grouped_native_preparation_is_stable_and_retires_with_one_fence) {
  Fixture f(Format::kNvfp4, true);
  auto control = std::make_shared<Control>(); control->native = true;
  auto cfg = f.config(Policy::kAdaptiveFractional); cfg.planner.minimum_fraction = 0;
  ExpertCache cache(f.store, cfg, host(f, control));
  cache.initialize();
  const std::array<size_t, 2> routed{0, 1};
  const uint8_t marker = 0;
  std::array<const uint8_t*, 2> addresses{&marker, &marker};
  refuses([&] { cache.prepared_addresses(std::array<size_t, 2>{0, 99}, addresses); });
  require(addresses[0] == &marker && addresses[1] == &marker,
          "invalid bulk index does not partially publish bindings");
  refuses([&] { cache.prepared_addresses(routed, std::span(addresses).first(1)); });
  cache.prepared_addresses(routed, addresses);
  require(!addresses[0] && !addresses[1], "unprepared bulk entries are explicitly cleared");
  const auto initial_revision = cache.prepared_revision();
  require(!cache.prepared_address(0), "unprepared experts have no GPU binding");
  require(!cache.prepare_resident(routed) && cache.stats().native_packs == 0,
          "partial routed set does not convert layouts speculatively");
  for (const auto e : routed) {
    cache.observe(std::array<size_t, 1>{e});
    auto lease = cache.acquire(e); check_bytes(lease, f, e);
  }
  require(cache.prepare_resident(routed) && cache.stats().native_packs == 2, "all hot experts pack inside the shared slab");
  const auto revision = cache.prepared_revision();
  require(revision > initial_revision && cache.prepared_address(0) && cache.prepared_address(1),
          "native packing publishes addresses with a new revision");
  require(cache.prepared_layer_revision(0) == revision && cache.prepared_layer_revision(1) == 0,
          "only the layer with newly prepared addresses needs publication");
  const auto packed = cache.stats();
  for (int repeat = 0; repeat < 4; ++repeat) {
    require(cache.prepare_resident(routed), "stable routed set remains prepared");
    std::vector<ExpertExecutionLease> leases;
    for (const auto e : routed) { leases.push_back(cache.acquire(e)); check_bytes(leases.back(), f, e); }
    const auto fences = control->finishes;
    cache.release_native_leases(leases);
    require(control->finishes == fences + 1 && !leases[0] && !leases[1] &&
                cache.stats().active_native_leases == 0, "one fence retires every grouped reader");
  }
  const auto after = cache.stats();
  require(cache.prepared_revision() == revision, "native hit execution leaves binding revision stable");
  const auto observations = cache.observations();
  cache.record_native_hits(std::array<size_t, 3>{0, 1, 0});
  require(cache.stats().requests == after.requests + 2 && cache.stats().native_hits == after.native_hits + 2 &&
          cache.observations() == observations + 3,
          "GPU hit accounting preserves unique executions and repeated route observations");
  cache.record_native_hits(std::array<size_t, 2>{1, 0});
  require(cache.stats().requests == after.requests + 4 && cache.stats().native_hits == after.native_hits + 4 &&
              cache.observations() == observations + 5,
          "the next layer visit counts the same resident experts again");
  require(after.native_packs == packed.native_packs && after.native_unpacks == packed.native_unpacks &&
              after.native_layout_copy_bytes == packed.native_layout_copy_bytes,
          "neighboring hot experts do not repeatedly unpack or relocate one another");
}

DGPP_TEST(expert_cache_failed_native_layout_conversion_poisons_before_publication) {
  Fixture f;
  auto control = std::make_shared<Control>(); control->native = true;
  ExpertCache cache(f.store, f.config(Policy::kWholeExpert), host(f, control));
  cache.initialize();
  { auto demand = cache.acquire(0); check_bytes(demand, f); }
  control->fail_copy = true;
  refuses([&] { (void)cache.acquire(0); });
  require(cache.stats().poisoned && cache.stats().native_packs == 0 && cache.stats().active_native_leases == 0,
          "a failed native pack cannot expose an executable native binding");
}

DGPP_TEST(expert_cache_whole_adaptation_hits_and_execution_slot_backpressure) {
  Fixture f;
  auto control = std::make_shared<Control>();
  ExpertCache cache(f.store, f.config(Policy::kWholeExpert), host(f, control));
  cache.initialize();
  require(f.store->stats().calls == 0, "whole cache starts cold");
  const std::array<size_t, 4> routes{0, 1, 0, 1};
  cache.observe(routes);
  cache.adapt();
  require(cache.residency().chunks == std::vector<size_t>({4, 4, 0, 0}), "whole experts only, no partial publication");
  const auto calls = f.store->stats().calls;
  auto first = cache.acquire(0);
  auto second = cache.acquire(1);
  check_bytes(first, f);
  check_bytes(second, f);
  require(!cache.acquire(2), "full execution pool returns backpressure without I/O");
  require(f.store->stats().calls == calls, "resident experts perform zero file reads");
  refuses([&] { cache.adapt(); });
  const auto fences = control->finishes;
  first.release();
  require(control->finishes == fences + 1, "release fences kernel readers before scratch reuse");
  auto missing = cache.acquire(2);
  check_bytes(missing, f);
  require(f.store->stats().calls == calls + 4, "nonresident whole expert reconstructed completely before execution");
  require(cache.stats().full_hits == 2 && cache.stats().peak_execution_slots == 2, "hits and peak leases measured");
}
DGPP_TEST(expert_cache_full_hit_workloads_skip_population_rescoring_until_locality_changes) {
  Fixture f;
  for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
    auto control = std::make_shared<Control>();
    ExpertCache cache(f.store, f.config(policy), host(f, control));
    cache.initialize();
    cache.observe(std::vector<size_t>(64, 0));
    cache.adapt();
    require(cache.residency().chunks[0] == 4, "hot expert is complete before hit-only adaptation");
    const auto generation = cache.residency().generation;
    const auto fences = control->finishes;
    cache.observe(std::vector<size_t>(128, 0));
    cache.adapt();
    require(cache.residency().generation == generation && control->finishes == fences,
            "complete observed coverage avoids both planning commit and storage fences");
    require(cache.observations() == 192, "hit-only fast path retains frequency observations");
    cache.observe(std::vector<size_t>(256, 3));
    cache.adapt();
    require(cache.residency().chunks[3] == 4, "a locality change re-enables promotion");
  }
}

DGPP_TEST(expert_cache_locality_shift_preserves_floor_and_only_loads_promotions) {
  Fixture f;
  ExpertCache cache(f.store, f.config(Policy::kAdaptiveFractional), host(f));
  cache.initialize();
  cache.observe(std::vector<size_t>(64, 0));
  cache.adapt();
  require(cache.residency().chunks[0] == 4, "hot expert promoted to full residency");
  auto counts = cache.residency().chunks;
  require(std::all_of(counts.begin(), counts.end(), [](size_t c) { return c >= 1; }), "cold experts preserve minimum coverage");
  auto lease = cache.acquire(0);
  check_bytes(lease, f);
  lease.release();
  cache.observe(std::vector<size_t>(128, 3));
  const auto before = f.store->stats().calls;
  cache.adapt();
  counts = cache.residency().chunks;
  require(counts[3] == 4 && counts[0] < 4, "allocation follows changed locality");
  require(std::all_of(counts.begin(), counts.end(), [](size_t c) { return c >= 1; }), "demotion never violates floor");
  require(f.store->stats().calls > before && cache.stats().promotions && cache.stats().demotions,
          "real store reads and transition counters track adaptation");
  for (size_t e = 0; e < 4; ++e) { auto execution = cache.acquire(e); check_bytes(execution, f); }
}
DGPP_TEST(expert_cache_whole_demand_reads_fill_cache_without_rereading_or_adaptation) {
  for (auto format : {Format::kMxfp4, Format::kNvfp4}) {
    Fixture f(format);
    auto cfg = f.config(Policy::kWholeExpert);
    cfg.planner.adaptation_bytes = 0;
    ExpertCache cache(f.store, cfg, host(f));
    cache.initialize();
    require(cache.telemetry().resident_chunks == 0, "empty pool has zero resident chunks");
    for (size_t e : {size_t{0}, size_t{1}}) {
      cache.observe(std::vector<size_t>{e});
      auto lease = cache.acquire(e);
      check_bytes(lease, f);
    }
    require(cache.residency().chunks == std::vector<size_t>({4, 4, 0, 0}), "first demand fills both complete-expert grants");
    const auto calls = f.store->stats().calls;
    require(calls == 8 && cache.stats().demand_admissions == 2, "exactly one read per demanded chunk also populates cache");
    for (size_t e : {size_t{0}, size_t{1}}) { auto lease = cache.acquire(e); check_bytes(lease, f); }
    require(f.store->stats().calls == calls && cache.stats().full_hits == 2, "immediate repeated demand is a full hit");
    cache.observe(std::vector<size_t>(128, 3));
    auto replacement = cache.acquire(3);
    check_bytes(replacement, f);
    require(f.store->stats().calls == calls + 4 && cache.stats().evictions == 1, "replacement reuses demand bytes and evicts one whole expert");
    require(cache.stats().demand_admissions == 3 && cache.stats().demand_admission_bytes == 12 * cache.memory().cache_slot_bytes,
            "demand admission bytes include aligned slots and are distinct from storage traffic");
    const auto occupied = cache.telemetry();
    require(occupied.total_chunks == 16 && occupied.resident_chunks == 8 &&
            occupied.resident_bytes == 8 * cache.memory().cache_slot_bytes,
            "replacement reuses the eight occupied slots");
  }
}

DGPP_TEST(expert_cache_failed_demand_admission_is_poisoned_without_partial_publication) {
  for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
  Fixture f;
  auto control = std::make_shared<Control>();
  ExpertCache cache(f.store, f.config(policy), host(f, control));
  cache.initialize();
  cache.observe(std::array<size_t, 1>{0});
  control->fail_copy = true;
  refuses([&] { (void)cache.acquire(0); });
  require(cache.stats().poisoned && cache.stats().demand_admissions == 0 && cache.stats().promotions == 0,
          "failed cache retention never publishes a complete demand admission");
  const auto held = cache.read_stats().staging_in_use;
  require(held >= cache.memory().staging_bytes / 3 && held <= cache.memory().staging_bytes,
          "failed demand-copy staging survives alongside bounded read-ahead until backend teardown");
  refuses([&] { (void)cache.acquire(0); });
  control->fail_copy = false;
  }
}
DGPP_TEST(expert_cache_prefetch_reserves_demand_capacity_and_does_not_fake_hits) {
  Fixture f;
  ExpertCache cache(f.store, f.config(Policy::kWholeExpert), host(f));
  cache.initialize();
  require(cache.prefetch(0) == 2, "speculation bounded below staging count");
  require(cache.prefetch(1) == 0, "speculation cannot consume demand reserve");
  auto unrelated = cache.acquire(1);
  check_bytes(unrelated, f);
  unrelated.release();
  auto prefetched = cache.acquire(0);
  check_bytes(prefetched, f);
  require(cache.stats().chunk_hits == 0 && cache.stats().full_hits == 0, "prefetch read tickets are not device cache hits");
  require(f.store->stats().calls == 8, "two prefetched chunks consumed once, no rereads");
  require(cache.read_stats().staging_peak <= cache.memory().staging_bytes, "bounded staging despite unconsumed speculation");
}
DGPP_TEST(expert_cache_failure_never_publishes_partial_transition_or_reuses_pending_staging) {
  Fixture f;
  auto control = std::make_shared<Control>();
  ExpertCache cache(f.store, f.config(Policy::kWholeExpert), host(f, control));
  cache.initialize();
  cache.observe(std::vector<size_t>(32, 0));
  control->fail_finish = true;
  refuses([&] { cache.adapt(); });
  require(cache.stats().poisoned, "failed fence poisons cache");
  refuses([&] { (void)cache.acquire(0); });
  refuses([&] { cache.adapt(); });
  control->fail_finish = false;
}
DGPP_TEST(expert_cache_copy_failure_holds_staging_until_backend_teardown) {
  Fixture f;
  auto control = std::make_shared<Control>();
  ExpertCache cache(f.store, f.config(Policy::kAdaptiveFractional), host(f, control));
  control->fail_copy = true;
  refuses([&] { cache.initialize(); });
  require(cache.stats().poisoned && !cache.stats().initialized, "initial population must complete before use");
  require(cache.read_stats().staging_in_use == cache.memory().staging_bytes / 3,
          "failed device copy cannot return its source to an I/O worker");
  refuses([&] { (void)cache.acquire(0); });
}
DGPP_TEST(expert_cache_execution_lease_outlives_owner_and_move_returns_exactly_one_slot) {
  Fixture f;
  auto control = std::make_shared<Control>();
  ExpertExecutionLease lease;
  {
    ExpertCache cache(f.store, f.config(Policy::kWholeExpert), host(f, control));
    cache.initialize();
    lease = cache.acquire(0);
  }
  check_bytes(lease, f);
  const auto before = control->finishes;
  auto moved = std::move(lease);
  require(!lease, "moved lease no longer owns slot");
  moved.release();
  require(control->finishes == before + 1 && !moved, "last lease retains storage and fences once");
}
DGPP_TEST(expert_cache_invalid_budget_refused_before_payload_allocation) {
  Fixture f;
  bool called = false;
  auto cfg = f.config(Policy::kAdaptiveFractional);
  cfg.planner.budget_bytes = 1;
  CacheStorageFactory factory = [&](const CacheMemory&, std::span<const std::span<uint8_t>>) -> std::unique_ptr<ExpertCacheStorage> {
    called = true;
    throw std::runtime_error("unexpected allocation");
  };
  refuses([&] { ExpertCache cache(f.store, cfg, factory); });
  require(!called, "budget check precedes backend allocation");
  cfg = f.config(Policy::kAdaptiveFractional);
  cfg.planner.minimum_fraction = 1;
  refuses([&] { ExpertCache cache(f.store, cfg, factory); });
  require(!called, "universal minimum validated before any allocation");
}
DGPP_TEST(expert_cache_thread_handoff_requires_quiescent_explicit_release_and_bind) {
  Fixture f;
  ExpertCache cache(f.store, f.config(Policy::kAdaptiveFractional), host(f));
  cache.initialize();
  std::exception_ptr failure;
  std::thread unauthorized([&] {
    try {
      refuses([&] { cache.bind_execution_thread(); });
      refuses([&] { (void)cache.stats(); });
      std::array<const uint8_t*, 1> addresses;
      refuses([&] { cache.prepared_addresses(std::array<size_t, 1>{0}, addresses); });
    } catch (...) { failure = std::current_exception(); }
  });
  unauthorized.join();
  if (failure) std::rethrow_exception(failure);
  auto lease = cache.acquire(0);
  refuses([&] { cache.release_execution_thread(); });
  lease.release();
  cache.release_execution_thread();
  refuses([&] { (void)cache.telemetry(); });
  std::thread engine([&] {
    try {
      cache.bind_execution_thread();
      auto work = cache.acquire(1);
      check_bytes(work, f);
      work.release();
      require(cache.telemetry().cache.active_execution_slots == 0, "new owner publishes completed metrics");
      cache.release_execution_thread();
    } catch (...) { failure = std::current_exception(); }
  });
  engine.join();
  if (failure) std::rethrow_exception(failure);
  cache.bind_execution_thread();
  require(cache.stats().requests == 2, "startup owner resumes after the worker joins");
}
DGPP_TEST(expert_resource_monitor_hysteresis_and_sampling_are_independent_of_wall_clock) {
  Fixture f;
  const auto mem = f.dir / "meminfo", block = f.dir / "stat";
  auto write = [&](uint64_t gib, uint64_t busy) {
    std::ofstream(mem) << "MemTotal: 131828224 kB\nMemAvailable: " << gib * 1024 * 1024 << " kB\n";
    std::ofstream(block) << "0 0 0 0 0 0 0 0 0 " << busy << " 0\n";
  };
  ResourcePressureMonitor monitor(mem.string(), block.string());
  write(3, 100);
  auto s = monitor.sample(1000);
  require(s.memory_pressure && !s.storage_busy_fraction && s.sample == 1, "first sample has no storage interval");
  write(5, 1050);
  require(monitor.sample(1500).sample == 1, "sampling capped at one hertz without filesystem rereads");
  s = monitor.sample(2000);
  require(s.memory_pressure && s.storage_pressure && *s.storage_busy_fraction == .95, "pressure thresholds and device interval");
  write(5, 1850);
  s = monitor.sample(3000);
  require(s.memory_pressure && s.storage_pressure, "both pressure signals retain hysteresis in their middle bands");
  write(7, 2450);
  s = monitor.sample(4000);
  require(s.background_allowed() && *s.available_bytes == 7ull * 1024 * 1024 * 1024 && *s.storage_busy_fraction == .6,
          "both gates resume below their release thresholds");
}
DGPP_TEST(expert_resource_monitor_unknown_reset_and_malformed_signals_do_not_invent_utilization) {
  Fixture f;
  const auto mem = f.dir / "meminfo", block = f.dir / "stat";
  ResourcePressureMonitor monitor(mem.string(), block.string());
  auto s = monitor.sample(1000);
  require(s.background_allowed() && !s.available_bytes && !s.storage_busy_fraction, "missing signals are unknown");
  std::ofstream(mem) << "MemAvailable: 0 kB\n";
  std::ofstream(block) << "0 0 0 0 0 0 0 0 0 1000 0\n";
  s = monitor.sample(2000);
  require(s.available_bytes == 0 && s.memory_pressure && !s.storage_busy_fraction, "zero memory is a valid pressure signal");
  std::ofstream(mem) << "MemAvailable: 18446744073709551615 kB\n";
  std::ofstream(block) << "0 0 0 0 0 0 0 0 0 50 0\n";
  s = monitor.sample(3000);
  require(!s.available_bytes && !s.storage_busy_fraction && s.background_allowed(), "overflow and reset counters become unknown");
  for (const auto text : {"MemAvailable: -1 kB\n", "MemAvailable: 10 MB\n", "MemAvailable: 10 kB extra\n"}) {
    std::ofstream(mem) << text;
    s = monitor.sample(4000 + s.sample * 1000);
    require(!s.available_bytes, "malformed memory source is unknown");
  }
  ResourcePressureLimits bad;
  bad.storage_resume_fraction = bad.storage_pause_fraction;
  refuses([&] { ResourcePressureMonitor invalid(mem.string(), block.string(), bad); });
}
DGPP_TEST(expert_cache_resource_pressure_defers_only_background_work) {
  for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
    Fixture f;
    ResourcePressure pressure;
    pressure.memory_pressure = true;
    ExpertCache cache(f.store, f.config(policy), host(f), [&] { return pressure; });
    cache.initialize();
    const auto before = cache.residency().chunks;
    const auto reads = f.store->stats().calls;
    for (int i = 0; i < 32; ++i) cache.observe(std::array<size_t, 1>{0});
    cache.adapt();
    require(cache.prefetch(0) == 0 && cache.residency().chunks == before && f.store->stats().calls == reads,
            "no background transition or prefetch under pressure");
    auto lease = cache.acquire(0);
    check_bytes(lease, f);
    lease.release();
    require(f.store->stats().calls > reads, "demand still loads all missing bytes under pressure");
    if (policy == Policy::kWholeExpert) require(cache.stats().demand_admissions == 1, "demand admission still reuses required reads");
    pressure.memory_pressure = false;
    pressure.storage_pressure = true;
    cache.adapt();
    require(cache.stats().adaptations_deferred == 2 && cache.stats().prefetches_deferred == 1 && cache.telemetry().pressure.storage_pressure,
            "storage pressure has the same bounded background gate and visible counters");
    for (int i = 0; i < 32; ++i) cache.observe(std::array<size_t, 1>{1});
    pressure.storage_pressure = false;
    const auto demand_reads = f.store->stats().calls;
    cache.adapt();
    require(f.store->stats().calls > demand_reads && !cache.telemetry().pressure.memory_pressure && !cache.telemetry().pressure.storage_pressure,
            "background promotions resume after pressure clears");
  }
}
DGPP_TEST(expert_cache_readiness_observes_completed_reads_without_consuming_them) {
  Fixture f;
  auto cfg = f.config(Policy::kWholeExpert);
  const auto record_bytes = cfg.reads.staging_budget_bytes / cfg.reads.buffers;
  cfg.planner.budget_bytes += 5 * record_bytes;
  cfg.reads.buffers = 8;
  cfg.reads.max_pending = 8;
  cfg.reads.staging_budget_bytes = 8 * record_bytes;
  ExpertCache cache(f.store, cfg, host(f));
  cache.initialize();
  require(!cache.demand_ready(0), "missing unqueued expert is not ready");
  require(cache.lookahead_demand(0) == 4, "queue every chunk of the expert");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!cache.demand_ready(0) && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  require(cache.demand_ready(0), "completed demand tickets make the expert ready");
  require(!cache.demand_ready(1), "other unqueued experts remain unavailable");
  require(cache.residency().chunks[0] == 0, "readiness does not admit staging bytes");
  const auto calls = f.store->stats().calls;
  { auto lease = cache.acquire(0); check_bytes(lease, f); }
  require(f.store->stats().calls == calls, "acquisition reuses the observed ready tickets");
  require(cache.demand_ready(0), "admitted resident expert stays ready");
  refuses([&] { (void)cache.demand_ready(99); });
}

DGPP_TEST(expert_cache_demand_lookahead_is_bounded_under_pressure) {
  for (auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
    Fixture f;
    auto cfg = f.config(policy);
    cfg.reads.prefetch_bytes = 0;
    ResourcePressure pressure;
    pressure.memory_pressure = pressure.storage_pressure = true;
    ExpertCache cache(f.store, cfg, host(f), [&] { return pressure; });
    cache.initialize();
    const auto before = cache.residency().chunks;
    require(cache.prefetch(0) == 0, "speculative reads remain pressure gated");
    const auto accepted = cache.read_stats().accepted;
    require(cache.lookahead_demand(0) == 1, "known demand uses reserved staging despite pressure");
    require(cache.lookahead_demand(0) == 0 && cache.lookahead_demand(1) == 0,
            "repeated or additional lookahead cannot consume the current-demand reserve");
    require(cache.read_stats().accepted == accepted + 1 && cache.read_stats().speculative_bytes == 0,
            "known demand coalesces without speculative budget");
    require(cache.residency().chunks == before, "lookahead alone never admits or evicts weights");
    auto lease = cache.acquire(0);
    check_bytes(lease, f);
    lease.release();
    require(cache.read_stats().staging_peak <= cfg.reads.staging_budget_bytes,
            "lookahead and synchronous acquisition share the bounded pool");
  }
}

DGPP_TEST(expert_cache_prime_demand_preserves_policy_and_reuses_reads) {
  for (auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
    Fixture f;
    auto cfg = f.config(policy);
    const auto record_bytes = cfg.reads.staging_budget_bytes / cfg.reads.buffers;
    cfg.planner.minimum_fraction = 0;
    cfg.execution_slots = 4;
    cfg.planner.budget_bytes += 2*pack_chunk(f.sources,128,128).layout.allocation_bytes;
    cfg.planner.budget_bytes += (16-cfg.reads.buffers)*record_bytes;
    cfg.reads.buffers = cfg.reads.max_pending = 16;
    cfg.reads.staging_budget_bytes = 16*record_bytes;
    ExpertCache cache(f.store, cfg, host(f));
    cache.initialize();
    const auto before = cache.residency().chunks;
    const auto observations = cache.observations();
    const std::array<size_t,2> mapping{0,1};
    const std::array<int32_t,4> ids{1,0,1,0};
    const auto accepted_before = cache.read_stats().accepted;
    const size_t expected = cache.experts()[0].records.size()-before[0] +
                            cache.experts()[1].records.size()-before[1];
    require(expected > 0 && cache.prime_demand(ids,mapping) == expected,
            "deduplicated first wave queues only missing chunks, including fractional experts");
    require(cache.prime_demand(ids,mapping) == 0, "repeat submission shares existing tickets");
    require(cache.observations() == observations && cache.residency().chunks == before,
            "early I/O neither observes nor admits experts");
    require(cache.read_stats().speculative_bytes == 0, "exact early reads have demand priority");
    { auto lease = cache.acquire(0); check_bytes(lease,f); }
    require(cache.read_stats().accepted == accepted_before+expected, "execution reuses early records");
    require(cache.read_stats().staging_peak <= cfg.reads.staging_budget_bytes, "same staging budget");
    const std::array<int32_t,1> invalid{-1};
    refuses([&] { cache.prime_demand(invalid,mapping); });
  }
}

int main() { return dgpp::test::run_all(); }

DGPP_TEST(expert_cache_demand_io_overlaps_current_chunk_completion_with_two_buffers) {
  for (const auto format : {Format::kMxfp4, Format::kNvfp4}) {
    for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
      Fixture f(format, true);
      auto cfg = f.config(policy);
      const auto record_bytes = f.store->records().front().layout.record_bytes;
      cfg.reads.buffers = 2;
      cfg.reads.staging_budget_bytes = 2 * record_bytes;
      cfg.planner.budget_bytes -= record_bytes;
      auto control = std::make_shared<Control>();
      ExpertCache cache(f.store, cfg, host(f, control));
      cache.initialize();
      const auto initial_chunks = cache.residency().chunks[0];
      require(initial_chunks <= 2, "at least two demand chunks exercise overlap");
      const auto calls = f.store->stats().calls;
      bool overlapped = false;
      control->before_finish = [&] {
        if (!control->staged_assemblies || overlapped) return;
        // Simulate a backend copy still reading the first staging buffer.
        // A serial loader cannot complete a second file read before this
        // callback returns. The other staging buffer must make progress.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (f.store->stats().calls < calls + 2 && std::chrono::steady_clock::now() < deadline)
          std::this_thread::yield();
        require(f.store->stats().calls >= calls + 2,
                "next demand read completes before the current GPU copy fence");
        overlapped = true;
      };
      auto lease = cache.acquire(0);
      control->before_finish = {};
      require(overlapped, "bounded demand pipeline was exercised");
      check_bytes(lease, f, 0);
      require(f.store->stats().calls == calls + 4 - initial_chunks,
              "look-ahead coalesces without duplicate file reads");
      require(cache.read_stats().staging_peak <= cache.memory().staging_bytes,
              "overlap stays inside the preallocated staging budget");
      lease.release();
    }
  }
}

DGPP_TEST(expert_cache_parallel_demand_window_preserves_bytes_and_staging_reserve) {
  for (const auto format : {Format::kMxfp4, Format::kNvfp4}) {
    for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
      Fixture f(format, true);
      auto cfg = f.config(policy);
      const auto record_bytes = cfg.reads.staging_budget_bytes / cfg.reads.buffers;
      cfg.planner.budget_bytes += 5 * record_bytes;
      cfg.reads.buffers = 8;
      cfg.reads.workers = 4;
      cfg.reads.max_pending = 16;
      cfg.reads.staging_budget_bytes = 8 * record_bytes;
      auto control = std::make_shared<Control>();
      ExpertCache cache(f.store, cfg, host(f, control));
      cache.initialize();
      const auto calls = f.store->stats().calls;
      const auto missing = 4 - cache.residency().chunks[0];
      bool pipelined = false;
      control->before_finish = [&] {
        if (!control->staged_assemblies || pipelined) return;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (f.store->stats().calls < calls + missing && std::chrono::steady_clock::now() < deadline)
          std::this_thread::yield();
        require(f.store->stats().calls == calls + missing,
                "all missing chunks read while the first device copy is still consuming staging");
        pipelined = true;
      };
      { auto lease = cache.acquire(0); check_bytes(lease, f, 0); }
      control->before_finish = {};
      require(pipelined, "parallel demand window was exercised");
      (void)cache.prefetch(1);  // independent tickets must keep their staging reserve
      for (size_t expert : {size_t{0}, size_t{2}, size_t{3}, size_t{0}}) {
        cache.observe(std::array<size_t, 1>{expert});
        auto lease = cache.acquire(expert);
        check_bytes(lease, f, expert);
        require(cache.read_stats().staging_in_use <= cache.memory().staging_bytes,
                "parallel read window stays inside preallocated staging");
      }
      require(cache.memory().allocated_bytes() <= cfg.planner.budget_bytes,
              "parallel reads remain charged to the common expert budget");
    }
  }
}

DGPP_TEST(expert_cache_staging_sources_survive_a_failed_completion_fence) {
  for (const auto format : {Format::kMxfp4, Format::kNvfp4}) {
    for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
      for (const bool fail : {false, true}) {
        Fixture f(format, true);
        auto control = std::make_shared<Control>();
        ExpertCache cache(f.store, f.config(policy), host(f, control));
        cache.initialize();
        const auto completed = cache.read_stats().completed;
        require(cache.prefetch(0) == 2, "two ready staging sources exercise batched copies");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (cache.read_stats().completed < completed + 2 && std::chrono::steady_clock::now() < deadline)
          std::this_thread::yield();
        require(cache.read_stats().completed == completed + 2, "prefetched reads completed");
        bool batched = false;
        control->before_finish = [&] {
          if (!control->staged_assemblies || batched) return;
          require(control->staged_assemblies >= 1, "submitted copy reaches its completion fence");
          require(cache.read_stats().staging_in_use >= cache.memory().staging_bytes / 3,
                  "every pending copy retains its staging source through the fence");
          batched = true;
          control->fail_finish = fail;
        };
        if (fail) {
          refuses([&] { (void)cache.acquire(0); });
          require(cache.stats().poisoned && cache.read_stats().staging_in_use >= cache.memory().staging_bytes / 3,
                  "failed completion keeps its source alive and poisons the cache");
          refuses([&] { (void)cache.acquire(0); });
        } else {
          auto lease = cache.acquire(0);
          check_bytes(lease, f, 0);
          require(cache.read_stats().staging_in_use == 0, "successful batch releases its sources");
        }
        require(batched, "copy completion fence was exercised");
        control->before_finish = {};
        control->fail_finish = false;
      }
    }
  }
}

DGPP_TEST(expert_cache_ready_batch_exact_bounded_and_admitted) {
  for (const auto format : {Format::kNvfp4, Format::kMxfp4})
    for (const auto policy : {Policy::kWholeExpert, Policy::kAdaptiveFractional}) {
      Fixture f(format, true);
      auto cfg = f.config(policy);
      // Reserve enough scratch for concurrent experts plus fractional donor
      // unpacking without changing the cache population budget.
      cfg.planner.budget_bytes += 2 * f.expected().size();
      cfg.execution_slots = 4;
      auto control = std::make_shared<Control>(); control->native = true;
      ExpertCache cache(f.store, cfg, host(f, control));
      cache.initialize();
      const std::vector<size_t> selected{3, 2, 1, 0};
      cache.observe(selected);
      size_t callbacks = 0, done = 0;
      cache.execute_ready(selected, [&](auto indices, auto leases) {
        ++callbacks;
        for (size_t i = 0; i < indices.size(); ++i) {
          const auto expected = f.expected(selected[indices[i]]);
          require(std::equal(expected.begin(), expected.end(), leases[i].data()), "ready expert exact payload");
          ++done;
        }
        if (done == 1 && policy == Policy::kWholeExpert)
          require(cache.read_stats().completed < 16, "first expert runs before all expert reads finish");
      });
      require(done == selected.size() && callbacks > 1, "independent ready callbacks cover all experts");
      require(control->assembly_batches > 0, "ready reads use batched assembly");
      require(cache.stats().active_execution_slots == 0, "ready scratch retired");
      require(cache.read_stats().staging_peak <= cache.memory().staging_bytes, "bounded ready staging");
      for (auto e : selected) {
        auto lease = cache.acquire(e, true);
        const auto expected = f.expected(e);
        require(std::equal(expected.begin(), expected.end(), lease.data()), "deferred admission preserves expert");
      }
    }
}

DGPP_TEST(expert_cache_ready_callback_failure_poisons_and_retires) {
  Fixture f;
  ExpertCache cache(f.store, f.config(Policy::kWholeExpert), host(f));
  cache.initialize();
  const std::vector<size_t> selected{0, 1};
  refuses([&] { cache.execute_ready(selected, [](auto, auto) { throw std::runtime_error("consumer failed"); }); });
  require(cache.stats().poisoned && cache.stats().active_execution_slots == 0, "failed batch poisons and retires scratch");
  refuses([&] { (void)cache.acquire(0); });
}

DGPP_TEST(expert_cache_next_group_is_reserved_before_current_execution) {
  for (const size_t buffers : {size_t{8},size_t{16}}) {
    Fixture f(Format::kNvfp4,true);
    auto cfg=f.config(Policy::kWholeExpert);
    const size_t record_bytes=cfg.reads.staging_budget_bytes/cfg.reads.buffers;
    cfg.planner.minimum_fraction=0;
    cfg.planner.budget_bytes+=(buffers-cfg.reads.buffers)*record_bytes;
    cfg.reads.buffers=cfg.reads.max_pending=buffers;
    cfg.reads.staging_budget_bytes=buffers*record_bytes;
    ExpertCache cache(f.store,cfg,host(f));
    cache.initialize();
    const std::array<size_t,4> selected{0,1,2,3};
    size_t done=0;
    cache.execute_ready(selected,[&](auto inputs,auto leases) {
      if (done==0 && buffers==16) require(cache.read_stats().accepted==16,
          "every read for the next group is submitted before current execution");
      for (size_t j=0;j<inputs.size();++j) {
        const auto expected=f.expected(selected[inputs[j]]);
        require(std::equal(expected.begin(),expected.end(),leases[j].data()),"group source bytes preserved");
        ++done;
      }
    });
    require(done==4 && cache.telemetry().file.calls==16,"both groups execute with one read per missing chunk");
    require(cache.read_stats().staging_peak<=cfg.reads.staging_budget_bytes,"two groups stay inside original reservation");
  }
}

DGPP_TEST(expert_cache_single_miss_executes_at_retained_address) {
  const char* mode = std::getenv("DGPP_EXPERT_DIRECT_NATIVE_ADMISSION");
  if (!mode || std::string_view(mode) != "2") dgpp::test::skip("requires direct admission mode 2");
  Fixture f(Format::kMxfp4, true);
  auto cfg = f.config(Policy::kWholeExpert);
  cfg.packed_fp4 = true;
  cfg.planner.learn_load_cost = false;
  cfg.planner.budget_bytes += cfg.execution_slots * f.expected().size();
  auto control = std::make_shared<Control>();
  control->native = true;
  ExpertCache cache(f.store, cfg, host(f, control));
  cache.initialize();
  for (size_t expert : {0u, 1u, 2u, 3u}) {
    const std::array demand{expert};
    cache.observe(demand);
    const uint8_t* packed = nullptr;
    cache.execute_ready(demand, [&](auto, auto leases) {
      check_bytes(leases.front(), f, expert);
      packed = leases.front().packed_data();
      require(packed != leases.front().data(), "consumer uses retained storage");
    });
    require(packed && packed == cache.prepared_address(expert), "published address is the executed extent");
    auto native = cache.acquire(expert);
    require(native.packed_data() == packed, "next reader sees the same extent");
    check_bytes(native, f, expert);
  }
}

DGPP_TEST(expert_cache_mapped_native_decode_retains_from_staging_after_first_use) {
  Fixture f;
  auto cfg = f.config(Policy::kWholeExpert);
  auto& id = f.identity;
  id.native_mx = true;
  id.chunk_intermediate = id.intermediate / id.world;
  auto layout = native_mx_record(id);
  std::vector<RecordKey> keys;
  for (uint32_t i = 0; i < 4; ++i) keys.push_back({0, i, 0, false});
  const auto path = f.path + ".native-mx";
  ExpertStoreBuilder builder(path, id, keys);
  for (size_t i = 0; i < keys.size(); ++i)
    builder.write(i, PackedChunk{layout, std::vector<uint8_t>(layout.allocation_bytes, 7+i)});
  builder.finish();
  auto store = std::make_shared<ExpertStore>(path, id, keys.size(), IoMode::kBuffered);
  cfg.packed_fp4 = cfg.reads.require_mx_nibbles = cfg.mapped_native_decode = true;
  cfg.planner.learn_load_cost = false;
  cfg.reads.buffers = cfg.execution_slots = 2;
  cfg.reads.staging_budget_bytes = cfg.reads.buffers * layout.record_bytes;
  cfg.planner.budget_bytes = cfg.reads.staging_budget_bytes + 4 * f.expected().size() + 4 * layout.allocation_bytes;
  auto ctl = std::make_shared<Control>();
  ctl->native = true;
  ExpertCache cache(store, cfg, host(f, ctl));
  cache.initialize();
  // The second wave reuses the first wave's two staging buffers.
  for (const auto selected : {std::array<size_t,2>{0,1}, std::array<size_t,2>{2,3}}) {
    const bool graph_layer = selected.front() == 2;
    cache.observe(selected);
    const size_t retained_before = ctl->retains;
    cache.execute_ready(selected, [&](auto inputs, auto leases) {
      require(ctl->retains == retained_before, "retention follows first-use submission");
      for (size_t j = 0; j < inputs.size(); ++j) {
        const auto* bytes = leases[j].packed_data();
        const auto expert = selected[inputs[j]];
        require(bytes[0] == 7+expert && bytes[layout.allocation_bytes-1] == 7+expert, "mapped source identity");
      }
    }, nullptr, {}, false, graph_layer);
    std::array<const uint8_t*,2> bindings;
    cache.prepared_addresses(selected, bindings, true);
    require(ctl->binding_lookups == (graph_layer ? 2u : 0u), "only graph retention permits unjoined bindings");
    cache.set_execution_context(nullptr);
    require(ctl->transfer_joins == (graph_layer ? 1u : 0u), "join retained bytes before the next graph");
    cache.prepared_addresses(selected, bindings, true);
    require(ctl->binding_lookups == (graph_layer ? 2u : 0u), "stream handoff clears deferred publication");
  }
  require(ctl->retains == 4 && ctl->staging_retires == 4 && ctl->staged_assemblies == 0,
          "one retention and reader fence per miss, zero scratch assemblies");
  for (size_t i = 0; i < keys.size(); ++i)
    require(cache.prepared_address(i) && *cache.prepared_address(i) == 7+i, "retained bytes survive staging reuse");
}

DGPP_TEST(expert_cache_native_wave_matches_sequential_admissions) {
  const char* mode = std::getenv("DGPP_EXPERT_DIRECT_NATIVE_ADMISSION");
  if (!mode || std::string_view(mode) != "2") dgpp::test::skip("requires direct admission mode 2");
  Fixture f;
  auto cfg = f.config(Policy::kWholeExpert);
  f.identity.native_mx = true;
  f.identity.chunk_intermediate = f.identity.intermediate / f.identity.world;
  const auto layout = native_mx_record(f.identity);
  const auto path = f.path + ".native-mx";
  std::vector<RecordKey> keys;
  for (uint32_t i = 0; i < 6; ++i) keys.push_back({0, i, 0, false});
  ExpertStoreBuilder writer(path, f.identity, keys);
  for (size_t i = 0; i < keys.size(); ++i)
    writer.write(i, PackedChunk{layout, std::vector<uint8_t>(layout.allocation_bytes, 10+i)});
  writer.finish();
  auto store = std::make_shared<ExpertStore>(path, f.identity, keys.size(), IoMode::kBuffered);
  cfg.packed_fp4 = cfg.reads.require_mx_nibbles = true;
  cfg.planner.learn_load_cost = false;
  cfg.planner.cooldown_routes = 3;
  cfg.planner.decay_routes = 1e30;
  cfg.reads.buffers = cfg.execution_slots = 2;
  cfg.reads.staging_budget_bytes = 2 * layout.record_bytes;
  cfg.planner.budget_bytes = cfg.reads.staging_budget_bytes + 4*f.expected().size() + 2*layout.allocation_bytes;
  for (const bool mapped : {false, true}) {
    cfg.mapped_native_decode = mapped;
    auto ctl = std::make_shared<Control>();
    ctl->native = true;
    ExpertCache cache(store, cfg, host(f, ctl));
    cache.initialize();
    auto policy = cfg.planner;
    policy.budget_bytes = 2 * layout.allocation_bytes;
    ResidencyPlanner reference(policy, std::vector<ExpertSpec>(keys.size(), {{layout.allocation_bytes}, 1.0}));
    const auto observe = [&](std::span<const size_t> ids) { cache.observe(ids); reference.observe(ids); };
    const auto wave = [&](std::array<size_t,2> ids) {
      observe(ids);
      std::array<const uint8_t*,2> executed{};
      cache.execute_ready(ids, [&](auto inputs, auto leases) {
        for (size_t i = 0; i < inputs.size(); ++i) {
          const auto input = inputs[i];
          const auto* bytes = leases[i].packed_data();
          require(bytes[0] == 10+ids[input] && bytes[layout.allocation_bytes-1] == bytes[0], "wave first-use bytes");
          executed[input] = bytes;
        }
      }, nullptr, {}, false, true);
      for (const auto e : ids) {
        auto plan = reference.propose_admission(e);
        if (plan.load_bytes) reference.commit_admission(e, plan);
      }
      const auto& got = cache.residency();
      const auto& expected = reference.current();
      require(got.chunks == expected.chunks && got.generation == expected.generation &&
              got.cache_bytes == expected.cache_bytes && got.load_bytes == expected.load_bytes &&
              got.release_bytes == expected.release_bytes, "wave and sequential planner agree");
      for (size_t e = 0; e < keys.size(); ++e) {
        auto* bytes = cache.prepared_address(e);
        require(bool(bytes) == bool(expected.chunks[e]), "victim binding removed");
        if (bytes) require(*bytes == 10+e, "retained bytes at correct binding");
      }
      for (size_t i = 0; i < ids.size(); ++i)
        if (!mapped && expected.chunks[ids[i]]) require(cache.prepared_address(ids[i]) == executed[i], "direct final slot");
    };
    observe(std::array<size_t,2>{0,1});
    wave({0,1});                     // free space
    wave({2,3});                     // both donors in cooldown
    observe(std::array<size_t,2>{3,3});
    wave({2,3});                     // tie rejects 2, 3 gets lowest-ID donor
    observe(std::array<size_t,8>{4,5,4,5,4,5,4,5});
    wave({4,5});                     // two different victims
    require(cache.stats().native_admission_waves == 4 && ctl->retains == 5, "four waves, five admissions");
  }
}
