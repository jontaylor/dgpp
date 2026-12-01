// Compare the real admission policy and V2 reconstruction at fixed K with
// both physical layouts. Pass the offline packer executable as argv[1].
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

#include "loaders/expert_cache.hpp"
#include "loaders/mx_packet_codec.hpp"

namespace {
using namespace dgpp::expert;
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
struct Fixture {
  fs::path dir;
  StoreIdentity id;
  std::vector<Bytes> native;
  Fixture() {
    char pattern[] = "/tmp/dgpp-packet-pool-XXXXXX";
    check(::mkdtemp(pattern) != nullptr, "mkdtemp");
    dir = pattern;
  }
  ~Fixture() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  std::shared_ptr<ExpertStore> build(const char* packer) {
    id.native_mx = true;
    id.hidden = 320;
    id.intermediate = id.chunk_intermediate = 192;
    id.checkpoint_sha256[0] = 42;
    auto layout = native_mx_record(id);
    std::vector<RecordKey> keys;
    for (size_t n = 0; n < 6; ++n) keys.push_back({0, uint32_t(n), 0, false});
    ExpertStoreBuilder builder(dir / "native", id, keys);
    std::mt19937 rng(172);
    for (unsigned n = 0; n < 6; ++n) {
      Bytes b(layout.allocation_bytes, uint8_t((n + 1) * 17));
      if (n >= 4)
        for (auto& x : b) x = static_cast<uint8_t>(rng());
      builder.write(n, {layout, b});
      b.resize(layout.record_bytes);
      native.push_back(std::move(b));
    }
    builder.finish();
    auto child = ::fork();
    check(child >= 0, "fork");
    if (!child) {
      ::execl(packer, packer, "pack", (dir / "native").c_str(), (dir / "packets").c_str(),
              "--threads", "3", nullptr);
      ::_exit(127);
    }
    int status = 0;
    check(::waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status),
          "fixture pack failed");
    id.mx_packet = true;
    return std::make_shared<ExpertStore>(dir / "packets", id, keys.size(), IoMode::kBuffered, true);
  }
};

class Storage final : public ExpertCacheStorage {
 public:
  explicit Storage(const CacheMemory& m)
      : mem_(m), slab_(m.cache_pool_bytes()), output_(m.execution_slot_bytes * m.execution_slots) {
    if (m.packet_pool.enabled()) map_.emplace(m.packet_pool);
  }
  const CacheMemory& memory() const override { return mem_; }
  PacketPoolMap* packet_pool() override { return map_ ? &*map_ : nullptr; }
  void retain(size_t l, std::span<const uint8_t> b) override {
    auto write = [&](uint64_t offset) { std::memcpy(slab_.data() + offset, b.data(), b.size()); };
    if (map_)
      map_->retain(
          l, b.size(),
          [&](uint64_t to, uint64_t from, uint32_t bytes) {
            std::memcpy(slab_.data() + to, slab_.data() + from, bytes);
          },
          write);
    else
      write(l * mem_.cache_slot_bytes);
  }
  void assemble(size_t slot, const StoreRecord& r, std::optional<size_t> l,
                std::span<const uint8_t> b) override {
    if (l) {
      auto length = r.layout.allocation_bytes;
      auto offset = map_ ? map_->source(*l, length) : *l * mem_.cache_slot_bytes;
      b = std::span(slab_).subspan(offset, length);
    }
    auto dest = std::span(output_).subspan(slot * mem_.execution_slot_bytes,
                                           (mem_.packet_native_bytes + 4095) / 4096 * 4096);
    dgpp::mx_packet::decode(b, 320, 192, dest);
    ++decodes_;
  }
  void begin_execution(size_t) override {}
  const uint8_t* execution_data(size_t slot) const override {
    return output_.data() + slot * mem_.execution_slot_bytes;
  }
  const uint8_t* packed_execution_data(size_t slot) override { return execution_data(slot); }
  uint64_t packet_decode_records() const override { return decodes_; }
  void finish() override {}

 private:
  CacheMemory mem_;
  Bytes slab_, output_;
  std::optional<PacketPoolMap> map_;
  uint64_t decodes_ = 0;
};

struct History {
  std::vector<std::vector<size_t>> sets;
  uint64_t hits = 0, misses = 0;
};
History run(const Fixture& fixture, std::shared_ptr<ExpertStore> store, bool classes) {
  CacheConfig cfg;
  cfg.packet_size_classes = classes;
  cfg.packed_fp4 = cfg.reads.require_mx_nibbles = true;
  cfg.reads.workers = 2;
  cfg.reads.buffers = 4;
  cfg.execution_slots = 3;
  cfg.reads.staging_budget_bytes = UINT64_MAX;
  cfg.planner.minimum_fraction = 0;
  cfg.planner.learn_load_cost = false;
  cfg.planner.cooldown_routes = 1;
  cfg.planner.decay_routes = 8;
  cfg.planner.adaptation_bytes = UINT64_MAX;
  cfg.planner.budget_bytes = UINT64_MAX;
  auto preflight_id = fixture.id;
  preflight_id.checkpoint_sha256.fill(0);
  const auto sizes = ExpertStore::plan_packet_sizes(fixture.dir / "packets", preflight_id,
                                                    store->records().size(), classes);
  auto all = expert_cache_memory(fixture.id, cfg, sizes);
  auto charge = 3 * all.cache_slot_bytes;
  if (classes) {
    auto p = plan_packet_pool(sizes.sorted_blob_bytes, UINT64_MAX, 3);
    check(p.small_slots == 1 && p.large_slots == 2, "unexpected optimum");
    charge = p.bytes();
  }
  cfg.planner.budget_bytes =
      all.staging_bytes + all.execution_slots * all.execution_slot_bytes + charge;
  auto pre = expert_cache_memory(fixture.id, cfg, sizes);
  ExpertCache cache(store, cfg,
                    [](const CacheMemory& m, auto) { return std::make_unique<Storage>(m); });
  check(cache.memory() == pre && pre.cache_slots == 3 && pre.cache_pool_bytes() == charge &&
            pre.allocated_bytes() == cfg.planner.budget_bytes,
        "preflight/storage charge mismatch");
  cache.initialize();
  History h;
  auto snapshot = [&] {
    const auto t = cache.telemetry();
    auto live = cache.residency().chunks;
    uint64_t payload = 0, n = 0;
    for (size_t i = 0; i < live.size(); ++i)
      if (live[i]) {
        payload += store->records()[i].layout.allocation_bytes;
        ++n;
      }
    check(t.resident_chunks == n && t.packet_resident_payload_bytes == payload &&
              t.resident_bytes >= payload && t.resident_bytes <= charge,
          "resident accounting");
    if (classes) {
      auto& u = t.packet_pool_usage;
      check(u.small_live + u.large_live == n &&
                t.resident_bytes == u.small_live * pre.packet_pool.small_stride +
                                        u.large_live * pre.packet_pool.large_stride,
            "occupied stride accounting");
    }
    h.sets.push_back(std::move(live));
  };
  auto scalar = [&](size_t e, unsigned heat) {
    for (unsigned i = 0; i < heat; ++i) cache.observe(std::array{e});
    auto lease = cache.acquire(e, true);
    check(std::equal(fixture.native[e].begin(), fixture.native[e].end(), lease.packed_data()),
          "scalar lost native bytes");
    lease.release();
    snapshot();
  };
  scalar(0, 1);
  scalar(1, 1);
  scalar(4, 1);
  scalar(1, 12);
  scalar(4, 12);
  scalar(5, 32);
  if (classes)
    check(cache.telemetry().packet_pool_usage.relocations > 0,
          "large admission missed borrowed small relocation");
  auto wave = [&](std::array<size_t, 3> seq, bool prefill) {
    cache.observe(seq, prefill);
    std::array<bool, 3> seen{};
    cache.execute_ready(
        seq,
        [&](auto positions, auto leases) {
          for (size_t j = 0; j < leases.size(); ++j) {
            auto pos = positions[j];
            auto& gold = fixture.native[seq[pos]];
            check(!seen[pos] && std::equal(gold.begin(), gold.end(), leases[j].packed_data()),
                  "queued hit or miss lost native bytes");
            seen[pos] = true;
          }
        },
        nullptr, {}, prefill);
    check(std::all_of(seen.begin(), seen.end(), [](bool x) { return x; }), "incomplete wave");
    snapshot();
  };
  for (bool prefill : {false, true}) {
    wave({3, 4, 1}, prefill);
    wave({1, 5, 2}, prefill);
    wave({0, 1, 5}, prefill);
    cache.adapt();
    snapshot();
  }
  auto t = cache.telemetry();
  h.hits = t.cache.packet_hit_decodes;
  h.misses = t.cache.packet_miss_decodes;
  check(h.hits && h.misses && t.cache.evictions && !t.cache.poisoned,
        "missing mixed eviction coverage");
  if (classes)
    check(t.cache.promotion_bytes == t.packet_pool_usage.placed_slot_bytes &&
              t.cache.demotion_bytes == t.packet_pool_usage.released_slot_bytes,
          "promotion/demotion bytes");
  return h;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    check(argc == 2, "usage: mx_packet_pool_cache_test PATH_TO_MX_PACKET_PACK");
    Fixture fixture;
    auto store = fixture.build(argv[1]);
    auto a = run(fixture, store, false), b = run(fixture, store, true);
    check(a.sets == b.sets && a.hits == b.hits && a.misses == b.misses,
          "size classes changed fixed-K admission");
    std::puts(
        "Equal fixed-K admission, actual slab accounting, scalar/ready mixed evictions and native "
        "bytes passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
