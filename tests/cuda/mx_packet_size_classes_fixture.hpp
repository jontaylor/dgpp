// Included after the common host/device Probe in mx_packet_cache_test.cpp.
// Only four bodies are read, even when the complete rank index is supplied.
void check_direct_prefill_groups(const std::shared_ptr<ExpertStore>& store, CacheConfig cfg,
    const std::vector<size_t>& ids, const std::array<std::vector<uint8_t>, 4>& gold,
    size_t borrower, uint64_t pool_bytes) {
  const auto& id = store->identity();
  const auto enabled = [](const char* key) {
    const auto* v = std::getenv(key);
    return v && std::string_view(v) == "1";
  };
  const bool grouped = enabled("DGPP_MX_PACKET_DIRECT_PREFILL_GROUP");
  const bool ready_groups = enabled("DGPP_EXPERT_READY_GROUPS");
  const bool ready_prefill = enabled("DGPP_EXPERT_READY_PREFILL");
  cfg.reads.buffers = cfg.execution_slots = 2;
  cfg.reads.adjacent_records = cfg.reads.prefill_adjacent_records = 1;
  const auto mem = expert_cache_memory(id, cfg, store->packet_sizes());
  cfg.planner.budget_bytes = mem.staging_bytes + mem.execution_slots*mem.execution_slot_bytes + pool_bytes;
  Probe probe(native_mx_record(id).allocation_bytes);
  probe.prepare_packet_capture();
  ExpertCache cache(store, cfg, probe.factory(id));
  cache.initialize();
  const auto demand = std::span<const size_t>(ids);
  auto bounded = [&](std::span<const size_t> selected, size_t destination) {
    cache.execute_ready(selected, [&](auto positions, auto leases) {
      require(positions.size() == selected.size(), "split complete packet wave");
      for (size_t j = 0; j < positions.size(); ++j) {
        require(positions[j] == j, "reordered packet wave");
        probe.capture_packet(destination+j, leases[j].packet_source(), id);
      }
    }, nullptr, {}, true, false, ReadyGrouping::kCompletePacketWave, PacketDirect::kB12x);
  };
  auto heat = [&](size_t local, size_t count) {
    for (size_t i = 0; i < count; ++i) cache.observe(demand.subspan(local, 1));
  };
  struct Release { ~Release() { release_read(); } } release;
  read_timed_out.store(false);
  held_read.store(store->records()[ids[0]].file_offset);
  require(cache.prime_group(demand.first(2), true) == 2, "cold prefill lookahead");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
  while (!cache.demand_ready(ids[1]) && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  require(!cache.demand_ready(ids[0]) && cache.demand_ready(ids[1]), "missing inverted cold read");
  const auto cold = cache.packet_prefill_group_size(demand, 2, 0, ready_groups, ready_prefill);
  const std::array reverse{ids[1], ids[0]};
  require(cold == (ready_groups ? 1u : 2u) &&
          cache.packet_prefill_group_size(reverse, 2, 0, ready_groups, ready_prefill) ==
              (ready_groups || ready_prefill ? 1u : 2u), "cold prefill group crossed its readiness boundary");
  release_read();
  cache.observe(demand.first(2), true);
  bounded(demand.first(cold), 0);
  if (cold == 1) bounded(demand.subspan(1, 1), 1);
  heat(2, 1);
  bounded(demand.subspan(2, 1), 2);
  probe.check(std::array<size_t,3>{0,1,2}, gold);
  heat(1, 12);
  heat(2, 12);
  heat(3, 32);
  bool rejected = false;
  try { cache.execute_resident_packets(demand, [](auto) { throw std::runtime_error("ran a partial group"); }); }
  catch (const std::logic_error&) { rejected = true; }
  require(rejected && !cache.stats().poisoned, "missing group member bypassed validation");

  // The next cold read is already queued. Its large admission will reuse a
  // physical source of this resident group before the test synchronizes.
  held_read.store(store->records()[ids[3]].file_offset);
  require(cache.prime_group(demand.last(1), true) == 1, "resident work lost cold lookahead");
  const auto before = cache.telemetry();
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  const auto readers = probe.activity.pool_readers;
#endif
  std::array<PacketSource,4> prior{};
  cache.packet_bindings(demand, prior);
  const size_t capacity = std::min(cfg.execution_slots / 2, cfg.reads.buffers);
  size_t groups = 0;
  for (size_t first = 0; first < 3;) {
    const size_t count = cache.packet_prefill_group_size(demand.subspan(first), capacity,
        grouped && first == 0 ? 3 : 0, ready_groups, ready_prefill);
    const auto selected = demand.subspan(first, count);
    if (grouped) {
      cache.execute_resident_packets(selected, [&](auto sources) {
        const auto live = cache.stats();
        require(sources.size() == 3 && live.active_native_leases == 3 && !live.active_execution_slots,
                "resident group used bounded scratch or lacked live ownership");
        for (size_t j = 0; j < sources.size(); ++j) {
          require(sources[j].data == prior[j].data && sources[j].bytes == prior[j].bytes,
                  "wrong physical resident source");
          probe.capture_packet(j, sources[j], id);
        }
      });
    } else bounded(selected, first);
    ++groups;
    first += count;
  }
  const auto hot = cache.telemetry();
  require(groups == (grouped ? 1u : 3u) && !hot.cache.active_native_leases &&
          hot.cache.requests - before.cache.requests == 3 && hot.cache.full_hits - before.cache.full_hits == 3 &&
          hot.cache.packet_direct_resident_experts - before.cache.packet_direct_resident_experts == 3 &&
          hot.file.returned_bytes == before.file.returned_bytes && !hot.cache.packet_decode_records &&
          !cache.demand_ready(ids[3]), "resident prefill waited on I/O, fragmented, or expanded a source");
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  require(probe.activity.pool_readers == readers + groups, "one pool reader fence per actual group");
#endif
  release_read();
  bounded(demand.last(1), 3);
  probe.check(std::array<size_t,4>{0,1,2,3}, gold);
  const auto after = cache.telemetry();
  std::array<PacketSource,4> current{};
  cache.packet_bindings(demand, current);
  require(!read_timed_out && !current[0].data && current[1].data && current[2].data && current[3].data &&
          after.file.returned_bytes - hot.file.returned_bytes == store->records()[ids[3]].layout.record_bytes &&
          !after.cache.packet_decode_records, "ordered cold admission or source lifetime changed");
  if (cfg.packet_size_classes)
    require(current[3].data == prior[borrower].data && current[borrower].data != prior[borrower].data &&
            after.packet_pool_usage.relocations == before.packet_pool_usage.relocations + 1,
            "cold retain failed to move the in-flight borrower");
  // A failed consumer can have submitted its first projection.
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
  const auto previous_fences = probe.activity.pool_readers;
  bool failed = false;
  try {
    cache.execute_resident_packets(demand.last(1), [](auto) { throw std::runtime_error("injected consumer failure"); });
  } catch (const std::runtime_error&) { failed = true; }
  require(failed && cache.stats().poisoned && probe.activity.pool_readers == previous_fences + 1,
          "failed resident group did not retire its reader");
#endif
  std::cout << "prefill_group=" << grouped << " ready_groups=" << ready_groups << " ready_prefill=" << ready_prefill
            << " size_classes=" << cfg.packet_size_classes << " inverted_cold_group=" << cold
            << " resident_groups=" << groups << " resident_experts=3 execution_slots=2 staging_slots=2"
            << " hot_read_bytes=0 expansions=0 relocations=" << after.packet_pool_usage.relocations << '\n';
}

void exercise_size_classes(const std::string& native_path, const std::string& packet_path, bool direct = false) {
  mx_packet::ArchiveHeader header{};
  require(bool(std::ifstream(packet_path, std::ios::binary)
                   .read(reinterpret_cast<char*>(&header), sizeof(header))),
          "packet header");
  StoreIdentity id;
  id.native_mx = true;
  id.rank = header.rank;
  id.world = header.world;
  id.hidden = header.hidden;
  id.chunk_intermediate = header.intermediate;
  id.intermediate = uint64_t(header.intermediate) * header.world;
  std::copy_n(header.checkpoint_sha256, 32, id.checkpoint_sha256.begin());
  ExpertStore native(native_path, id, header.record_count, IoMode::kBuffered, true);
  id.mx_packet = true;
  id.mx_direct_tiles = (header.flags & mx_packet::kDirectTiles) != 0;
  auto store =
      std::make_shared<ExpertStore>(packet_path, id, header.record_count, IoMode::kDirect, true);
  const auto sizes = ExpertStore::plan_packet_sizes(packet_path, id, header.record_count, true);
  const auto mixed = plan_packet_pool(sizes.sorted_blob_bytes, UINT64_MAX, 3);
  require(mixed.slots() == 3 && mixed.small_slots && mixed.large_slots,
          "K=3 requires two populated size classes");
  // Fill every small slot, borrow a large slot for the next small record, and
  // fill all other large slots. The fourth distinct record is large.
  std::vector<size_t> small, large;
  for (size_t r = 0; r < store->records().size(); ++r) {
    if (store->records()[r].layout.allocation_bytes <= mixed.small_stride) {
      if (small.size() <= mixed.small_slots) small.push_back(r);
    } else if (large.size() < mixed.large_slots)
      large.push_back(r);
  }
  require(small.size() == mixed.small_slots + 1 && large.size() == mixed.large_slots,
          "insufficient real records to force a borrow");
  std::vector<size_t> ids = small;
  ids.insert(ids.end(), large.begin(), large.end());
  const size_t borrower = small.size() - 1;
  const auto layout = native_mx_record(id);
  std::array<std::vector<uint8_t>, 4> gold;
  for (size_t i = 0; i < 4; ++i) {
    gold[i].resize(layout.record_bytes);
    native.read(ids[i], gold[i]);
  }
  std::vector<std::vector<size_t>> control;
  for (bool classes : {false, true}) {
    CacheConfig cfg;
    cfg.packed_fp4 = cfg.reads.require_mx_nibbles = true;
    cfg.packet_size_classes = classes;
    if (direct) cfg.packet_direct = id.mx_direct_tiles ? PacketDirect::kB12x : PacketDirect::kV1;
    cfg.reads.workers = 2;
    cfg.reads.buffers = 4;
    cfg.execution_slots = 3;
    cfg.reads.staging_budget_bytes = UINT64_MAX;
    cfg.planner.minimum_fraction = 0;
    cfg.planner.learn_load_cost = false;
    cfg.planner.cooldown_routes = 1;
    cfg.planner.decay_routes = 8;
    cfg.planner.budget_bytes = UINT64_MAX;
    const auto all = expert_cache_memory(id, cfg, sizes);
    const auto payload = classes ? mixed.bytes() : 3 * all.cache_slot_bytes;
    cfg.planner.budget_bytes =
        all.execution_slots * all.execution_slot_bytes + all.staging_bytes + payload;
    Probe probe(layout.allocation_bytes);
    if (direct) probe.prepare_packet_capture();
    ExpertCache cache(store, cfg, probe.factory(id));
    cache.initialize();
    if (direct) {
      const auto incompatible = id.mx_direct_tiles ? PacketDirect::kV1 : PacketDirect::kB12x;
      bool rejected = false;
      try {
        cache.execute_ready(std::array{ids[0]}, [](auto, auto) {}, nullptr, {}, false, false,
                            ReadyGrouping::kAvailable, incompatible);
      } catch (const std::invalid_argument&) { rejected = true; }
      require(rejected && !cache.stats().requests && !cache.stats().poisoned, "incompatible direct consumer accepted");
    }
    require(cache.memory().cache_slots == 3 && cache.memory().cache_pool_bytes() == payload,
            "physical preflight charge");
    std::vector<std::vector<size_t>> decisions;
    auto capture_direct = [&](size_t e, size_t out, const ExpertExecutionLease& lease) {
      const auto source = lease.packet_source();
      require(source.bytes == store->records()[ids[e]].layout.allocation_bytes, "packet lease includes padding");
      require(source.binding(cfg.packet_direct)[2] == uint64_t(id.mx_direct_tiles), "wrong direct projection tag");
      bool refused = false;
      try { (void)lease.packed_data(); } catch (const std::logic_error&) { refused = true; }
      require(refused, "ordinary kernel could read a packet binding");
      probe.capture_packet(out, source, id);
    };
    auto scalar = [&](size_t local, size_t out, unsigned heat) {
      for (unsigned j = 0; j < heat; ++j) cache.observe(std::array{ids[local]});
      if (direct) {
        cache.execute_ready(std::array{ids[local]}, [&](auto, auto leases) {
          capture_direct(local, out, leases.front());
          cache.record_packet_dispatch(false, 1, 1, true);
        }, nullptr, {}, false, true, ReadyGrouping::kAvailable, cfg.packet_direct);
      } else {
        auto lease = cache.acquire(ids[local], true);
        require(bool(lease), "scalar execution backpressure");
        probe.capture(out, lease);
        lease.release();
      }
      decisions.push_back(cache.residency().chunks);
    };
    for (size_t local = 0; local < 3; ++local) scalar(local, local, 1);
    probe.check(std::array<size_t, 3>{0, 1, 2}, gold);
    // Preserve the small borrower and one other hot expert. The cold donor is
    // in a small physical slot, forcing an ordered D2D before its reuse.
    scalar(1, 0, 12);
    scalar(2, 1, 12);
    probe.check(std::array<size_t, 2>{1, 2}, gold);
    auto before = cache.telemetry();
    std::array<PacketSource, 4> prior{};
    if (direct) cache.packet_bindings(ids, prior);
    const auto revision = cache.prepared_revision();
    scalar(borrower, 0, 1);
    scalar(3, 1, 32);  // No host fence between the prior borrowed hit and admission.
    probe.check(std::array<size_t, 2>{borrower, 3}, gold);
    const auto after = cache.telemetry();
    auto counts = cache.residency().chunks;
    require(!counts[ids[0]] && counts[ids[1]] && counts[ids[2]] && counts[ids[3]],
            "unexpected logical eviction");
    if (direct) {
      std::array<PacketSource, 4> after_bindings{};
      cache.packet_bindings(ids, after_bindings);
      require(!after_bindings[0].data && !prior[3].data && prior[borrower].data &&
              after_bindings[3].bytes == store->records()[ids[3]].layout.allocation_bytes &&
              after_bindings[3].data == (classes ? prior[borrower].data : prior[0].data),
              "same physical address was not rebound to its new record and size");
      std::array<uint64_t, 6> table{};
      const auto previous = classes ? prior[borrower] : prior[0];
      previous.write_binding(table.data(), table.data()+3, cfg.packet_direct, true);
      require(!previous.write_binding(table.data(), table.data()+3, cfg.packet_direct, false),
              "unchanged directory incurred an upload");
      require(after_bindings[3].write_binding(table.data(), table.data()+3, cfg.packet_direct, false) ==
                  (previous.bytes != after_bindings[3].bytes) &&
              table[1] == after_bindings[3].bytes && std::equal(table.begin(), table.begin()+3, table.begin()+3),
              "directory lost a changed length at an identical physical address");
      if (id.mx_direct_tiles && mx_direct::flat_prebound_requested()) {
        previous.write_flat_b12x_binding(table.data(), table.data()+3, true);
        const auto changed = after_bindings[3].write_flat_b12x_binding(table.data(), table.data()+3, false);
        require(changed == (previous.bytes != after_bindings[3].bytes), "flat same-base length change");
        auto empty = after_bindings[0];
        require(empty.write_flat_b12x_binding(table.data(), table.data()+3, false) &&
                std::all_of(table.begin(),table.end(),[](auto word){ return word == 0; }), "flat eviction");
        if (classes) {
          const auto before = mx_direct::b12x_flat_binding(prior[borrower].data,prior[borrower].bytes);
          const auto moved = after_bindings[borrower];
          moved.write_flat_b12x_binding(table.data(),table.data()+3,true);
          const auto delta = reinterpret_cast<uintptr_t>(moved.data) - reinterpret_cast<uintptr_t>(prior[borrower].data);
          for (size_t d = 0; d < 2; ++d)
            require(table[3*d] == before[d][0]+delta && table[3*d+1] == before[d][1]+delta &&
                    table[3*d+2] == 0, "flat relocated borrower retained a stale projection");
        }
      }
      if (classes) {
        require(after_bindings[borrower].data != prior[borrower].data &&
                cache.prepared_layer_revision(cache.experts()[ids[borrower]].layer) > revision,
                "relocated borrower missing from published revisions");
      }
      require(cache.prepared_address(ids[3]) == nullptr, "encoded pointer published in native table");
    }
    if (classes) {
      const auto& u = after.packet_pool_usage;
      require(u.relocations == 1 &&
                  u.relocation_bytes == store->records()[ids[borrower]].layout.allocation_bytes,
              "actual borrowed-small relocation did not run exactly once");
      require(after.resident_bytes == payload && u.small_live == mixed.small_slots &&
                  u.large_live == mixed.large_slots,
              "occupied class ledger");
    }
    require(after.file.returned_bytes - before.file.returned_bytes ==
                store->records()[ids[3]].layout.record_bytes,
            "one physical miss expected");
    probe.switch_stream(cache);
    const std::array<size_t, 3> hot{ids[1], ids[2], ids[3]};
    cache.execute_ready(hot, [&](auto positions, auto leases) {
      for (size_t j = 0; j < leases.size(); ++j) {
        if (direct) capture_direct(positions[j]+1, positions[j], leases[j]);
        else probe.capture(positions[j], leases[j]);
      }
      if (direct) cache.record_packet_dispatch(true, leases.size(), 2*leases.size());
    }, nullptr, {}, true, false, ReadyGrouping::kCompletePacketWave, cfg.packet_direct);
    probe.check(std::array<size_t, 3>{1, 2, 3}, gold);
    const auto warm = cache.telemetry();
    require(after.file.returned_bytes == warm.file.returned_bytes &&
                warm.cache.packet_hit_decodes - after.cache.packet_hit_decodes == (direct ? 0 : 3) &&
                warm.packet_pool_usage.relocations == after.packet_pool_usage.relocations,
            "hit wave reread or moved a compressed record");
    if (direct) {
      cache.record_native_hits(std::array{hot[0], hot[0], hot[2]}, true);
      auto d = cache.stats();
      require(!d.packet_decode_records && !d.packet_miss_decodes && !d.packet_hit_decodes &&
              !d.direct_native_hits && d.packet_direct_decode_experts == 9 && d.packet_direct_decode_rows == 10 &&
              d.packet_direct_service_experts == 7 && d.packet_direct_service_rows == 7 &&
              d.packet_direct_mapped_experts == 4 && d.packet_direct_resident_experts == 8 &&
              d.packet_direct_graph_experts == 2 && d.packet_direct_graph_rows == 3 &&
              d.packet_direct_prefill_experts == 3 && d.packet_direct_prefill_rows == 6,
              "direct dispatch and reference graph accounting");
#ifdef DGPP_MX_PACKET_CACHE_HOST_REFERENCE
      require(probe.activity.staging_readers == 4 && probe.activity.pool_readers >= 4,
              "mapped or pool reader was released without a fence");
#endif
      for (bool prefill : {false, true}) {
        cache.execute_ready(hot, [&](auto positions, auto leases) {
          for (size_t j = 0; j < leases.size(); ++j) probe.capture(positions[j], leases[j]);
        }, nullptr, {}, prefill, !prefill);
        probe.check(std::array<size_t,3>{1,2,3}, gold);
      }
      d = cache.stats();
      require(d.packet_fallback_decode_expansions == 3 && d.packet_fallback_service_expansions == 3 &&
              d.packet_fallback_prefill_expansions == 3 && d.packet_decode_records == 6,
              "materialized fallbacks must count each decoded record in its actual phase");
      for (bool prefill : {false, true}) {
        auto fallback = cache.acquire(hot[0], true, false, prefill);
        probe.capture(0, fallback);
        fallback.release();
        probe.check(std::array<size_t,1>{1}, gold);
      }
      d = cache.stats();
      require(d.packet_fallback_decode_expansions == 4 && d.packet_fallback_prefill_expansions == 4 &&
              d.packet_fallback_service_expansions == 3 && d.packet_decode_records == 8, "scalar fallback phase accounting");
      if (!classes) {
        // One pool slot, two pinned pages. A later mapped miss runs while an
        // earlier read is held. Neither first-use completion nor slot reuse
        // may change demand-order admission or the earlier resident's bytes.
        auto bounded = cfg;
        bounded.reads.buffers = 2;
        bounded.reads.adjacent_records = bounded.reads.prefill_adjacent_records = 1;
        bounded.planner.budget_bytes = all.execution_slots * all.execution_slot_bytes +
            2 * sizes.staging_slot_bytes() + all.cache_slot_bytes;
        bounded.planner.decay_routes = 1e30;
        ExpertCache mixed(store, bounded, probe.factory(id));
        mixed.initialize();
        probe.switch_stream(mixed);
        mixed.observe(std::array{ids[0]});
        mixed.execute_ready(std::array{ids[0]}, [&](auto, auto leases) {
          capture_direct(0, 0, leases.front());
        }, nullptr, {}, false, true, ReadyGrouping::kAvailable, cfg.packet_direct);
        const std::array routed{ids[0], ids[1], ids[2]};
        for (int i = 0; i < 8; ++i) mixed.observe(std::span(routed).subspan(1));
        mixed.observe(routed);
        bool slow = false, early = false;
        read_timed_out.store(false);
        held_read.store(store->records()[ids[1]].file_offset);
        struct Release { ~Release() { release_read(); } } release;
        mixed.execute_ready(routed, [&](auto positions, auto leases) {
          for (size_t j = 0; j < leases.size(); ++j) {
            const auto pos = positions[j];
            capture_direct(pos, pos, leases[j]);
            if (pos == 1) slow = true;
            if (pos == 2) { early = !slow; release_read(); }
          }
        }, nullptr, {}, false, true, ReadyGrouping::kAvailable, cfg.packet_direct);
        probe.check(std::array<size_t,3>{0,1,2}, gold);
        require(early && !read_timed_out && mixed.residency().chunks[ids[1]] && !mixed.residency().chunks[ids[2]],
                "mixed direct wave lost demand order or blocked ready GPU work");
        // Two unrelated lookahead tickets own the entire pinned pool. Demand
        // the held-layout hit and another cold expert as one prefill group.
        prime_ready(mixed, std::array{ids[0], ids[2]});
        const std::array pre{ids[1], ids[3]};
        size_t groups = 0;
        mixed.execute_ready(pre, [&](auto positions, auto leases) {
          require(positions.size() == 2 && ++groups == 1, "fragmented direct prefill dispatch");
          capture_direct(1, 0, leases[0]);
          capture_direct(3, 1, leases[1]);
        }, nullptr, {}, true, false, ReadyGrouping::kCompletePacketWave, cfg.packet_direct);
        probe.check(std::array<size_t,2>{1,3}, gold);
        require(!mixed.stats().packet_decode_records, "mixed direct wave materialized a weight");
      }
    }
    if (classes)
      require(decisions == control, "fixed-K resident sets differ");
    else
      control = std::move(decisions);
    if (direct && id.mx_direct_tiles)
      check_direct_prefill_groups(store, cfg, ids, gold, borrower, payload);
    std::cout << "size_classes=" << classes << " direct=" << direct << " direct_tiles=" << id.mx_direct_tiles
              << " rank=" << id.rank << " K=3 pool_bytes=" << payload
              << " small_slots=" << cache.memory().packet_pool.small_slots
              << " large_slots=" << cache.memory().packet_pool.large_slots
              << " relocated_bytes=" << warm.packet_pool_usage.relocation_bytes
              << " moves=" << warm.packet_pool_usage.relocations
              << " warm_hits=3 source_ordinals=" << ids[0] << ',' << ids[1] << ',' << ids[2] << ','
              << ids[3] << '\n';
  }
}
