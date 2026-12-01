#include "loaders/mx_packet_pool.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <deque>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace dgpp::expert;
namespace {
void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
template <class Fn>
void rejects(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("expected rejection");
}
void planner_test() {
  // Brute force all numbers of physical large slots, cutoffs and capacities.
  // Check feasibility from all live expert subsets, independent of the planner formula.
  const std::vector<uint32_t> sizes{16, 16, 32, 32, 32, 64, 112, 112};
  for (unsigned limit = 0; limit <= sizes.size(); ++limit) {
    for (unsigned budget = 0; budget < 960; budget += 13) {
      uint32_t max_k = 0;
      uint64_t min_cost = 0;
      for (auto s : sizes) {
        for (unsigned k = 0; k <= limit; ++k) {
          for (unsigned l = 0; l <= k; ++l) {
            uint64_t charge = s * (k - l) + sizes.back() * l;
            if (charge > budget || k < max_k || (k == max_k && charge >= min_cost)) continue;
            bool legal = true;
            for (unsigned subset = 0; subset < 1u << sizes.size(); ++subset) {
              unsigned count = 0, large = 0;
              for (unsigned i = 0; i < sizes.size(); ++i)
                if (subset & (1u << i)) {
                  ++count;
                  large += sizes[i] > s;
                }
              if (count == k && large > l) legal = false;
            }
            if (legal) {
              max_k = k;
              min_cost = charge;
            }
          }
        }
      }
      auto plan = plan_packet_pool(sizes, budget, limit);
      check(plan.slots() == max_k && plan.bytes() == min_cost,
            "planner differs from all-subset optimum");
    }
  }
  rejects([] { (void)plan_packet_pool(std::array<uint32_t, 2>{16, 15}, 100); });
  rejects([] { (void)plan_packet_pool(std::array<uint32_t, 2>{16, 17}, 100); });
  auto same = plan_packet_pool(std::array<uint32_t, 3>{32, 32, 32}, 64);
  check(same.slots() == 2 && same.bytes() == 64, "one-class fallback");
}
struct Stream {
  explicit Stream(PacketPoolLayout plan)
      : map(plan), arena(plan.bytes() + 32, 0xac), owners(plan.slots()) {}
  struct Record {
    uint32_t bytes = 0;
    uint8_t tag = 0;
  };
  PacketPoolMap map;
  std::vector<uint8_t> arena;
  std::vector<Record> owners;
  std::deque<std::function<void()>> queue;
  uint64_t moves = 0, moved = 0;
  void retain(size_t logical, Record r) {
    map.retain(
        logical, r.bytes,
        [&](auto dst, auto src, uint32_t n) {
          check(src + n <= dst || dst + n <= src, "D2D source and destination overlap");
          ++moves;
          moved += n;
          queue.emplace_back(
              [=, this] { std::copy_n(arena.begin() + src, n, arena.begin() + dst); });
        },
        [&](auto dst) {
          queue.emplace_back([=, this] { std::fill_n(arena.begin() + dst, r.bytes, r.tag); });
        });
    owners[logical] = r;
  }
  void release(size_t logical) {
    map.release(logical);
    owners[logical] = {};
  }
  void decode_all() {
    uint64_t charge = 0;
    std::vector<std::pair<uint64_t, uint64_t>> extents;
    for (size_t l = 0; l < owners.size(); ++l) {
      auto r = owners[l];
      if (!r.bytes) continue;
      auto off = map.source(l, r.bytes);
      auto cap = map.live_stride(l);
      check(off % 16 == 0 && r.bytes <= cap && off + cap <= map.layout().bytes(),
            "invalid physical hit extent");
      charge += cap;
      extents.emplace_back(off, off + cap);
      queue.emplace_back([=, this] {
        check(std::all_of(arena.begin() + off, arena.begin() + off + r.bytes,
                          [&](auto b) { return b == r.tag; }),
              "stale queued reader or aliased packet");
      });
    }
    std::sort(extents.begin(), extents.end());
    for (size_t j = 1; j < extents.size(); ++j)
      check(extents[j - 1].second <= extents[j].first, "two live records alias");
    const auto u = map.usage();
    check(u.resident_bytes == charge && u.small_live + u.large_live == extents.size() &&
              u.relocations == moves && u.relocation_bytes == moved,
          "incorrect physical metrics");
  }
  void drain() {
    for (auto& op : queue) op();
    queue.clear();
    check(std::all_of(arena.end() - 32, arena.end(), [](auto b) { return b == 0xac; }),
          "arena guard overwritten");
  }
};
void mapping_test() {
  Stream s({32, 96, 2, 2});
  s.retain(0, {16, 1});
  s.retain(1, {32, 2});
  s.retain(2, {16, 3});
  s.retain(3, {96, 4});
  s.decode_all();
  s.release(0);
  s.retain(0, {80, 5});
  s.decode_all();
  check(s.moves == 1 && s.moved == 16, "missing borrowed-slot relocation");
  s.retain(1, {16, 6});
  s.decode_all();
  s.release(0);
  s.retain(0, {16, 7});
  s.decode_all();
  // A wave can overwrite an occupied logical donor without releasing it first.
  // Its former small slot serves as the relocation destination.
  s.retain(1, {80, 8});
  s.decode_all();
  s.drain();
  check(s.moves == 2, "occupied donor did not provide relocation destination");
  const auto before = s.map.usage();
  rejects([&] { s.retain(2, {96, 9}); });  // Three large records exceed this test population.
  rejects([&] { s.retain(2, {112, 9}); });
  rejects([&] { (void)s.map.source(3, 16); });
  check(s.map.usage().relocations == before.relocations, "invalid request mutated map");
  s.retain(2, {32, 9});
  s.decode_all();
  s.drain();  // Valid retry after prevalidation rejection.
  std::mt19937 rng(217);
  for (unsigned iteration = 0; iteration < 10000; ++iteration) {
    size_t l = rng() % 4;
    auto old = s.owners[l];
    if (old.bytes && rng() % 3 == 0)
      s.release(l);
    else {
      unsigned other_large = 0;
      for (size_t j = 0; j < 4; ++j) other_large += j != l && s.owners[j].bytes > 32;
      const bool large = other_large < 2 && rng() % 2;
      s.retain(l, {large ? 96u : 16u, uint8_t(rng())});
    }
    s.decode_all();
    if (iteration % 29 == 0) s.drain();
  }
  s.drain();
}
void failure_test() {
  for (bool fail_move : {false, true}) {
    PacketPoolMap map({32, 96, 1, 1});
    auto no_move = [](auto, auto, auto) { throw std::logic_error("unexpected relocation"); };
    auto no_write = [](auto) {};
    map.retain(0, 32, no_move, no_write);
    map.retain(1, 16, no_move, no_write);
    unsigned submitted = 0;
    rejects([&] {
      map.retain(
          0, 96,
          [&](auto, auto, auto) {
            ++submitted;
            if (fail_move) throw std::runtime_error("D2D");
          },
          [&](auto) {
            ++submitted;
            throw std::runtime_error("H2D");
          });
    });
    check(submitted == (fail_move ? 1u : 2u), "wrong partial submission count");
    rejects([&] { (void)map.source(0, 32); });
    rejects([&] { map.release(1); });
    rejects([&] { map.retain(0, 32, no_move, no_write); });
    check(!map.usage().relocations, "failed replacement published");
  }
}
}  // namespace
int main() {
  try {
    planner_test();
    mapping_test();
    failure_test();
    std::puts(
        "Optimal cutoffs, all live subsets, stream-ordered relocation, alias guards and failure "
        "ownership passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
