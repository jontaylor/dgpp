#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace dgpp::expert {

// Small slots precede large slots in one contiguous device allocation. All
// counts and strides originate in the validated uint32 archive directory.
struct PacketPoolLayout {
  uint32_t small_stride = 0, large_stride = 0, small_slots = 0, large_slots = 0;
  bool enabled() const { return large_stride != 0; }
  uint64_t slots() const { return uint64_t(small_slots) + large_slots; }
  uint64_t bytes() const {
    return uint64_t(small_stride) * small_slots + uint64_t(large_stride) * large_slots;
  }
  uint64_t offset(uint32_t p) const {
    return p < small_slots
               ? uint64_t(p) * small_stride
               : uint64_t(small_slots) * small_stride + uint64_t(p - small_slots) * large_stride;
  }
  bool operator==(const PacketPoolLayout&) const = default;
};

// Maximize logical capacity first, then minimize its physical charge. For a
// cutoff s, any live K-set contains at most min(K,count(size>s)) large records.
// Testing each distinct size exhausts the possible cutoffs. The one-class
// plan also covers budgets that cannot fit every potentially large record.
inline PacketPoolLayout plan_packet_pool(std::span<const uint32_t> sorted_sizes, uint64_t budget,
                                         uint32_t limit = UINT32_MAX) {
  if (sorted_sizes.empty() || sorted_sizes.size() > UINT32_MAX || !sorted_sizes.front() ||
      !std::is_sorted(sorted_sizes.begin(), sorted_sizes.end()))
    throw std::invalid_argument("packet pool: invalid sorted population");
  const uint32_t max = sorted_sizes.back();
  limit = std::min(limit, static_cast<uint32_t>(sorted_sizes.size()));
  PacketPoolLayout best{max, max, uint32_t(std::min<uint64_t>(limit, budget / max)), 0};
  for (size_t end = 1; end <= sorted_sizes.size(); ++end) {
    const uint32_t small = sorted_sizes[end - 1];
    if (small % 16) throw std::invalid_argument("packet pool: unaligned blob");
    if (end != sorted_sizes.size() && sorted_sizes[end] == small) continue;
    const uint32_t large_count = sorted_sizes.size() - end;
    if (large_count >= limit || uint64_t(large_count) * max > budget) continue;
    const auto remaining = budget - uint64_t(large_count) * max;
    const auto small_count = uint32_t(std::min<uint64_t>(limit - large_count, remaining / small));
    PacketPoolLayout candidate{small, max, small_count, large_count};
    if (candidate.slots() > best.slots() ||
        (candidate.slots() == best.slots() && candidate.bytes() < best.bytes()))
      best = candidate;
  }
  return best;
}

struct PacketPoolUsage {
  uint64_t resident_bytes = 0, small_live = 0, large_live = 0;
  uint64_t relocations = 0, relocation_bytes = 0;
  uint64_t placed_slot_bytes = 0, released_slot_bytes = 0;
};

// Engine-thread owned. All payload readers, moves and writes use the same
// ordered copy stream. A physical address can be snapshotted only for a
// submitted decode, never published as a persistent native graph binding.
class PacketPoolMap {
 public:
  explicit PacketPoolMap(PacketPoolLayout plan) : layout_(plan) {
    if (!plan.enabled() || !plan.small_stride || plan.small_stride > plan.large_stride ||
        (plan.small_stride | plan.large_stride) % 16 || plan.slots() > UINT32_MAX)
      throw std::invalid_argument("packet pool: invalid layout");
    logical_.assign(plan.slots(), none);
    physical_.resize(plan.slots());
    lists_[small_free].reserve(plan.small_slots);
    lists_[large_free].reserve(plan.large_slots);
    lists_[borrowed].reserve(plan.large_slots);
    for (uint32_t p = 0; p < plan.slots(); ++p) insert(p);
  }
  const PacketPoolLayout& layout() const { return layout_; }
  PacketPoolUsage usage() const {
    const auto small = layout_.small_slots - lists_[small_free].size();
    const auto large = layout_.large_slots - lists_[large_free].size();
    return {small * uint64_t(layout_.small_stride) + large * uint64_t(layout_.large_stride),
            small,
            large,
            moves_,
            moved_bytes_,
            placed_,
            released_};
  }
  uint64_t source(size_t logical, uint64_t bytes) const {
    const auto p = binding(logical);
    if (p == none || physical_[p].bytes != bytes)
      throw std::logic_error("packet pool: missing or stale binding");
    return layout_.offset(p);
  }
  uint32_t live_stride(size_t logical) const {
    const auto p = binding(logical);
    if (p == none) throw std::logic_error("packet pool: empty logical slot");
    return stride(p);
  }
  void release(size_t logical) {
    const auto p = binding(logical);
    if (p == none) throw std::logic_error("packet pool: slot already released");
    released_ += stride(p);
    bind(p, none, 0);
  }

  // The destination logical slot may already belong to a wave donor. Moving
  // a small borrower frees exactly one suitably sized slot. Validate every
  // address before enqueuing; after an enqueue error, pending DMA may already
  // own either extent. The cache must be drained/destroyed before reuse.
  template <class Move, class Write>
  void retain(size_t logical, size_t bytes, Move&& move, Write&& write) {
    const uint32_t old = binding(logical);
    if (!bytes || bytes % 16 || bytes > layout_.large_stride)
      throw std::invalid_argument("packet pool: invalid record size");
    const bool small = bytes <= layout_.small_stride;
    uint32_t dest = none, move_to = none;
    if (small && old < layout_.small_slots)
      dest = old;
    else if (small && !lists_[small_free].empty())
      dest = lists_[small_free].back();
    else if (old != none && old >= layout_.small_slots)
      dest = old;
    else if (!lists_[large_free].empty())
      dest = lists_[large_free].back();
    else if (!small && !lists_[borrowed].empty()) {
      dest = lists_[borrowed].back();
      move_to = old < layout_.small_slots ? old : last(small_free);
      if (move_to == none)
        throw std::logic_error("packet pool: no small destination for relocation");
    }
    if (dest == none) throw std::logic_error("packet pool: no physical slot for live set");
    const auto occupant = physical_[dest];
    try {
      if (move_to != none) move(layout_.offset(move_to), layout_.offset(dest), occupant.bytes);
      write(layout_.offset(dest));
    } catch (...) {
      poisoned_ = true;
      throw;
    }
    // Metadata only from here. Lists have their maximum capacities reserved.
    if (old != none) {
      released_ += stride(old);
      bind(old, none, 0);
    }
    if (move_to != none) {
      bind(dest, none, 0);
      bind(move_to, occupant.logical, occupant.bytes);
      ++moves_;
      moved_bytes_ += occupant.bytes;
    }
    bind(dest, static_cast<uint32_t>(logical), static_cast<uint32_t>(bytes));
    placed_ += stride(dest);
  }

 private:
  static constexpr uint32_t none = UINT32_MAX;
  enum List { small_free, large_free, borrowed, unlisted };
  struct Physical {
    uint32_t logical = none, bytes = 0, position = none;
  };
  PacketPoolLayout layout_;
  std::vector<uint32_t> logical_;
  std::vector<Physical> physical_;
  std::array<std::vector<uint32_t>, 3> lists_;
  uint64_t moves_ = 0, moved_bytes_ = 0, placed_ = 0, released_ = 0;
  bool poisoned_ = false;

  uint32_t binding(size_t logical) const {
    if (poisoned_) throw std::logic_error("packet pool: failed transfer, cannot reuse bindings");
    return logical_.at(logical);
  }
  uint32_t last(List l) const { return lists_[l].empty() ? none : lists_[l].back(); }
  uint32_t stride(uint32_t p) const {
    return p < layout_.small_slots ? layout_.small_stride : layout_.large_stride;
  }
  List bucket(uint32_t p) const {
    const auto& b = physical_[p];
    if (b.logical == none) return p < layout_.small_slots ? small_free : large_free;
    return p >= layout_.small_slots && b.bytes <= layout_.small_stride ? borrowed : unlisted;
  }
  void insert(uint32_t p) {
    if (auto l = bucket(p); l != unlisted) {
      physical_[p].position = lists_[l].size();
      lists_[l].push_back(p);
    }
  }
  void bind(uint32_t p, uint32_t logical, uint32_t bytes) {
    auto& b = physical_[p];
    if (auto l = bucket(p); l != unlisted) {
      auto& list = lists_[l];
      list[b.position] = list.back();
      physical_[list.back()].position = b.position;
      list.pop_back();
    }
    if (b.logical != none) logical_[b.logical] = none;
    b = {logical, bytes, none};
    if (logical != none) logical_[logical] = p;
    insert(p);
  }
};
}  // namespace dgpp::expert
