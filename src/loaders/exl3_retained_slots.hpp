#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace dgpp::expert {

// Rank-local LRU for immutable expert payloads. A wave first protects all
// hits, then claims slots for fills. Neither can be evicted until the next
// wave, after the caller has retired reads, kernels, and promotion copies.
class Exl3RetainedSlots {
 public:
  static constexpr int capacity = 36;
  Exl3RetainedSlots(int keys, int slots) : locations_(keys, -1), slots_(slots) {}

  void begin_wave() { wave_ = clock_; }

  int touch(int key) {
    const int slot = locations_[key];
    if (slot >= 0) slots_[slot].last_use = ++clock_;
    return slot;
  }

  int claim(int key) {
    int candidate = -1;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
      const auto& slot = slots_[i];
      if (slot.key < 0) {
        candidate = i;
        break;
      }
      if (slot.last_use <= wave_ && slot.last_use < oldest) {
        candidate = i;
        oldest = slot.last_use;
      }
    }
    if (candidate < 0) return -1;
    auto& slot = slots_[candidate];
    if (slot.key >= 0) locations_[slot.key] = -1;
    locations_[key] = candidate;
    slot = {key, ++clock_};
    return candidate;
  }

  void erase(int key) {
    auto& location = locations_[key];
    if (location < 0) return;
    slots_[location] = {};
    location = -1;
  }

  void clear() {
    std::fill(locations_.begin(), locations_.end(), -1);
    std::fill(slots_.begin(), slots_.end(), Slot{});
  }

 private:
  struct Slot { int key = -1; uint64_t last_use = 0; };
  std::vector<int> locations_;
  std::vector<Slot> slots_;
  uint64_t clock_ = 0;
  uint64_t wave_ = 0;
};

}  // namespace dgpp::expert
