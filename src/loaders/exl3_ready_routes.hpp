#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace dgpp::expert {

// Pack complete short runs for a service wave. Logical positions include the
// shared slot after each row, so down scatters to the ordinary ordered fold.
inline int pack_exl3_ready_routes(std::span<const int32_t> ids, int top_k, std::span<const int> ready,
                                  int max_run, std::span<int32_t> order, std::span<int32_t> runs) {
  size_t slots = 0;
  for (const int expert : ready) {
    const size_t start = slots;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] != expert) continue;
      if (slots == order.size() || slots - start >= size_t(max_run)) return 0;
      order[slots++] = static_cast<int32_t>(i + i / top_k);
    }
    if (start == slots) return 0;
    runs[start] = static_cast<int32_t>(slots - start);
    std::fill(runs.begin() + start + 1, runs.begin() + slots, 0);
  }
  return static_cast<int>(slots);
}

}  // namespace dgpp::expert
