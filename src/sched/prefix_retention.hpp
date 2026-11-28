#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

namespace dgpp::sched {

enum class PrefixBoundary : uint32_t { kIntermediate, kSystem, kEos };

// A physical snapshot may be the latest continuation of several conversations.
// A newer submission wins after history compaction, even if an older one
// finishes later. Within one submission prefer the longest usable state.
struct PrefixRetention {
  PrefixBoundary boundary = PrefixBoundary::kIntermediate;
  std::map<uint64_t, uint64_t> turns;  // thread fingerprint -> submission ordinal

  bool merge(const PrefixRetention& other) {
    bool changed = other.boundary > boundary;
    boundary = std::max(boundary, other.boundary);
    for (const auto& [thread, turn] : other.turns) {
      auto& current = turns[thread];
      changed |= turn > current;
      current = std::max(current, turn);
    }
    return changed;
  }
};

// Compute the deepest current continuation separately for each tier. Include
// the prospective insert so an advancing thread can replace its own old tip.
// A null incoming pointer is compulsory reclamation (live KV or a restore).
template <class Entry, class Eligible>
int prefix_victim(const std::vector<Entry>& entries, Eligible eligible, bool protect_keys,
                  const PrefixRetention* incoming, int64_t position) {
  using Version = std::pair<uint64_t, int64_t>;
  std::map<uint64_t, Version> newest;
  const auto observe = [&](const PrefixRetention& retention, int64_t pos) {
    for (const auto& [thread, turn] : retention.turns)
      newest[thread] = std::max(newest[thread], Version{turn, pos});
  };
  for (const auto& entry : entries)
    if (entry.live) observe(entry.retention, entry.position);
  if (incoming) observe(*incoming, position);
  const auto priority = [&](const PrefixRetention& retention, int64_t pos) {
    for (const auto& [thread, turn] : retention.turns)
      if (newest.at(thread) == Version{turn, pos}) return 3;
    return static_cast<int>(retention.boundary);
  };
  const int ceiling = incoming ? priority(*incoming, position) : 3;
  int victim = -1;
  std::tuple<int, bool, uint64_t> best;
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    if (!e.live || !eligible(e)) continue;
    const int rank = priority(e.retention, e.position);
    if (rank > ceiling) continue;
    const auto score = std::make_tuple(rank, protect_keys && !e.key.empty(), e.last_use);
    if (victim < 0 || score < best) {
      best = score;
      victim = static_cast<int>(i);
    }
  }
  return victim;
}

}  // namespace dgpp::sched
