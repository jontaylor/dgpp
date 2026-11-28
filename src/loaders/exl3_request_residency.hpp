#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <ostream>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dgpp::expert {

inline void write_exl3_routes(std::ostream& trace, uint64_t layer, bool decode, size_t top_k,
                              std::span<const int32_t> routes, std::span<const uint64_t> requests,
                              uint64_t misses, std::chrono::steady_clock::time_point now) {
  const uint64_t header[] = {layer, uint64_t(decode), uint64_t(top_k), requests.size(), misses,
      uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count())};
  trace.write(reinterpret_cast<const char*>(header), sizeof(header));
  trace.write(reinterpret_cast<const char*>(requests.data()), requests.size_bytes());
  trace.write(reinterpret_cast<const char*>(routes.data()), routes.size_bytes());
  if (!trace) throw std::runtime_error("EXL3 residency trace: write failed");
}

// One target layer, whose prepared TP shards all have the same geometry.
// Locations are the seed placement's physical slots. A swap exchanges one
// resident location and one scratch location; the number of each is fixed.
class Exl3RequestResidency {
 public:
  using Clock = std::chrono::steady_clock;
  Exl3RequestResidency(std::span<const uint8_t> cold, std::chrono::seconds window,
                       bool decode_frequency = false, std::ostream* trace = nullptr, uint64_t layer = 0)
      : cold_(cold.begin(), cold.end()), window_(window), location_(cold.size()), history_(cold.size()),
        needed_(cold.size()), decode_touches_(decode_frequency ? cold.size() : 0),
        trace_(trace), layer_(layer) {
    std::iota(location_.begin(), location_.end(), 0);
    if (decode_frequency) touched_.reserve(cold.size());
  }

  int location(int expert) const { return location_[expert]; }
  bool resident(int expert) const { return !cold_[location(expert)]; }
  uint64_t revision() const { return revision_; }

  std::span<const uint8_t> needed() const { return needed_; }

  // A zero request denotes padding. Its weights are still protected if the
  // kernel executes that row, but it contributes no evidence for promotion.
  template <bool KnownHits = false, class Promote>
  void update(std::span<const int32_t> routes, std::span<const uint64_t> requests, int top_k,
              Clock::time_point now, Promote promote, bool decode = false) {
    if (!valid_) throw std::logic_error("EXL3 residency: interrupted resident-slot write");
    if (top_k <= 0 || routes.size() != requests.size() * top_k)
      throw std::logic_error("EXL3 request residency: inconsistent route geometry");
    const auto cutoff = now - window_;
    const bool use_decode_frequency = decode && !decode_touches_.empty();
    const bool defer_expiry = KnownHits;
    if (use_decode_frequency) touched_.clear();
    const auto expire = [cutoff](auto& seen) {
      if (!seen.empty() && seen.front().last <= cutoff) {
        const auto live = std::find_if(seen.begin(), seen.end(), [&](const Touch& t) { return t.last > cutoff; });
        seen.erase(seen.begin(), live);
      }
    };
    std::fill(needed_.begin(), needed_.end(), 0);
    for (size_t row = 0; row < requests.size(); ++row) {
      const uint64_t id = requests[row];
      for (int k = 0; k < top_k; ++k) {
        const int expert = routes[row * top_k + k];
        if (expert < 0 || size_t(expert) >= needed_.size())
          throw std::out_of_range("EXL3 request residency: invalid route");
        if (!id) {
          if (!needed_[expert]) needed_[expert] = 1;  // executes, padding only
          continue;
        }
        auto& seen = history_[expert];
        if (needed_[expert] != 2) {
          if (defer_expiry) expire(seen);
          if (use_decode_frequency) touched_.push_back(expert);
        }
        needed_[expert] = 2;  // at least one real request in this batch
        // Contiguous rows of the same request commonly select this expert.
        if (!seen.empty() && seen.back().id == id) {
          seen.back().last = now;
          continue;
        }
        auto it = std::find_if(seen.begin(), seen.end(), [id](const Touch& t) { return t.id == id; });
        if (it != seen.end()) seen.erase(it);
        seen.push_back({id, now});
      }
    }

    // The caller verified every route against the resident binding. Untouched
    // history can expire when a later pass next needs to compare scores.
    if (trace_) record_routes(routes, requests, top_k, now, decode);
    if (use_decode_frequency) advance_decode_frequency(now);
    if (defer_expiry) return;
    candidates_.clear();
    victims_.clear();
    const auto score = [&](int e) {
      return std::pair{history_[e].size(), use_decode_frequency ? std::popcount(decode_bits(e)) : 0};
    };
    const auto can_replace = [&](int e, auto victim) {
      const auto candidate = score(e);
      // A one-off decode touch may establish request frequency, but cannot
      // displace another expert solely on the decode tie-breaker.
      return candidate.first > victim.first ||
             (candidate.first == victim.first && candidate.second >= 2 && candidate.second > victim.second);
    };
    auto coolest_resident = std::pair{std::numeric_limits<size_t>::max(), 0};
    for (size_t e = 0; e < needed_.size(); ++e) {
      auto& seen = history_[e];
      expire(seen);
      if (needed_[e] == 2 && !resident(e)) candidates_.push_back(e);
      if (!needed_[e] && resident(e)) {
        victims_.push_back(e);
        coolest_resident = std::min(coolest_resident, score(static_cast<int>(e)));
      }
    }
    std::erase_if(candidates_, [&](int e) { return !can_replace(e, coolest_resident); });
    if (candidates_.empty()) return;
    const auto hotter = [&](int a, int b) {
      const auto sa = score(a), sb = score(b);
      return sa != sb ? sa > sb : a < b;
    };
    std::sort(candidates_.begin(), candidates_.end(), hotter);
    std::sort(victims_.begin(), victims_.end(), hotter);
    for (int e : candidates_) {
      if (victims_.empty() || !can_replace(e, score(victims_.back()))) break;
      const int victim = victims_.back();
      victims_.pop_back();
      // If a transfer fails partway through the three projections, this
      // location can no longer serve its previous owner.
      valid_ = false;
      promote(e, location(e), location(victim));
      valid_ = true;
      std::swap(location_[e], location_[victim]);
      ++revision_;
    }
  }

 private:
  // Keep each expert's bitset in the coordinates of its last touch. Untouched
  // experts age when scored, and a long decode gap resets everyone's history
  // with one epoch update.
  uint64_t decode_bits(size_t expert) const {
    const auto& touch = decode_touches_[expert];
    const uint64_t age = decode_pass_ - touch.pass;
    return touch.pass < decode_epoch_ || age >= 64 ? 0 : touch.bits << age;
  }
  void advance_decode_frequency(Clock::time_point now) {
    ++decode_pass_;
    if (now - last_decode_ >= window_) decode_epoch_ = decode_pass_;
    last_decode_ = now;
    for (const int expert : touched_)
      decode_touches_[expert] = {decode_bits(expert) | 1, decode_pass_};
  }

  // Record the policy inputs and the exact set size of cold routes before
  // eviction. The writer is diagnostic-only and owned by the serving model.
  void record_routes(std::span<const int32_t> routes, std::span<const uint64_t> requests, int top_k,
                     Clock::time_point now, bool decode) {
    uint64_t misses = 0;
    for (size_t e = 0; e < needed_.size(); ++e)
      if (needed_[e] && !resident(static_cast<int>(e))) ++misses;
    write_exl3_routes(*trace_, layer_, decode, top_k, routes, requests, misses, now);
  }

  struct Touch { uint64_t id; Clock::time_point last; };
  struct DecodeTouch { uint64_t bits = 0, pass = 0; };
  bool valid_ = true;
  uint64_t revision_ = 1;  // zero denotes a layer not yet published to the GPU
  std::vector<uint8_t> cold_;
  std::chrono::seconds window_;
  std::vector<int> location_;
  std::vector<std::vector<Touch>> history_;
  std::vector<uint8_t> needed_;
  std::vector<DecodeTouch> decode_touches_;
  std::vector<int> touched_;
  uint64_t decode_pass_ = 0, decode_epoch_ = 0;
  Clock::time_point last_decode_{};
  std::vector<int> candidates_, victims_;
  std::ostream* trace_ = nullptr;
  uint64_t layer_ = 0;
};
}  // namespace dgpp::expert
