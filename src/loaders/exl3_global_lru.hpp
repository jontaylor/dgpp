#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dgpp::expert {

// A rank-wide byte budget. Each layer visit is one instant of recency.
// Ties within a visit are ordered by flattened expert ID, including the seed.
class Exl3GlobalLru {
 public:
  Exl3GlobalLru(std::span<const uint8_t> cold, std::vector<size_t> layer_bytes, size_t experts,
                  size_t page, size_t staging, bool protect_decode = false)
      : sizes_(std::move(layer_bytes)), experts_(experts), protect_decode_(protect_decode),
        resident_(cold.size()), position_(cold.size()),
        revisions_(sizes_.size(), 1), needed_(experts) {
    if (!page || !experts || sizes_.empty() || cold.size() / experts != sizes_.size() || cold.size() % experts)
      throw std::invalid_argument("EXL3 global LRU: invalid geometry");
    offsets_.push_back(0);
    for (auto bytes : sizes_) {
      if (!bytes) throw std::invalid_argument("EXL3 global LRU: empty expert");
      strides_.push_back(bytes + (page - bytes % page) % page);
      offsets_.push_back(offsets_.back() + experts * strides_.back());
    }
    for (size_t id = 0; id < cold.size(); ++id) {
      if (cold[id]) continue;
      add(id);
      backed_ += stride(id);
    }
    capacity_ = used_;
    protected_limit_ = capacity_ / 4 * 3 + (capacity_ % 4) * 3 / 4;
    limit_ = capacity_ + staging;
    if (backed_ > limit_ || *std::max_element(strides_.begin(), strides_.end()) * experts_ > limit_)
      throw std::invalid_argument("EXL3 global LRU: seed or single layer exceeds the physical byte budget");
  }

  Exl3GlobalLru(const Exl3GlobalLru&) = delete;
  Exl3GlobalLru& operator=(const Exl3GlobalLru&) = delete;

  bool resident(size_t layer, size_t expert) const { return resident_.at(layer * experts_ + expert); }
  uint64_t revision(size_t layer) const { return revisions_.at(layer); }
  size_t limit() const { return limit_; }
  size_t visit_experts() const { return distinct_.size(); }
  size_t backed_bytes() const { return backed_; }
  size_t decode_protected_bytes() const { return protected_bytes_; }
  size_t payload_bytes(size_t layer) const { return sizes_.at(layer); }
  size_t address_bytes() const { return offsets_.back(); }
  size_t layer_offset(size_t layer) const { return offsets_.at(layer); }
  size_t offset(size_t id) const { return offsets_.at(id / experts_) + id % experts_ * stride(id); }
  size_t stride(size_t id) const { return strides_.at(id / experts_); }

  // The caller owns the GPU gate or has retired the previous layer. Every
  // routed expert (including padding) is protected while victims are released.
  // Reserve and discard act on whole disjoint OS pages at stable addresses.
  // A failed read leaves the visit open: no subsequent pass can use a partial fill.
  template<class Discard, class Reserve>
  size_t begin(size_t layer, std::span<const int32_t> routes, std::span<const uint64_t> owners,
               size_t k, bool hits_only, Discard discard, Reserve reserve, bool decode = false) {
    if (active_ || layer >= sizes_.size() || !k || routes.size() % k || routes.size() / k != owners.size())
      throw std::logic_error("EXL3 global LRU: interrupted fill or inconsistent route geometry");
    active_ = true;
    layer_ = layer;
    decode_ = decode;
    distinct_.clear();
    recency_.clear();
    admit_.clear();
    // needed_ encodes absent, padding-only, real, and newly admitted.
    std::fill(needed_.begin(), needed_.end(), 0);
    size_t misses = 0, protected_bytes = 0;
    for (size_t i = 0; i < routes.size(); ++i) {
      const size_t e = routes[i];
      auto& needed = needed_.at(e);
      if (!needed) {
        distinct_.push_back(e);
        if (resident(layer, e)) protected_bytes += sizes_[layer];
        else ++misses;
        needed = 1;
      }
      if (owners[i / k]) needed = 2;
    }
    if (hits_only && misses) throw std::logic_error("EXL3 global LRU: published hit has no backing");
    for (auto e : distinct_) {
      const size_t id = layer * experts_ + e;
      if (needed_[e] == 1) continue;
      if (!resident_[id]) {
        if (sizes_[layer] > capacity_ - protected_bytes) continue;
        protected_bytes += sizes_[layer];
        admit_.push_back(id);
        needed_[e] = 3;
      }
      recency_.push_back(id);
    }
    if (!misses) return 0;
    for (size_t id : temporary_) {
      discard(id);
      backed_ -= stride(id);
    }
    temporary_.clear();
    const size_t payload = admit_.size() * sizes_[layer];
    const size_t pages = misses * strides_[layer];
    auto next = order_.begin();
    while (used_ + payload > capacity_ || backed_ + pages > limit_) {
      while (next != order_.end() && *next / experts_ == layer && needed_[*next % experts_]) ++next;
      const size_t id = victim(next);
      discard(id);
      if (resident_[id] == kProtected) {
        protected_bytes_ -= sizes_[id / experts_];
        protected_.erase(position_[id]);
      } else {
        if (position_[id] == next) ++next;
        order_.erase(position_[id]);
      }
      resident_[id] = kAbsent;
      ++revisions_[id / experts_];
      used_ -= sizes_[id / experts_];
      backed_ -= stride(id);
    }
    for (auto e : distinct_) {
      const size_t id = layer * experts_ + e;
      if (resident_[id]) continue;
      reserve(id);
      backed_ += stride(id);
      if (needed_[e] != 3) temporary_.push_back(id);
    }
    return misses;
  }

  // Publish only after every cold triple has completed. Ready groups can
  // execute earlier using this visit's protected (and private) destinations.
  void finish() {
    if (!active_) throw std::logic_error("EXL3 global LRU: no visit to finish");
    for (size_t id : admit_) add(id);
    if (!admit_.empty()) ++revisions_[layer_];
    std::sort(recency_.begin(), recency_.end());
    for (size_t id : recency_) touch(id);
    active_ = false;
  }

 private:
  enum State : uint8_t { kAbsent, kOrdinary, kDecodeOnce, kProtected };

  size_t victim(std::list<size_t>::const_iterator first) const {
    if (first == order_.end()) {
      for (size_t id : protected_)
        if (id / experts_ != layer_ || !needed_[id % experts_]) return id;
      throw std::logic_error("EXL3 global LRU: no unprotected victim");
    }
    if (!protect_decode_ || decode_) return *first;
    // Prefer the layer reached latest in the next forward sweep. Count
    // eligible experts only and break ties by ordinary LRU order.
    size_t best = *first, farthest = 0, candidates = 0;
    for (auto it = first; it != order_.end() && candidates < 64; ++it) {
      const size_t id = *it, layer = id / experts_;
      if (layer == layer_ && needed_[id % experts_]) continue;
      ++candidates;
      const size_t distance = (layer + sizes_.size() - layer_) % sizes_.size();
      if (distance > farthest) { best = id; farthest = distance; }
    }
    return best;
  }

  void touch(size_t id) {
    auto& state = resident_[id];
    if (state == kProtected) {
      if (decode_) protected_.splice(protected_.end(), protected_, position_[id]);
      return;
    }
    const size_t bytes = sizes_[id / experts_];
    if (protect_decode_ && decode_ && state == kDecodeOnce && bytes <= protected_limit_) {
      protected_.splice(protected_.end(), order_, position_[id]);
      state = kProtected;
      protected_bytes_ += bytes;
      while (protected_bytes_ > protected_limit_) {
        const size_t oldest = protected_.front();
        order_.splice(order_.end(), protected_, position_[oldest]);
        resident_[oldest] = kOrdinary;
        protected_bytes_ -= sizes_[oldest / experts_];
      }
    } else {
      order_.splice(order_.end(), order_, position_[id]);
      if (protect_decode_ && decode_) state = kDecodeOnce;
    }
  }

  void add(size_t id) {
    resident_[id] = kOrdinary;
    position_[id] = order_.insert(order_.end(), id);
    used_ += sizes_[id / experts_];
  }
  std::vector<size_t> sizes_, strides_, offsets_;
  size_t experts_, used_ = 0, capacity_ = 0, backed_ = 0, limit_ = 0, layer_ = 0;
  bool protect_decode_, decode_ = false;
  size_t protected_bytes_ = 0, protected_limit_ = 0;
  std::list<size_t> order_, protected_;
  std::vector<uint8_t> resident_;
  std::vector<std::list<size_t>::iterator> position_;
  std::vector<uint64_t> revisions_;
  std::vector<uint8_t> needed_;
  std::vector<size_t> distinct_, recency_, admit_, temporary_;
  bool active_ = false;
};

}  // namespace dgpp::expert
