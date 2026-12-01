#include "sched/prefix_tokens.hpp"

#include <algorithm>
#include <cstring>
#include <bit>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "sched/prefix_cache.hpp"
#include "adapters/sha256.hpp"

namespace dgpp::sched {
namespace {
using Ids = std::span<const int64_t>;
using Payload = std::shared_ptr<const std::vector<int64_t>>;
struct Hash {
  using is_transparent = void;
  size_t operator()(const Payload& p) const noexcept { return (*this)(Ids(*p)); }
  size_t operator()(Ids ids) const noexcept {
    return std::hash<std::string_view>{}({reinterpret_cast<const char*>(ids.data()), ids.size_bytes()});
  }
};
struct Equal {
  using is_transparent = void;
  bool operator()(const Payload& a, const Payload& b) const noexcept { return (*this)(Ids(*a), Ids(*b)); }
  bool operator()(Ids a, const Payload& b) const noexcept { return (*this)(a, Ids(*b)); }
  bool operator()(const Payload& a, Ids b) const noexcept { return (*this)(Ids(*a), b); }
  bool operator()(Ids a, Ids b) const noexcept {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
  }
};
}  // namespace

struct PrefixTokenStore::Table {
  struct Block { uint32_t slot; size_t refs; std::string digest; };
  using Blocks = std::unordered_map<Payload, Block, Hash, Equal>;
  static constexpr uint32_t end = UINT32_MAX;
  // Map node addresses survive rehash. Vacant slots form a free list so
  // releasing the last owner never allocates, including during unwinding.
  struct Slot { Blocks::value_type* node; uint32_t next; };
  Blocks blocks;
  std::vector<Slot> slots;
  uint32_t free = end;
  uint64_t released = 0;

  uint32_t acquire(Ids ids) {
    auto it = blocks.find(ids);
    if (it != blocks.end()) {
      ++it->second.refs;
      return it->second.slot;
    }
    if (free == end) {
      if (slots.size() >= end) throw std::length_error("prefix token block index exhausted");
      slots.push_back({nullptr, end});
      free = static_cast<uint32_t>(slots.size() - 1);
    }
    const uint32_t slot = free;
    it = blocks.emplace(std::make_shared<const std::vector<int64_t>>(ids.begin(), ids.end()), Block{slot, 1, {}}).first;
    free = slots[slot].next;
    slots[slot].node = &*it;
    return slot;
  }

  void release(uint32_t slot) {
    auto* node = slots[slot].node;
    if (--node->second.refs) return;
    if (node->first.use_count() == 1) released += node->first->capacity() * sizeof(int64_t);
    blocks.erase(node->first);
    slots[slot] = {nullptr, free};
    free = slot;
  }
};

struct PrefixTokens::Sequence {
  std::shared_ptr<PrefixTokenStore::Table> table;
  std::shared_ptr<std::vector<uint32_t>> blocks = std::make_shared<std::vector<uint32_t>>();
  size_t length = 0;
  uint64_t hash = PrefixCache::kSeed;
  Ids block(size_t i) const { return *table->slots[(*blocks)[i]].node->first; }
  ~Sequence() {
    for (auto slot : *blocks) table->release(slot);
    if (blocks.use_count() == 1) table->released += blocks->capacity() * sizeof(uint32_t);
  }
};

PrefixTokenStore::PrefixTokenStore() : table_(std::make_shared<Table>()) {}
size_t PrefixTokenStore::live_blocks() const { return table_->blocks.size(); }
uint64_t PrefixTokenStore::released_bytes() const { return table_->released; }

PrefixTokens PrefixTokenStore::intern(Ids ids) const {
  PrefixTokens tokens;
  if (ids.empty()) return tokens;
  auto seq = std::make_shared<PrefixTokens::Sequence>();
  seq->table = table_;
  seq->length = ids.size();
  seq->hash = PrefixCache::hash_prefix(ids.data(), ids.size());
  seq->blocks->reserve(1 + (ids.size() - 1) / block_tokens);
  while (!ids.empty()) {
    const auto block = ids.first(std::min(ids.size(), block_tokens));
    seq->blocks->push_back(table_->acquire(block));
    ids = ids.subspan(block.size());
  }
  tokens.seq_ = std::move(seq);
  return tokens;
}

PrefixTokenCheckpoint PrefixTokenStore::checkpoint(std::span<const PrefixTokens> ordered) const {
  PrefixTokenCheckpoint image;
  image.rows_.reserve(ordered.size());
  if (ordered.empty()) return image;
  image.blocks_.resize(table_->slots.size());
  for (size_t i = 0; i < table_->slots.size(); ++i) {
    const auto* node = table_->slots[i].node;
    if (node) image.blocks_[i] = node->first;
  }
  for (const auto& ids : ordered) {
    if (!ids.seq_ || ids.seq_->table != table_) throw std::logic_error("prefix checkpoint: foreign or empty row");
    image.rows_.push_back({ids.hash(), ids.seq_->blocks});
  }
  return image;
}

namespace {
// Slabs already store native 64-bit little-endian token IDs on supported hosts.
static_assert(std::endian::native == std::endian::little);
template<class T>
void put(const PrefixTokenCheckpoint::Sink& sink, T value) {
  const auto* p = reinterpret_cast<const uint8_t*>(&value);
  sink({p, sizeof(T)});
}
template<class T>
bool take(std::span<const uint8_t>& bytes, T& value) {
  if (bytes.size() < sizeof(T)) return false;
  std::memcpy(&value, bytes.data(), sizeof(T));
  bytes = bytes.subspan(sizeof(T));
  return true;
}
}  // namespace

void PrefixTokenCheckpoint::write_to(const Sink& sink) const {
  // IDs in the file are local to this generation. Only disk-visible rows
  // participate: the live table may also contain private or image prefixes.
  std::vector<uint32_t> wire(blocks_.size(), UINT32_MAX);
  std::vector<const std::vector<int64_t>*> used;
  for (const auto& row : rows_) {
    if (row.slots->size() > UINT32_MAX) throw std::length_error("prefix checkpoint row too large");
    for (uint32_t slot : *row.slots) {
      if (wire[slot] != UINT32_MAX) continue;
      wire[slot] = static_cast<uint32_t>(used.size());
      used.push_back(blocks_[slot].get());
    }
  }
  put(sink, static_cast<uint32_t>(used.size()));
  for (auto* block : used) {
    put(sink, static_cast<uint8_t>(block->size()));
    const auto* first = reinterpret_cast<const uint8_t*>(block->data());
    sink({first, block->size() * sizeof(int64_t)});
  }
  std::vector<uint32_t> refs;
  for (const auto& row : rows_) {
    put(sink, row.hash);
    put(sink, static_cast<uint32_t>(row.slots->size()));
    refs.clear();
    refs.reserve(row.slots->size());
    for (uint32_t slot : *row.slots) refs.push_back(wire[slot]);
    sink({reinterpret_cast<const uint8_t*>(refs.data()), refs.size() * sizeof(uint32_t)});
  }
}

bool PrefixTokenStore::read_checkpoint(std::span<const uint8_t> data, size_t expected_rows,
                                       std::vector<PrefixTokens>& out) const {
  uint32_t count = 0;
  if (!take(data, count) || count > data.size() / (1 + sizeof(int64_t))) return false;
  // Hold dictionary references until all rows have acquired theirs. Destructors
  // also undo every acquisition on a truncated or inconsistent checkpoint.
  PrefixTokens::Sequence dictionary;
  dictionary.table = table_;
  dictionary.blocks->reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    uint8_t n = 0;
    if (!take(data, n) || !n || n > block_tokens || data.size() < n * sizeof(int64_t)) return false;
    int64_t aligned[block_tokens];
    std::memcpy(aligned, data.data(), n * sizeof(int64_t));
    dictionary.blocks->push_back(table_->acquire({aligned, n}));
    data = data.subspan(n * sizeof(int64_t));
  }
  if (expected_rows > data.size() / (sizeof(uint64_t) + 2 * sizeof(uint32_t))) return false;
  std::vector<PrefixTokens> rows(expected_rows);
  for (auto& row : rows) {
    auto seq = std::make_shared<PrefixTokens::Sequence>();
    seq->table = table_;
    uint32_t refs = 0;
    if (!take(data, seq->hash) || !take(data, refs) || !refs || refs > data.size() / sizeof(uint32_t))
      return false;
    seq->blocks->reserve(refs);
    for (uint32_t j = 0; j < refs; ++j) {
      uint32_t wire = 0;
      if (!take(data, wire) || wire >= count) return false;
      const auto slot = (*dictionary.blocks)[wire];
      auto& node = *table_->slots[slot].node;
      if (j + 1 != refs && node.first->size() != block_tokens) return false;
      ++node.second.refs;
      seq->blocks->push_back(slot);
      seq->length += node.first->size();
    }
    row.seq_ = std::move(seq);
  }
  if (!data.empty()) return false;
  out = std::move(rows);
  return true;
}

size_t PrefixTokens::size() const { return seq_ ? seq_->length : 0; }
uint64_t PrefixTokens::hash() const { return seq_ ? seq_->hash : PrefixCache::kSeed; }

std::string PrefixTokens::content_digest() const {
  // Fixed-width SHA-256 block digests bind the exact ID bytes, order and tail.
  // The scheduler thread computes each distinct block digest once during adoption.
  adapters::Sha256 ordered;
  const uint64_t lookup_hash = hash();
  ordered.update(&lookup_hash, sizeof(lookup_hash));
  if (seq_) for (uint32_t slot : *seq_->blocks) {
    auto& node = *seq_->table->slots[slot].node;
    if (node.second.digest.empty())
      node.second.digest = adapters::sha256(node.first->data(), node.first->size() * sizeof(int64_t));
    ordered.update(node.second.digest);
  }
  return ordered.finish();
}

size_t PrefixTokens::common_prefix(Ids prompt) const {
  size_t matched = 0;
  const size_t limit = std::min(size(), prompt.size());
  while (matched < limit) {
    const auto block = seq_->block(matched / PrefixTokenStore::block_tokens);
    const size_t count = std::min(block.size(), limit - matched);
    const auto other = prompt.subspan(matched, count);
    if (!Equal{}(block.first(count), other))
      return matched + (std::mismatch(other.begin(), other.end(), block.begin()).first - other.begin());
    matched += count;
  }
  return matched;
}

bool PrefixTokens::matches(Ids ids) const {
  return size() == ids.size() && common_prefix(ids) == size();
}

bool PrefixTokens::matches(const PrefixTokens& ids) const {
  if (seq_ == ids.seq_) return true;
  if (size() != ids.size()) return false;
  if (seq_->table == ids.seq_->table) return *seq_->blocks == *ids.seq_->blocks;
  for (size_t i = 0; i < seq_->blocks->size(); ++i)
    if (!Equal{}(seq_->block(i), ids.seq_->block(i))) return false;
  return true;
}

void PrefixTokens::copy_to(size_t offset, std::span<int64_t> out) const {
  if (offset > size() || out.size() > size() - offset) throw std::out_of_range("prefix token slice");
  while (!out.empty()) {
    const auto whole = seq_->block(offset / PrefixTokenStore::block_tokens);
    const auto block = whole.subspan(offset % PrefixTokenStore::block_tokens);
    const size_t count = std::min(out.size(), block.size());
    std::memcpy(out.data(), block.data(), count * sizeof(int64_t));
    offset += count;
    out = out.subspan(count);
  }
}
}  // namespace dgpp::sched
