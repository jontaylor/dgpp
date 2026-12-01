#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace dgpp::sched {

// Immutable snapshot IDs. Copies (including an in-flight spill) share one
// sequence of block references. The scheduler thread owns all mutations.
class PrefixTokens {
 public:
  size_t size() const;
  uint64_t hash() const;
  std::string content_digest() const;
  size_t common_prefix(std::span<const int64_t> prompt) const;
  bool matches(std::span<const int64_t> ids) const;
  bool matches(const PrefixTokens& ids) const;
  void copy_to(size_t offset, std::span<int64_t> out) const;

 private:
  friend class PrefixTokenStore;
  struct Sequence;
  std::shared_ptr<const Sequence> seq_;
};

// A point-in-time view for the file worker. Its buffers are immutable and
// independent of the scheduler's slot lifetimes and subsequent slot reuse.
class PrefixTokenCheckpoint {
 public:
  using Sink = std::function<void(std::span<const uint8_t>)>;
  void write_to(const Sink& sink) const;
  size_t entries() const { return rows_.size(); }

 private:
  friend class PrefixTokenStore;
  std::vector<std::shared_ptr<const std::vector<int64_t>>> blocks_;
  struct Row {
    uint64_t hash;
    std::shared_ptr<const std::vector<uint32_t>> slots;
  };
  std::vector<Row> rows_;
};

// Copies of the store use the same interning table. A block's bytes are
// released with its last reference and its 32-bit slot can then be reused.
class PrefixTokenStore {
 public:
  static constexpr size_t block_tokens = 128;
  PrefixTokenStore();
  PrefixTokens intern(std::span<const int64_t> ids) const;
  PrefixTokenCheckpoint checkpoint(std::span<const PrefixTokens> ordered) const;
  bool read_checkpoint(std::span<const uint8_t> data, size_t expected_rows, std::vector<PrefixTokens>& out) const;
  size_t live_blocks() const;
  uint64_t released_bytes() const;

 private:
  friend struct PrefixTokens::Sequence;
  struct Table;
  std::shared_ptr<Table> table_;
};

}  // namespace dgpp::sched
