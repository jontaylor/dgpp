#pragma once
// Bounded cache for immutable, separately stored payload/scale rows. Storage
// alignment is 4 KiB even on hosts with 64 KiB virtual-memory pages.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "loaders/direct_block_aio.hpp"

namespace dgpp {
inline bool direct_engram_enabled() {
  const char* value = std::getenv("DGPP_ENGRAM_DIRECT");
  return value && std::atoi(value) != 0;
}
class DirectRowCache {
 public:
  static constexpr size_t kWorkers = 16, kBlock = 4096, kWays = 4;
  struct Stats { uint64_t reads, bytes, hits, misses; };
  struct ScaleRows { uint64_t first, count; };
  struct PackedLayout {
    std::string path;
    std::span<const ScaleRows> ranges;
  };
  static bool packed_resident_scales() {
    const char* value = std::getenv("DGPP_ENGRAM_RESIDENT_SCALES");
    return direct_engram_enabled() && value && std::string_view(value) == "packed3";
  }
  static size_t resident_scale_budget() {
    if (packed_resident_scales()) return size_t{1152} << 20;
    const char* value = std::getenv("DGPP_ENGRAM_RESIDENT_SCALES");
    return direct_engram_enabled() && value && value[0] == '1' && value[1] == '\0' ? size_t{3} << 30 : 0;
  }
  static size_t resident_scale_row_bytes(size_t scale_bytes, bool packed) {
    if (!packed) return scale_bytes;
    if (scale_bytes != 8) throw std::invalid_argument("Engram packed3 needs eight scale bytes per row");
    return 3;
  }
  static size_t reserved_bytes(size_t row_bytes) {
    const size_t slots = row_cache_slots();
    const size_t plan = prefill_aio_enabled()
        ? slots * sizeof(uint32_t) + slots / kWays + DirectBlockAio::scratch_bytes() : 0;
    return slots * (row_bytes + sizeof(uint32_t)) + slots / kWays + kWorkers * 2 * kBlock + plan;
  }
  // Per-call indices: one row id + one destination offset per requested row.
  static size_t index_bytes(size_t rows) { return rows * sizeof(Request) + kWorkers * sizeof(std::vector<Request>); }
  DirectRowCache(const std::string& path, uint64_t payload, uint64_t scales,
                 uint64_t rows, size_t payload_bytes, size_t scale_bytes,
                 const PackedLayout* packed = nullptr)
      : payload_(payload), scales_(scales), rows_(rows), pb_(payload_bytes), sb_(scale_bytes),
        data_(row_cache_slots() * (pb_+sb_)), tags_(row_cache_slots(), UINT32_MAX),
        victims_(row_cache_slots() / kWays) {
    if (!rows || rows > INT32_MAX || !pb_ || !sb_) throw std::invalid_argument("direct rows: invalid geometry");
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (packed ? 0 : O_DIRECT));
    if (fd < 0) throw std::runtime_error("direct rows: cannot open " + path);
    struct Close { int fd; ~Close() { if (fd >= 0) ::close(fd); } } guard{fd};
    Close packed_fd{-1};
    struct stat st{};
    if (::fstat(fd, &st) || st.st_size < 0 || payload > uint64_t(st.st_size) || scales > uint64_t(st.st_size) ||
        rows > (uint64_t(st.st_size)-payload)/pb_ || rows > (uint64_t(st.st_size)-scales)/sb_)
      throw std::runtime_error("direct rows: table exceeds file");
    for (auto& worker : workers_) for (auto& block : worker.blocks) {
      void* p = nullptr;
      if (::posix_memalign(&p, kBlock, kBlock)) throw std::bad_alloc();
      block.data.reset(static_cast<uint8_t*>(p));
    }
    if (packed) {
      packed_fd.fd = ::open(packed->path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      if (packed_fd.fd < 0) throw std::runtime_error("direct rows: cannot open " + packed->path);
      load_packed_layout(packed_fd.fd, st, *packed);
    }
    if (prefill_aio_enabled() && !packed && pb_ <= kBlock && sb_ <= kBlock)
      aio_ = std::make_unique<DirectBlockAio>();
    if (const char* profile = std::getenv("DGPP_ENGRAM_READ_TRACE"); profile && std::string_view(profile) == "1")
      open_read_trace();
    auto& source = packed ? packed_fd : guard;
    fd_ = source.fd;
    const char* parallel = std::getenv("DGPP_ENGRAM_PARALLEL_SMALL");
    parallel_small_ = parallel && std::atoi(parallel) != 0;
    const char* persistent = std::getenv("DGPP_ENGRAM_PERSISTENT_PREFILL");
    persistent_prefill_ = persistent && std::string_view(persistent) == "1";
    const char* clock = std::getenv("DGPP_ENGRAM_ROW_CACHE_CLOCK");
    clock_ = clock && std::string_view(clock) == "1";
    if (parallel_small_ || persistent_prefill_) {
      threads_.reserve(kWorkers);
      for (size_t w = 0; w < kWorkers; ++w) {
        threads_.emplace_back([this, w](std::stop_token stop) {
          uint64_t seen = 0;
          std::unique_lock lock(pool_mutex_);
          while (pool_ready_.wait(lock, stop, [&] { return generation_ != seen; })) {
            seen = generation_;
            lock.unlock();
            pool_job_(w);
            lock.lock();
            if (--pending_ == 0) pool_done_.notify_one();
          }
        });
      }
    }
    source.fd = -1;
  }
  ~DirectRowCache() {
    for (auto& thread : threads_) thread.request_stop();
    pool_ready_.notify_all();
    threads_.clear();
    if (fd_ >= 0) ::close(fd_);
  }
  DirectRowCache(const DirectRowCache&) = delete;
  DirectRowCache& operator=(const DirectRowCache&) = delete;
  // Called during table construction, before any gather can run.
  void retain_scales(std::span<const ScaleRows> selected, const uint8_t* scale_plane, bool packed = false) {
    if (!selected.empty() && !scale_plane) throw std::invalid_argument("direct rows: missing scale plane");
    const size_t stored_bytes = resident_scale_row_bytes(sb_, packed);
    uint64_t end = 0;
    for (const auto& range : selected) {
      if (!range.count || range.first < end || range.first >= rows_ || range.count > rows_ - range.first)
        throw std::invalid_argument("direct rows: invalid resident scale interval");
      end = range.first + range.count;
      const uint8_t* first = scale_plane + range.first * sb_;
      if (!packed) {
        resident_scales_.push_back({range, {first, first + range.count * sb_}, false});
        continue;
      }
      ResidentScale retained{range, std::vector<uint8_t>(range.count * stored_bytes), true};
      for (size_t row = 0; row < range.count; ++row) {
        uint32_t bits = 0;
        for (size_t i = 0; i < 8; ++i) {
          const unsigned code = unsigned(first[row * 8 + i]) - kPackedScaleBase;
          if (code >= 8) throw std::invalid_argument("Engram packed3 scale outside 122 through 129");
          bits |= code << (i * 3);
        }
        auto* dst = retained.data.data() + row * stored_bytes;
        dst[0] = bits;
        dst[1] = bits >> 8;
        dst[2] = bits >> 16;
      }
      resident_scales_.push_back(std::move(retained));
    }
  }
  Stats stats() const { return {reads_.load(), bytes_.load(), hits_.load(), misses_.load()}; }
  uint64_t aio_gathers() const { return aio_gathers_.load(std::memory_order_relaxed); }
  void gather(const int32_t* ids, int64_t stride, const int32_t* selected, int heads, int n, uint8_t* dst) {
    if (n <= 0 || heads <= 0) return;
    // The model's current and look-ahead channels may call the same table.
    // One owner protects cache tags and the bounded per-worker block buffers.
    std::lock_guard lock(mutex_);
    const uint64_t trace_start = read_trace_ ? trace_timestamp() : 0;
    if (read_trace_) for (auto& worker : workers_) worker.trace.clear();
    std::array<std::vector<Request>, kWorkers> requests;
    const size_t total = static_cast<size_t>(n)*heads;
    for (size_t i = 0; i < total; ++i) {
      const int32_t row = ids[(i/heads)*stride + selected[i%heads]];
      if (row < 0 || uint64_t(row) >= rows_) throw std::out_of_range("direct rows: row index");
      requests[set(row)%kWorkers].push_back({static_cast<uint32_t>(row), i});
    }
    if (aio_ && total >= 4096 && has_cold_sample(requests)) {
      gather_aio(requests, dst);
      aio_gathers_.fetch_add(1, std::memory_order_relaxed);
      if (read_trace_) write_read_trace(n, heads, trace_start);
      return;
    }
    std::array<std::exception_ptr, kWorkers> errors{};
    const auto work = [&](size_t w) {
      try {
        auto& jobs = requests[w];
        // Preserve output order through explicit offsets, while improving
        // block locality and making repeated ids hit the compact row cache.
        if (total > 256) std::sort(jobs.begin(), jobs.end(), [](auto a, auto b) { return a.row < b.row; });
        for (const auto& job : jobs) {
          const auto* row = get(w, job.row);
          std::memcpy(dst + job.output*(pb_+sb_), row, pb_+sb_);
        }
      } catch (...) { errors[w] = std::current_exception(); }
    };
    size_t missing = 0;
    if (total <= 256 && parallel_small_) {
      for (const auto& jobs : requests) {
        for (const auto& job : jobs) {
          const size_t first = set(job.row)*kWays;
          if (std::find(tags_.begin()+first, tags_.begin()+first+kWays, job.row) == tags_.begin()+first+kWays &&
              ++missing == 2) break;
        }
        if (missing == 2) break;
      }
    }
    if (total <= 256 ? missing >= 2 : persistent_prefill_) {
      std::unique_lock pool_lock(pool_mutex_);
      pool_job_ = work;
      pending_ = kWorkers;
      ++generation_;
      pool_ready_.notify_all();
      pool_done_.wait(pool_lock, [&] { return pending_ == 0; });
      pool_job_ = {};
    } else if (total <= 256) {
      for (size_t w = 0; w < kWorkers; ++w) work(w);
    } else {
      // jthread also joins already-created workers if thread creation fails.
      std::vector<std::jthread> threads;
      for (size_t w = 0; w < kWorkers; ++w)
        if (!requests[w].empty()) threads.emplace_back(work, w);
    }
    for (auto error : errors) if (error) std::rethrow_exception(error);
    if (read_trace_) write_read_trace(n, heads, trace_start);
  }
 private:
  static bool prefill_aio_enabled() {
    const char* value = std::getenv("DGPP_ENGRAM_PREFILL_AIO");
    return value && std::string_view(value) == "1";
  }
  static size_t row_cache_slots() {
    static const size_t slots = [] {
      const char* value = std::getenv("DGPP_ENGRAM_ROW_CACHE_LOG2");
      if (!value) return size_t{1} << 18;
      unsigned exponent = 0;
      const char* end = value + std::strlen(value);
      const auto parsed = std::from_chars(value, end, exponent);
      if (parsed.ec != std::errc{} || parsed.ptr != end || exponent < 18 || exponent > 21)
        throw std::invalid_argument("DGPP_ENGRAM_ROW_CACHE_LOG2 must be 18 through 21");
      return size_t{1} << exponent;
    }();
    return slots;
  }

  struct Request { uint32_t row; size_t output; };
  using RequestGroups = std::array<std::vector<Request>, kWorkers>;
  struct Block {
    std::unique_ptr<uint8_t, decltype(&std::free)> data{nullptr, &std::free};
    const uint8_t* transient = nullptr;  // a completed AIO slot, valid through this batch
    uint64_t offset = UINT64_MAX;
    size_t valid = 0;
  };
  struct Worker {
    std::array<Block, 2> blocks;
    std::vector<uint64_t> trace;
  };
  struct AioBatch {
    std::span<const uint64_t> offsets;
    std::array<Worker, kWorkers>& workers;
    size_t consumed = 0;
    ~AioBatch() {
      // The replay only needs the last block of each worker and plane at
      // the next batch boundary. Earlier blocks were consumed in place.
      for (auto& worker : workers)
        for (auto& block : worker.blocks) {
          if (!block.transient) continue;
          std::memcpy(block.data.get(), block.transient, block.valid);
          block.transient = nullptr;
        }
    }
  };
  bool has_cold_sample(const RequestGroups& requests) const {
    size_t misses = 0;
    for (const auto& jobs : requests) {
      const size_t samples = std::min<size_t>(jobs.size(), 4);
      for (size_t i = 0; i < samples; ++i) {
        const uint32_t row = jobs[i * jobs.size() / samples].row;
        const auto first = tags_.begin() + set(row) * kWays;
        if (std::find(first, first + kWays, row) == first + kWays && ++misses >= 4) return true;
      }
    }
    return false;
  }

  static uint64_t trace_timestamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
  }

  void open_read_trace() {
    static_assert(std::endian::native == std::endian::little);
    std::string path = "/tmp/dgpp-engram-blocks." + std::to_string(getpid()) + ".XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) throw std::runtime_error("Engram block trace: cannot create file");
    read_trace_.reset(fdopen(fd, "wb"));
    if (!read_trace_) {
      close(fd);
      unlink(path.c_str());
      throw std::runtime_error("Engram block trace: cannot open stream");
    }
    if (std::fwrite("DGEROW01", 1, 8, read_trace_.get()) != 8)
      throw std::runtime_error("Engram block trace: cannot write header");
  }

  void write_read_trace(int rows, int heads, uint64_t start) {
    const std::array<uint64_t, 5> header{static_cast<uint64_t>(rows), static_cast<uint64_t>(heads),
                             kWorkers, start, trace_timestamp()};
    const auto write = [&](const uint64_t* values, size_t count) {
      if (count && std::fwrite(values, sizeof(uint64_t), count, read_trace_.get()) != count)
        throw std::runtime_error("Engram block trace: write failed");
    };
    write(header.data(), header.size());
    for (auto& worker : workers_) {
      const uint64_t count = worker.trace.size();
      write(&count, 1);
      write(worker.trace.data(), worker.trace.size());
    }
    if (std::fflush(read_trace_.get()))
      throw std::runtime_error("Engram block trace: flush failed");
  }
  static constexpr unsigned kPackedScaleBase = 122;
  struct ResidentScale { ScaleRows rows; std::vector<uint8_t> data; bool packed; };
  struct PackedRange { ScaleRows rows; uint64_t first_block; };
  void load_packed_layout(int fd, const struct stat& original, const PackedLayout& layout) {
    static_assert(std::endian::native == std::endian::little);
    const auto invalid = [&] { throw std::runtime_error("direct rows: bad packed Engram image " + layout.path); };
    const auto nanoseconds = [](const timespec& value) {
      return uint64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
    };
    // Header is one direct-I/O block. The row cache starts with invalid tags.
    auto* block = workers_[0].blocks[0].data.get();
    ssize_t got;
    do { got = ::pread(fd, block, kBlock, 0); } while (got < 0 && errno == EINTR);
    const std::array<uint64_t, 11> expected{original.st_dev, original.st_ino, uint64_t(original.st_size),
        nanoseconds(original.st_mtim), nanoseconds(original.st_ctim), payload_, scales_, rows_, pb_, sb_,
        layout.ranges.size()};
    constexpr size_t prefix = 8 + sizeof(expected);
    packed_rows_per_block_ = kBlock / (pb_ + sb_);
    if (got != kBlock || std::memcmp(block, "DGENPK01", 8) ||
        std::memcmp(block + 8, expected.data(), sizeof(expected)) || !packed_rows_per_block_ ||
        layout.ranges.empty() || layout.ranges.size() > (kBlock - prefix) / 16)
      invalid();
    uint64_t next_block = 1, end = 0;
    for (size_t i = 0; i < layout.ranges.size(); ++i) {
      const auto range = layout.ranges[i];
      const std::array<uint64_t, 2> expected_range{range.first, range.count};
      if (std::memcmp(block + prefix + i * sizeof(expected_range), expected_range.data(), sizeof(expected_range)) ||
          !range.count || range.first < end || range.first >= rows_ || range.count > rows_ - range.first)
        invalid();
      end = range.first + range.count;
      packed_ranges_.push_back({range, next_block});
      next_block += (range.count + packed_rows_per_block_ - 1) / packed_rows_per_block_;
    }
    struct stat packed {};
    if (::fstat(fd, &packed) || !S_ISREG(packed.st_mode) || uint64_t(packed.st_size) != next_block * kBlock)
      invalid();
  }
  size_t set(uint32_t row) const {
    uint32_t h = row;
    h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
    return h & (victims_.size() - 1);
  }
  void note_hit(uint8_t& state, size_t way) const {
    if (clock_) state |= uint8_t(1u << (4 + way));
  }
  size_t choose_victim(uint8_t& state) const {
    static_assert(kWays == 4);
    size_t way = state & (kWays - 1);
    if (clock_) {
      // Keep the existing hand in the low bits and one reference bit
      // per way in the upper nibble. A new row earns protection on reuse.
      while (state & (1u << (4 + way))) {
        state &= uint8_t(~(1u << (4 + way)));
        way = (way + 1) % kWays;
      }
    }
    state = uint8_t((state & 0xf0) | ((way + 1) % kWays));
    return way;
  }
  const ResidentScale* resident_scale(uint32_t row) const {
    const auto range = std::lower_bound(resident_scales_.begin(), resident_scales_.end(), row,
        [](const ResidentScale& scale, uint32_t id) { return scale.rows.first + scale.rows.count <= id; });
    return range != resident_scales_.end() && row >= range->rows.first ? &*range : nullptr;
  }
  void gather_aio(RequestGroups& requests, uint8_t* dst) {
    static_assert(kBlock == DirectBlockAio::kBlock);
    for (auto& jobs : requests)
      std::sort(jobs.begin(), jobs.end(), [](auto a, auto b) { return a.row < b.row; });
    // Plan with private tags. Per-worker row order and one cached block per
    // plane are identical to the synchronous path. Different workers own
    // disjoint sets, so interleaving them cannot affect replacements.
    auto tags = tags_;
    auto victims = victims_;
    std::array<std::array<uint64_t, 2>, kWorkers> last{};
    std::array<size_t, kWorkers> next{}, copied{};
    for (size_t w = 0; w < kWorkers; ++w)
      for (size_t plane = 0; plane < 2; ++plane) last[w][plane] = workers_[w].blocks[plane].offset;
    std::vector<uint64_t> offsets;
    offsets.reserve(DirectBlockAio::kBatch);
    const auto plan_plane = [&](uint64_t start, size_t count, uint64_t& previous) {
      const uint64_t end = (start + count - 1) / kBlock * kBlock;
      for (uint64_t block = start / kBlock * kBlock; block <= end; block += kBlock) {
        if (previous != block) offsets.push_back(block);
        previous = block;
      }
    };
    for (;;) {
      offsets.clear();
      bool any = false;
      // One row can need two blocks from each of the two planes.
      while (offsets.size() + 4 <= DirectBlockAio::kBatch) {
        bool advanced = false;
        for (size_t w = 0; w < kWorkers && offsets.size() + 4 <= DirectBlockAio::kBatch; ++w) {
          if (next[w] == requests[w].size()) continue;
          advanced = any = true;
          const uint32_t row = requests[w][next[w]++].row;
          const size_t group = set(row), first = group * kWays;
          const auto match = std::find(tags.begin() + first, tags.begin() + first + kWays, row);
          if (match != tags.begin() + first + kWays) {
            note_hit(victims[group], match - (tags.begin() + first));
            continue;
          }
          tags[first + choose_victim(victims[group])] = row;
          plan_plane(payload_ + uint64_t(row) * pb_, pb_, last[w][0]);
          if (!resident_scale(row)) plan_plane(scales_ + uint64_t(row) * sb_, sb_, last[w][1]);
        }
        if (!advanced) break;
      }
      if (!any) break;
      aio_->read(fd_, offsets);
      AioBatch batch{offsets, workers_};
      // Replay the same round-robin order all the way to the batch boundary.
      for (;;) {
        bool advanced = false;
        for (size_t w = 0; w < kWorkers; ++w) {
          if (copied[w] == next[w]) continue;
          const auto job = requests[w][copied[w]++];
          const auto* row = get<true>(w, job.row, &batch);
          std::memcpy(dst + job.output * (pb_ + sb_), row, pb_ + sb_);
          advanced = true;
        }
        if (!advanced) break;
      }
      if (batch.consumed != offsets.size()) throw std::logic_error("Engram AIO read plan was not consumed");
    }
  }
  template <bool Async>
  void copy(Worker& worker, unsigned plane, uint64_t offset, size_t bytes, uint8_t* dst, AioBatch* batch) {
    auto& block = worker.blocks[plane];
    while (bytes) {
      const uint64_t begin = offset / kBlock * kBlock;
      const size_t within = offset - begin, take = std::min(bytes, kBlock-within);
      const bool fetch = block.offset != begin;
      // A 4 KiB aligned offset leaves room for the plane and actual-read bit.
      if (read_trace_) worker.trace.push_back(begin | (plane << 1) | unsigned(fetch));
      if (fetch) {
        block.offset = UINT64_MAX;
        if constexpr (Async) {
          if (batch->consumed >= batch->offsets.size() || batch->offsets[batch->consumed] != begin)
            throw std::logic_error("Engram AIO block differs from its read plan");
          const auto data = aio_->block(batch->consumed++);
          block.transient = data.data();
          block.valid = data.size();
        } else {
          ssize_t got;
          do { got = ::pread(fd_, block.data.get(), kBlock, static_cast<off_t>(begin)); } while (got < 0 && errno == EINTR);
          if (got <= 0) throw std::runtime_error("direct rows: failed block read");
          block.valid = static_cast<size_t>(got);
        }
        block.offset = begin;
        ++reads_; bytes_ += block.valid;
      }
      if (within+take > block.valid) throw std::runtime_error("direct rows: truncated row");
      const auto* source = block.data.get();
      if constexpr (Async) {
        if (block.transient) source = block.transient;
      }
      std::memcpy(dst, source + within, take);
      offset += take; dst += take; bytes -= take;
    }
  }
  template <bool Async = false>
  const uint8_t* get(size_t worker, uint32_t row, AioBatch* batch = nullptr) {
    const size_t group = set(row), first = group*kWays;
    for (size_t i = 0; i < kWays; ++i) if (tags_[first+i] == row) {
      note_hit(victims_[group], i);
      ++hits_; return data_.data()+(first+i)*(pb_+sb_);
    }
    ++misses_;
    const size_t slot = first + choose_victim(victims_[group]);
    tags_[slot] = UINT32_MAX;
    auto* dst = data_.data()+slot*(pb_+sb_);
    if (packed_rows_per_block_) {
      const auto range = std::lower_bound(packed_ranges_.begin(), packed_ranges_.end(), row,
          [](const PackedRange& r, uint32_t id) { return r.rows.first + r.rows.count <= id; });
      if (range == packed_ranges_.end() || row < range->rows.first)
        throw std::out_of_range("direct rows: row outside rank's packed ranges");
      const uint64_t relative = row - range->rows.first;
      const uint64_t block = range->first_block + relative / packed_rows_per_block_;
      const uint64_t within = (relative % packed_rows_per_block_) * (pb_ + sb_);
      copy<Async>(workers_[worker], 0, block * kBlock + within, pb_ + sb_, dst, batch);
      tags_[slot] = row;
      return dst;
    }
    copy<Async>(workers_[worker], 0, payload_+uint64_t(row)*pb_, pb_, dst, batch);
    if (const auto* scale = resident_scale(row)) {
      const size_t offset = row - scale->rows.first;
      if (scale->packed) {
        const auto* src = scale->data.data() + offset * 3;
        const uint32_t bits = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16);
        for (size_t i = 0; i < 8; ++i) dst[pb_ + i] = kPackedScaleBase + ((bits >> (3 * i)) & 7);
      } else {
        std::memcpy(dst + pb_, scale->data.data() + offset * sb_, sb_);
      }
    } else {
      copy<Async>(workers_[worker], 1, scales_+uint64_t(row)*sb_, sb_, dst+pb_, batch);
    }
    tags_[slot] = row;  // publish only after both immutable planes are complete
    return dst;
  }
  int fd_ = -1;
  uint64_t payload_, scales_, rows_;
  size_t pb_, sb_;
  std::vector<uint8_t> data_;
  std::vector<uint32_t> tags_;
  std::vector<uint8_t> victims_;
  std::vector<ResidentScale> resident_scales_;
  size_t packed_rows_per_block_ = 0;
  std::vector<PackedRange> packed_ranges_;
  std::array<Worker, kWorkers> workers_;
  std::unique_ptr<DirectBlockAio> aio_;
  std::atomic<uint64_t> aio_gathers_{0};
  struct CloseTrace {
    void operator()(std::FILE* file) const noexcept { std::fclose(file); }
  };
  std::unique_ptr<std::FILE, CloseTrace> read_trace_;
  std::mutex mutex_;
  std::atomic<uint64_t> reads_{0}, bytes_{0}, hits_{0}, misses_{0};
  std::mutex pool_mutex_;
  std::condition_variable_any pool_ready_, pool_done_;
  std::function<void(size_t)> pool_job_;
  bool parallel_small_ = false;
  bool persistent_prefill_ = false;
  bool clock_ = false;
  uint64_t generation_ = 0;
  size_t pending_ = 0;
  std::vector<std::jthread> threads_;
};
}  // namespace dgpp
