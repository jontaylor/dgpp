#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace dgpp::expert {
inline bool direct_exl3_prefill() {
  static const bool enabled = [] {
    const char* mode = std::getenv("DGPP_EXL3_DIRECT_PREFILL");
    return mode && std::string_view(mode) == "1";
  }();
  return enabled;
}

inline bool paged_exl3_decode() {
  static const bool enabled = [] {
    const char* mode = std::getenv("DGPP_EXL3_PAGED_DECODE");
    return mode && std::string_view(mode) == "1";
  }();
  return enabled;
}

inline bool retain_exl3_decode_misses() {
  static const bool enabled = [] {
    const char* mode = std::getenv("DGPP_EXL3_RETAIN_DECODE_MISSES");
    return mode && std::string_view(mode) == "1";
  }();
  return enabled;
}

inline bool direct_exl3_staging() {
  return direct_exl3_prefill() || paged_exl3_decode();
}

inline bool coalesce_exl3_projections() {
  static const bool enabled = [] {
    const char* mode = std::getenv("DGPP_EXL3_COALESCE_PROJECTIONS");
    return mode && std::string_view(mode) == "1";
  }();
  return enabled;
}

inline bool parallel_exl3_projections() {
  static const bool enabled = [] {
    const char* mode = std::getenv("DGPP_EXL3_PARALLEL_PROJECTIONS");
    return mode && std::string_view(mode) == "1";
  }();
  return enabled;
}

inline bool fill_exl3_projection_readers() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_EXL3_FILL_PROJECTION_READERS");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

inline bool exl3_batch_draft_graph() {
  static const bool enabled = [] {
    const char* mode = std::getenv("DGPP_EXL3_BATCH_DRAFT_GRAPH");
    return !mode || std::string_view(mode) != "0";
  }();
  return enabled;
}

struct Exl3ShardFd {
  explicit Exl3ShardFd(const std::string& path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT)) {
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "EXL3 direct open " + path);
  }
  ~Exl3ShardFd() { ::close(fd); }
  Exl3ShardFd(const Exl3ShardFd&) = delete;
  Exl3ShardFd& operator=(const Exl3ShardFd&) = delete;
  int fd;
};
struct Exl3Extent { int fd = -1; uint64_t offset = 0; };

// One ready notification covers all three projections of an expert. Workers
// write straight into disjoint slots of the GPU-visible staging slab.
class Exl3PrefillReader {
 public:
  static constexpr size_t projections = 3;
  struct Range { Exl3Extent source; uint8_t* destination; size_t bytes; };
  struct Job { int expert; std::array<Range, projections> ranges; };
  static constexpr int workers = 8;
  Exl3PrefillReader() {
    for (int i = 0; i < workers; ++i)
      threads_.emplace_back([this](std::stop_token stop) { work(stop); });
    if (const char* flag = std::getenv("DGPP_EXL3_NATIVE_DECODE_AIO");
        flag && std::string_view(flag) == "1") {
      if (::syscall(SYS_io_setup, workers, &aio_) < 0) aio_ = 0;
    }
  }
  ~Exl3PrefillReader() { destroy_aio(); }
  uint64_t aio_reads() const { return aio_reads_; }
  uint64_t limited_notifications() const { return limited_notifications_; }
  uint64_t coalesced_reads() const { return coalesced_reads_.load(std::memory_order_relaxed); }
  // Single engine-thread entry. Submit the reads before the resident
  // callback, and drain them even when a CUDA launch or a peer read fails.
  template <class Resident, class Ready>
  void run(std::span<const Job> jobs, Resident resident, Ready ready, size_t min_ready = workers,
           std::span<const int> cached = {}, bool graph_decode = false) {
    if (!min_ready) throw std::invalid_argument("EXL3 reader: empty completion group");
    if (jobs.empty()) {
      resident();
      if (!cached.empty()) ready(cached);
      return;
    }
    if (graph_decode && min_ready == 1 && cached.empty() && aio_ &&
        !parallel_exl3_projections() && jobs.size() <= workers && try_aio(jobs, resident, ready)) return;
    const size_t total = jobs.size() + cached.size();
    std::unique_lock lock(mutex_);
    completed_.reserve(total);
    completed_.clear();
    if (!cached.empty()) completed_.assign(cached.begin(), cached.end());
    jobs_ = jobs;
    // Small decode misses can use spare readers without delaying any
    // expert's first read. Publish the expert only after all three finish.
    split_jobs_ = 0;
    if (min_ready == 1 && parallel_exl3_projections()) {
      if (jobs.size() <= pending_.size()) {
        split_jobs_ = jobs.size();
      } else if (fill_exl3_projection_readers() && jobs.size() < workers) {
        // Every coalesced expert needs one worker. Each split replaces one
        // whole-expert read with three independent projection reads.
        split_jobs_ = std::min(pending_.size(), (workers - jobs.size()) / (projections - 1));
      }
    }
    if (split_jobs_) pending_.fill(projections);
    next_ = delivered_ = 0;
    error_ = nullptr;
    const size_t items = jobs.size() + split_jobs_ * (projections - 1);
    static const bool limited = [] {
      const char* mode = std::getenv("DGPP_EXL3_DECODE_NOTIFY_COUNT");
      return mode && std::string_view(mode) == "1";
    }();
    if (limited && min_ready == 1 && items < workers) {
      ++limited_notifications_;
      // All consumers share the queue predicate, and the engine still
      // holds mutex_. A running worker can also observe pending items
      // before waiting, so a missed wake cannot hide available work.
      for (size_t i = 0; i < items; ++i) work_.notify_one();
    } else {
      work_.notify_all();
    }
    lock.unlock();
    try {
      resident();
      lock.lock();
      while (delivered_ < total) {
        // Prefill coalesces a worker group. Decode can issue the first ready
        // expert once the graph releases its slots. Both take all ready peers.
        const size_t threshold = delivered_ + std::min(min_ready, total - delivered_);
        done_.wait(lock, [&] { return completed_.size() >= threshold || error_; });
        if (error_) std::rethrow_exception(error_);
        const auto wave = std::span<const int>(completed_).subspan(delivered_);
        delivered_ = completed_.size();
        lock.unlock();
        ready(wave);
        lock.lock();
      }
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      done_.wait(lock, [&] { return completed_.size() == total; });
      jobs_ = {};
      throw;
    }
    jobs_ = {};
  }

 private:
  static void read(const Range& range) {
    ssize_t got;
    do {
      got = ::pread(range.source.fd, range.destination, range.bytes, range.source.offset);
    } while (got < 0 && errno == EINTR);
    if (got < 0) throw std::system_error(errno, std::generic_category(), "EXL3 direct expert read");
    if (size_t(got) != range.bytes)
      throw std::runtime_error("EXL3 short direct expert read at offset " + std::to_string(range.source.offset) +
                               " (" + std::to_string(got) + " of " + std::to_string(range.bytes) + " bytes)");
  }
  static Range joined_range(const Job& job) {
    if (!coalesce_exl3_projections()) return {};
    std::array<const Range*, 3> ordered{&job.ranges[0], &job.ranges[1], &job.ranges[2]};
    std::sort(ordered.begin(), ordered.end(),
              [](const Range* a, const Range* b) { return a->source.offset < b->source.offset; });
    const auto& [first, second, third] = ordered;
    const auto follows = [](const Range& a, const Range& b) {
      return a.source.fd == b.source.fd && a.source.offset + a.bytes == b.source.offset &&
             a.destination + a.bytes == b.destination;
    };
    if (!follows(*first, *second) || !follows(*second, *third)) return {};
    return {first->source, first->destination, first->bytes + second->bytes + third->bytes};
  }

  void read_expert(const Job& job) {
    const auto joined = joined_range(job);
    if (joined.bytes) {
      read(joined);
      coalesced_reads_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    for (const auto& range : job.ranges) read(range);
  }

  void destroy_aio() {
    if (!aio_) return;
    long status;
    do { status = ::syscall(SYS_io_destroy, aio_); } while (status < 0 && errno == EINTR);
    if (status < 0 && errno != EINVAL) std::terminate();
    aio_ = 0;
  }

  size_t reap_aio(std::span<io_event> events) {
    long received;
    do {
      received = ::syscall(SYS_io_getevents, aio_, 1L, events.size(), events.data(), nullptr);
    } while (!received || (received < 0 && errno == EINTR));
    if (received < 0) {
      const int error = errno;
      // Destroy waits for outstanding transfers before the caller can reuse
      // the staging slab, even if the completion queue became unusable.
      destroy_aio();
      throw std::system_error(error, std::generic_category(), "EXL3 io_getevents");
    }
    return static_cast<size_t>(received);
  }

  template <class Resident, class Ready>
  bool try_aio(std::span<const Job> jobs, Resident& resident, Ready& ready) {
    std::array<iocb, workers> requests{};
    std::array<iocb*, workers> pending{};
    for (size_t i = 0; i < jobs.size(); ++i) {
      const auto range = joined_range(jobs[i]);
      if (!range.bytes) return false;
      auto& request = requests[i];
      request.aio_data = i;
      request.aio_lio_opcode = IOCB_CMD_PREAD;
      request.aio_fildes = range.source.fd;
      request.aio_buf = reinterpret_cast<uintptr_t>(range.destination);
      request.aio_nbytes = range.bytes;
      request.aio_offset = range.source.offset;
      pending[i] = &request;
    }
    long queued;
    do { queued = ::syscall(SYS_io_submit, aio_, jobs.size(), pending.data()); }
    while (queued < 0 && errno == EINTR);
    if (queued < 0) {
      if (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOSYS) destroy_aio();
      else if (errno != EAGAIN) throw std::system_error(errno, std::generic_category(), "EXL3 io_submit");
      return false;
    }

    size_t outstanding = static_cast<size_t>(queued);
    std::array<io_event, workers> events;
    const auto drain = [&] {
      while (outstanding) outstanding -= reap_aio(std::span(events).first(outstanding));
    };
    if (outstanding != jobs.size()) {
      // Nothing was published. Drain the partial submission before letting
      // the worker pool reuse the same destinations.
      drain();
      return false;
    }

    try {
      resident();
      std::array<bool, workers> seen{};
      std::array<int, workers> wave{};
      while (outstanding) {
        const size_t n = reap_aio(std::span(events).first(outstanding));
        outstanding -= n;
        for (size_t i = 0; i < n; ++i) {
          const auto& event = events[i];
          const size_t index = event.data;
          if (index >= jobs.size() || seen[index] || event.res2 ||
              event.res != static_cast<int64_t>(requests[index].aio_nbytes))
            throw std::runtime_error("EXL3 failed or short native AIO expert read");
          seen[index] = true;
          wave[i] = jobs[index].expert;
        }
        aio_reads_ += n;
        coalesced_reads_.fetch_add(n, std::memory_order_relaxed);
        ready(std::span<const int>(wave).first(n));
      }
    } catch (...) {
      if (aio_) drain();
      throw;
    }
    return true;
  }

  void work(std::stop_token stop) {
    std::unique_lock lock(mutex_);
    while (work_.wait(lock, stop, [&] {
      return next_ < jobs_.size() + split_jobs_ * (projections - 1);
    })) {
      const size_t item = next_++;
      const bool split = item < split_jobs_ * projections;
      const size_t index = split ? item / projections : item - split_jobs_ * (projections - 1);
      const Job job = jobs_[index];
      lock.unlock();
      std::exception_ptr failure;
      try {
        if (split) read(job.ranges[item % projections]);
        else read_expert(job);
      }
      catch (...) { failure = std::current_exception(); }
      lock.lock();
      if (failure && !error_) error_ = failure;
      if (!split || --pending_[index] == 0) completed_.push_back(job.expert);
      done_.notify_one();
    }
  }
  std::mutex mutex_;
  std::condition_variable_any work_;
  std::condition_variable done_;
  std::span<const Job> jobs_;
  size_t split_jobs_ = 0;
  std::array<size_t, workers / projections> pending_{};
  size_t next_ = 0, delivered_ = 0;
  std::exception_ptr error_;
  std::vector<int> completed_;
  std::atomic<uint64_t> coalesced_reads_{0};
  uint64_t limited_notifications_ = 0;  // single engine thread; read after drain
  aio_context_t aio_ = 0;
  uint64_t aio_reads_ = 0;
  std::vector<std::jthread> threads_;
};
}  // namespace dgpp::expert
