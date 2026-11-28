#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <linux/aio_abi.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <sys/syscall.h>
#include <system_error>
#include <unistd.h>

namespace dgpp {

// One file and one owner per batch. Completions are retained in submission
// order so the row cache can consume them in its original replacement order.
class DirectBlockAio {
 public:
  static constexpr size_t kBlock = 4096, kDepth = 64, kBatch = 256;
  static constexpr size_t scratch_bytes() { return kBatch * kBlock; }

  DirectBlockAio() {
    void* storage = nullptr;
    const int rc = posix_memalign(&storage, kBlock, scratch_bytes());
    if (rc) throw std::system_error(rc, std::generic_category(), "Engram AIO scratch");
    data_.reset(static_cast<uint8_t*>(storage));
  }
  ~DirectBlockAio() { reset(); }
  DirectBlockAio(const DirectBlockAio&) = delete;
  DirectBlockAio& operator=(const DirectBlockAio&) = delete;

  std::span<const uint8_t> block(size_t index) const {
    return {data_.get() + index * kBlock, sizes_.at(index)};
  }

  void read(int fd, std::span<const uint64_t> offsets) {
    if (offsets.empty()) return;
    if (offsets.size() > kBatch) throw std::invalid_argument("Engram AIO batch exceeds scratch");
    if (!context_) checked(syscall(SYS_io_setup, kDepth, &context_), "Engram io_setup");
    try {
      read_batch(fd, offsets);
    } catch (...) {
      // Retire every outstanding destination before the caller or next
      // gather can access this scratch, including after a partial submission.
      reset();
      throw;
    }
  }

 private:
  static long checked(long result, const char* action) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), action);
    return result;
  }

  void reset() noexcept {
    if (!context_) return;
    long rc;
    do { rc = syscall(SYS_io_destroy, context_); } while (rc < 0 && errno == EINTR);
    // Scratch must never be freed or reused while the kernel owns it.
    if (rc < 0) std::terminate();
    context_ = 0;
  }

  void read_batch(int fd, std::span<const uint64_t> offsets) {
    std::array<iocb, kBatch> requests{};
    for (size_t n = 0; n < offsets.size(); ++n) {
      auto& io = requests[n];
      io.aio_data = n;
      io.aio_lio_opcode = IOCB_CMD_PREAD;
      io.aio_fildes = fd;
      io.aio_buf = reinterpret_cast<uintptr_t>(data_.get() + n * kBlock);
      io.aio_nbytes = kBlock;
      io.aio_offset = offsets[n];
      sizes_[n] = 0;
    }
    std::array<iocb*, kDepth> batch{};
    std::array<io_event, kDepth> events{};
    size_t submitted = 0, completed = 0;
    while (completed < offsets.size()) {
      const size_t count = std::min(offsets.size() - submitted, kDepth - (submitted - completed));
      if (count) {
        for (size_t i = 0; i < count; ++i) batch[i] = &requests[submitted + i];
        long rc;
        do { rc = syscall(SYS_io_submit, context_, count, batch.data()); } while (rc < 0 && errno == EINTR);
        if (rc < 0 && errno == EAGAIN && submitted > completed) rc = 0;
        submitted += checked(rc, "Engram io_submit");
      }
      if (submitted == completed) throw std::runtime_error("Engram AIO queue made no progress");
      long rc;
      do { rc = syscall(SYS_io_getevents, context_, 1L, submitted - completed, events.data(), nullptr); }
      while (rc < 0 && errno == EINTR);
      checked(rc, "Engram io_getevents");
      for (long i = 0; i < rc; ++i) {
        const auto& result = events[i];
        if (result.data >= submitted || sizes_[result.data] || result.res <= 0 ||
            result.res > static_cast<int64_t>(kBlock) || result.res2)
          throw std::runtime_error("Engram AIO invalid block completion");
        sizes_[result.data] = static_cast<size_t>(result.res);
      }
      completed += rc;
    }
  }

  aio_context_t context_ = 0;
  std::unique_ptr<uint8_t, decltype(&std::free)> data_{nullptr, &std::free};
  std::array<size_t, kBatch> sizes_{};
};

}  // namespace dgpp
