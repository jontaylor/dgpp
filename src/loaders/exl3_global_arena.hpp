#pragma once

#include "loaders/exl3_global_lru.hpp"
#include "loaders/exl3_request_residency.hpp"

#include <sys/mman.h>
#include <unistd.h>
#include <system_error>

namespace dgpp::expert {

// Only used on coherent GPUs which walk the host's own page tables. A
// captured view keeps the same pointer for the lifetime of the model.
class Exl3GlobalArena {
 public:
  Exl3GlobalArena(std::span<const uint8_t> cold, std::vector<size_t> bytes, size_t experts,
                  size_t page, size_t staging, std::ostream* trace, bool protect_decode = false)
      : policy(cold, std::move(bytes), experts, page, staging, protect_decode), trace_(trace) {
    void* address = mmap(nullptr, policy.address_bytes(), PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (address == MAP_FAILED) fail("mmap");
    base_ = static_cast<uint8_t*>(address);
    if (madvise(base_, policy.address_bytes(), MADV_NOHUGEPAGE)) {
      const auto error = errno;
      munmap(base_, policy.address_bytes());
      throw std::system_error(error, std::generic_category(), "EXL3 global arena MADV_NOHUGEPAGE");
    }
  }
  ~Exl3GlobalArena() { munmap(base_, policy.address_bytes()); }

  uint8_t* layer_base(size_t layer) const { return base_ + policy.layer_offset(layer); }
  void reserve(size_t id) {
    // Direct I/O faults these pages as it fills them. Locking on fault avoids
    // a serial CPU first-touch pass and keeps resident trellises off swap.
    if (mlock2(base_ + policy.offset(id), policy.stride(id), MLOCK_ONFAULT)) fail("mlock2");
  }
  void begin(size_t layer, std::span<const int32_t> ids, std::span<const uint64_t> owners,
             size_t k, bool decode, bool hits_only = false) {
    const size_t misses = policy.begin(layer, ids, owners, k, hits_only, [&](size_t id) {
      auto* ptr = base_ + policy.offset(id);
      const size_t bytes = policy.stride(id);
      if (munlock(ptr, bytes) || madvise(ptr, bytes, MADV_DONTNEED)) fail("release");
    }, [&](size_t id) { reserve(id); }, decode);
    if (trace_) write_exl3_routes(*trace_, layer, decode, k, ids, owners, misses,
                                  std::chrono::steady_clock::now());
  }
  Exl3GlobalLru policy;

 private:
  [[noreturn]] static void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), std::string("EXL3 global arena ") + operation);
  }
  uint8_t* base_ = nullptr;
  std::ostream* trace_;
};
}  // namespace dgpp::expert
