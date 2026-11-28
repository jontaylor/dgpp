#pragma once

#include <cstdint>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

namespace dgpp {

inline bool arm_timed_event_wait_available() {
#if defined(__aarch64__) && defined(__linux__)
  constexpr unsigned long wfxt = 1UL << 31;
  static const bool available = (getauxval(AT_HWCAP2) & wfxt) != 0;
  return available;
#else
  return false;
#endif
}

// Callers check WFxT support first and recheck the word after waking.
// An exclusive load observes a publication that raced the wait, and the
// timer bounds latency even when a coherent store does not signal the CPU.
inline void arm_wait_while_equal(uint32_t* word, uint32_t previous, uint32_t timeout_us) {
#if defined(__aarch64__) && defined(__linux__)
  uint64_t now, frequency;
  __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(now) :: "memory");
  __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(frequency));
  const uint64_t deadline = now + (frequency * timeout_us + 999999) / 1000000;
  __asm__ __volatile__("mov x9, %[deadline]\n\t"
                       "sevl\n\twfe\n\t"
                       "ldxr w10, %[word]\n\t"
                       "cmp w10, %w[previous]\n\t"
                       "b.ne 1f\n\t"
                       ".inst 0xd5031009\n\t"  // wfet x9
                       "1:\n\tclrex"
                       : [word] "+Q"(*word)
                       : [previous] "r"(previous), [deadline] "r"(deadline)
                       : "x9", "x10", "cc", "memory");
#else
  (void)word;
  (void)previous;
  (void)timeout_us;
#endif
}

}  // namespace dgpp
