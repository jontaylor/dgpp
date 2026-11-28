#pragma once

namespace dgpp {

// DeepSeek V4.1 retains this many extra ring entries so a rejected suffix
// cannot overwrite the previous attention window. The first row is pending.
inline constexpr int kMaxEagerVerifyRows = 64;

}  // namespace dgpp
