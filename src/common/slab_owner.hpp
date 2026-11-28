#pragma once

#include <string>

namespace dgpp {

// Owns the local PID file until the tier finishes all I/O and cleanup.
class SlabOwner {
 public:
  SlabOwner() = default;
  SlabOwner(const SlabOwner&) = delete;
  SlabOwner& operator=(const SlabOwner&) = delete;
  ~SlabOwner();

  void acquire(const std::string& slab);
  const std::string& pid_file() const { return path_; }

 private:
  int fd_ = -1;
  std::string path_;
};

}  // namespace dgpp
