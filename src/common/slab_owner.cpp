#include "common/slab_owner.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <system_error>

namespace dgpp {
namespace fs = std::filesystem;

SlabOwner::~SlabOwner() {
  // Unlinking this name would allow another process to lock a different inode.
  if (fd_ >= 0) ::close(fd_);
}

void SlabOwner::acquire(const std::string& slab) {
  if (fd_ >= 0) throw std::logic_error("SlabOwner: already acquired");
  const auto canonical = fs::weakly_canonical(fs::absolute(slab)).string();
  uint64_t hash = UINT64_C(14695981039346656037);
  for (unsigned char byte : canonical) hash = (hash ^ byte) * UINT64_C(1099511628211);

  const auto uid = std::to_string(::geteuid());
  const fs::path runtime = fs::path("/run/user") / uid;
  // Services and manual launches under the same account use the same path,
  // irrespective of their working directory, port or XDG environment.
  // The same file must also exclude a daemon that started before logind
  // created /run/user/<uid>. Keep one boot-local directory in either case.
  const auto dir = fs::path("/dev/shm") / ("dgpp-" + uid);
  if (::mkdir(dir.c_str(), 0700) < 0 && errno != EEXIST)
    throw std::system_error(errno, std::generic_category(), "creating " + dir.string());
  struct stat st {};
  if (::lstat(dir.c_str(), &st) < 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 0077))
    throw std::runtime_error("NvmeTier: expected a private local PID directory at " + dir.string());

  auto visible_dir = dir;
  if (fs::is_directory(runtime)) {
    const auto alias = runtime / "dgpp";
    // A preexisting runtime directory may be used for other purposes. The
    // alias is for discovery only; ownership always uses the tmpfs file.
    std::error_code ec;
    fs::create_directory_symlink(dir, alias, ec);
    if (!ec || fs::equivalent(dir, alias, ec)) visible_dir = alias;
  }
  const auto name = "slab-" + std::to_string(hash) + ".pid";
  path_ = (visible_dir / name).string();
  fd_ = ::open((dir / name).c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
  if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "opening " + path_);
  if (::fstat(fd_, &st) < 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || st.st_nlink != 1)
    throw std::runtime_error("NvmeTier: invalid PID file " + path_);
  if (::flock(fd_, LOCK_EX | LOCK_NB) < 0) {
    const int err = errno;
    if (err != EWOULDBLOCK) throw std::system_error(err, std::generic_category(), "locking " + path_);
    char owner[32];
    const ssize_t n = ::pread(fd_, owner, sizeof owner, 0);
    const std::string text = n > 0 ? std::string(owner, n) : "";
    const auto end = text.find('\n');
    const auto pid = text.substr(0, end);
    throw std::runtime_error("NvmeTier: " + canonical + " is held by another process on this host" +
                             (pid.empty() ? "" : " (PID " + pid + ")") + "; " + path_);
  }
  const auto record = std::to_string(::getpid()) + "\n";
  const ssize_t written = ::pwrite(fd_, record.data(), record.size(), 0);
  if (written != static_cast<ssize_t>(record.size()))
    throw std::system_error(written < 0 ? errno : EIO, std::generic_category(), "writing " + path_);
  if (::ftruncate(fd_, record.size()) < 0)
    throw std::system_error(errno, std::generic_category(), "truncating " + path_);
}
}  // namespace dgpp
