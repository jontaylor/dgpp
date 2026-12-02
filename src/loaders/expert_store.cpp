#include "loaders/expert_store.hpp"
#include "loaders/mx_direct_binding.hpp"
#include "loaders/mx_packet_format.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/uio.h>
#include <tuple>
#include <unistd.h>

namespace dgpp::expert {
namespace {
constexpr uint64_t kPage = 4096, kEntry = 64, kSeed = 14695981039346656037ull;
constexpr std::array<uint8_t, 8> kMagic{'D', 'G', 'P', 'P', 'X', 'P', 'R', 'T'};
constexpr uint32_t kVersion = 1;
std::atomic<uint64_t> temporary_id{0};
[[noreturn]] void error(const std::string& what) { throw std::runtime_error("expert store: " + what); }
uint64_t add(uint64_t a, uint64_t b) {
  if (b > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
      a > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - b) error("file extent overflow");
  return a + b;
}
uint64_t aligned(uint64_t n) { return n % kPage ? add(n, kPage - n % kPage) : n; }
size_t host_page() {
  static const size_t page = [] {
    const long n = ::sysconf(_SC_PAGESIZE);
    if (n <= 0) error("cannot determine system page size");
    return std::max<size_t>(kPage, n);
  }();
  return page;
}
uint64_t hash(std::span<const uint8_t> data, uint64_t state = kSeed) {
  for (auto b : data) state = (state ^ b) * 1099511628211ull;
  return state;
}
void put(std::span<uint8_t> out, size_t at, uint64_t value, size_t bytes = 8) {
  for (size_t i = 0; i < bytes; ++i) out[at + i] = static_cast<uint8_t>(value >> (i * 8));
}
uint64_t get(std::span<const uint8_t> in, size_t at, size_t bytes = 8) {
  uint64_t value = 0;
  for (size_t i = 0; i < bytes; ++i) value |= static_cast<uint64_t>(in[at + i]) << (i * 8);
  return value;
}
void write_all(int fd, std::span<const uint8_t> data, uint64_t offset) {
  while (!data.empty()) {
    const size_t count = std::min<size_t>(data.size(), 1ull << 30);
    const auto n = ::pwrite(fd, data.data(), count, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) error("write failed: " + std::string(std::strerror(errno)));
    offset = add(offset, static_cast<uint64_t>(n));
    data = data.subspan(static_cast<size_t>(n));
  }
}
void read_all(int fd, std::span<uint8_t> data, uint64_t offset) {
  while (!data.empty()) {
    const auto n = ::pread(fd, data.data(), std::min<size_t>(data.size(), 1ull << 30), static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) error("short or failed metadata read");
    offset = add(offset, static_cast<uint64_t>(n));
    data = data.subspan(static_cast<size_t>(n));
  }
}
std::vector<ChunkLayout> layouts(const StoreIdentity& id) {
  if (std::all_of(id.checkpoint_sha256.begin(), id.checkpoint_sha256.end(), [](uint8_t v) { return v == 0; }))
    error("a complete source identity is required");
  return partition(id.hidden, id.intermediate, id.world, id.rank, id.chunk_intermediate, id.format);
}
std::vector<StoreRecord> plan(const StoreIdentity& id, const std::vector<RecordKey>& keys, uint64_t* file_bytes) {
  if (keys.empty() || keys.size() > (static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - kPage) / kEntry)
    error("invalid record count");
  if (id.native_mx && std::all_of(id.checkpoint_sha256.begin(), id.checkpoint_sha256.end(), [](uint8_t v) { return v == 0; }))
    error("a complete source identity is required");
  const auto chunks = id.native_mx ? std::vector{native_mx_record(id)} : layouts(id);
  uint64_t offset = aligned(add(kPage, keys.size() * kEntry));
  std::set<std::tuple<uint32_t, uint32_t, uint32_t, bool>> seen;
  std::vector<StoreRecord> records;
  records.reserve(keys.size());
  for (const auto& key : keys) {
    if (key.chunk >= chunks.size() || !seen.emplace(key.layer, key.expert, key.chunk, key.draft).second)
      error("duplicate or out-of-range chunk key");
    records.push_back({key, chunks[key.chunk], offset, 0});
    offset = add(offset, chunks[key.chunk].record_bytes);
  }
  *file_bytes = offset;
  return records;
}
std::vector<uint8_t> index_bytes(const std::vector<StoreRecord>& records) {
  std::vector<uint8_t> bytes(records.size() * kEntry);
  for (size_t i = 0; i < records.size(); ++i) {
    auto entry = std::span<uint8_t>(bytes).subspan(i * kEntry, kEntry);
    const auto& r = records[i];
    put(entry, 0, r.key.layer, 4);
    put(entry, 4, r.key.expert, 4);
    put(entry, 8, r.key.chunk, 4);
    put(entry, 12, r.key.draft ? 1 : 0, 4);
    put(entry, 16, r.layout.intermediate_begin);
    put(entry, 24, r.layout.intermediate_size);
    put(entry, 32, r.file_offset);
    put(entry, 40, r.layout.record_bytes);
    put(entry, 48, r.checksum);
    put(entry, 56, r.layout.allocation_bytes);
  }
  return bytes;
}
std::array<uint8_t, kPage> header(const StoreIdentity& id, size_t records, uint64_t file_bytes, uint64_t index_hash) {
  std::array<uint8_t, kPage> h{};
  std::copy(kMagic.begin(), kMagic.end(), h.begin());
  put(h, 8, id.native_mx ? 2 : kVersion, 4);
  put(h, 12, id.format == Format::kMxfp4 ? 0 : 1, 4);
  put(h, 16, id.rank, 4);
  put(h, 20, id.world, 4);
  put(h, 24, id.hidden);
  put(h, 32, id.intermediate);
  put(h, 40, id.chunk_intermediate);
  put(h, 48, records);
  put(h, 56, file_bytes);
  std::copy(id.checkpoint_sha256.begin(), id.checkpoint_sha256.end(), h.begin() + 64);
  put(h, 96, index_hash);
  put(h, 104, hash(std::span<const uint8_t>(h).first(104)));
  return h;
}
std::filesystem::path parent(const std::string& path) {
  const auto p = std::filesystem::path(path).parent_path();
  return p.empty() ? std::filesystem::path(".") : p;
}

mx_packet::ArchiveHeader packet_header(int fd, uint64_t file_bytes, const StoreIdentity& id,
                                       size_t record_count, bool check_digest) {
  const auto native = native_mx_record(id);
  std::array<uint8_t, kPage> bytes;
  read_all(fd, bytes, 0);
  mx_packet::ArchiveHeader h;
  std::memcpy(&h, bytes.data(), sizeof(h));
  if (!id.native_mx || !id.mx_packet || std::memcmp(h.magic, mx_packet::kArchiveMagic, sizeof(h.magic)) ||
      h.version != mx_packet::kVersion || h.header_bytes != kPage || h.entry_bytes != sizeof(mx_packet::ArchiveEntry) ||
      h.flags != (mx_packet::kComplete | mx_packet::kVerified |
                  (id.mx_direct_tiles ? mx_packet::kDirectTiles : 0u)) ||
      h.header_hash != hash(std::span(bytes).first(offsetof(mx_packet::ArchiveHeader, header_hash))) ||
      !std::all_of(bytes.begin()+sizeof(h), bytes.end(), [](uint8_t b) { return b == 0; }) ||
      h.file_bytes != file_bytes || file_bytes < kPage || !record_count || record_count > UINT32_MAX ||
      h.record_count != record_count || h.native_records != record_count || record_count > (file_bytes-kPage)/kEntry ||
      h.rank != id.rank || h.world != id.world || h.hidden != id.hidden || h.intermediate != id.chunk_intermediate ||
      h.native_record_bytes != native.record_bytes || h.max_blob_bytes < sizeof(mx_packet::BlobHeader) ||
      h.max_blob_bytes > UINT32_MAX || h.max_extent_bytes != aligned(h.max_blob_bytes) ||
      h.max_extent_bytes > file_bytes || h.max_blob_bytes > h.sum_blob_bytes || h.sum_blob_bytes > file_bytes ||
      (check_digest && !std::equal(id.checkpoint_sha256.begin(), id.checkpoint_sha256.end(), h.checkpoint_sha256)))
    error("invalid MX packet archive header, source identity or population");
  return h;
}

bool prebound_flat(const StoreIdentity& expected) {
  const bool enabled = expected.mx_direct_tiles && mx_direct::flat_prebound_requested();
  if (enabled && (!expected.mx_packet || !expected.native_mx || expected.world != 2 ||
      expected.hidden != mx_direct::kFlatHidden || expected.chunk_intermediate != mx_direct::kFlatIntermediate))
    error("prebound MXF1 requires the TP2 native MX packet geometry");
  return enabled;
}

std::vector<StoreRecord> packet_records(int fd, const StoreIdentity& id, const mx_packet::ArchiveHeader& h,
                                        bool validate_flat) {
  std::vector<mx_packet::ArchiveEntry> entries(h.record_count);
  auto index = std::span<uint8_t>(reinterpret_cast<uint8_t*>(entries.data()), entries.size()*sizeof(entries.front()));
  read_all(fd, index, kPage);
  if (hash(index) != h.index_hash) error("MX packet index checksum mismatch");
  std::vector<RecordKey> keys;
  keys.reserve(entries.size());
  for (const auto& e : entries) keys.push_back({e.layer, e.expert, e.chunk, e.draft != 0});
  uint64_t native_bytes = 0;
  auto records = plan(id, keys, &native_bytes);
  for (size_t i = 0; i < records.size(); ++i) records[i].checksum = entries[i].native_checksum;
  if (h.native_file_bytes != native_bytes || hash(index_bytes(records)) != h.native_index_hash)
    error("MX packet archive does not reproduce the native V2 index");
  uint64_t offset = aligned(add(kPage, index.size())), largest = 0, sum = 0;
  for (size_t i = 0; i < records.size(); ++i) {
    const auto& e = entries[i];
    if (e.native_index != i || e.draft > 1 || e.reserved || e.blob_bytes < sizeof(mx_packet::BlobHeader) ||
        e.blob_bytes % mx_packet::kAlign ||
        e.file_offset != offset || e.extent_bytes != aligned(e.blob_bytes))
      error("invalid MX packet record ordinal, key or extent");
    if (validate_flat) (void)mx_direct::b12x_flat_layout(e.blob_bytes);
    auto& r = records[i];
    r.file_offset = offset;
    r.checksum = e.blob_checksum;
    r.layout.useful_bytes = r.layout.allocation_bytes = e.blob_bytes;
    r.layout.record_bytes = e.extent_bytes;
    offset = add(offset, e.extent_bytes);
    largest = std::max<uint64_t>(largest, e.blob_bytes);
    sum = add(sum, e.blob_bytes);
  }
  if (offset != h.file_bytes || sum != h.sum_blob_bytes || largest != h.max_blob_bytes)
    error("MX packet index disagrees with archive extents or pool sizes");
  return records;
}
MxPacketSizes packet_population(const mx_packet::ArchiveHeader& h, const std::vector<StoreRecord>& records) {
  MxPacketSizes result{h.max_blob_bytes, h.max_extent_bytes, h.record_count, {}};
  result.sorted_blob_bytes.reserve(records.size());
  for (const auto& r : records) result.sorted_blob_bytes.push_back(r.layout.allocation_bytes);
  std::sort(result.sorted_blob_bytes.begin(), result.sorted_blob_bytes.end());
  return result;
}
}  // namespace

uint64_t MxPacketSizes::staging_slot_bytes() const {
  const auto page = host_page();
  return max_read_bytes % page ? add(max_read_bytes, page - max_read_bytes % page) : max_read_bytes;
}

ChunkLayout native_mx_record(const StoreIdentity& id) {
  if (id.format != Format::kMxfp4 || !id.world || !id.chunk_intermediate ||
      id.chunk_intermediate != id.intermediate / id.world || id.hidden % 64 || id.chunk_intermediate % 64 ||
      id.hidden > static_cast<uint64_t>(std::numeric_limits<int>::max() / 2) / id.chunk_intermediate)
    error("native MX records require a complete 64-aligned MXFP4 expert shard");
  const auto full = partition(id.hidden, id.intermediate, id.world, id.rank, id.chunk_intermediate, id.format).at(0);
  ChunkLayout layout{};
  layout.intermediate_begin = full.intermediate_begin;
  layout.intermediate_size = full.intermediate_size;
  layout.useful_bytes = 3 * (full.gate.payload_bytes + full.gate.scales_bytes / 2);
  layout.allocation_bytes = layout.useful_bytes;
  layout.record_bytes = aligned(layout.allocation_bytes);
  return layout;
}

ExpertStore ExpertStore::open_repack_source(const std::string& path) {
  std::array<uint8_t, kPage> h{};
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) error("cannot open repack source");
  try { read_all(fd, h, 0); } catch (...) { ::close(fd); throw; }
  ::close(fd);
  if (!std::equal(kMagic.begin(), kMagic.end(), h.begin()) || get(h, 8, 4) != kVersion ||
      get(h, 12, 4) != 0 || get(h, 104) != hash(std::span<const uint8_t>(h).first(104)))
    error("repacking requires a canonical MXFP4 source");
  StoreIdentity id;
  id.rank = get(h, 16, 4);
  id.world = get(h, 20, 4);
  id.hidden = get(h, 24);
  id.intermediate = get(h, 32);
  id.chunk_intermediate = get(h, 40);
  std::copy_n(h.begin()+64, 32, id.checkpoint_sha256.begin());
  return ExpertStore(path, id, get(h, 48), IoMode::kBuffered);
}

ExpertStoreBuilder::ExpertStoreBuilder(std::string path, StoreIdentity identity, std::vector<RecordKey> keys)
    : path_(std::move(path)), identity_(identity), written_(keys.size(), false) {
  if (identity.mx_packet) error("MX packet archives require the offline packet encoder");
  records_ = plan(identity, keys, &file_bytes_);
  temporary_ = path_ + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(temporary_id++);
  // Anonymous images disappear when the last descriptor closes, including
  // SIGKILL during preparation. Unsupported filesystems retain named staging.
#ifdef O_TMPFILE
  fd_ = ::open(parent(path_).c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
  anonymous_ = fd_ >= 0;
#endif
  if (fd_ < 0) fd_ = ::open(temporary_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd_ < 0) error("create temporary image: " + std::string(std::strerror(errno)));
  temporary_linked_ = !anonymous_;
  if (::ftruncate(fd_, static_cast<off_t>(file_bytes_)) != 0) {
    const auto why = std::string(std::strerror(errno));
    ::close(fd_);
    fd_ = -1;
    if (temporary_linked_) ::unlink(temporary_.c_str());
    error("size temporary image: " + why);
  }
  // Reserve the complete image before packing, rather than discovering a
  // full disk after minutes of reads and writes to a sparse file.
  const int allocated = ::posix_fallocate(fd_, 0, static_cast<off_t>(file_bytes_));
  if (allocated && allocated != EOPNOTSUPP && allocated != ENOSYS && allocated != EINVAL) {
    ::close(fd_);
    fd_ = -1;
    if (temporary_linked_) ::unlink(temporary_.c_str());
    error("reserve temporary image: " + std::string(std::strerror(allocated)));
  }
}
ExpertStoreBuilder::~ExpertStoreBuilder() {
  if (fd_ >= 0) ::close(fd_);
  if (!published_ && temporary_linked_) ::unlink(temporary_.c_str());
}
void ExpertStoreBuilder::write(size_t index, const PackedChunk& chunk) {
  if (published_ || index >= records_.size() || written_[index]) error("invalid or duplicate record write");
  auto& record = records_[index];
  // Compare the complete layout, not only its total size, before reading bytes.
  const auto& expected = record.layout;
  if (chunk.layout.intermediate_begin != expected.intermediate_begin ||
      chunk.layout.intermediate_size != expected.intermediate_size || chunk.bytes.size() != expected.allocation_bytes)
    error("chunk does not match planned record");
  // The authoritative view is the identity-derived layout, not the caller's
  // mutable pointer offsets. Validate without allocating a full expert.
  const auto views_equal = [](const MatrixLayout& a, const MatrixLayout& b) {
    return a.rows == b.rows && a.cols == b.cols && a.payload_offset == b.payload_offset &&
           a.payload_bytes == b.payload_bytes && a.scales_offset == b.scales_offset &&
           a.scales_bytes == b.scales_bytes && a.global_offset == b.global_offset;
  };
  if (!views_equal(chunk.layout.gate, expected.gate) || !views_equal(chunk.layout.up, expected.up) ||
      !views_equal(chunk.layout.down, expected.down) || chunk.layout.useful_bytes != expected.useful_bytes ||
      chunk.layout.record_bytes != expected.record_bytes || chunk.layout.allocation_bytes != expected.allocation_bytes)
    error("invalid packed chunk layout");
  write_all(fd_, chunk.bytes, record.file_offset);
  const std::array<uint8_t, kPage> zeros{};
  const auto padding = std::span<const uint8_t>(zeros).first(expected.record_bytes - expected.allocation_bytes);
  write_all(fd_, padding, add(record.file_offset, expected.allocation_bytes));
  record.checksum = hash(padding, hash(chunk.bytes));
  written_[index] = true;
}
void ExpertStoreBuilder::finish() {
  if (published_ || std::find(written_.begin(), written_.end(), false) != written_.end())
    error("cannot publish an incomplete or already published image");
  const auto index = index_bytes(records_);
  write_all(fd_, index, kPage);
  const auto h = header(identity_, records_.size(), file_bytes_, hash(index));
  write_all(fd_, h, 0);
  if (::fdatasync(fd_) != 0) error("sync temporary image failed");
  if (anonymous_) {
    const auto descriptor = "/proc/self/fd/" + std::to_string(fd_);
    if (::linkat(AT_FDCWD, descriptor.c_str(), AT_FDCWD, temporary_.c_str(), AT_SYMLINK_FOLLOW) != 0)
      error("link completed image: " + std::string(std::strerror(errno)));
    temporary_linked_ = true;
  }
  if (::rename(temporary_.c_str(), path_.c_str()) != 0) error("publish image failed");
  published_ = true;
  const int dir = ::open(parent(path_).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir < 0) error("open publication directory failed (image already renamed)");
  const int synced = ::fsync(dir);
  ::close(dir);
  if (synced != 0) error("sync publication directory failed (image already renamed)");
}

MxPacketSizes ExpertStore::plan_packet_sizes(const std::string& path, const StoreIdentity& expected, size_t count, bool distribution) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) error("cannot open MX packet archive " + path);
  try {
    struct stat st{};
    if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kPage))
      error("invalid MX packet archive file");
    const auto h = packet_header(fd, st.st_size, expected, count, false);
    MxPacketSizes result{h.max_blob_bytes, h.max_extent_bytes, h.record_count, {}};
    const bool validate_flat = prebound_flat(expected);
    if (distribution || validate_flat) {
      // Preflight precedes checkpoint binding. Use the archive identity to
      // validate the complete native index and all physical record extents.
      auto id = expected;
      std::copy_n(h.checkpoint_sha256, 32, id.checkpoint_sha256.begin());
      const auto records = packet_records(fd, id, h, validate_flat);
      if (distribution) result = packet_population(h, records);
    }
    ::close(fd);
    return result;
  } catch (...) { ::close(fd); throw; }
}

ExpertStore::ExpertStore(const std::string& path, const StoreIdentity& expected, size_t expected_records,
                         IoMode mode, bool verify_record_checksums)
    : identity_(expected), mode_(mode), verify_record_checksums_(verify_record_checksums) {
  if (mode != IoMode::kBuffered && mode != IoMode::kDirect) error("unknown I/O mode");
  validate_prebound_flat_ = prebound_flat(expected);
  const int metadata = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (metadata < 0) error("open image failed");
  int body = -1;
  try {
    struct stat st{};
    if (::fstat(metadata, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kPage))
      error("invalid image file");
    if (expected.mx_packet) {
      const auto h = packet_header(metadata, st.st_size, expected, expected_records, true);
      records_ = packet_records(metadata, expected, h, validate_prebound_flat_);
      packet_sizes_ = packet_population(h, records_);
    } else {
      std::array<uint8_t, kPage> h{};
      read_all(metadata, h, 0);
      if (!std::equal(kMagic.begin(), kMagic.end(), h.begin()) || get(h, 8, 4) != (expected.native_mx ? 2u : kVersion) ||
          get(h, 104) != hash(std::span<const uint8_t>(h).first(104)) ||
          get(h, 48) != expected_records || get(h, 56) != static_cast<uint64_t>(st.st_size) ||
          !expected_records || expected_records > (static_cast<uint64_t>(st.st_size) - kPage) / kEntry)
        error("invalid header or record population");
      const auto expected_header = header(expected, expected_records, static_cast<uint64_t>(st.st_size), get(h, 96));
      if (h != expected_header) error("image identity or layout version mismatch");
      std::vector<uint8_t> index(expected_records * kEntry);
      read_all(metadata, index, kPage);
      if (hash(index) != get(h, 96)) error("index checksum mismatch");
      std::vector<RecordKey> keys;
      keys.reserve(expected_records);
      for (size_t i = 0; i < expected_records; ++i) {
        const auto e = std::span<const uint8_t>(index).subspan(i * kEntry, kEntry);
        if (get(e, 12, 4) > 1) error("invalid record flags");
        keys.push_back({static_cast<uint32_t>(get(e, 0, 4)), static_cast<uint32_t>(get(e, 4, 4)),
                        static_cast<uint32_t>(get(e, 8, 4)), get(e, 12, 4) != 0});
      }
      uint64_t planned_bytes = 0;
      records_ = plan(expected, keys, &planned_bytes);
      if (planned_bytes != static_cast<uint64_t>(st.st_size)) error("invalid body extents");
      for (size_t i = 0; i < records_.size(); ++i) records_[i].checksum = get(index, i * kEntry + 48);
      if (index_bytes(records_) != index) error("record extent/geometry mismatch");
    }
    if (mode == IoMode::kDirect) {
      body = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      if (body < 0) error("direct I/O unavailable (buffered fallback was not requested)");
      struct stat other{};
      if (::fstat(body, &other) != 0 || other.st_dev != st.st_dev || other.st_ino != st.st_ino || other.st_size != st.st_size)
        error("image changed during open");
      fd_ = body;
      body = -1;
      ::close(metadata);
    } else {
      fd_ = metadata;
    }
  } catch (...) {
    ::close(metadata);
    if (body >= 0) ::close(body);
    throw;
  }
  // Optional diagnostic only: fixed-size completion records, no model payload.
  // One append per read preserves worker concurrency without a tracing mutex.
  try {
    if (const char* prefix = std::getenv("DGPP_EXPERT_READ_TRACE"); prefix && *prefix) {
      const auto trace = std::string(prefix) + ".r" + std::to_string(identity_.rank) +
          ".p" + std::to_string(::getpid()) + ".bin";
      trace_fd_ = ::open(trace.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
      if (trace_fd_ < 0) error("cannot open diagnostic read trace");
    }
  } catch (...) { ::close(fd_); fd_ = -1; throw; }
}
ExpertStore::~ExpertStore() {
  if (trace_fd_ >= 0) ::close(trace_fd_);
  if (fd_ >= 0) ::close(fd_);
}
bool ExpertStore::can_split(size_t index) const {
  const auto& layout = records_.at(index).layout;
  return !identity_.native_mx && identity_.format == Format::kMxfp4 && !verify_record_checksums_ &&
      layout.down.payload_offset > 0 && layout.down.payload_offset % kPage == 0;
}
void ExpertStore::read(size_t index, std::span<uint8_t> destination, ExpertProjection projection) const {
  if (index >= records_.size()) error("invalid read index");
  const auto& record = records_[index];
  if (destination.size() != record.layout.record_bytes ||
      (mode_ == IoMode::kDirect && reinterpret_cast<uintptr_t>(destination.data()) % kPage))
    error("read staging has invalid size/alignment");
  const auto timestamp = [] { return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch()).count()); };
  const uint64_t trace_start = trace_fd_ >= 0 ? timestamp() : 0;
  auto remaining = destination;
  uint64_t offset = record.file_offset;
  if (projection != ExpertProjection::kAll) {
    if (!can_split(index)) error("unsupported projection read");
    const size_t split = record.layout.down.payload_offset;
    if (projection == ExpertProjection::kGateUp) remaining = remaining.first(split);
    else { remaining = remaining.subspan(split); offset += split; }
  }
  const auto read_size = remaining.size();
  const auto read_offset = offset;
  try {
    while (!remaining.empty()) {
      calls_.fetch_add(1, std::memory_order_relaxed);
      const auto n = ::pread(fd_, remaining.data(), std::min<size_t>(remaining.size(), 1ull << 30), static_cast<off_t>(offset));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) error("short or failed record read");
      bytes_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
      offset = add(offset, static_cast<uint64_t>(n));
      remaining = remaining.subspan(static_cast<size_t>(n));
    }
    if (validate_prebound_flat_)
      mx_direct::validate_b12x_flat_record(destination.first(record.layout.allocation_bytes));
    if (verify_record_checksums_) {
      const auto checked = identity_.mx_packet ? destination.first(record.layout.allocation_bytes) : destination;
      if (hash(checked) != record.checksum) error("record checksum mismatch");
    }
    if (trace_fd_ >= 0) {
      // Native uint64 fields: start/end Unix ns, layer, expert, chunk, draft,
      // record bytes, file offset. Consumers must reject incomplete records.
      const uint64_t event[]{trace_start, timestamp(), record.key.layer, record.key.expert,
          record.key.chunk, record.key.draft, read_size, read_offset};
      ssize_t written;
      do { written = ::write(trace_fd_, event, sizeof(event)); } while (written < 0 && errno == EINTR);
      if (written != static_cast<ssize_t>(sizeof(event))) error("incomplete diagnostic read trace");
    }
  } catch (...) {
    failures_.fetch_add(1, std::memory_order_relaxed);
    throw;
  }
}
size_t ExpertStore::vector_alignment() const {
  // The Spark SMMU maps 64 KiB pages even though the image uses 4 KiB sectors.
  return mode_ == IoMode::kDirect || identity_.mx_packet ? host_page() : kPage;
}
void ExpertStore::read_adjacent(size_t first, std::span<const std::span<uint8_t>> destinations) const {
  if (!accepts_read_batch() || destinations.empty() || destinations.size() > max_read_batch ||
      first >= records_.size() || destinations.size() > records_.size() - first)
    error("invalid adjacent read");
  std::array<iovec, max_read_batch> vectors;
  uint64_t offset = records_[first].file_offset;
  uint64_t end = offset;
  const size_t alignment = vector_alignment();
  bool scalar = false;
  for (size_t i = 0; i < destinations.size(); ++i) {
    const auto& r = records_[first + i];
    auto dst = destinations[i];
    if (r.file_offset != end || dst.size() != r.layout.record_bytes ||
        (mode_ == IoMode::kDirect && reinterpret_cast<uintptr_t>(dst.data()) % kPage))
      error("adjacent read staging size, alignment or offset mismatch");
    if (mode_ == IoMode::kDirect && (reinterpret_cast<uintptr_t>(dst.data()) % alignment ||
        (i + 1 < destinations.size() && dst.size() % alignment))) scalar = true;
    vectors[i] = {dst.data(), dst.size()};
    end = add(end, dst.size());
  }
  // Independently valid direct reads can form an invalid scatter/gather DMA
  // list at a subpage boundary. Use the same O_DIRECT fd for such layouts.
  if (scalar) {
    for (size_t j = 0; j < destinations.size(); ++j) read(first + j, destinations[j]);
    return;
  }
  size_t i = 0;
  while (i < destinations.size()) {
    calls_.fetch_add(1, std::memory_order_relaxed);
    const auto n = ::preadv(fd_, vectors.data() + i, static_cast<int>(destinations.size() - i),
                            static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      const int saved_errno = errno;
      failures_.fetch_add(1, std::memory_order_relaxed);
      error("adjacent read at record " + std::to_string(first + i) +
            ", file offset " + std::to_string(offset) + ", " +
            std::to_string(destinations.size() - i) + " remaining buffers: " +
            (n == 0 ? "unexpected EOF" : std::strerror(saved_errno)));
    }
    bytes_.fetch_add(n, std::memory_order_relaxed);
    offset += n;
    size_t consumed = static_cast<size_t>(n);
    while (i < destinations.size() && consumed >= vectors[i].iov_len) {
      consumed -= vectors[i].iov_len;
      ++i;
    }
    if (consumed) {
      vectors[i].iov_base = static_cast<uint8_t*>(vectors[i].iov_base) + consumed;
      vectors[i].iov_len -= consumed;
    }
  }
  if (validate_prebound_flat_) {
    try {
      for (size_t j = 0; j < destinations.size(); ++j)
        mx_direct::validate_b12x_flat_record(destinations[j].first(records_[first+j].layout.allocation_bytes));
    } catch (...) { failures_.fetch_add(1, std::memory_order_relaxed); throw; }
  }
}
ReadStats ExpertStore::stats() const {
  return {calls_.load(std::memory_order_relaxed), bytes_.load(std::memory_order_relaxed), failures_.load(std::memory_order_relaxed)};
}
}  // namespace dgpp::expert
