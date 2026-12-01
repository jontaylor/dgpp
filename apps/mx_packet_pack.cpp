// Offline V2 -> MX packet archive and independent random-access disk verifier.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>

#include "loaders/expert_store.hpp"
#include "loaders/mx_direct_codec.hpp"
#include "loaders/mx_direct_format.hpp"
#include "loaders/mx_packet_codec.hpp"
#include "loaders/mx_packet_format.hpp"

namespace {
using namespace dgpp::mx_packet;
namespace expert = dgpp::expert;
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
using Digest = std::array<uint8_t, SHA256_DIGEST_LENGTH>;
using Clock = std::chrono::steady_clock;
static_assert(std::endian::native == std::endian::little);
enum class BlobFormat : uint32_t {
  rans = kBlobMagic, direct = dgpp::mx_direct::kMagic, flat = dgpp::mx_direct::kFlatMagic
};
const char* format_name(BlobFormat format) {
  if (format == BlobFormat::flat) return "flat";
  return format == BlobFormat::direct ? "direct" : "rans";
}

void check(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}
[[noreturn]] void io_error(const std::string& what) {
  throw std::system_error(errno, std::generic_category(), what);
}
uint64_t aligned(uint64_t n, uint64_t a = kPage) {
  return (n + a - 1) & ~(a - 1);
}
template <class T>
View bytes(const T& t) {
  return {reinterpret_cast<const uint8_t*>(&t), sizeof(t)};
}
template <class T>
View sequence(const std::vector<T>& v) {
  return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(T)};
}
bool zero(View v) {
  return std::all_of(v.begin(), v.end(), [](uint8_t x) { return !x; });
}
struct File {
  int fd = -1;
  explicit File(int f) : fd(f) {}
  ~File() {
    if (fd >= 0) ::close(fd);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
};
void read_at(int fd, std::span<uint8_t> out, uint64_t offset) {
  while (!out.empty()) {
    auto n = ::pread(fd, out.data(), out.size(), static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) io_error("pread");
    check(n != 0, "unexpected EOF");
    out = out.subspan(n);
    offset += n;
  }
}
void write_at(int fd, View data, uint64_t offset) {
  while (!data.empty()) {
    auto n = ::pwrite(fd, data.data(), data.size(), static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) io_error("pwrite");
    check(n != 0, "short pwrite");
    data = data.subspan(n);
    offset += n;
  }
}
uint64_t file_size(int fd) {
  struct stat s{};
  if (::fstat(fd, &s) != 0) io_error("fstat");
  check(S_ISREG(s.st_mode) && s.st_size >= 0, "expected a regular file");
  return s.st_size;
}
int open_input(const fs::path& p) {
  int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) io_error("open " + p.string());
  return fd;
}
// An interrupted full-rank build on a local Linux filesystem releases the
// anonymous inode automatically. The named fallback also excludes collisions.
class Output {
 public:
  explicit Output(fs::path path)
      : path_(std::move(path)), directory_(path_.parent_path()), file_(-1) {
    if (directory_.empty()) directory_ = ".";
    struct stat st{};
    if (::lstat(path_.c_str(), &st) == 0)
      throw std::runtime_error("output already exists: " + path_.string());
    if (errno != ENOENT) io_error("stat " + path_.string());
#ifdef O_TMPFILE
    file_.fd = ::open(directory_.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
#endif
    if (file_.fd < 0) {
      std::string name = path_.string() + ".partial.XXXXXX";
      file_.fd = ::mkostemp(name.data(), O_CLOEXEC);
      if (file_.fd < 0) io_error("create output in " + directory_.string());
      temporary_ = std::move(name);
    }
  }
  ~Output() {
    if (!temporary_.empty()) ::unlink(temporary_.c_str());
  }
  int fd() const { return file_.fd; }
  void publish() {
    if (::fdatasync(fd())) io_error("sync " + path_.string());
    auto src = temporary_.empty() ? "/proc/self/fd/" + std::to_string(fd()) : temporary_;
    if (::linkat(AT_FDCWD, src.c_str(), AT_FDCWD, path_.c_str(),
                 temporary_.empty() ? AT_SYMLINK_FOLLOW : 0))
      io_error("publish " + path_.string());
    if (!temporary_.empty()) {
      if (::unlink(temporary_.c_str())) io_error("unlink completed temporary");
      temporary_.clear();
    }
    File dir(::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (dir.fd < 0 || ::fsync(dir.fd)) io_error("sync output directory");
  }

 private:
  fs::path path_, directory_;
  File file_;
  std::string temporary_;
};

template <class T>
T field(View h, size_t at) {
  T v;
  std::memcpy(&v, h.data() + at, sizeof(v));
  return v;
}
struct Source {
  File file;
  uint64_t size, index_hash;
  expert::StoreIdentity id;
  std::unique_ptr<expert::ExpertStore> store;
  explicit Source(const fs::path& p) : file(open_input(p)), size(file_size(file.fd)) {
    std::array<uint8_t, kPage> h;
    read_at(file.fd, h, 0);
    check(std::memcmp(h.data(), "DGPPXPRT", 8) == 0 && field<uint32_t>(h, 8) == 2 &&
              field<uint32_t>(h, 12) == 0 && field<uint64_t>(h, 104) == fnv1a(View(h).first(104)),
          "expected a native MX V2 expert image");
    id.native_mx = true;
    id.rank = field<uint32_t>(h, 16);
    id.world = field<uint32_t>(h, 20);
    id.hidden = field<uint64_t>(h, 24);
    id.intermediate = field<uint64_t>(h, 32);
    id.chunk_intermediate = field<uint64_t>(h, 40);
    auto count = field<uint64_t>(h, 48);
    std::copy_n(h.data() + 64, 32, id.checkpoint_sha256.begin());
    index_hash = field<uint64_t>(h, 96);
    auto layout = expert::native_mx_record(id);
    check(count && count <= UINT32_MAX && field<uint64_t>(h, 56) == size && size >= kPage &&
              count <= (size - kPage) / (64 + layout.record_bytes),
          "invalid native population/extent");
    // Open the very same inode through the serving V2 validator, including
    // its complete metadata checks and per-read native FNV checksum.
    store = std::make_unique<expert::ExpertStore>("/proc/self/fd/" + std::to_string(file.fd), id,
                                                  count, expert::IoMode::kBuffered);
  }
  uint32_t h() const { return id.hidden; }
  uint32_t i() const { return id.chunk_intermediate; }
  uint64_t record_bytes() const { return store->records().front().layout.record_bytes; }
  uint64_t native_bytes() const { return store->records().front().layout.allocation_bytes; }
  ArchiveHeader header(size_t count, bool direct_tiles) const {
    ArchiveHeader a{};
    std::memcpy(a.magic, kArchiveMagic, 8);
    a.version = kVersion;
    a.header_bytes = kPage;
    a.entry_bytes = sizeof(ArchiveEntry);
    a.native_records = store->records().size();
    a.record_count = count;
    a.flags = kVerified | (count == a.native_records ? kComplete : 0u) |
              (direct_tiles ? kDirectTiles : 0u);
    a.rank = id.rank;
    a.world = id.world;
    a.hidden = h();
    a.intermediate = i();
    a.native_file_bytes = size;
    a.native_index_hash = index_hash;
    a.native_record_bytes = record_bytes();
    std::copy_n(id.checkpoint_sha256.begin(), 32, a.checkpoint_sha256);
    return a;
  }
};
struct Selection {
  uint32_t first, last;
};
uint32_t number(std::string_view v) {
  uint32_t n = 0;
  auto [end, err] = std::from_chars(v.data(), v.data() + v.size(), n);
  check(!v.empty() && err == std::errc{} && end == v.data() + v.size(),
        "invalid number: " + std::string(v));
  return n;
}
std::vector<Selection> ranges(std::string_view v) {
  std::vector<Selection> result;
  while (true) {
    auto comma = v.find(',');
    auto interval = v.substr(0, comma);
    auto dash = interval.find('-');
    auto first = number(interval.substr(0, dash));
    auto last = dash == v.npos ? first : number(interval.substr(dash + 1));
    check(last >= first, "reversed record range");
    result.push_back({first, last});
    if (comma == v.npos) break;
    v.remove_prefix(comma + 1);
  }
  std::sort(result.begin(), result.end(), [](auto a, auto b) { return a.first < b.first; });
  for (size_t j = 1; j < result.size(); ++j)
    check(result[j - 1].last < result[j].first, "overlapping record ranges");
  return result;
}
struct Options {
  bool pack;
  BlobFormat format = BlobFormat::rans;
  fs::path source, archive, report;
  std::string expected_native_sha;
  size_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
  std::vector<Selection> selection;
};
Options options(int argc, char** argv) {
  constexpr const char* usage =
      "usage: mx_packet_pack {pack|verify} NATIVE_V2 ARCHIVE [--threads N] [--records 0,3-7,...] "
      "[--format rans|direct|flat] [--report FILE.tsv] [--expect-native-sha256 SHA256]; "
      "verify requires --format";
  check(argc >= 4, usage);
  auto mode = std::string_view(argv[1]);
  check(mode == "pack" || mode == "verify", usage);
  Options o{};
  o.pack = mode == "pack";
  o.source = argv[2];
  o.archive = argv[3];
  bool specified_format = false;
  for (int k = 4; k < argc; k += 2) {
    check(k + 1 < argc, usage);
    auto flag = std::string_view(argv[k]);
    if (flag == "--threads") {
      o.threads = number(argv[k + 1]);
      check(o.threads >= 1 && o.threads <= 256, "threads must be 1..256");
    } else if (flag == "--format") {
      const auto format = std::string_view(argv[k + 1]);
      check(!specified_format, "duplicate --format");
      specified_format = true;
      if (format == "flat") o.format = BlobFormat::flat;
      else if (format == "direct") o.format = BlobFormat::direct;
      else check(format == "rans", "expected --format rans, direct or flat");
    } else if (flag == "--records")
      o.selection = ranges(argv[k + 1]);
    else if (flag == "--report")
      o.report = argv[k + 1];
    else if (flag == "--expect-native-sha256") {
      o.expected_native_sha = argv[k + 1];
      check(o.expected_native_sha.size() == 64 &&
                o.expected_native_sha.find_first_not_of("0123456789abcdef") == std::string::npos,
            "expected a lowercase SHA-256 hex digest");
    } else
      throw std::runtime_error(usage);
  }
  check(o.pack || specified_format, "verify requires explicit --format rans, direct or flat");
  if (!o.report.empty())
    check(fs::weakly_canonical(o.archive) != fs::weakly_canonical(o.report),
          "report and archive need distinct paths");
  return o;
}
Digest sha256(View data) {
  Digest d;
  check(SHA256(data.data(), data.size(), d.data()) != nullptr, "SHA256 failed");
  return d;
}
std::string hex(const Digest& digest) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out(64, '0');
  for (size_t i = 0; i < digest.size(); ++i) {
    out[2 * i] = digits[digest[i] >> 4];
    out[2 * i + 1] = digits[digest[i] & 15];
  }
  return out;
}
// Feed ordered body reads into the same digest as the actual file prefix.
// A full-rank run can check a NAS custody SHA without a second NAS pass.
class FileHash {
 public:
  FileHash(int fd, uint64_t prefix) : ctx_(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
    check(ctx_ && EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) == 1,
          "initialize file SHA-256");
    std::array<uint8_t, 65536> buffer;
    for (uint64_t off = 0; off < prefix;) {
      auto span = std::span(buffer).first(std::min<uint64_t>(buffer.size(), prefix - off));
      read_at(fd, span, off);
      append(span);
      off += span.size();
    }
  }
  void append(View data) {
    check(EVP_DigestUpdate(ctx_.get(), data.data(), data.size()) == 1, "update file SHA-256");
  }
  std::string finish() {
    Digest d;
    unsigned n = 0;
    check(EVP_DigestFinal_ex(ctx_.get(), d.data(), &n) == 1 && n == d.size(),
          "finish file SHA-256");
    return hex(d);
  }

 private:
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_;
};
uint64_t body_start(uint64_t count) {
  return aligned(kPage + count * sizeof(ArchiveEntry));
}
void account(ArchiveHeader& a, const ArchiveEntry& e) {
  a.file_bytes += e.extent_bytes;
  a.sum_blob_bytes += e.blob_bytes;
  a.max_blob_bytes = std::max<uint64_t>(a.max_blob_bytes, e.blob_bytes);
  a.max_extent_bytes = std::max(a.max_extent_bytes, e.extent_bytes);
}
ArchiveEntry entry_for(const Source& source, uint32_t ordinal) {
  const auto& r = source.store->records()[ordinal];
  ArchiveEntry e{};
  e.native_index = ordinal;
  e.layer = r.key.layer;
  e.expert = r.key.expert;
  e.chunk = r.key.chunk;
  e.draft = r.key.draft;
  e.native_checksum = r.checksum;
  return e;
}
// Validate the complete index even for a one-record verification. Derive the
// legal maximum record allocation from the source before using on-disk sizes.
ArchiveHeader read_index(int fd, const Source& source, BlobFormat format, std::vector<ArchiveEntry>& index) {
  std::array<uint8_t, kPage> page;
  read_at(fd, page, 0);
  auto disk = field<ArchiveHeader>(page, 0);
  check(disk.header_hash == fnv1a(View(page).first(offsetof(ArchiveHeader, header_hash))) &&
            zero(View(page).subspan(sizeof(disk))) && disk.record_count &&
            disk.record_count <= source.store->records().size() &&
            disk.file_bytes == file_size(fd) && body_start(disk.record_count) <= disk.file_bytes,
        "invalid archive header/size");
  index.resize(disk.record_count);
  read_at(fd, {reinterpret_cast<uint8_t*>(index.data()), index.size() * sizeof(ArchiveEntry)},
          kPage);
  const bool direct_tiles = (disk.flags & kDirectTiles) != 0;
  check(direct_tiles == (format != BlobFormat::rans), "archive flag differs from --format");
  auto a = source.header(index.size(), direct_tiles);
  a.file_bytes = body_start(index.size());
  a.index_hash = fnv1a(sequence(index));
  uint64_t index_end = kPage + index.size() * sizeof(ArchiveEntry);
  auto pad = std::span(page).first(a.file_bytes - index_end);
  read_at(fd, pad, index_end);
  check(zero(pad), "nonzero index padding");
  uint64_t tiles = uint64_t(source.h()) * source.i() / kTileCodes;
  uint64_t packets = (tiles + kPacketTiles - 1) / kPacketTiles;
  uint64_t max_blob = sizeof(BlobHeader) + 3 * (4096 + aligned((packets + 1) * 4, 16) + packets * 16) +
                      source.native_bytes();
  if (format == BlobFormat::flat) max_blob = dgpp::mx_direct::max_flat_blob_bytes(source.h(), source.i());
  if (format == BlobFormat::direct) max_blob = dgpp::mx_direct::max_blob_bytes(source.h(), source.i());
  for (size_t j = 0; j < index.size(); ++j) {
    auto& e = index[j];
    check(e.native_index < a.native_records && (!j || e.native_index > index[j - 1].native_index),
          "invalid native ordinal");
    auto expected = entry_for(source, e.native_index);
    check(e.layer == expected.layer && e.expert == expected.expert && e.chunk == expected.chunk &&
              e.draft == expected.draft && e.native_checksum == expected.native_checksum &&
              e.file_offset == a.file_bytes && !e.reserved && e.blob_bytes >= sizeof(BlobHeader) &&
              e.blob_bytes <= max_blob && e.blob_bytes % kAlign == 0 &&
              e.extent_bytes == aligned(e.blob_bytes) &&
              e.extent_bytes <= disk.file_bytes - a.file_bytes,
          "invalid archive entry for selected --format");
    if (format == BlobFormat::flat) {
      // Compact W2 saves one step, compact W13 saves two. These are the
      // only four legal byte lengths, including for unselected entries.
      const uint64_t step = uint64_t(source.h()) * source.i() / 128;
      const auto saving = max_blob - e.blob_bytes;
      check(saving <= 3 * step && saving % step == 0, "invalid --format flat record extent");
    }
    account(a, e);
  }
  a.header_hash = fnv1a(bytes(a).first(offsetof(ArchiveHeader, header_hash)));
  check(!std::memcmp(&a, &disk, sizeof(a)),
        "archive identity, index checksum or physical totals mismatch");
  return a;
}
std::vector<uint32_t> ordinals(const Options& o, size_t native_count,
                               const std::vector<ArchiveEntry>& index) {
  std::vector<uint32_t> result;
  if (!o.selection.empty()) {
    for (auto range : o.selection) {
      check(range.last < native_count, "record selection exceeds native image");
      for (uint64_t x = range.first; x <= range.last; ++x) result.push_back(x);
    }
  } else if (o.pack) {
    result.resize(native_count);
    std::iota(result.begin(), result.end(), 0u);
  } else
    for (auto& e : index) result.push_back(e.native_index);
  return result;
}
struct Scratch {
  Bytes native, decoded, blob;
};
struct Receipt {
  ArchiveEntry entry;
  Digest native_sha, blob_sha, decoded_sha;
  PacketCounts counts;
};
std::string receipt_columns(BlobFormat format) {
  const char* units = format == BlobFormat::flat ? "matrices\traw_weight_matrices\tnative_scale_matrices" :
                                                   "packets\traw_weight_packets\tliteral_scale_packets";
  return std::string("native_index\tlayer\texpert\tchunk\tdraft\tnative_record_bytes\tblob_bytes\textent_bytes\t") +
         units + "\tnative_sha256\tblob_sha256\tdecoded_sha256\n";
}
void report_row(const Receipt& r, uint64_t native_bytes, int fd, uint64_t& offset) {
  auto& e = r.entry;
  std::ostringstream s;
  s << e.native_index << '\t' << e.layer << '\t' << e.expert << '\t' << e.chunk << '\t' << e.draft
    << '\t' << native_bytes << '\t' << e.blob_bytes << '\t' << e.extent_bytes << '\t'
    << r.counts.packets << '\t' << r.counts.raw_weights << '\t' << r.counts.literal_scales << '\t'
    << hex(r.native_sha) << '\t' << hex(r.blob_sha) << '\t' << hex(r.decoded_sha) << '\n';
  auto line = s.str();
  write_at(fd, {reinterpret_cast<const uint8_t*>(line.data()), line.size()}, offset);
  offset += line.size();
}
void read_extent(int fd, const ArchiveEntry& e, Bytes& buffer) {
  buffer.resize(e.extent_bytes);
  read_at(fd, buffer, e.file_offset);
  check(zero(View(buffer).subspan(e.blob_bytes)), "nonzero record sector padding");
}
Receipt process(const Source& source, bool pack, BlobFormat format, int archive, ArchiveEntry e, Scratch& s) {
  s.native.resize(source.record_bytes());
  s.decoded.resize(source.record_bytes());
  source.store->read(e.native_index, s.native);
  if (pack) {
    if (format == BlobFormat::flat)
      dgpp::mx_direct::encode_flat(s.native, source.h(), source.i(), s.blob);
    else if (format == BlobFormat::direct)
      dgpp::mx_direct::encode(s.native, source.h(), source.i(), s.blob);
    else
      encode(s.native, source.h(), source.i(), s.blob);
    check(s.blob.size() <= UINT32_MAX, "encoded record exceeds archive size field");
    e.blob_bytes = s.blob.size();
    e.extent_bytes = aligned(e.blob_bytes);
    e.blob_checksum = fnv1a(s.blob);
    s.blob.resize(e.extent_bytes);
  } else {
    read_extent(archive, e, s.blob);
    check(fnv1a(View(s.blob).first(e.blob_bytes)) == e.blob_checksum,
          "disk blob checksum mismatch");
  }
  auto blob = View(s.blob).first(e.blob_bytes);
  check(field<uint32_t>(blob, 0) == static_cast<uint32_t>(format), "record magic differs from --format");
  auto counts = format == BlobFormat::rans ? decode(blob, source.h(), source.i(), s.decoded) :
                          dgpp::mx_direct::decode(blob, source.h(), source.i(), s.decoded);
  check(s.native == s.decoded, "restored native V2 bytes differ");
  Receipt r{e, sha256(s.native), sha256(blob), sha256(s.decoded), counts};
  check(r.native_sha == r.decoded_sha, "restored native V2 SHA-256 differs");
  return r;
}

void run(const Options& o) {
  auto start = Clock::now();
  Source source(o.source);
  std::vector<ArchiveEntry> index;
  std::unique_ptr<Output> output, report;
  File input(o.pack ? -1 : open_input(o.archive));
  ArchiveHeader archive{};
  if (!o.pack) archive = read_index(input.fd, source, o.format, index);
  auto selected = ordinals(o, source.store->records().size(), index);
  std::optional<FileHash> native_hash, archive_hash;
  if (selected.size() == source.store->records().size())
    native_hash.emplace(source.file.fd, source.store->records().front().file_offset);
  check(o.expected_native_sha.empty() || native_hash.has_value(),
        "checking a source file SHA requires every native record");
  if (!o.pack && selected.size() == index.size())
    archive_hash.emplace(input.fd, body_start(index.size()));
  std::vector<size_t> positions;
  positions.reserve(selected.size());
  if (o.pack) {
    output = std::make_unique<Output>(o.archive);
    archive = source.header(selected.size(), o.format != BlobFormat::rans);
    archive.file_bytes = body_start(selected.size());
    for (auto ordinal : selected) {
      positions.push_back(index.size());
      index.push_back(entry_for(source, ordinal));
    }
  } else
    for (auto ordinal : selected) {
      auto it = std::lower_bound(index.begin(), index.end(), ordinal,
                                 [](const auto& e, auto key) { return e.native_index < key; });
      check(it != index.end() && it->native_index == ordinal,
            "requested native ordinal absent from packet archive");
      positions.push_back(it - index.begin());
    }
  const auto columns = receipt_columns(o.format);
  uint64_t report_offset = columns.size();
  if (!o.report.empty()) {
    report = std::make_unique<Output>(o.report);
    write_at(report->fd(),
             {reinterpret_cast<const uint8_t*>(columns.data()), columns.size()}, 0);
  }
  auto threads = std::min(o.threads, selected.size());
  std::vector<Digest> native_digests(selected.size()), blob_digests(selected.size());
  PacketCounts total{};
  std::atomic<size_t> next{0};
  size_t completed = 0;
  std::mutex mutex;
  std::condition_variable wake;
  std::exception_ptr failure;
  auto last_progress = start;
  auto worker = [&] {
    Scratch s;
    size_t job = selected.size();
    try {
      while ((job = next.fetch_add(1)) < selected.size()) {
        size_t pos = positions[job];
        auto r = process(source, o.pack, o.format, input.fd, index[pos], s);
        // At most one native, decoded and compressed record per worker. Assign
        // native ordinals monotonically and write in order for sequential NAS
        // reads/local writes and byte-identical archives at any thread count.
        std::unique_lock lock(mutex);
        wake.wait(lock, [&] { return failure || completed == job; });
        if (failure) return;
        if (native_hash) native_hash->append(s.native);
        if (archive_hash) archive_hash->append(s.blob);
        if (o.pack) {
          r.entry.file_offset = archive.file_bytes;
          write_at(output->fd(), s.blob, r.entry.file_offset);
          index[pos] = r.entry;
          account(archive, r.entry);
        }
        if (report) report_row(r, source.record_bytes(), report->fd(), report_offset);
        native_digests[job] = r.native_sha;
        blob_digests[job] = r.blob_sha;
        total.packets += r.counts.packets;
        total.raw_weights += r.counts.raw_weights;
        total.literal_scales += r.counts.literal_scales;
        ++completed;
        auto now = Clock::now();
        if (now - last_progress >= std::chrono::seconds(10)) {
          double sec = std::chrono::duration<double>(now - start).count();
          std::fprintf(stderr, "%zu/%zu records, %.1f native MiB/s, %.0f s remaining\n", completed,
                       selected.size(), completed * source.record_bytes() / (1048576. * sec),
                       (selected.size() - completed) * sec / completed);
          last_progress = now;
        }
        lock.unlock();
        wake.notify_all();
      }
    } catch (const std::exception& ex) {
      std::lock_guard lock(mutex);
      if (!failure)
        failure = std::make_exception_ptr(std::runtime_error(
            "native ordinal " + std::to_string(selected.at(job)) + ": " + ex.what()));
      next.store(selected.size());
      wake.notify_all();
    }
  };
  std::vector<std::jthread> workers;
  try {
    for (size_t i = 0; i < threads; ++i) workers.emplace_back(worker);
  } catch (...) {
    {
      std::lock_guard lock(mutex);
      failure = std::current_exception();
      next.store(selected.size());
    }
    wake.notify_all();
  }
  workers.clear();
  if (failure) std::rethrow_exception(failure);
  const auto native_sha = native_hash ? native_hash->finish() : std::string{};
  check(o.expected_native_sha.empty() || o.expected_native_sha == native_sha,
        "complete native file SHA-256 mismatch");
  auto disk_sha = archive_hash ? archive_hash->finish() : std::string{};
  if (o.pack) {
    write_at(output->fd(), sequence(index), kPage);
    archive.index_hash = fnv1a(sequence(index));
    archive.header_hash = fnv1a(bytes(archive).first(offsetof(ArchiveHeader, header_hash)));
    write_at(output->fd(), bytes(archive), 0);
    // Read back the published metadata through the independent validation path.
    std::vector<ArchiveEntry> readback;
    const auto staged = read_index(output->fd(), source, o.format, readback);
    check(!std::memcmp(&staged, &archive, sizeof(archive)) &&
              !std::memcmp(readback.data(), index.data(), sequence(index).size()),
          "staged archive metadata readback differs");
    if (o.format == BlobFormat::flat) {
      // Verify the exact extent written to the new inode before publishing
      // it. Hash header, index, padding and bodies in physical file order.
      FileHash staged_hash(output->fd(), body_start(index.size()));
      Bytes extent;
      for (size_t j = 0; j < index.size(); ++j) {
        read_extent(output->fd(), index[j], extent);
        check(sha256(View(extent).first(index[j].blob_bytes)) == blob_digests[j],
              "staged flat record SHA-256 differs at ordinal " + std::to_string(index[j].native_index));
        staged_hash.append(extent);
      }
      disk_sha = staged_hash.finish();
    }
    output->publish();
  }
  if (report) report->publish();
  auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
  uint64_t count = selected.size(), payload = archive.sum_blob_bytes;
  // expert_cache_memory grants a 16-byte aligned slot of the largest blob.
  auto pool_stride = aligned(archive.max_blob_bytes, kAlign);
  struct stat physical{};
  if (::fstat(o.pack ? output->fd() : input.fd, &physical)) io_error("stat packet archive");
  std::cout << std::fixed << std::setprecision(3) << "{\"action\":\""
            << (o.pack ? "pack" : "verify") << "\",\"format\":\"" << format_name(o.format)
            << "\",\"rank\":" << archive.rank
            << ",\"threads\":" << threads << ",\"verified_records\":" << count
            << ",\"archive_records\":" << archive.record_count
            << ",\"native_records\":" << archive.native_records
            << ",\"complete\":" << ((archive.flags & kComplete) ? "true" : "false")
            << ",\"native_file_bytes\":" << source.size
            << ",\"native_alloc_bytes_per_record\":" << source.native_bytes()
            << ",\"native_page_bytes_per_record\":" << source.record_bytes()
            << ",\"verified_native_page_bytes\":" << count * source.record_bytes()
            << ",\"archive_bytes\":" << archive.file_bytes
            << ",\"archive_allocated_bytes\":" << uint64_t(physical.st_blocks) * 512
            << ",\"archive_header_index_bytes\":" << body_start(archive.record_count)
            << ",\"sum_blob_bytes\":" << payload
            << ",\"sum_extent_bytes\":" << archive.file_bytes - body_start(archive.record_count)
            << ",\"max_blob_bytes\":" << archive.max_blob_bytes
            << ",\"max_extent_bytes\":" << archive.max_extent_bytes
            << ",\"pool_stride_bytes\":" << pool_stride
            << ",\"pool_bytes_all_records\":" << pool_stride * archive.record_count
            << ",\"pool_slack_all_records\":" << pool_stride * archive.record_count - payload;
  if (o.format == BlobFormat::flat)
    std::cout << ",\"matrices_verified\":" << total.packets << ",\"raw_weight_matrices\":" << total.raw_weights
              << ",\"native_scale_matrices\":" << total.literal_scales
              << ",\"compact_scale_matrices\":" << total.packets - total.literal_scales;
  else
    std::cout << ",\"packets_verified\":" << total.packets << ",\"raw_weight_packets\":" << total.raw_weights
              << ",\"literal_scale_packets\":" << total.literal_scales;
  std::cout << ",\"native_file_sha256\":"
            << (native_sha.empty() ? "null" : "\"" + native_sha + "\"")
            << ",\"archive_file_sha256\":" << (disk_sha.empty() ? "null" : "\"" + disk_sha + "\"")
            << ",\"ordered_native_digests_sha256\":\"" << hex(sha256(sequence(native_digests)))
            << "\",\"ordered_blob_digests_sha256\":\"" << hex(sha256(sequence(blob_digests)))
            << "\",\"elapsed_s\":" << seconds
            << ",\"native_mib_per_s\":" << count * source.record_bytes() / (1048576. * seconds)
            << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(options(argc, argv));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mx_packet_pack: %s\n", e.what());
    return 1;
  }
}
