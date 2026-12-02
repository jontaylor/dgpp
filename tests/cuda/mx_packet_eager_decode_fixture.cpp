// Cold/hot TP2 image fixture for mx_packet_eager_decode_test.
// Each rank bank holds seven records: LE uint64 flat length, native V2 page,
// complete MXF1 bytes. The first six have compact scales and the last has raw
// scales. Native and MXF1 inputs are independently checked byte for byte.
#include "mx_packet_eager_decode_fixture.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "loaders/mx_direct_binding.hpp"
#include "loaders/mx_direct_codec.hpp"
#include "loaders/mx_packet_format.hpp"

namespace eager {
constexpr unsigned H = 5120, I = 1152, E = 384;
constexpr unsigned V = H * I / 64 * 99, Page = (V + 4095) & ~4095u;
using Bytes = std::vector<uint8_t>;
namespace fs = std::filesystem;
inline void need(bool ok, std::string_view message) {
  if (!ok) throw std::runtime_error(std::string(message));
}
inline dgpp::expert::StoreIdentity identity(unsigned rank, bool flat) {
  dgpp::expert::StoreIdentity i;
  i.rank = rank;
  i.world = 2;
  i.hidden = H;
  i.intermediate = 2 * I;
  i.chunk_intermediate = I;
  i.native_mx = true;
  i.mx_packet = i.mx_direct_tiles = flat;
  i.checkpoint_sha256[0] = 0x64 + rank;
  return i;
}
inline fs::path image(const fs::path& dir, bool flat) {
  return dir / (flat ? "rank.native-mx.mxpacket.direct" : "rank.native-mx");
}
}  // namespace eager
namespace eager {
using namespace dgpp;
namespace {
struct NativeEntry {
  uint32_t layer, expert, chunk, draft;
  uint64_t begin, inter, offset, extent, checksum, allocation;
};
static_assert(sizeof(NativeEntry) == 64);
template <class T>
auto as_bytes(const T& t) {
  return std::span(reinterpret_cast<const uint8_t*>(&t), sizeof(t));
}
uint64_t hash(std::span<const uint8_t> b) {
  uint64_t h = 14695981039346656037ull;
  for (auto v : b) h = (h ^ v) * 1099511628211ull;
  return h;
}
uint64_t aligned(uint64_t n) {
  return (n + 4095) & ~uint64_t(4095);
}
struct File {
  int fd;
  explicit File(const fs::path& p)
      : fd(open(p.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600)) {
    need(fd >= 0, "exclusive fixture create");
  }
  ~File() { close(fd); }
  void put(uint64_t offset, std::span<const uint8_t> b) {
    while (!b.empty()) {
      auto n = pwrite(fd, b.data(), b.size(), offset);
      if (n < 0 && errno == EINTR) continue;
      need(n > 0, "fixture write");
      offset += n;
      b = b.subspan(n);
    }
  }
  void finish(uint64_t extent) {
    need(ftruncate(fd, extent) == 0 && fdatasync(fd) == 0, "fixture flush");
  }
};
}  // namespace
void prepare(unsigned rank, const fs::path& bank, const fs::path& dir) {
  auto id = identity(rank, false);
  std::array<Bytes, 8> native, flat;
  std::array<uint64_t, 8> nh{}, fh{};
  std::ifstream in(bank, std::ios::binary);
  Bytes check(Page);
  for (unsigned j = 0; j < 8; ++j) {
    native[j].resize(Page);
    if (j < 7) {
      uint64_t n{};
      need(bool(in.read(reinterpret_cast<char*>(&n), 8)) &&
               n == mx_direct::b12x_flat_header(j != 6, j != 6).blob_bytes,
           "fixture flat extent");
      flat[j].resize(n);
      need(bool(in.read(reinterpret_cast<char*>(native[j].data()), Page)) &&
               bool(in.read(reinterpret_cast<char*>(flat[j].data()), n)),
           "short rank bank");
    } else {
      auto h = mx_direct::b12x_flat_header(true, true);
      flat[j].resize(h.blob_bytes);
      std::memcpy(flat[j].data(), &h, sizeof(h));
      mx_direct::decode(flat[j], H, I, native[j]);
    }
    mx_direct::validate_b12x_flat_record(flat[j]);
    mx_direct::decode(flat[j], H, I, check);
    need(check == native[j], "rank flat and native pages disagree");
    nh[j] = hash(native[j]);
    fh[j] = hash(flat[j]);
  }
  need(in.peek() == EOF, "trailing fixture bytes");
  std::array<NativeEntry, E> ni{};
  std::array<mx_packet::ArchiveEntry, E> fi{};
  uint64_t off = aligned(4096 + sizeof(fi)), native0 = off;
  File a(image(dir, false)), f(image(dir, true));
  mx_packet::ArchiveHeader h{};
  std::memcpy(h.magic, mx_packet::kArchiveMagic, 8);
  h.version = 1;
  h.header_bytes = 4096;
  h.entry_bytes = 64;
  h.flags = mx_packet::kComplete | mx_packet::kVerified | mx_packet::kDirectTiles;
  h.rank = rank;
  h.world = 2;
  h.hidden = H;
  h.intermediate = I;
  h.native_records = h.record_count = E;
  std::copy(id.checkpoint_sha256.begin(), id.checkpoint_sha256.end(), h.checkpoint_sha256);
  const auto begin = expert::native_mx_record(id).intermediate_begin;
  std::set<uint64_t> distinct;
  Bytes npage, blob;
  const size_t plane = H * I;
  auto rotate_groups = [](Bytes& data, size_t at, int groups, size_t width, int shift) {
    const size_t rowbytes = (H / 64) * width;
    for (int g = 0; g < groups; ++g) {
      auto start = data.begin() + at + g * rowbytes;
      std::rotate(start, start + size_t(shift) * width, start + rowbytes);
    }
  };
  for (unsigned e = 0; e < E; ++e) {
    const bool live = e < 82;
    const unsigned j = live ? (e == 0 || e >= 80 ? 6 : e % 6) : 7;
    auto const& model = native[j];
    auto const& encoded = flat[j];
    const uint32_t n = encoded.size();
    const uint64_t extent = aligned(n), pos = native0 + uint64_t(e) * Page;
    uint64_t native_hash = nh[j], flat_hash = fh[j];
    if (live) {
      npage = model;
      blob = encoded;
      const auto& m = mx_direct::b12x_flat_layout(n).matrix[1];
      // Permute whole down output-channel blocks together with their scales.
      // Every sign, magnitude and exponent remains an exact source label.
      const unsigned shift = (e + (e >= 80 ? 13 : 0)) % (H / 64);
      rotate_groups(npage, plane + plane / 32, I / 16, 512, shift);
      rotate_groups(npage, plane + plane / 32 + plane / 2, I / 32, 32, shift);
      rotate_groups(blob, m.directory, I / 16, 512, shift);
      rotate_groups(blob, m.scale_base, I / 32, m.reserved ? 16 : 32, shift);
      mx_direct::decode(blob, H, I, check);
      need(check == npage, "permuted native bytes or scales");
      native_hash = hash(npage);
      flat_hash = hash(blob);
      need(distinct.insert(native_hash).second, "duplicate live payload");
      a.put(pos, npage);
      f.put(off, blob);
    } else {
      // Zero-weight filler: write only the two nonzero native scale regions.
      a.put(pos + plane, std::span(model).subspan(plane, plane / 32));
      a.put(pos + plane + plane / 32 + plane / 2,
            std::span(model).subspan(plane + plane / 32 + plane / 2, plane / 64));
      f.put(off, std::span(encoded).first(sizeof(mx_direct::Header)));
    }
    ni[e] = {0, e, 0, 0, begin, I, pos, Page, native_hash, V};
    fi[e] = {e, 0, e, 0, 0, n, off, extent, native_hash, flat_hash, 0};
    h.max_blob_bytes = std::max<uint64_t>(h.max_blob_bytes, n);
    h.sum_blob_bytes += n;
    off += extent;
  }
  h.native_file_bytes = native0 + uint64_t(E) * Page;
  h.native_index_hash = hash(as_bytes(ni));
  h.file_bytes = off;
  h.index_hash = hash(as_bytes(fi));
  h.max_extent_bytes = aligned(h.max_blob_bytes);
  h.native_record_bytes = Page;
  h.header_hash = hash(as_bytes(h).first(offsetof(mx_packet::ArchiveHeader, header_hash)));
  Bytes head(4096);
  memcpy(head.data(), "DGPPXPRT", 8);
  auto put = [&](size_t offset, auto value) {
    memcpy(head.data() + offset, &value, sizeof(value));
  };
  put(8, uint32_t(2));
  put(16, uint32_t(rank));
  put(20, uint32_t(2));
  put(24, uint64_t(H));
  put(32, uint64_t(2 * I));
  put(40, uint64_t(I));
  put(48, uint64_t(E));
  put(56, h.native_file_bytes);
  memcpy(head.data() + 64, h.checkpoint_sha256, 32);
  put(96, h.native_index_hash);
  put(104, hash(std::span(head).first(104)));
  a.put(0, head);
  a.put(4096, as_bytes(ni));
  a.finish(h.native_file_bytes);
  f.put(0, as_bytes(h));
  f.put(4096, as_bytes(fi));
  f.finish(h.file_bytes);
  for (bool encoded : {false, true}) {
    expert::ExpertStore store(image(dir, encoded), identity(rank, encoded), E,
                              expert::IoMode::kBuffered, true);
    for (unsigned e = 0; e <= 82; ++e) {
      Bytes data(store.records()[e].layout.record_bytes);
      store.read(e, data);
      if (encoded) {
        mx_direct::decode(std::span(data).first(fi[e].blob_bytes), H, I, check);
        need(hash(check) == ni[e].checksum, "stored decoded page identity");
      } else
        need(hash(data) == ni[e].checksum, "stored native page identity");
    }
  }
  std::printf(
      "EAGER_FIXTURE rank=%u unique_records=%zu resident_set=80 new_misses=2 raw=3 compact=79 "
      "signed_codes_scales_exact=1\n",
      rank, distinct.size());
}
std::shared_ptr<expert::ExpertStore> open_store(unsigned rank, const fs::path& dir, bool encoded) {
  need(rank < 2, "fixture rank");
  return std::make_shared<expert::ExpertStore>(image(dir, encoded), identity(rank, encoded), E,
                                               expert::IoMode::kDirect, true);
}

expert::CacheConfig cache_config(const expert::ExpertStore& store) {
  using namespace expert;
  constexpr int Hot = 80, Slots = 12;
  const auto& id = store.identity();
  const bool stock = !id.mx_packet;
  CacheConfig cfg;
  cfg.packed_fp4 = cfg.reads.require_mx_nibbles = true;
  cfg.packet_direct = stock ? PacketDirect::kOff : PacketDirect::kB12x;
  cfg.packet_size_classes = !stock;
  cfg.execution_slots = Slots;
  cfg.reads.buffers = 15;
  cfg.reads.workers = 8;
  cfg.reads.max_pending = 256;
  cfg.planner.minimum_fraction = 0;
  cfg.planner.cooldown_routes = 0;
  cfg.planner.learn_load_cost = false;
  cfg.planner.decay_routes = 1e12;
  cfg.planner.budget_bytes = cfg.reads.staging_budget_bytes = UINT64_MAX;
  auto mem = expert_cache_memory(id, cfg, store.packet_sizes());
  const auto pool =
      stock ? (Hot + 2) * mem.cache_slot_bytes
            : plan_packet_pool(store.packet_sizes().sorted_blob_bytes, UINT64_MAX, Hot).bytes();
  cfg.planner.budget_bytes =
      mem.staging_bytes + mem.execution_slots * mem.execution_slot_bytes + pool;
  return cfg;
}

void prepare_cache(expert::ExpertCache& cache) {
  using namespace expert;
  constexpr int Hot = 80, Slots = 12;
  const bool stock = cache.memory().packet_direct == PacketDirect::kOff;
  cache.initialize();
  need(cache.memory().cache_slots == size_t(stock ? Hot + 2 : Hot) &&
           cache.memory().execution_slots == Slots,
       "fixture slot budget");
  for (int e = 0; e < (stock ? Hot + 2 : Hot); ++e) {
    const std::array<size_t, 1> one{size_t(e)};
    cache.observe(one);
    if (stock)
      cache.acquire(e).release();
    else
      cache.execute_ready(
          one, [](auto, auto leases) { need(leases.front().packet_source().data, "seed packet"); },
          nullptr, {}, false, false, ReadyGrouping::kAvailable, PacketDirect::kB12x);
  }
  // Keep the two small victims cold. The large misses must be admitted even
  // if the two outstanding reads complete in opposite orders on the ranks.
  for (int i = 0; i < 40; ++i)
    for (size_t e = 0; e < Hot + 2; ++e)
      if (e != 1 && e != 2) cache.observe(std::array{e});
  const auto count = size_t(stock ? Hot + 2 : Hot);
  for (size_t e = 0; e < E; ++e)
    need(cache.residency().chunks[e] == unsigned(e < count), "incorrect initial residency");
}
}  // namespace eager
