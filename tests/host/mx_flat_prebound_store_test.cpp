#include "loaders/expert_cache.hpp"
#include "loaders/expert_store.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace dgpp;
using namespace dgpp::expert;
using Bytes = std::vector<uint8_t>;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void reject(F fn) {
  try { fn(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid prebound record accepted");
}
struct Temp {
  std::filesystem::path path;
  Temp() {
    std::string pattern = (std::filesystem::temp_directory_path() / "dgpp-flat-bind-XXXXXX").string();
    check(mkdtemp(pattern.data()), "temporary directory");
    path = pattern;
  }
  ~Temp() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

void test(const char* packer) {
  setenv("DGPP_MX_PACKET_FLAT_PREBOUND", "1", 1);
  Temp temp;
  const auto v2 = temp.path / "native", archive = temp.path / "flat";
  StoreIdentity id;
  id.world = 2; id.hidden = 5120; id.intermediate = 2304; id.chunk_intermediate = 1152;
  id.native_mx = true; id.checkpoint_sha256[0] = 91;
  const auto layout = native_mx_record(id);
  ExpertStoreBuilder builder(v2, id, {{0,0,0,false},{0,1,0,false},{0,2,0,false},{0,3,0,false}});
  constexpr size_t m = 5120 * 1152;
  for (unsigned i = 0; i < 4; ++i) {
    Bytes data(layout.allocation_bytes, 0x88);
    if (!(i & 2)) data[m + m/32 - 1] = 0x0f;
    if (!(i & 1)) data[m + m/32 + m/2 + m/64 - 1] = 0x0f;
    builder.write(i, {layout, data});
  }
  builder.finish();
  const auto pack = [&](const auto& path, const char* format) {
    const auto pid = fork();
    check(pid >= 0, "fork");
    if (!pid) {
      execl(packer, packer, "pack", v2.c_str(), path.c_str(), "--format", format, nullptr);
      _exit(127);
    }
    int status;
    check(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status), "archive packer");
  };
  pack(archive, "flat");
  id.mx_packet = id.mx_direct_tiles = true;
  const auto tiled = temp.path / "tiled";
  pack(tiled, "direct");
  for (bool distribution : {false, true}) {
    const auto sizes = ExpertStore::plan_packet_sizes(archive, id, 4, distribution);
    check(sizes.records == 4 && sizes.sorted_blob_bytes.size() == (distribution ? 4u : 0u), "flat index plan");
    reject([&]{ (void)ExpertStore::plan_packet_sizes(tiled, id, 4, distribution); });
  }
  reject([&]{ ExpertStore wrong(tiled, id, 4, IoMode::kBuffered, false); });
  ExpertStore store(archive, id, 4, IoMode::kBuffered, false);
  std::array<Bytes,4> buffers;
  std::array<std::span<uint8_t>,4> destinations;
  for (size_t i = 0; i < 4; ++i) {
    buffers[i].resize(store.records()[i].layout.record_bytes);
    destinations[i] = buffers[i];
  }
  store.read_adjacent(0, destinations);
  constexpr uintptr_t base = 0x200000000ull;
  mx_direct::FlatBindingPair table{};
  for (size_t i = 0; i < 4; ++i) {
    store.read(i, buffers[i]);
    const auto bytes = store.records()[i].layout.allocation_bytes;
    mx_direct::Header header;
    std::memcpy(&header, buffers[i].data(), sizeof(header));
    check(bytes == header.blob_bytes && header.matrix[0].reserved == (i >> 1) &&
          header.matrix[1].reserved == (i & 1), "codec scale modes");
    PacketSource source{reinterpret_cast<const uint8_t*>(base), size_t(bytes)};
    const auto previous = table;
    check(source.write_flat_b12x_binding(table[0].data(), table[1].data(), false), "rebind changed exact length");
    if (i == 1) check(previous[0] == table[0] && previous[1] != table[1], "W2-only change");
    check(!source.write_flat_b12x_binding(table[0].data(), table[1].data(), false), "stable hit was dirty");
    for (unsigned d = 0; d < 2; ++d) {
      const auto& p = header.matrix[d];
      check(table[d][0] == base+p.directory && table[d][1] == ((base+p.scale_base)|p.reserved) &&
            table[d][2] == 0, "indexed and physical headers disagree");
    }
    PacketSource moved{reinterpret_cast<const uint8_t*>(base+0x2000000), size_t(bytes)};
    for (size_t d = 0; d < 2; ++d) {
      auto relocated = mx_direct::b12x_flat_binding(moved.data, moved.bytes)[d];
      check(relocated[0] == table[d][0]+0x2000000 && relocated[1] == table[d][1]+0x2000000, "relocated base");
    }
    mx_direct::FlatBindingPair ordinary;
    source.write_binding(ordinary[0].data(), ordinary[1].data(), PacketDirect::kB12x, true);
    check(ordinary[0] == std::array<uint64_t,3>{base, bytes, 1} && ordinary[0] == ordinary[1], "W4A8 blob ABI");
  }
  auto prior = table;
  for (auto invalid : {PacketSource{nullptr, 128}, PacketSource{reinterpret_cast<const uint8_t*>(base), 127},
                       PacketSource{reinterpret_cast<const uint8_t*>(UINTPTR_MAX-15), store.records()[0].layout.allocation_bytes}}) {
    reject([&]{invalid.write_flat_b12x_binding(table[0].data(),table[1].data(),true);});
    check(table == prior, "partial publication");
  }
  check(PacketSource{}.write_flat_b12x_binding(table[0].data(),table[1].data(),false) &&
        table == mx_direct::FlatBindingPair{}, "eviction did not clear both projections");
  // Corruption of the second record must fail unchecked scalar and gathered I/O.
  const auto offset = store.records()[1].file_offset;
  auto corrupt = [&](size_t field, uint32_t value) {
    std::fstream out(archive, std::ios::in | std::ios::out | std::ios::binary);
    check(bool(out.seekp(offset+field).write(reinterpret_cast<char*>(&value), sizeof(value))), "fixture patch");
  };
  corrupt(offsetof(mx_direct::Header, matrix) + sizeof(mx_direct::Matrix) + offsetof(mx_direct::Matrix, reserved), 2);
  reject([&]{store.read(1,buffers[1]);});
  reject([&]{store.read_adjacent(0,destinations);});
  corrupt(0, mx_direct::kMagic);
  reject([&]{store.read(1,buffers[1]);});
  check(store.stats().failures == 3, "incorrect physical read failure count");
  std::puts("FLAT_PREBOUND_STORE_PASS modes=4 scalar=1 adjacent=1 eviction=1 relocation=1 w2_only=1 w4a8=1");
}
}
int main(int argc, char** argv) try {
  check(argc == 2, "usage: mx_flat_prebound_store_test MX_PACKET_PACK");
  test(argv[1]);
  return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
