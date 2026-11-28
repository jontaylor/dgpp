#include "loaders/direct_row_cache.hpp"
#include "common/test.hpp"
#include <filesystem>
#include <fstream>

namespace {
void require(bool v, const char* why) { if (!v) throw std::runtime_error(why); }
struct Fixture {
  std::string path = "/tmp/dgpp-direct-rows-XXXXXX";
  static constexpr size_t rows=5000, pb=128, sb=8, payload=1234, scales=payload+rows*pb+19;
  Fixture() {
    int fd=mkstemp(path.data()); require(fd>=0,"temporary file"); close(fd);
    std::vector<uint8_t> data(scales+rows*sb);
    for (size_t row=0;row<rows;++row) {
      for (size_t c=0;c<pb;++c)data[payload+row*pb+c]=(row*37+c*13)%251;
      for (size_t c=0;c<sb;++c)data[scales+row*sb+c]=(row*11+c*3)%251;
    }
    std::ofstream out(path,std::ios::binary); out.write(reinterpret_cast<char*>(data.data()),data.size());
  }
  ~Fixture(){std::filesystem::remove(path);}
  void check(const std::vector<int32_t>& ids,const std::vector<uint8_t>& out) {
    for(size_t i=0;i<ids.size();++i) {
      for(size_t c=0;c<pb;++c)require(out[i*(pb+sb)+c]==(ids[i]*37+c*13)%251,"payload bytes and row order");
      for(size_t c=0;c<sb;++c)require(out[i*(pb+sb)+pb+c]==(ids[i]*11+c*3)%251,"scale bytes and row order");
    }
  }
};
}
DGPP_TEST(direct_rows_memory_plan_includes_configured_slots) {
  const char* value = std::getenv("DGPP_ENGRAM_ROW_CACHE_LOG2");
  const int exponent = value ? std::stoi(value) : 18;
  require(exponent >= 18 && exponent <= 21, "fixture Engram cache exponent");
  const size_t slots = size_t{1} << exponent;
  const char* aio = std::getenv("DGPP_ENGRAM_PREFILL_AIO");
  const size_t extra = aio && std::string_view(aio) == "1"
      ? slots * sizeof(uint32_t) + slots / 4 + dgpp::DirectBlockAio::scratch_bytes() : 0;
  const size_t bytes = slots * 140 + slots / 4 + 16 * 2 * 4096 + extra;
  require(dgpp::DirectRowCache::reserved_bytes(136) == bytes, "model plan covers configured Engram row cache");
}

DGPP_TEST(direct_rows_preserve_cross_block_rows_cache_and_concurrent_gathers) {
  Fixture f;
  dgpp::DirectRowCache cache(f.path,f.payload,f.scales,f.rows,f.pb,f.sb);
  std::vector<int32_t> ids(512);
  for(size_t i=0;i<ids.size();++i)ids[i]=i%7 ? (i*37)%f.rows : 17;
  ids.back()=f.rows-1; // final short block at an unaligned EOF
  std::vector<uint8_t> out(ids.size()*(f.pb+f.sb));
  const int32_t select=0;
  cache.gather(ids.data(),1,&select,1,ids.size(),out.data()); f.check(ids,out);
  auto before=cache.stats(); require(before.misses>0 && before.hits>0,"duplicates hit cached compact rows");
  std::vector<uint8_t> second(out.size());
  std::jthread a([&]{cache.gather(ids.data(),1,&select,1,ids.size(),out.data());});
  std::jthread b([&]{cache.gather(ids.data(),1,&select,1,ids.size(),second.data());});
  a.join(); b.join(); f.check(ids,out); f.check(ids,second);
  require(cache.stats().reads==before.reads,"warm row cache performs no file reads");
  require(before.bytes<=before.reads*4096,"reads are bounded storage blocks rather than host pages");
  bool failed=false;int32_t invalid=f.rows;
  try{cache.gather(&invalid,1,&select,1,1,out.data());}catch(const std::out_of_range&){failed=true;}
  require(failed,"invalid rows are rejected");
}
DGPP_TEST(direct_rows_propagate_short_read_without_publishing_a_cache_hit) {
  Fixture f;
  dgpp::DirectRowCache cache(f.path,f.payload,f.scales,f.rows,f.pb,f.sb);
  std::filesystem::resize_file(f.path,0);
  std::array<int32_t,2> ids{42,43}; int32_t select=0;std::array<uint8_t,272> out{};
  for(int i=0;i<2;++i){bool failed=false;
    try{cache.gather(ids.data(),1,&select,1,ids.size(),out.data());}catch(const std::runtime_error&){failed=true;}
    require(failed,"truncated input throws on every attempted row read");
  }
  require(cache.stats().hits==0,"failed row never becomes a cache hit");
}

DGPP_TEST(direct_rows_small_gathers_preserve_order_and_reuse_under_concurrency) {
  Fixture f;
  dgpp::DirectRowCache cache(f.path,f.payload,f.scales,f.rows,f.pb,f.sb);
  std::vector<int32_t> ids(192);
  for (size_t i=0;i<ids.size();++i) ids[i]=i%5 ? (i*113)%f.rows : 17;
  std::vector<uint8_t> a(ids.size()*(f.pb+f.sb)), b(a.size());
  const int32_t select=0;
  std::jthread x([&]{cache.gather(ids.data(),1,&select,1,ids.size(),a.data());});
  std::jthread y([&]{cache.gather(ids.data(),1,&select,1,ids.size(),b.data());});
  x.join(); y.join(); f.check(ids,a); f.check(ids,b);
  const auto reads=cache.stats().reads;
  for (int i=0;i<10;++i) cache.gather(ids.data(),1,&select,1,ids.size(),a.data());
  f.check(ids,a); require(cache.stats().reads==reads,"repeated small gathers reuse cached rows");
}

DGPP_TEST(direct_rows_clock_protects_a_reused_row_from_a_collision) {
  Fixture f;
  const char* cache_exponent = std::getenv("DGPP_ENGRAM_ROW_CACHE_LOG2");
  const auto slots = size_t{1} << (cache_exponent ? std::stoi(cache_exponent) : 18);
  const uint32_t mask = slots / dgpp::DirectRowCache::kWays - 1;
  std::array<int32_t, 5> colliding{};
  size_t count = 0;
  for (uint32_t row = 0; row < (1u << 26) && count < colliding.size(); ++row) {
    uint32_t h = row;
    h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
    if ((h & mask) == 0) colliding[count++] = row;
  }
  require(count == colliding.size(), "fixture has one full set and a conflicting row");
  constexpr size_t pb = Fixture::pb, sb = Fixture::sb;
  const uint64_t rows = static_cast<uint64_t>(colliding.back()) + 1, scales = rows * pb;
  std::filesystem::resize_file(f.path, scales + rows * sb);
  {
    std::fstream file(f.path, std::ios::in | std::ios::out | std::ios::binary);
    for (size_t i = 0; i < count; ++i) {
      const std::string payload(pb, char(0x20 + i)), scale(sb, char(0x40 + i));
      file.seekp(uint64_t(colliding[i]) * pb);
      file.write(payload.data(), payload.size());
      file.seekp(scales + uint64_t(colliding[i]) * sb);
      file.write(scale.data(), scale.size());
    }
    require(bool(file), "write the five rows to a sparse image");
  }
  dgpp::DirectRowCache cache(f.path, 0, scales, rows, pb, sb);
  std::array<uint8_t, pb + sb> out;
  const int32_t select = 0;
  const auto fetch = [&](size_t i) {
    cache.gather(&colliding[i], 1, &select, 1, 1, out.data());
    require(std::all_of(out.begin(), out.begin() + pb, [i](uint8_t v) { return v == 0x20 + i; }) &&
            std::all_of(out.begin() + pb, out.end(), [i](uint8_t v) { return v == 0x40 + i; }),
            "colliding rows retain their payload and scales");
  };
  for (size_t row : {0, 1, 2, 3, 0, 4, 0}) fetch(row);
  const char* mode = std::getenv("DGPP_ENGRAM_ROW_CACHE_CLOCK");
  const bool clock = mode && std::string_view(mode) == "1";
  require(cache.stats().hits == (clock ? 2u : 1u), "reuse protects only the referenced way");

  // Exercise eviction after all four ways gain a reference bit inside one
  // gather. With AIO enabled, its shadow planner must choose the same victim.
  dgpp::DirectRowCache batched(f.path, 0, scales, rows, pb, sb);
  std::vector<int32_t> batch;
  for (auto row : colliding) batch.insert(batch.end(), 1000, row);
  std::reverse(batch.begin(), batch.end());  // scatter in a different order from the planner
  std::vector<uint8_t> gathered(batch.size() * (pb + sb));
  batched.gather(batch.data(), 1, &select, 1, batch.size(), gathered.data());
  for (size_t index = 0; index < batch.size(); ++index) {
    const size_t i = 4 - index / 1000;
    const auto begin = gathered.begin() + index * (pb + sb);
    require(std::all_of(begin, begin + pb, [i](uint8_t v) { return v == 0x20 + i; }) &&
            std::all_of(begin + pb, begin + pb + sb, [i](uint8_t v) { return v == 0x40 + i; }),
            "the planned replacement keeps sorted and scattered rows exact");
  }
  require(batched.stats().misses == 5, "only the first lookup of each row misses");
  batched.gather(&colliding[0], 1, &select, 1, 1, out.data());
  require(batched.stats().misses == 6, "clock wrap reclaims the first way");
  const char* aio = std::getenv("DGPP_ENGRAM_PREFILL_AIO");
  require(batched.aio_gathers() == unsigned(aio && std::string_view(aio) == "1"),
          "the large collision fixture also covers the AIO planner");
}

DGPP_TEST(direct_rows_persistent_prefill_matches_fresh_workers) {
  struct RestoreMode {
    std::string value;
    bool set = false;
    RestoreMode() {
      if (const char* old = std::getenv("DGPP_ENGRAM_PERSISTENT_PREFILL")) {
        value = old;
        set = true;
      }
    }
    ~RestoreMode() {
      if (set) setenv("DGPP_ENGRAM_PERSISTENT_PREFILL", value.c_str(), 1);
      else unsetenv("DGPP_ENGRAM_PERSISTENT_PREFILL");
    }
  } restore;
  Fixture f;
  require(setenv("DGPP_ENGRAM_PERSISTENT_PREFILL", "0", 1) == 0, "reference mode");
  dgpp::DirectRowCache reference(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  require(setenv("DGPP_ENGRAM_PERSISTENT_PREFILL", "1", 1) == 0, "candidate mode");
  dgpp::DirectRowCache candidate(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  const int32_t select = 0;
  for (const int count : {512, 16, 2048, 192, 257, 512}) {
    std::vector<int32_t> ids(count);
    for (int i = 0; i < count; ++i)
      ids[i] = (i * 151 + count * 17 + (i % 3 == 0 ? 4200 : 0)) % f.rows;
    std::vector<uint8_t> expected(ids.size() * (f.pb + f.sb)), actual(expected.size());
    reference.gather(ids.data(), 1, &select, 1, count, expected.data());
    candidate.gather(ids.data(), 1, &select, 1, count, actual.data());
    f.check(ids, actual);
    require(actual == expected, "byte-identical gathers across pool generations");
    const auto a = reference.stats(), b = candidate.stats();
    require(a.reads == b.reads && a.bytes == b.bytes && a.hits == b.hits && a.misses == b.misses,
            "persistent workers retain shard and block ownership");
  }
}

DGPP_TEST(direct_rows_prefill_aio_preserves_reads_tags_and_outputs) {
  struct RestoreMode {
    const char* key = "DGPP_ENGRAM_PREFILL_AIO";
    std::string value;
    bool set = false;
    RestoreMode() {
      if (const char* old = std::getenv(key)) { value = old; set = true; }
    }
    ~RestoreMode() {
      if (set) setenv(key, value.c_str(), 1);
      else unsetenv(key);
    }
  } restore;
  Fixture f;
  require(setenv(restore.key, "0", 1) == 0, "reference mode");
  dgpp::DirectRowCache reference(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  require(setenv(restore.key, "1", 1) == 0, "AIO mode");
  dgpp::DirectRowCache candidate(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  std::vector<uint8_t> scales(f.rows * f.sb);
  for (size_t row = 0; row < f.rows; ++row)
    for (size_t c = 0; c < f.sb; ++c) scales[row * f.sb + c] = (row * 11 + c * 3) % 251;
  const dgpp::DirectRowCache::ScaleRows resident[]{ {32, 2048}, {3500, 200} };
  reference.retain_scales(resident, scales.data());
  candidate.retain_scales(resident, scales.data());

  const int32_t select = 0;
  for (const int count : {32, 6000, 6000, 160, 6200}) {
    std::vector<int32_t> ids(count);
    for (int i = 0; i < count; ++i) ids[i] = (i * 151) % f.rows;
    ids.back() = f.rows - 1;  // validate valid bytes in a short final block
    std::vector<uint8_t> expected(ids.size() * (f.pb + f.sb)), actual(expected.size());
    reference.gather(ids.data(), 1, &select, 1, count, expected.data());
    candidate.gather(ids.data(), 1, &select, 1, count, actual.data());
    f.check(ids, actual);
    require(actual == expected, "AIO preserves scatter order and both planes");
    const auto a = reference.stats(), b = candidate.stats();
    require(a.reads == b.reads && a.bytes == b.bytes && a.hits == b.hits && a.misses == b.misses,
            "AIO preserves the row and block cache decisions");
  }
  require(candidate.aio_gathers() == 1, "AIO dispatches for the cold prefill only");
}

DGPP_TEST(direct_block_aio_retries_after_short_file_completion) {
  Fixture f;
  struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
  } source{open(f.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC)};
  require(source.fd >= 0, "open direct fixture");
  dgpp::DirectBlockAio queue;
  const uint64_t failed[]{0, 1u << 20, 4096};
  bool rejected = false;
  try { queue.read(source.fd, failed); }
  catch (const std::runtime_error&) { rejected = true; }
  require(rejected, "EOF completion rejects a partially successful batch");

  const uint64_t retry[]{4096, 0};
  queue.read(source.fd, retry);
  require(queue.block(0).size() == 4096 && queue.block(1).size() == 4096,
          "fresh context can serve after the failed batch retires");
  std::ifstream expected(f.path, std::ios::binary);
  std::array<uint8_t, 8192> bytes{};
  expected.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  require(expected.good() &&
              std::equal(queue.block(0).begin(), queue.block(0).end(), bytes.begin() + 4096) &&
              std::equal(queue.block(1).begin(), queue.block(1).end(), bytes.begin()),
          "completions are returned in input order");
}

DGPP_TEST(direct_rows_resident_scale_ranges_preserve_bytes_and_skip_reads) {
  Fixture f;
  dgpp::DirectRowCache reference(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  dgpp::DirectRowCache candidate(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  std::vector<uint8_t> scales(f.rows * f.sb);
  std::ifstream file(f.path, std::ios::binary);
  file.seekg(f.scales);
  file.read(reinterpret_cast<char*>(scales.data()), scales.size());
  require(bool(file), "read original scales");
  const std::array ranges{dgpp::DirectRowCache::ScaleRows{2, 999}, dgpp::DirectRowCache::ScaleRows{4000, 1000}};
  candidate.retain_scales(ranges, scales.data());
  const std::vector<int32_t> ids{1, 2, 999, 1000, 1001, 4000, 17, 4999};
  std::vector<uint8_t> expected(ids.size() * (f.pb + f.sb)), actual(expected.size());
  const int32_t select = 0;
  reference.gather(ids.data(), 1, &select, 1, ids.size(), expected.data());
  candidate.gather(ids.data(), 1, &select, 1, ids.size(), actual.data());
  f.check(ids, actual);
  require(actual == expected, "both resident and file-backed scales match");
  require(candidate.stats().reads < reference.stats().reads, "resident scales avoid file reads");
}

DGPP_TEST(direct_rows_three_bit_scales_are_lossless_and_reject_out_of_range_codes) {
  Fixture fixture;
  using Cache = dgpp::DirectRowCache;
  const std::array ranges{Cache::ScaleRows{11, 37}, Cache::ScaleRows{fixture.rows - 9, 9}};
  std::vector<uint8_t> scales(fixture.rows * fixture.sb);
  {
    std::fstream file(fixture.path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekg(fixture.scales);
    file.read(reinterpret_cast<char*>(scales.data()), scales.size());
    for (const auto& [first, count] : ranges)
      for (size_t row = first; row < first + count; ++row)
        for (size_t column = 0; column < fixture.sb; ++column)
          scales[row * fixture.sb + column] = 122 + (row + column) % 8;
    file.seekp(fixture.scales);
    file.write(reinterpret_cast<const char*>(scales.data()), scales.size());
    require(bool(file), "write three-bit scale fixture");
  }
  Cache reference(fixture.path, fixture.payload, fixture.scales, fixture.rows, fixture.pb, fixture.sb);
  Cache candidate(fixture.path, fixture.payload, fixture.scales, fixture.rows, fixture.pb, fixture.sb);
  reference.retain_scales(ranges, scales.data());
  candidate.retain_scales(ranges, scales.data(), true);
  constexpr size_t width = fixture.pb + fixture.sb;
  const std::vector<int32_t> ids{11, 47, 48, 4991, 4999, 22, 46, 12, 10, 4990, 4991};
  std::vector<uint8_t> expected(ids.size() * width), actual(expected.size());
  const int32_t select = 0;
  reference.gather(ids.data(), 1, &select, 1, ids.size(), expected.data());
  candidate.gather(ids.data(), 1, &select, 1, ids.size(), actual.data());
  require(actual == expected, "packed and byte-wide resident scales produce identical rows");
  require(reference.stats().reads == candidate.stats().reads, "packed lookup performs no extra reads");
  for (uint8_t invalid : {121, 130}) {
    scales[ranges.front().first * fixture.sb] = invalid;
    bool rejected = false;
    try {
      candidate.retain_scales(ranges, scales.data(), true);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "nonrepresentable scale is rejected before packing");
  }
}

DGPP_TEST(direct_rows_packed_blocks_preserve_rows_and_validate_the_source) {
  Fixture f;
  using Cache = dgpp::DirectRowCache;
  constexpr size_t block = Cache::kBlock, width = f.pb + f.sb, per_block = block / width;
  const std::array ranges{Cache::ScaleRows{3, 37}, Cache::ScaleRows{700, 63}, Cache::ScaleRows{4996, 4}};
  const auto packed_path = f.path + ".engram";
  struct Cleanup {
    std::string path;
    ~Cleanup() { std::filesystem::remove(path); }
  } cleanup{packed_path};
  struct stat source {};
  require(::stat(f.path.c_str(), &source) == 0, "source file identity");
  const auto ns = [](const timespec& ts) { return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec; };
  const std::array<uint64_t, 11> metadata{source.st_dev, source.st_ino, uint64_t(source.st_size),
      ns(source.st_mtim), ns(source.st_ctim), f.payload, f.scales, f.rows, f.pb, f.sb, ranges.size()};
  {
    std::ofstream out(packed_path, std::ios::binary);
    std::array<char, block> data{};
    std::memcpy(data.data(), "DGENPK01", 8);
    std::memcpy(data.data() + 8, metadata.data(), sizeof(metadata));
    for (size_t i = 0; i < ranges.size(); ++i) {
      const std::array<uint64_t, 2> range{ranges[i].first, ranges[i].count};
      std::memcpy(data.data() + 8 + sizeof(metadata) + i * sizeof(range), range.data(), sizeof(range));
    }
    out.write(data.data(), data.size());
    for (const auto& [first, count] : ranges) {
      for (size_t start = first; start < first + count; start += per_block) {
        data.fill(0);
        for (size_t i = 0; i < std::min(per_block, first + count - start); ++i) {
          const size_t id = start + i;
          for (size_t c = 0; c < f.pb; ++c) data[i * width + c] = (id * 37 + c * 13) % 251;
          for (size_t c = 0; c < f.sb; ++c) data[i * width + f.pb + c] = (id * 11 + c * 3) % 251;
        }
        out.write(data.data(), data.size());
      }
    }
    require(bool(out), "packed fixture written");
  }
  const Cache::PackedLayout layout{packed_path, ranges};
  Cache reference(f.path, f.payload, f.scales, f.rows, f.pb, f.sb);
  Cache packed(f.path, f.payload, f.scales, f.rows, f.pb, f.sb, &layout);
  const std::vector<int32_t> ids{4999, 3, 32, 33, 39, 700, 761, 762, 4996, 33};
  std::vector<uint8_t> expected(ids.size() * width), actual(expected.size());
  const int32_t select = 0;
  reference.gather(ids.data(), 1, &select, 1, ids.size(), expected.data());
  packed.gather(ids.data(), 1, &select, 1, ids.size(), actual.data());
  f.check(ids, actual);
  require(actual == expected, "packed Engram bytes match legacy gather");
  require(packed.stats().reads < reference.stats().reads && packed.stats().reads <= packed.stats().misses,
          "a cold packed row requires at most one read");
  bool rejected = false;
  const int32_t unowned = 40;
  try {
    packed.gather(&unowned, 1, &select, 1, 1, actual.data());
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  require(rejected, "packed image rejects rows from other ranks");
  std::filesystem::last_write_time(f.path, std::filesystem::last_write_time(f.path) + std::chrono::seconds(1));
  rejected = false;
  try {
    Cache wrong_source(f.path, f.payload, f.scales, f.rows, f.pb, f.sb, &layout);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  require(rejected, "packed image rejects changed source identity");
}

int main() { return dgpp::test::run_all(); }
