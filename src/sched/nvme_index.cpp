#include "sched/nvme_index.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <zstd.h>

#include "adapters/sha256.hpp"

namespace dgpp::sched {
namespace {
static_assert(std::endian::native == std::endian::little);
constexpr std::string_view magic = "DGPPNVM";
constexpr size_t frame_bytes = 1 << 20;
using Bytes = std::span<const uint8_t>;

template<class T>
void append(std::vector<uint8_t>& out, T value) {
  const auto* p = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), p, p + sizeof(T));
}

template<class T>
bool consume(Bytes& in, T& value) {
  if (in.size() < sizeof(T)) return false;
  std::memcpy(&value, in.data(), sizeof(T));
  in = in.subspan(sizeof(T));
  return true;
}

// Each section is a sequence of size-prefixed frames with a zero terminator.
// Encode on the file worker with bounded scratch, including during serving.
class Frames {
 public:
  explicit Frames(std::vector<uint8_t>& out) : out_(out), compressed_(ZSTD_compressBound(frame_bytes)) {
    pending_.reserve(frame_bytes);
  }
  void write(Bytes src) {
    while (!src.empty()) {
      const auto chunk = src.first(std::min(src.size(), frame_bytes - pending_.size()));
      pending_.insert(pending_.end(), chunk.begin(), chunk.end());
      src = src.subspan(chunk.size());
      if (pending_.size() == frame_bytes) flush();
    }
  }
  void finish_section() {
    if (!pending_.empty()) flush();
    append(out_, uint32_t{0});
  }
 private:
  void flush() {
    const size_t n = ZSTD_compress(compressed_.data(), compressed_.size(), pending_.data(), pending_.size(), 1);
    if (ZSTD_isError(n)) throw std::runtime_error(ZSTD_getErrorName(n));
    append(out_, static_cast<uint32_t>(n));
    out_.insert(out_.end(), compressed_.begin(), compressed_.begin() + n);
    pending_.clear();
  }
  std::vector<uint8_t>& out_;
  std::vector<uint8_t> pending_, compressed_;
};

bool read_section(Bytes& in, std::vector<uint8_t>* out) {
  // Count verified frame lengths before allocating. Decode directly into the
  // destination. The read-only preflight can skip expanding the ID dictionary.
  Bytes frames = in;
  size_t total = 0;
  for (;;) {
    uint32_t n;
    if (!consume(in, n)) return false;
    if (n == 0) break;
    if (n > in.size() || n > ZSTD_compressBound(frame_bytes)) return false;
    const auto len = ZSTD_getFrameContentSize(in.data(), n);
    if (!len || len > frame_bytes || len > SIZE_MAX - total) return false;
    total += len;
    in = in.subspan(n);
  }
  if (total == 0) return false;
  if (!out) return true;
  if (total > out->max_size()) return false;
  out->resize(total);
  size_t done = 0;
  while (done < total) {
    uint32_t n;
    if (!consume(frames, n)) return false;
    const size_t len = ZSTD_getFrameContentSize(frames.data(), n);
    if (ZSTD_decompress(out->data() + done, len, frames.data(), n) != len) return false;
    done += len;
    frames = frames.subspan(n);
  }
  return true;
}
}  // namespace

bool parse_nvme_index(const std::vector<uint8_t>& file, const std::string& binding,
                      std::vector<uint8_t>* shared, std::vector<uint64_t>* digests, std::vector<uint8_t>* tokens) {
  if (file.size() < 8 || std::memcmp(file.data(), magic.data(), magic.size())) return false;
  const bool packed = file[7] == '3';
  if (!packed && file[7] != '2') return false;
  Bytes in = Bytes(file).subspan(8);
  if (packed) {
    if (in.size() <= 64) return false;
    const size_t end = file.size() - 64;
    if (std::memcmp(file.data() + end, adapters::sha256(file.data(), end).data(), 64)) return false;
    in = in.first(in.size() - 64);
  }
  uint32_t key;
  if (!consume(in, key) || key != binding.size() || key > in.size() ||
      std::memcmp(in.data(), binding.data(), key)) return false;
  in = in.subspan(key);
  if (packed) {
    if (!read_section(in, shared)) return false;
  } else {
    uint64_t length;
    if (!consume(in, length) || length > in.size()) return false;
    shared->assign(in.begin(), in.begin() + length);
    in = in.subspan(length);
  }
  uint32_t count;
  if (!consume(in, count) || count > in.size() / sizeof(uint64_t)) return false;
  digests->resize(count);
  if (count) std::memcpy(digests->data(), in.data(), count * sizeof(uint64_t));
  in = in.subspan(count * sizeof(uint64_t));
  if (tokens) tokens->clear();
  return (!packed || read_section(in, tokens)) && in.empty();
}

std::vector<uint8_t> write_nvme_index(const std::string& binding, const std::vector<uint8_t>& shared,
                                      const std::vector<uint64_t>& digests, const PrefixTokenCheckpoint* tokens) {
  if (binding.size() > UINT32_MAX || digests.size() > UINT32_MAX || (tokens && tokens->entries() != digests.size()))
    throw std::invalid_argument("NVMe index: invalid binding or entry count");
  std::vector<uint8_t> out(magic.begin(), magic.end());
  out.push_back(tokens ? '3' : '2');
  append(out, static_cast<uint32_t>(binding.size()));
  out.insert(out.end(), binding.begin(), binding.end());
  if (!tokens) {
    append(out, static_cast<uint64_t>(shared.size()));
    out.insert(out.end(), shared.begin(), shared.end());
    append(out, static_cast<uint32_t>(digests.size()));
    for (uint64_t d : digests) append(out, d);
    return out;
  }

  Frames frames(out);
  frames.write(shared);
  frames.finish_section();
  append(out, static_cast<uint32_t>(digests.size()));
  for (uint64_t d : digests) append(out, d);
  tokens->write_to([&frames](Bytes data) { frames.write(data); });
  frames.finish_section();
  const std::string checksum = adapters::sha256(out.data(), out.size());
  out.insert(out.end(), checksum.begin(), checksum.end());
  return out;
}
}  // namespace dgpp::sched
