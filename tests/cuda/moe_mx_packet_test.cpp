#include "common/cuda_check.hpp"
#include "kernels/moe_fp4_pack.hpp"
#include "kernels/moe_mx_packet.hpp"
#include "loaders/expert_store.hpp"
#include "loaders/mx_packet_codec.hpp"
#include "loaders/mx_packet_format.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace dgpp;
namespace mx = dgpp::mx_packet;
using Bytes = std::vector<uint8_t>;
constexpr unsigned kGuard = 32;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

struct Buffer {
  uint8_t* data = nullptr;
  bool pinned;
  explicit Buffer(size_t bytes, bool mapped = false) : pinned(mapped) {
    if (mapped) DGPP_CUDA_OK(cudaHostAlloc(&data, bytes, cudaHostAllocMapped));
    else DGPP_CUDA_OK(cudaMalloc(&data, bytes));
  }
  ~Buffer() { if (pinned) cudaFreeHost(data); else cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

struct Stream {
  cudaStream_t stream;
  Stream() { DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(stream); }
};

struct Fixture { Bytes blob, native; };

// Use the same packer as expert_repack_mx to get the independent byte oracle.
// The three distributions force entropy coding, raw codes and literal scales.
Fixture synthetic(int h, int i, unsigned kind, cudaStream_t stream) {
  const size_t m = size_t(h) * i, stride = m / 2 + m / 32;
  const size_t size = moe_fp4_packed_bytes(h, i, 32, true);
  Bytes src(3 * stride);
  Buffer canonical(src.size()), packed(size);
  Fp4ExpertSource matrices{};
  uint32_t rng = 137 + kind;
  for (unsigned p = 0; p < 3; ++p) {
    const size_t base = p * stride;
    for (size_t j = 0; j < m / 32; ++j) {
      const unsigned scale = kind == 1 ? 8 : kind == 2 ? (j + p) % 16 : (j + p) % 4 + 6;
      src[base + m / 2 + j] = 0x70 | scale;
      for (unsigned b = 0; b < 16; ++b) {
        uint8_t byte = 0;
        for (unsigned nibble = 0; nibble < 2; ++nibble) {
          rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
          const unsigned symbol = kind == 1 ? (b + nibble * 3 + j + p) % 16 :
              (rng & 7) < 5 ? scale : (rng >> 8) & 15;
          byte |= symbol << (nibble * 4);
        }
        src[base + j * 16 + b] = byte;
      }
    }
    matrices.payload[p] = canonical.data + base;
    matrices.scales[p] = canonical.data + base + m / 2;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(canonical.data, src.data(), src.size(), cudaMemcpyHostToDevice, stream));
  launch_moe_fp4_pack(moe_fp4_packed_view(packed.data, h, i, 32, true), matrices, h, i, stream, 32);
  Fixture f;
  f.native.resize((size + mx::kPage - 1) & ~size_t(mx::kPage - 1));
  DGPP_CUDA_OK(cudaMemcpyAsync(f.native.data(), packed.data, size, cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  mx::encode(f.native, h, i, f.blob);
  Bytes decoded(f.native.size(), 0xa5);
  const auto counts = mx::decode(f.blob, h, i, decoded);
  require(decoded == f.native, "host encoder lost native packer bytes");
  require(kind == 0 ? counts.raw_weights == 0 :
          kind == 1 ? counts.raw_weights == counts.packets && counts.literal_scales == 0 :
                      counts.literal_scales == counts.packets, "fixture failed to exercise its packet mode");
  f.native.resize(size);
  return f;
}

// Exercise the runtime's two input addresses using different physical records.
// Guard bytes stay outside the native slot even when a disk record has padding.
struct DeviceRecord {
  Buffer source, mapped, original, output;
  const Fixture& fixture;
  uint8_t* mapped_device = nullptr;
  explicit DeviceRecord(const Fixture& f, cudaStream_t stream)
      : source(f.blob.size()), mapped(f.blob.size(), true), original(f.native.size()),
        output(f.native.size() + 2 * kGuard), fixture(f) {
    std::memcpy(mapped.data, f.blob.data(), f.blob.size());
    DGPP_CUDA_OK(cudaHostGetDevicePointer(&mapped_device, mapped.data, 0));
    DGPP_CUDA_OK(cudaMemcpyAsync(source.data, mapped.data, f.blob.size(), cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(original.data, f.native.data(), f.native.size(), cudaMemcpyHostToDevice, stream));
  }
  MxPacketDecode descriptor(bool use_mapped) const {
    return {use_mapped ? mapped_device : source.data, fixture.blob.size(), output.data + kGuard};
  }
  void poison(cudaStream_t stream) const {
    DGPP_CUDA_OK(cudaMemsetAsync(output.data, 0xa5, fixture.native.size() + 2*kGuard, stream));
  }
  void verify(cudaStream_t stream) const {
    Bytes result(fixture.native.size() + 2*kGuard);
    DGPP_CUDA_OK(cudaMemcpyAsync(result.data(), output.data, result.size(), cudaMemcpyDeviceToHost, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    for (size_t j = 0; j < result.size(); ++j) {
      const uint8_t expected = j < kGuard || j >= result.size() - kGuard ? 0xa5 : fixture.native[j - kGuard];
      if (result[j] != expected)
        throw std::runtime_error(std::format("native byte mismatch at guarded offset {}, got {} expected {}",
                                              j, result[j], expected));
    }
  }
};

uint32_t read_error(uint32_t* error, cudaStream_t stream) {
  uint32_t result;
  DGPP_CUDA_OK(cudaMemcpyAsync(&result, error, sizeof(result), cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  return result;
}

template<class F> double time_wave(F submit, int iterations, cudaStream_t stream) {
  cudaEvent_t start, stop;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&stop));
  for (int i = 0; i < 3; ++i) submit();
  DGPP_CUDA_OK(cudaEventRecord(start, stream));
  for (int i = 0; i < iterations; ++i) submit();
  DGPP_CUDA_OK(cudaEventRecord(stop, stream));
  DGPP_CUDA_OK(cudaEventSynchronize(stop));
  float ms;
  DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
  DGPP_CUDA_OK(cudaEventDestroy(stop));
  DGPP_CUDA_OK(cudaEventDestroy(start));
  return double(ms) / iterations;
}

void refill_timings(std::span<const MxPacketDecode> span, int h, int i, cudaStream_t stream, int iterations,
                    bool mapped) {
  for (unsigned trial = 0; trial < 4; ++trial) {
    std::array<double, 2> ms;
    const bool reverse = trial == 1 || trial == 2;
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned reg = reverse ? 1 - j : j;
      ms[reg] = time_wave([&] {
        if (reg) launch_moe_mx_packet_register_refill_bench(span, h, i, stream);
        else launch_moe_mx_packet_decode(span, h, i, stream);
      }, iterations, stream);
    }
    std::printf("source=%s mode=refill_ab records=%zu iterations=%d trial=%u first=%s "
                "shared_wave_ms=%.6f register_wave_ms=%.6f register_change_pct=%.2f\n",
                mapped ? "mapped" : "device", span.size(), iterations, trial,
                reverse ? "register" : "shared", ms[0], ms[1], 100*(ms[1]/ms[0]-1));
  }
}

void exercise(const std::vector<Fixture>& fixtures, int h, int i, cudaStream_t stream, int iterations,
              bool compare_refill) {
  std::vector<std::unique_ptr<DeviceRecord>> records;
  for (const auto& f : fixtures) records.push_back(std::make_unique<DeviceRecord>(f, stream));
  Buffer flag(sizeof(uint32_t));
  auto* error = reinterpret_cast<uint32_t*>(flag.data);
  DGPP_CUDA_OK(cudaMemsetAsync(error, 0, sizeof(*error), stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  for (bool mapped : {false, true}) {
    std::vector<MxPacketDecode> jobs;
    for (auto& r : records) jobs.push_back(r->descriptor(mapped));
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch_moe_mx_packet_decode(jobs, h, i, stream, error);
    cudaGraph_t graph;
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
      for (const auto& r : records) r->poison(stream);
      DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      require(!read_error(error, stream), "valid packet rejected during replay");
      for (const auto& r : records) r->verify(stream);
    }
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
    if (compare_refill) {
      for (const auto& r : records) r->poison(stream);
      launch_moe_mx_packet_register_refill_bench(jobs, h, i, stream, error);
      require(!read_error(error, stream), "register refill rejected a valid blob");
      for (const auto& r : records) r->verify(stream);
      if (iterations) {
        refill_timings(std::span(jobs).first(1), h, i, stream, iterations, mapped);
        if (jobs.size() > 1) refill_timings(jobs, h, i, stream, iterations, mapped);
      }
      continue;
    }
    if (!iterations) continue;
    for (size_t n : {size_t(1), jobs.size()}) {
      const auto span = std::span<const MxPacketDecode>(jobs).first(n);
      size_t blob_bytes = 0;
      for (const auto& job : span) blob_bytes += job.source_bytes;
      const size_t native_bytes = fixtures.front().native.size() * n;
      auto report = [&](const char* name, double ms) {
        std::printf("source=%s mode=%s records=%zu iterations=%d input_B=%zu native_B=%zu "
                    "wave_ms=%.5f us_per_expert=%.2f input_GBps=%.3f native_GBps=%.3f\n",
                    mapped ? "mapped" : "device", name, n, iterations, blob_bytes, native_bytes,
                    ms, 1000*ms/n, blob_bytes/(ms*1e6), native_bytes/(ms*1e6));
      };
      report("separate", time_wave([&] {
        for (const auto& job : span) launch_moe_mx_packet_decode(job, h, i, stream);
      }, iterations, stream));
      if (n > 1) report("grouped", time_wave([&] {
        launch_moe_mx_packet_decode(span, h, i, stream);
      }, iterations, stream));
      if (n == jobs.size()) break;
    }
  }
  if (iterations && !compare_refill) {
    const double ms = time_wave([&] {
      for (const auto& r : records)
        DGPP_CUDA_OK(cudaMemcpyAsync(r->output.data + kGuard, r->original.data, r->fixture.native.size(),
                                     cudaMemcpyDeviceToDevice, stream));
    }, iterations, stream);
    std::printf("source=device mode=native_copy records=%zu iterations=%d wave_ms=%.5f native_GBps=%.3f\n",
                records.size(), iterations, ms, records.size()*fixtures.front().native.size()/(ms*1e6));
  }
  auto broken = records.front()->descriptor(false);
  broken.source_bytes -= 16;
  launch_moe_mx_packet_decode(broken, h, i, stream, error);
  require(read_error(error, stream) == 1, "truncated blob accepted");

  // Corrupt just the packet directory, retaining the correct blob byte count.
  mx::BlobHeader header;
  std::memcpy(&header, fixtures.front().blob.data(), sizeof(header));
  const uint32_t beyond_end = UINT32_MAX - 15;
  DGPP_CUDA_OK(cudaMemcpyAsync(records.front()->source.data + header.projection[0].directory_offset, &beyond_end,
                               sizeof(beyond_end), cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaMemsetAsync(error, 0, sizeof(*error), stream));
  launch_moe_mx_packet_decode(records.front()->descriptor(false), h, i, stream, error);
  require(read_error(error, stream) == 1, "out-of-range packet directory accepted");

  // Keep the packet extent and padding valid, but remove a final renorm byte.
  const auto& blob = fixtures.front().blob;
  const auto& proj = header.projection[0];
  for (unsigned p = 0; p < proj.packets; ++p) {
    uint32_t offset;
    std::memcpy(&offset, blob.data() + proj.directory_offset + 4*p, sizeof(offset));
    mx::PacketHeader ph;
    std::memcpy(&ph, blob.data() + offset, sizeof(ph));
    if (ph.flags || ph.code_bytes <= 128 || ph.code_bytes % 16 == 1) continue;
    --ph.code_bytes;
    DGPP_CUDA_OK(cudaMemcpyAsync(records.front()->source.data, blob.data(), blob.size(), cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaMemcpyAsync(records.front()->source.data + offset, &ph, sizeof(ph), cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaMemsetAsync(error, 0, sizeof(*error), stream));
    launch_moe_mx_packet_decode(records.front()->descriptor(false), h, i, stream, error);
    require(read_error(error, stream) == 1, "invalid rANS stream closure accepted");
    break;
  }
}

void archive_test(const char* native_path, const char* archive_path, size_t limit, int iterations, bool compare_refill,
                  cudaStream_t stream) {
  mx::ArchiveHeader header;
  std::ifstream file(archive_path, std::ios::binary);
  require(bool(file.read(reinterpret_cast<char*>(&header), sizeof(header))) &&
          !std::memcmp(header.magic, mx::kArchiveMagic, sizeof(header.magic)), "cannot read packet archive header");
  expert::StoreIdentity id{};
  id.native_mx = true;
  id.rank = header.rank; id.world = header.world; id.hidden = header.hidden;
  id.chunk_intermediate = header.intermediate;
  id.intermediate = uint64_t(header.intermediate) * header.world;
  std::copy_n(header.checkpoint_sha256, 32, id.checkpoint_sha256.begin());
  expert::ExpertStore native(native_path, id, header.native_records, expert::IoMode::kBuffered);
  id.mx_packet = true;
  expert::ExpertStore archive(archive_path, id, header.native_records, expert::IoMode::kBuffered);
  const size_t n = std::min(limit, native.records().size());
  require(n > 0, "empty fixture");
  std::vector<Fixture> fixtures(n);
  for (size_t j = 0; j < n; ++j) {
    const auto& nrec = native.records().at(j);
    const auto& prec = archive.records().at(j);
    require(nrec.key == prec.key, "native/packet record identity mismatch");
    auto& f = fixtures[j];
    f.native.resize(nrec.layout.record_bytes); f.blob.resize(prec.layout.record_bytes);
    native.read(j, f.native); archive.read(j, f.blob);
    f.native.resize(nrec.layout.allocation_bytes); f.blob.resize(prec.layout.allocation_bytes);
    std::printf("ordinal=%zu layer=%u expert=%u native_B=%zu blob_B=%zu\n", j,
                nrec.key.layer, nrec.key.expert, f.native.size(), f.blob.size());
  }
  exercise(fixtures, header.hidden, header.intermediate, stream, iterations, compare_refill);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 2;
    cudaDeviceProp prop{};
    DGPP_CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) return 2;
    std::printf("device=%s sm=%d.%d SMs=%d L2_B=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize);
    Stream s;
    prepare_moe_mx_packet_decode();
    const bool compare_refill = argc > 1 && std::string(argv[1]) == "--refill-ab";
    if (argc == 1 || (argc == 2 && compare_refill)) {
      for (auto [h, i] : {std::pair{64, 64}, std::pair{320, 192}}) {
        std::vector<Fixture> f;
        for (unsigned kind = 0; kind < 3; ++kind) f.push_back(synthetic(h, i, kind, s.stream));
        exercise(f, h, i, s.stream, 0, compare_refill);
      }
    } else {
      require(argc >= 4 && argc <= 6 && (std::string(argv[1]) == "--archive" || compare_refill),
              "usage: moe_mx_packet_test [--archive|--refill-ab NATIVE_V2 MXPACKET [RECORDS [ITERATIONS]]]");
      const int records = argc >= 5 ? std::stoi(argv[4]) : 4;
      const int iterations = argc >= 6 ? std::stoi(argv[5]) : 20;
      require(records > 0 && iterations >= 0, "invalid record count or iterations");
      archive_test(argv[2], argv[3], records, iterations, compare_refill, s.stream);
    }
    std::puts("native V2 byte parity, guards, mapped/device graph replay and malformed inputs passed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
