// Convert an existing rank-local MXFP4 image with the same pack kernels used by serving.
#include "common/cuda_check.hpp"
#include "kernels/moe_fp4_pack.hpp"
#include "loaders/expert_store.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace {
using namespace dgpp;
using namespace dgpp::expert;

struct DeviceBytes {
  uint8_t* data = nullptr;
  explicit DeviceBytes(size_t n) { DGPP_CUDA_OK(cudaMalloc(&data, n)); }
  ~DeviceBytes() { cudaFree(data); }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
};

void repack(const std::string& path) {
  const auto destination = path + ".native-mx";
  if (std::filesystem::exists(destination)) throw std::runtime_error("destination already exists: " + destination);
  auto source = ExpertStore::open_repack_source(path);
  auto id = source.identity();
  const int hidden = id.hidden, intermediate = id.intermediate / id.world;
  const size_t chunks = partition(id.hidden, id.intermediate, id.world, id.rank, id.chunk_intermediate, id.format).size();
  id.chunk_intermediate = intermediate;
  id.native_mx = true;
  const auto disk = native_mx_record(id);
  const auto full = partition(id.hidden, id.intermediate, id.world, id.rank, intermediate, id.format).front();
  const auto& records = source.records();
  if (records.size() % chunks) throw std::runtime_error("incomplete source experts");
  std::vector<RecordKey> keys;
  for (size_t i = 0; i < records.size(); i += chunks) {
    auto key = records[i].key;
    for (size_t c = 0; c < chunks; ++c) {
      key.chunk = c;
      if (key != records[i+c].key) throw std::runtime_error("source chunks out of order");
    }
    keys.push_back(records[i].key);
  }
  if (moe_fp4_packed_bytes(hidden, intermediate, 32, true) != disk.allocation_bytes)
    throw std::logic_error("store and CUDA native MX sizes disagree");
  ExpertStoreBuilder output(destination, id, keys);
  std::vector<uint8_t> canonical(full.allocation_bytes), read;
  PackedChunk result{disk, std::vector<uint8_t>(disk.allocation_bytes)};
  DeviceBytes input(canonical.size()), packed(result.bytes.size());
  Fp4ExpertSource matrices{};
  const std::array<MatrixLayout,3> layout{full.gate, full.up, full.down};
  for (int m = 0; m < 3; ++m) {
    matrices.payload[m] = input.data + layout[m].payload_offset;
    matrices.scales[m] = input.data + layout[m].scales_offset;
  }
  const auto view = moe_fp4_packed_view(packed.data, hidden, intermediate, 32, true);
  for (size_t e = 0; e < keys.size(); ++e) {
    for (size_t c = 0; c < chunks; ++c) {
      const auto& r = records[e*chunks+c];
      read.resize(r.layout.record_bytes);
      source.read(e*chunks+c, read);
      scatter_chunk(r.layout, std::span(read).first(r.layout.allocation_bytes), hidden,
                    intermediate, id.format, canonical, full.intermediate_begin);
    }
    for (const auto& m : layout) {
      const auto scales = std::span(canonical).subspan(m.scales_offset, m.scales_bytes);
      if (std::any_of(scales.begin(), scales.end(), [](uint8_t b) { return (b & 0xf0) != 0x70; }))
        throw std::runtime_error("MX scales cannot be packed losslessly, expert " + std::to_string(e));
    }
    DGPP_CUDA_OK(cudaMemcpy(input.data, canonical.data(), canonical.size(), cudaMemcpyHostToDevice));
    launch_moe_fp4_pack(view, matrices, hidden, intermediate, nullptr, 32);
    DGPP_CUDA_OK(cudaMemcpy(result.bytes.data(), packed.data, result.bytes.size(), cudaMemcpyDeviceToHost));
    // Catch an incompatible kernel or tile permutation before publication.
    if (e == 0 || e+1 == keys.size()) {
      Fp4ExpertDestination restored{};
      for (int m = 0; m < 3; ++m) {
        restored.payload[m] = input.data + layout[m].payload_offset;
        restored.scales[m] = input.data + layout[m].scales_offset;
      }
      DGPP_CUDA_OK(cudaMemset(input.data, 0, canonical.size()));
      launch_moe_fp4_unpack(restored, view, hidden, intermediate, nullptr, 32);
      std::vector<uint8_t> decoded(canonical.size());
      DGPP_CUDA_OK(cudaMemcpy(decoded.data(), input.data, decoded.size(), cudaMemcpyDeviceToHost));
      if (decoded != canonical) throw std::runtime_error("native MX round trip changed expert weights");
    }
    output.write(e, result);
    if ((e+1)%1024 == 0) std::fprintf(stderr, "%zu/%zu experts\n", e+1, keys.size());
  }
  output.finish();
  std::fprintf(stderr, "published %zu experts to %s\n", keys.size(), destination.c_str());
}
}

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: expert_repack_mx RANK_IMAGE.experts");
    repack(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
