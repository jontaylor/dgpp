// The optional --adapter DIR RANK gate checks the published FP32 tensors
// against the TP2 device slices and executes the entry and projection math.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unistd.h>

#include "adapters/sha256.hpp"
#include "common/cuda_check.hpp"
#include "dsv41_fixture.hpp"
#include "models/dsv41/model.hpp"

namespace {
using namespace dgpp;
namespace fs = std::filesystem;
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
template <class T>
struct Buffer {
  T* data;
  explicit Buffer(size_t n) { DGPP_CUDA_OK(cudaMalloc(&data, n * sizeof(T))); }
  ~Buffer() { cudaFree(data); }
  void upload(const std::vector<T>& v) {
    DGPP_CUDA_OK(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read(size_t n) const {
    std::vector<T> v(n);
    DGPP_CUDA_OK(cudaMemcpy(v.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

struct AdapterFile {
  std::string header = "{";
  std::vector<float> values;
  void matrix(std::string name, int rows, int cols, float magnitude) {
    if (!values.empty()) header += ",";
    size_t start = values.size();
    for (int i = 0; i < rows * cols; ++i)
      values.push_back(magnitude * std::sin(float(1 + i % 197) * 0.17f));
    header += std::format("\"{}\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}",
                          name, rows, cols, start * 4, values.size() * 4);
  }
  std::string write(const fs::path& path) {
    fs::create_directories(path.parent_path());
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    uint64_t len = header.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<char*>(&len), 8)
        .write(header.data(), len)
        .write(reinterpret_cast<char*>(values.data()), values.size() * 4);
    f.close();
    return adapters::file_sha256(path.string());
  }
};

void synthetic(const fs::path& dir, bool export_only = false) {
  auto cfg = dsv41fx::tiny_config();
  cfg.num_hidden_layers = 40;
  cfg.compress_ratios.resize(cfg.max_layer(), 1);
  std::fill(cfg.compress_ratios.begin() + 4, cfg.compress_ratios.begin() + 40, 1);
  std::fill(cfg.compress_ratios.begin() + 40, cfg.compress_ratios.end(), 0);
  cfg.index_source_layer_ids = {2, 4, 24, 28, 32, 36};
  cfg.dspark_target_layer_ids = {23, 34, 39};
  auto ckpt = dir / "checkpoint";
  std::string json = dsv41fx::tiny_config_json();
  const auto replace = [&](std::string from, std::string to) {
    json.replace(json.find(from), from.size(), to);
  };
  replace("\"num_hidden_layers\": 8", "\"num_hidden_layers\": 40");
  std::string ratios;
  for (auto r : cfg.compress_ratios) ratios += (ratios.empty() ? "" : ", ") + std::to_string(r);
  replace("[0, 0, 2, 2, 1, 1, 1, 1, 0, 0]", "[" + ratios + "]");
  replace("[2, 4, 6]", "[2, 4, 24, 28, 32, 36]");
  replace("[5, 6, 7]", "[23, 34, 39]");
  dsv41fx::write_fixture(cfg, ckpt.string(), json.c_str());
  (void)dsv41fx::fixture_sidecar(cfg, ckpt.string());
  const int h = cfg.hidden_size, s = cfg.shared_expert_inter();
  auto root = dir / "adapter";
  AdapterFile entry;
  for (auto name : {"gs", "gm"}) entry.matrix(std::string("entry.p1.") + name, 4, h, 0.17f);
  entry.matrix("entry.p1.a", 2 * h, 128, 0.003f);
  entry.matrix("entry.p1.b", 128, h, 0.003f);
  auto eh = entry.write(root / "entry.safetensors");
  std::vector<std::string> hashes;
  for (int start : {24, 36}) {
    AdapterFile file;
    for (int l = start; l < (start == 24 ? 36 : 40); ++l) {
      auto factor = [&](std::string name, int in, int out) {
        auto prefix = std::format("blocks.{}.{}.", l, name);
        file.matrix(prefix + "lora_a", in, 16, 0.007f);
        file.matrix(prefix + "lora_b", 16, out, 0.007f);
      };
      factor("attn.linears.wkv", h, cfg.head_dim);
      factor("attn.linears.wq_a", h, cfg.q_lora_rank);
      factor("attn.linears.wq_b", cfg.q_lora_rank, cfg.num_attention_heads * cfg.head_dim);
      factor("attn.linears.wo_b", cfg.o_groups * cfg.o_lora_rank, h);
      for (int i = 0; i < cfg.o_groups; ++i)
        factor(std::format("attn.linears.wo_a.g{}", i), cfg.heads_per_group() * cfg.head_dim,
               cfg.o_lora_rank);
      factor("ffn.shared_experts.w1", h, s);
      factor("ffn.shared_experts.w3", h, s);
      factor("ffn.shared_experts.w2", s, h);
    }
    hashes.push_back(file.write(root / (start == 24 ? "core" : "coda") / "adapter.safetensors"));
  }
  std::ofstream(root / "loop.json") << std::format(
      R"({{"format":"sushi-dsv41-loop-v1","hidden":{},"hc_mult":4,"entry_rank":128,"lora_rank":16,"control":false,"lora_round":"trainer","lora_scale":2,"core":[24,36],"coda":[36,37,38,39],"passes":2,"entry_sha256":"{}","adapters":{{"core":{{"adapter_sha256":"{}"}},"coda":{{"adapter_sha256":"{}"}}}}}})",
      h, eh, hashes[0], hashes[1]);
  if (export_only) return;
  const std::vector<int64_t> ids = {7,  19, 32, 23, 1,  28, 34, 17, 83,
                                    16, 11, 26, 60, 66, 77, 81, 23, 31};
  Dsv41Model::Outputs baseline;
  {
    Dsv41Model stock(cfg, ckpt.string(), 128, 512, Dsv41Residency::Resident);
    baseline = stock.forward(ids, true);
  }
  cfg.loop_adapter = root.string();
  cfg.loop_identity = dsv41_loop_identity(root.string()).sha256;
  {
    const auto manifest_path = root / "loop.json";
    std::ifstream input(manifest_path);
    const std::string original{std::istreambuf_iterator<char>(input), {}};
    std::string single = original;
    single.replace(single.find("\"control\":false"), 15, "\"control\":true");
    std::ofstream(manifest_path) << single;
    auto one = cfg;
    const auto manifest = dsv41_loop_identity(root.string());
    one.loop_control = manifest.control;
    one.loop_identity = manifest.sha256;
    check(one.loop_control && one.loop_visits() == 0, "single pass in control manifest");
    Dsv41Model control(one, ckpt.string(), 128, 512, Dsv41Residency::Resident);
    const auto learned = control.forward(ids, true);
    check(learned.layer_states.size() == 40 && learned.route_ids.size() == 40, "40 control visits");
    for (int l = 0; l < 24; ++l)
      check(learned.layer_states[l] == baseline.layer_states[l], "control prelude");
    check(learned.layer_states[24] != baseline.layer_states[24] && learned.logits != baseline.logits,
          "control applies learned projections on its first pass");
    std::ofstream(manifest_path) << original;
  }
  cfg.loop_contrast = 0.3f;
  Dsv41Model model(cfg, ckpt.string(), 128, 512, Dsv41Residency::Resident, nullptr, 0, 1, 2, true,
                   8);
  auto looped = model.forward(ids, true);
  check(looped.layer_states.size() == 52 && looped.route_ids.size() == 52, "52 captured visits");
  for (int i = 0; i < 36; ++i)
    check(baseline.layer_states[i] == looped.layer_states[i],
          "stock first pass, layer " + std::to_string(i));
  check(looped.layer_states[24] != looped.layer_states[36] && baseline.logits != looped.logits,
        "learned pass affects hidden and logits");
  check(std::all_of(looped.logits.begin(), looped.logits.end(),
                    [](float x) { return std::isfinite(x); }),
        "finite logits");
  model.set_prefill_bounded(true);
  std::vector<int64_t> prompt(128);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = ids[i % ids.size()];
  model.session_prefill(0, prompt);
  Buffer<uint8_t> snapshot(model.session_snapshot_bytes());
  auto meta = model.session_snapshot(0, snapshot.data);
  model.session_attach(1, snapshot.data, meta);
  check(model.session_step(0, 11).logits == model.session_step(1, 11).logits,
        "restored recurrent rings and draft state");
  model.session_release_snapshot(meta);
  model.session_close(0);
  model.session_close(1);

  // Change the resident set on the repeated layer. Its two visits share
  // weight bindings but only the later visit supplies an adapted shared row.
  Dsv41ExpertPaging paging;
  paging.image_directory = (dir / "expert-images").string();
  paging.chunk_intermediate = 64;
  paging.cache.planner.budget_bytes = 18u << 20;
  paging.cache.planner.policy = expert::Policy::kWholeExpert;
  paging.cache.execution_slots = 2;
  paging.cache.reads.buffers = 4;
  paging.cache.reads.workers = 2;
  paging.cache.reads.max_pending = 8;
  const auto chunk = expert::partition(cfg.hidden_size, cfg.moe_intermediate_size, 1, 0, 64,
                                       expert::Format::kMxfp4)
                         .front();
  paging.cache.reads.staging_budget_bytes = paging.cache.reads.buffers * chunk.record_bytes;
  Dsv41Model paged(cfg, ckpt.string(), 128, 512, Dsv41Residency::Resident, nullptr, 0, 1, 2, true,
                   8, false, &paging);
  paged.set_prefill_bounded(true);
  for (const std::vector<int64_t>& prompt : std::vector<std::vector<int64_t>>{{7}, ids, {7}}) {
    check(model.session_prefill(0, prompt).logits == paged.session_prefill(0, prompt).logits,
          "paged recurrent prefill agrees with the resident walk");
    for (int token : {19, 32, 23}) {
      check(model.session_step(0, token).logits == paged.session_step(0, token).logits,
            "paged recurrent decode agrees after reuse of expert bindings");
    }
    paged.session_close(0);
    model.session_close(0);
  }
}

const float* tensor(const SafetensorsFile& f, const std::string& name) {
  return static_cast<const float*>(f.at(name).data);
}
void released(const std::string& dir, int rank) {
  Dsv41TextConfig c;
  c.kv_source_layer_ids = {2, 8, 14, 20};
  c.index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
  c.candidate_source_layer_id = 20;
  c.compress_ratios.assign(c.max_layer(), 1);
  c.loop_adapter = dir;
  c.loop_identity = dsv41_loop_identity(dir).sha256;
  c.loop_contrast = 0.3f;
  Dsv41Recurrent d(c, rank, 2, 2);
  auto file = SafetensorsFile::open(dir + "/core/adapter.safetensors");
  const auto& f = d.factors(24).qb;
  const auto* a = tensor(*file, "blocks.24.attn.linears.wq_b.lora_a");
  const auto* b = tensor(*file, "blocks.24.attn.linears.wq_b.lora_b");
  std::vector<uint16_t> x(f.input), y(f.output);
  for (int i = 0; i < f.input; ++i) x[i] = float_to_bf16_bits(std::sin(i * 0.103f));
  Buffer<uint16_t> dx(f.input), dy(f.output);
  dx.upload(x);
  dy.upload(y);
  loop_lora(f, dx.data, f.input, dy.data, f.output, 1, d.scale, d.work, nullptr);
  auto got = dy.read(f.output);
  std::array<double, 16> z{};
  for (int i = 0; i < f.input; ++i)
    for (int k = 0; k < 16; ++k) z[k] += bf16_bits_to_float(x[i]) * a[i * 16 + k];
  double err = 0, power = 0;
  for (int j = 0; j < f.output; ++j) {
    double v = 0;
    for (int k = 0; k < 16; ++k) v += z[k] * b[k * 2 * f.output + rank * f.output + j];
    v *= d.scale;
    err += std::pow(bf16_bits_to_float(got[j]) - v, 2);
    power += v * v;
  }
  check(power > 0 && std::sqrt(err / power) < 0.003, "released column-sharded LoRA versus FP64");
  auto e = SafetensorsFile::open(dir + "/entry.safetensors");
  const int h = c.hidden_size, hc = c.hc_mult;
  std::vector<uint16_t> anchor(hc * h), state(hc * h);
  for (int i = 0; i < hc * h; ++i) {
    anchor[i] = float_to_bf16_bits(std::cos((i % 457) * 0.013f));
    state[i] = float_to_bf16_bits(std::sin((i % 307) * 0.031f));
  }
  Buffer<uint16_t> da(hc * h), ds(hc * h);
  Buffer<float> dp(hc);
  da.upload(anchor);
  ds.upload(state);
  dp.upload({1, 2, 3, 4});
  d.save_anchor(da.data, dp.data, 1, nullptr);
  dp.upload({0, 0, 0, 0});
  d.enter(ds.data, dp.data, 1, nullptr);
  check(dp.read(hc) == std::vector<float>({1, 2, 3, 4}), "entry restores anchor coefficients");
  auto out = ds.read(hc * h);
  auto ga = tensor(*e, "entry.p1.gs"), gm = tensor(*e, "entry.p1.gm");
  auto ea = tensor(*e, "entry.p1.a"), eb = tensor(*e, "entry.p1.b");
  double error = 0, energy = 0;
  for (int t = 0; t < hc; ++t) {
    double na = 0, ns = 0;
    for (int i = 0; i < h; ++i) {
      na += std::pow(bf16_bits_to_float(anchor[t * h + i]), 2);
      ns += std::pow(bf16_bits_to_float(state[t * h + i]), 2);
    }
    na = std::sqrt(na / h + 1.e-6);
    ns = std::sqrt(ns / h + 1.e-6);
    std::array<double, 128> latent{};
    double match = 0;
    for (int i = 0; i < h; ++i) {
      double s = bf16_bits_to_float(state[t * h + i]) / ns,
             a0 = bf16_bits_to_float(anchor[t * h + i]) / na;
      match += s * s;
      for (int k = 0; k < 128; ++k) latent[k] += s * ea[i * 128 + k] + a0 * ea[(i + h) * 128 + k];
    }
    match = na / std::sqrt(match / h + 1.e-6);
    for (int i = 0; i < h; ++i) {
      double dv = 0;
      for (int k = 0; k < 128; ++k) dv += latent[k] * eb[k * h + i];
      int j = t * h + i;
      double av = bf16_bits_to_float(anchor[j]);
      double expected =
          av + std::tanh(ga[j]) * (bf16_bits_to_float(state[j]) / ns * match - av) + gm[j] * dv;
      error += std::pow(bf16_bits_to_float(out[j]) - expected, 2);
      energy += expected * expected;
    }
  }
  check(std::sqrt(error / energy) < 0.003, "released four-stream entry versus FP64");
  d.contrast(ds.data, 1, nullptr);
  const auto contrast = ds.read(hc * h);
  double contrast_error = 0, contrast_power = 0;
  for (int t = 0; t < hc; ++t) {
    double a2 = 0, b2 = 0;
    for (int i = t * h; i < (t + 1) * h; ++i) {
      double a = bf16_bits_to_float(out[i]),
             b = a + c.loop_contrast * (a - bf16_bits_to_float(state[i]));
      a2 += a * a;
      b2 += b * b;
    }
    double ratio = std::sqrt((a2 / h + 1.e-6) / (b2 / h + 1.e-6));
    for (int i = t * h; i < (t + 1) * h; ++i) {
      double a = bf16_bits_to_float(out[i]),
             wanted = (a + c.loop_contrast * (a - bf16_bits_to_float(state[i]))) * ratio;
      contrast_error += std::pow(bf16_bits_to_float(contrast[i]) - wanted, 2);
      contrast_power += wanted * wanted;
    }
  }
  check(std::sqrt(contrast_error / contrast_power) < 0.003, "released LoopCD versus FP64");
  std::cout << "TP2 rank " << rank << " projection relative L2 " << std::sqrt(err / power)
            << ", entry relative L2 " << std::sqrt(error / energy) << "\n";
}
}  // namespace
int main(int argc, char** argv) {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 2;
    if (argc == 4 && std::string_view(argv[1]) == "--adapter")
      released(argv[2], std::stoi(argv[3]));
    else if (argc == 3 && std::string_view(argv[1]) == "--write-fixture") {
      check(fs::create_directory(argv[2]), "fixture destination must be new");
      synthetic(argv[2], true);
    } else if (argc == 1) {
      char tmp[] = "/tmp/dgpp-recurrent-test-XXXXXX";
      check(mkdtemp(tmp) != nullptr, "test directory");
      try {
        synthetic(tmp);
      } catch (...) {
        fs::remove_all(tmp);
        throw;
      }
      fs::remove_all(tmp);
    } else
      return 1;
    std::cout << "PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
