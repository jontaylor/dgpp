#include "models/dsv41/recurrent.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "adapters/sha256.hpp"
#include "common/cuda_check.hpp"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/glm_spec.hpp"
#include "kernels/scale_gemm.hpp"
#include "loaders/safetensors.hpp"
#include "models/dsv41/loader.hpp"

namespace dgpp {
namespace {
std::string manifest(const std::string& dir) {
  std::ifstream in(std::filesystem::path(dir) / "loop.json");
  if (!in) throw std::runtime_error("cannot read recurrent adapter loop.json in " + dir);
  std::ostringstream bytes;
  bytes << in.rdbuf();
  return bytes.str();
}
void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("DSV4.1 recurrent adapter: " + what);
}
std::string digest(const minijson::Value& m, const std::string& name) {
  const auto& v =
      name == "entry" ? m.at("entry_sha256") : m.at("adapters").at(name).at("adapter_sha256");
  const std::string hex(v.as_string());
  require(hex.size() == 64 && hex.find_first_not_of("0123456789abcdef") == std::string::npos,
          "bad digest for " + name);
  return hex;
}
void validate_layout(const Dsv41TextConfig& cfg, int world) {
  require(!cfg.weights_exl3 && !cfg.experts_nvfp4 && cfg.num_hidden_layers == 40 &&
              cfg.hc_mult == 4 && cfg.hidden_size > 0 && world > 0 && cfg.o_groups % world == 0 &&
              cfg.shared_expert_inter() % world == 0 && cfg.decoder_first_layer() < 24 &&
              cfg.is_index_source(24) && cfg.is_index_source(36) &&
              cfg.candidate_source_layer_id < 24,
          "requires the native MXFP4 1017 model geometry");
  for (int l = 24; l < 40; ++l)
    require(!cfg.is_kv_source(l) && cfg.compress_ratio(l) == 1,
            "adapted layer must be a KV consumer");
}
}  // namespace
Dsv41LoopManifest dsv41_loop_identity(const std::string& dir) {
  const auto bytes = manifest(dir);
  const auto m = minijson::parse_document(bytes).root;
  const auto& core = m.at("core").items();
  require(m.at("format").as_string() == "sushi-dsv41-loop-v1" && core.size() == 2 &&
              core[0].as_int() == 24 && core[1].as_int() == 36 && m.at("hidden").as_int() > 0 &&
              m.at("hc_mult").as_int() == 4 && m.at("entry_rank").as_int() == 128 &&
              m.at("lora_rank").as_int() == 16 && m.at("passes").as_int() >= 2 &&
              m.at("control").is_bool() &&
              m.at("lora_round").as_string() == "trainer" &&
              std::isfinite(static_cast<float>(m.at("lora_scale").as_double(NAN))),
          "unsupported loop.json");
  for (const auto& part : {"entry", "core", "coda"}) (void)digest(m, part);
  const auto& coda = m.at("coda").items();
  require(coda.size() == 4, "expected four coda layers");
  for (int i = 0; i < 4; ++i) require(coda[i].as_int() == 36 + i, "coda layer order");
  return {adapters::sha256(bytes), m.at("control").as_bool()};
}

void* Dsv41Recurrent::allocate(size_t bytes) {
  void* p = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&p, bytes));
  std::unique_ptr<void, Free> owner(p);
  buffers_.push_back(std::move(owner));
  return p;
}

size_t Dsv41Recurrent::planned_bytes(const Dsv41TextConfig& c, int world, int rows) {
  validate_layout(c, world);
  const size_t h = c.hidden_size, q = c.q_lora_rank, kv = c.head_dim;
  const size_t heads = c.num_attention_heads / world, groups = c.o_groups / world;
  const size_t gi = c.heads_per_group() * kv, go = c.o_lora_rank,
               inter = c.shared_expert_inter() / world;
  const size_t attention = h + q + q + heads * kv + h + kv + groups * (gi + go) + groups * go + h;
  const size_t weights = 16 * 16 * (attention + 3 * (h + inter)) +
                         (c.loop_control ? 0 : 3 * h * 128 + 2 * c.hc_mult * h);
  const size_t scratch =
      rows * ((c.loop_control ? 0 : 2 * c.hc_mult * h * (1 + (c.loop_contrast != 0)) + 4 * c.hc_mult) + 6 * h + 4 * inter);
  return weights * 4 + scratch +
         (loop_partial_floats(h, std::max({h, gi, groups * go, inter, q})) + 96) * 4;
}

Dsv41Recurrent::Dsv41Recurrent(const Dsv41TextConfig& c, int rank, int world, int rows)
    : hidden_(c.hidden_size),
      streams_(c.hc_mult),
      inter_(c.shared_expert_inter() / world),
      omega_(c.loop_contrast),
      limit_(c.swiglu_limit) {
  validate_layout(c, world);
  require(rank >= 0 && rank < world, "TP rank out of range");
  const auto bytes = manifest(c.loop_adapter);
  require(adapters::sha256(bytes) == c.loop_identity, "manifest changed after admission");
  const auto meta = minijson::parse_document(bytes).root;
  require(meta.at("hidden").as_int() == c.hidden_size,
          "adapter hidden width differs from checkpoint");
  require(meta.at("control").as_bool() == c.loop_control && (!c.loop_control || omega_ == 0),
          "one-pass control requires the matching manifest and zero contrast");
  scale = meta.at("lora_scale").as_double();
  const int h = hidden_, g = c.o_groups / world, gi = c.heads_per_group() * c.head_dim,
            go = c.o_lora_rank;
  auto open = [&](const std::string& name) {
    const auto path = std::filesystem::path(c.loop_adapter) /
                      (name == "entry" ? "entry.safetensors" : name + "/adapter.safetensors");
    auto f = SafetensorsFile::open(path.string());
    require(adapters::sha256(f->map_base(), f->map_size()) == digest(meta, name),
            "weight hash mismatch for " + name);
    return f;
  };
  auto matrix = [&](const SafetensorsFile& file, const std::string& key, int nr, int nc, int r0,
                    int rn, int c0, int cn) {
    const auto& t = file.at(key);
    require(t.dtype == DType::F32 && t.shape == std::vector<int64_t>{nr, nc},
            "tensor layout for " + key);
    auto* dest = static_cast<float*>(allocate(size_t(rn) * cn * 4));
    const auto* src = static_cast<const float*>(t.data) + size_t(r0) * nc + c0;
    DGPP_CUDA_OK(cudaMemcpy2D(dest, cn * sizeof(float), src, nc * sizeof(float), cn * sizeof(float),
                              rn, cudaMemcpyHostToDevice));
    return dest;
  };
  auto e = open("entry");
  if (!c.loop_control) {
    entry_.gs = matrix(*e, "entry.p1.gs", streams_, h, 0, streams_, 0, h);
    entry_.gm = matrix(*e, "entry.p1.gm", streams_, h, 0, streams_, 0, h);
    entry_.a = matrix(*e, "entry.p1.a", 2 * h, 128, 0, 2 * h, 0, 128);
    entry_.b = matrix(*e, "entry.p1.b", 128, h, 0, 128, 0, h);
  }
  for (auto name : {"core", "coda"}) {
    auto f = open(name);
    const bool core = std::string_view(name) == "core";
    require(f->tensor_count() == size_t(core ? 12 : 4) * 2 * (7 + c.o_groups),
            "unexpected projection set in " + std::string(name));
    for (int l = core ? 24 : 36; l < (core ? 36 : 40); ++l) {
      auto& w = factors_[l - 24];
      auto factor = [&](std::string target, int in, int out, bool slice_in = false,
                        bool slice_out = false) {
        const std::string key = "blocks." + std::to_string(l) + "." + target;
        const int ki = slice_in ? in / world : in, no = slice_out ? out / world : out;
        return LoopFactor{
            matrix(*f, key + ".lora_a", in, 16, slice_in ? rank * ki : 0, ki, 0, 16),
            matrix(*f, key + ".lora_b", 16, out, 0, 16, slice_out ? rank * no : 0, no), ki, no};
      };
      w.qa = factor("attn.linears.wq_a", h, c.q_lora_rank);
      w.qb = factor("attn.linears.wq_b", c.q_lora_rank, c.num_attention_heads * c.head_dim, false,
                    true);
      w.kv = factor("attn.linears.wkv", h, c.head_dim);
      for (int j = 0; j < g; ++j)
        w.oa.push_back(factor("attn.linears.wo_a.g" + std::to_string(rank * g + j), gi, go));
      w.ob = factor("attn.linears.wo_b", c.o_groups * go, h, true);
      w.gate = factor("ffn.shared_experts.w1", h, c.shared_expert_inter(), false, true);
      w.up = factor("ffn.shared_experts.w3", h, c.shared_expert_inter(), false, true);
      w.down = factor("ffn.shared_experts.w2", c.shared_expert_inter(), h, true);
    }
  }
  auto bf = [&](size_t n) { return static_cast<uint16_t*>(allocate(n * 2)); };
  auto fp = [&](size_t n) { return static_cast<float*>(allocate(n * 4)); };
  const size_t n = rows;
  anchor_ = c.loop_control ? nullptr : bf(n * streams_ * h);
  previous_ = omega_ ? bf(n * streams_ * h) : nullptr;
  pre_ = c.loop_control ? nullptr : fp(n * streams_);
  work = {fp(loop_partial_floats(h, std::max({h, gi, g * go, inter_, c.q_lora_rank}))), fp(96)};
  gate_ = bf(n * inter_);
  up_ = bf(n * inter_);
  shared_out = bf(n * h);
  routed = fp(n * h);
}

void Dsv41Recurrent::save_anchor(const uint16_t* s, const float* pre, int rows,
                                 cudaStream_t stream) {
  glm_device_copy(anchor_, s, size_t(rows) * streams_ * hidden_ * 2, stream);
  glm_device_copy(pre_, pre, size_t(rows) * streams_ * 4, stream);
}
void Dsv41Recurrent::enter(uint16_t* s, float* pre, int rows, cudaStream_t stream) {
  if (previous_) glm_device_copy(previous_, s, size_t(rows) * streams_ * hidden_ * 2, stream);
  loop_enter(entry_, anchor_, s, rows, streams_, hidden_, work, stream);
  glm_device_copy(pre, pre_, size_t(rows) * streams_ * 4, stream);
}
void Dsv41Recurrent::contrast(uint16_t* s, int rows, cudaStream_t stream) {
  if (previous_) loop_contrast(s, previous_, rows * streams_, hidden_, omega_, stream);
}
void Dsv41Recurrent::shared(const Dsv41MoeResident& moe, const LoopLayerFactors& l,
                            const uint16_t* x, int rows, bool decode, void* ws, size_t bytes,
                            cudaStream_t stream) {
  auto project = [&](int idx, const LoopFactor& f, const uint16_t* in, uint16_t* out) {
    const auto& w = moe.shared[idx];
    launch_scale_gemm_grid_bf16(in, f.input, w.payload, w.scales, out, rows, f.output, f.input,
                                stream, f.output, 5, 5, true, ws, bytes, !decode);
    loop_lora(f, in, f.input, out, f.output, rows, scale, work, stream);
  };
  project(0, l.gate, x, gate_);
  project(1, l.up, x, up_);
  launch_moe_swiglu_clamp(gate_, up_, gate_, size_t(rows) * inter_, limit_, stream);
  project(2, l.down, gate_, shared_out);
}
}  // namespace dgpp
