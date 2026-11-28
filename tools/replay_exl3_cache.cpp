// Offline per-rank DGEXRSD1 demand replay. See docs/adaptive-expert-residency.md.
#include "loaders/exl3_global_lru.hpp"
#include "loaders/exl3_request_residency.hpp"
#include "loaders/minijson.hpp"

#include <array>
#include <charconv>
#include <string_view>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <set>
#include <tuple>

namespace {
using Policy = dgpp::expert::Exl3RequestResidency;
using Sizes = std::vector<uint64_t>;
using Mask = std::vector<uint8_t>;
using Key = std::tuple<uint64_t, uint64_t, size_t>;  // frequency, last visit, flat expert ID

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<int64_t> numbers(const char* file, const char* field) {
  std::ifstream input(file);
  require(input.good(), std::string("cannot open ") + file);
  std::string body{std::istreambuf_iterator<char>(input), {}};
  auto doc = dgpp::minijson::parse_document(body);
  const auto& array = doc.root.at(field);
  require(array.is_array(), field);
  std::vector<int64_t> out;
  for (const auto& item : array.items()) {
    require(item.kind() == dgpp::minijson::Value::Kind::Int, field);
    out.push_back(item.as_int());
  }
  return out;
}

template<class T> bool read(std::istream& input, std::span<T> output) {
  return bool(input.read(reinterpret_cast<char*>(output.data()), output.size_bytes()));
}

struct Result {
  uint64_t visits = 0, visits_with_misses = 0, misses = 0, bytes = 0;
  void add(size_t cold, size_t bytes_per_expert) {
    ++visits;
    visits_with_misses += cold != 0;
    misses += cold;
    bytes += cold * bytes_per_expert;
  }
};

struct Demand {
  int expert;
  unsigned real_touches;
};

struct Pool {
  uint64_t capacity = 0, free = 0;
  std::set<Key> victims;
};

class Replacement {
 public:
  Replacement(const Mask& seed, const Sizes& bytes, size_t experts, bool global, bool lfu)
      : bytes_(bytes), experts_(experts), lfu_(lfu), pools_(global ? 1 : bytes.size()),
        cold_(seed), keys_(seed.size()) {
    for (size_t id = 0; id < seed.size(); ++id) {
      if (seed[id]) continue;
      const size_t layer = id / experts_;
      auto& pool = pool_for(layer);
      pool.capacity += bytes_[layer];
      keys_[id] = {0, 0, id};
      pool.victims.insert(keys_[id]);
    }
  }

  size_t visit(size_t layer, std::span<const Demand> demand, uint64_t visit_id) {
    auto& pool = pool_for(layer);
    const uint64_t size = bytes_[layer];
    uint64_t protected_bytes = 0;
    size_t misses = 0;
    for (const auto& [expert, touches] : demand) {
      const size_t id = layer * experts_ + expert;
      if (cold_[id]) {
        ++misses;
      } else {
        pool.victims.erase(keys_[id]);
        protected_bytes += size;
      }
    }
    for (const auto& [expert, touches] : demand) {
      const size_t id = layer * experts_ + expert;
      if (!touches) continue;  // Padding needs service, but supplies no evidence of reuse.
      if (cold_[id]) {
        if (size > pool.capacity - protected_bytes) continue;
        while (pool.free < size) {
          auto victim = pool.victims.begin();
          require(victim != pool.victims.end(), "resident byte accounting");
          const size_t old = std::get<2>(*victim);
          pool.victims.erase(victim);
          cold_[old] = 1;
          pool.free += bytes_[old / experts_];
        }
        pool.free -= size;
        protected_bytes += size;
        cold_[id] = 0;
        keys_[id] = {0, 0, id};
      }
      auto& [frequency, last_visit, identity] = keys_[id];
      if (lfu_) frequency += touches;
      last_visit = visit_id;
    }
    for (const Demand& entry : demand) {
      const size_t id = layer * experts_ + entry.expert;
      if (!cold_[id]) pool.victims.insert(keys_[id]);
    }
    return misses;
  }

 private:
  Pool& pool_for(size_t layer) { return pools_[pools_.size() == 1 ? 0 : layer]; }
  const Sizes& bytes_;
  size_t experts_;
  bool lfu_;
  std::vector<Pool> pools_;
  Mask cold_;
  std::vector<Key> keys_;
};

std::vector<Policy> request_policy(const Mask& seed, size_t experts, uint64_t window, bool frequency) {
  std::vector<Policy> policies;
  for (size_t i = 0; i < seed.size(); i += experts)
    policies.emplace_back(std::span(seed).subspan(i, experts), std::chrono::seconds(window), frequency);
  return policies;
}

void replay(const char* trace, const char* metadata, const char* original, bool live, uint64_t since_ns) {
  std::ifstream input(trace, std::ios::binary);
  std::array<char, 8> magic;
  std::array<uint64_t, 4> header;
  require(read(input, std::span<char>(magic)) && read(input, std::span<uint64_t>(header)), "invalid trace header");
  const std::string_view format(magic.data(), magic.size());
  const bool protect_decode = format == "DGEXDPR1";
  const bool global = format == "DGEXLRU1" || protect_decode;
  require(global || format == "DGEXRSD1", "unknown residency trace format");
  std::array<uint64_t,2> limits{};
  if (global) require(read(input, std::span<uint64_t>(limits)) &&
                      limits[0] >= 4096 && limits[0] <= 65536 && std::has_single_bit(limits[0]) &&
                      limits[1] <= (1ull << 40), "invalid global LRU physical limits");
  const auto [layers, experts, window, frequency] = header;
  require(layers && layers <= 256 && experts && experts <= 4096 && (global || window) && window <= 86400 &&
          frequency <= 1, "invalid geometry");
  Mask seed(layers * experts);
  require(read(input, std::span(seed)) && std::ranges::all_of(seed, [](uint8_t v){return v <= 1;}),
          "invalid startup mask");
  Sizes bytes;
  for (auto n : numbers(metadata, "expert_bytes_per_rank")) {
    require(n > 0 && n <= (1LL<<32), "invalid expert size");
    bytes.push_back(n);
  }
  require(bytes.size() == layers, "geometry/metadata mismatch");
  Mask prior(seed.size(), 1);
  for (auto id : numbers(original, "resident")) {
    require(id >= 0 && size_t(id) < prior.size() && prior[id], "invalid original placement");
    prior[id] = 0;
  }
  uint64_t deployed_bytes = 0, original_bytes = 0;
  for (size_t i = 0; i < seed.size(); ++i) {
    if (!seed[i]) deployed_bytes += bytes[i/experts];
    if (!prior[i]) original_bytes += bytes[i/experts];
  }
  require(deployed_bytes == original_bytes, "original and deployed byte budgets differ");
  std::optional<dgpp::expert::Exl3GlobalLru> runtime;
  if (global) runtime.emplace(seed, bytes, experts, limits[0], limits[1], protect_decode);
  auto deployed = request_policy(seed, experts, window, frequency);
  auto incumbent = request_policy(prior, experts, window, frequency);
  std::vector<Replacement> alternatives;
  for (bool lfu : {false,true})
    for (bool global : {false,true}) alternatives.emplace_back(seed, bytes, experts, global, lfu);
  constexpr std::array names{"deployed","original","layer_lru","global_lru","layer_lfu","global_lfu"};
  std::array<std::array<Result,2>,names.size()> stats{};
  uint64_t visits = 0;
  std::vector<uint64_t> owners, last_ns(layers);
  std::vector<int32_t> routes;
  std::vector<Demand> demand;
  std::vector<int> position(experts, -1);
  while (input.peek() != EOF) {
    std::array<uint64_t,6> h;
    if (!read(input, std::span<uint64_t>(h))) break;
    const auto [layer, decode, k, rows, observed, ns] = h;
    require(layer < layers && decode <= 1 && k && k <= experts && rows && rows <= 1048576 &&
            rows*k <= (1U<<24) && observed <= experts && ns >= last_ns[layer], "invalid event");
    owners.resize(rows);
    routes.resize(rows*k);
    if (!read(input, std::span(owners)) || !read(input, std::span(routes))) break;
    last_ns[layer] = ns;
    ++visits;
    demand.clear();
    for (size_t i = 0; i < routes.size(); ++i) {
      int e = routes[i];
      require(e >= 0 && size_t(e) < experts, "invalid expert ID");
      if (position[e] < 0) {
        position[e] = static_cast<int>(demand.size());
        demand.push_back({e,0});
      }
      demand[position[e]].real_touches += owners[i/k] != 0;
    }
    size_t index = 0;
    auto now = Policy::Clock::time_point(std::chrono::duration_cast<Policy::Clock::duration>(
        std::chrono::nanoseconds(ns)));
    for (Policy* policy : {&deployed[layer], &incumbent[layer]}) {
      size_t misses = std::ranges::count_if(demand, [&](const Demand& d){return !policy->resident(d.expert);});
      if (!index && runtime) {
        auto noop = [](size_t) {};
        misses = runtime->begin(layer, routes, owners, k, false, noop, noop, decode);
        runtime->finish();
      } else {
        policy->update(routes, owners, k, now, [](int,int,int){}, decode);
      }
      if (!index) require(misses == observed, "deployed miss count mismatch at visit " + std::to_string(visits));
      if (ns >= since_ns) stats[index][decode].add(misses, bytes[layer]);
      ++index;
    }
    for (auto& alt : alternatives) {
      const size_t misses = alt.visit(layer, demand, visits);
      if (ns >= since_ns) stats[index][decode].add(misses, bytes[layer]);
      ++index;
    }
    for (const Demand& d : demand) position[d.expert] = -1;
  }
  require(!input.bad() && (live || !input.fail()), "incomplete final event (use --live for an active file)");
  std::cerr << visits << " complete visits, " << deployed_bytes << " resident bytes per rank\n";
  std::cout << "policy,phase,layer_visits,visits_with_misses,expert_misses,expert_read_bytes\n";
  for (size_t p = 0; p < names.size(); ++p) {
    for (unsigned d = 0; d < 2; ++d) {
      const auto& r = stats[p][d];
      std::cout << names[p] << ',' << (d ? "decode" : "prefill") << ',' << r.visits << ','
                << r.visits_with_misses << ',' << r.misses << ',' << r.bytes << '\n';
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: replay_exl3_cache routes.rN.bin trace-metadata.json original-rN.json [--live] [--since-ns N]\n";
    return 2;
  }
  try {
    bool live = false;
    uint64_t since_ns = 0;
    for (int i = 4; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--live") {
        live = true;
      } else if (arg == "--since-ns" && i+1 < argc) {
        std::string_view value(argv[++i]);
        const auto end = value.data() + value.size();
        auto [next, error] = std::from_chars(value.data(), end, since_ns);
        require(error == std::errc{} && next == end, "invalid monotonic timestamp");
      } else {
        throw std::runtime_error("unknown or incomplete option: " + std::string(arg));
      }
    }
    replay(argv[1], argv[2], argv[3], live, since_ns);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
