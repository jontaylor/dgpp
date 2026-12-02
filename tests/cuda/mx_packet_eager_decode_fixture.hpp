#pragma once

#include <filesystem>

#include "loaders/expert_cache.hpp"

namespace eager {
void prepare(unsigned rank, const std::filesystem::path& bank, const std::filesystem::path& dir);
std::shared_ptr<dgpp::expert::ExpertStore> open_store(unsigned rank,
                                                      const std::filesystem::path& dir,
                                                      bool encoded);
dgpp::expert::CacheConfig cache_config(const dgpp::expert::ExpertStore& store);
void prepare_cache(dgpp::expert::ExpertCache& cache);
}  // namespace eager
