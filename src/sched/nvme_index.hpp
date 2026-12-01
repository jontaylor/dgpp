#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sched/prefix_tokens.hpp"

namespace dgpp::sched {

// Both formats carry the shared record layout and the rank-local KV digests.
// V2 stores IDs in slab runs. V3 atomically publishes their dictionary and
// row references in this checksummed, losslessly compressed file as well.
bool parse_nvme_index(const std::vector<uint8_t>& file, const std::string& binding,
                      std::vector<uint8_t>* shared, std::vector<uint64_t>* digests,
                      std::vector<uint8_t>* tokens = nullptr);
std::vector<uint8_t> write_nvme_index(const std::string& binding, const std::vector<uint8_t>& shared,
                                      const std::vector<uint64_t>& digests,
                                      const PrefixTokenCheckpoint* tokens = nullptr);

}  // namespace dgpp::sched
