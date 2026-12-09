#pragma once

#include "loaders/minijson.hpp"
#include "text/tokenizer.hpp"

namespace dgpp::text {
// The Qwen4 native encoder tokenizes each protocol or data segment independently.
// Expanded media placeholders come only from the serving image processor, in input order.
std::vector<int64_t> qwen4_chat_tokens(const Tokenizer& tokenizer, const minijson::Value& globals,
                                       const std::vector<std::string>& media = {});
}
