#include "text/qwen4_prompt.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

#include "text/chat_template.hpp"

namespace dgpp::text {
namespace {
using Json = minijson::Value;

std::string_view field(const Json& value, std::string_view key) {
  const auto* v = value.find(key);
  return v && v->is_string() ? v->as_string() : std::string_view{};
}

std::string json_text(const Json& value) {
  return Value::from_minijson(value).to_json(false);
}

// Python str.strip() includes these non-ASCII code points and U+001C..001F.
size_t space_width(std::string_view s) {
  if (s.empty()) return 0;
  const unsigned char c = s.front();
  if (c == ' ' || (c >= 9 && c <= 13) || (c >= 28 && c <= 31)) return 1;
  if (c < 128) return 0;
  for (const std::string_view ws : {"\u0085", "\u00a0", "\u1680", "\u2000", "\u2001", "\u2002", "\u2003",
                                    "\u2004", "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a",
                                    "\u2028", "\u2029", "\u202f", "\u205f", "\u3000"})
    if (s.starts_with(ws)) return ws.size();
  return 0;
}

std::string_view trim(std::string_view s, bool left, bool right) {
  if (left) {
    while (const size_t n = space_width(s)) s.remove_prefix(n);
  }
  while (right && !s.empty()) {
    size_t start = s.size() - 1;
    while (start && (static_cast<unsigned char>(s[start]) & 0xc0) == 0x80) --start;
    if (!space_width(s.substr(start))) break;
    s.remove_suffix(s.size() - start);
  }
  return s;
}

std::string reasoning_text(const Json* value) {
  if (!value || value->is_null()) return {};
  if (value->is_string()) return std::string(value->as_string());
  if (!value->is_array()) return json_text(*value);
  std::string out;
  for (const auto& part : value->items()) {
    if (part.is_string()) out += part.as_string();
    else if (part.is_object() && (!part.find("type") || field(part, "type") == "text")) out += field(part, "text");
    else out += json_text(part);
  }
  return out;
}

class Encoder {
 public:
  Encoder(const Tokenizer& tok, const std::vector<std::string>& media) : tok_(tok), media_(media) {}
  void put(std::string_view s, bool protocol) {
    if (s.empty()) return;
    const auto ids = protocol ? tok_.encode(s) : tok_.encode_content(s);
    tokens.insert(tokens.end(), ids.begin(), ids.end());
  }
  void catalog(const Json& tools) {
    put("\n\n", true);
    put("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", true);
    for (const auto& t : tools.items()) {
      const auto* fn = t.find("function");
      if (fn && field(t, "type") == "function") put(json_text(t), false);
      else put("{\"type\": \"function\", \"function\": " + json_text(fn ? *fn : t) + "}", false);
      put("\n", true);
    }
    put("</tools>\n\nIf you choose to call a function, use exactly this format:\n", true);
    put("<tool_call>\n", true);
    put("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false);
    put("</tool_call>", true);
  }
  void call(const Json& call) {
    const auto& fn = call.at("function");
    std::string body = "<function=" + std::string(field(fn, "name")) + ">\n";
    if (const auto* args = fn.find("arguments")) {
      if (!args->is_null() && !args->is_object()) throw std::invalid_argument("expected normalized tool arguments");
      for (const auto& m : args->members())
        body += "<parameter=" + m.key + ">\n" +
                (m.value.is_string() ? std::string(m.value.as_string()) : json_text(m.value)) + "\n</parameter>\n";
    }
    put("<tool_call>\n", true);
    put(body + "</function>\n", false);
    put("</tool_call>", true);
  }
  void content(const Json* v, bool assistant) {
    if (!v || v->is_null()) return;
    if (!v->is_array()) {
      if (v->is_string()) put(trim(v->as_string(), assistant, assistant), false);
      else put(json_text(*v), false);
      return;
    }
    struct Part { std::string_view text; bool media; };
    std::vector<Part> parts;
    for (const auto& part : v->items()) {
      if (part.is_string()) parts.push_back({part.as_string(), false});
      else if (field(part, "type") == "text") parts.push_back({field(part, "text"), false});
      else if (field(part, "type") == "image_url" || field(part, "type") == "video_url") {
        if (next_media_ == media_.size()) throw std::invalid_argument("missing processed Qwen4 media");
        parts.push_back({media_[next_media_++], true});
      } else throw std::invalid_argument("unsupported Qwen4 content part");
    }
    if (assistant) {
      for (auto& p : parts) {
        if (p.media) break;
        p.text = trim(p.text, true, false);
        if (!p.text.empty()) break;
      }
      for (auto p = parts.rbegin(); p != parts.rend() && !p->media; ++p) {
        p->text = trim(p->text, false, true);
        if (!p->text.empty()) break;
      }
    }
    for (const auto& part : parts) put(part.text, part.media);
  }
  std::vector<int64_t> tokens;
 private:
  const Tokenizer& tok_;
  const std::vector<std::string>& media_;
  size_t next_media_ = 0;
};
}  // namespace

std::vector<int64_t> qwen4_chat_tokens(const Tokenizer& tok, const minijson::Value& globals,
                                       const std::vector<std::string>& media) {
  auto effort = field(globals, "reasoning_effort");
  const auto* thinking = globals.find("enable_thinking");
  if (effort.empty()) effort = thinking && !thinking->as_bool() ? "off" : "high";
  if ((effort != "off" && effort != "xhigh" && effort != "high" && effort != "low") ||
      (thinking && thinking->as_bool() == (effort == "off")))
    throw std::invalid_argument("invalid Qwen4 thinking settings");
  Encoder enc(tok, media);
  enc.put("<|im_start|>system\n", true);
  enc.put("Reasoning effort is set to " + std::string(effort) + ".", false);
  if (const auto* tools = globals.find("tools"); tools && !tools->items().empty()) enc.catalog(*tools);
  enc.put("<|im_end|>\n", true);
  const auto& msgs = globals.at("messages").items();
  size_t keep_from = 0;
  if (const auto* keep = globals.find("preserve_thinking"); keep && keep->is_bool() && !keep->as_bool()) {
    for (size_t i = 0; i < msgs.size(); ++i)
      if (field(msgs[i], "role") == "user") keep_from = i;
  }
  std::map<std::string_view, size_t> calls;
  for (size_t i = 0; i < msgs.size();) {
    const auto& msg = msgs[i];
    auto role = field(msg, "role");
    if (role == "developer") role = "system";
    if (role == "tool") {
      std::vector<const Json*> run;
      bool matched = true;
      while (i < msgs.size() && field(msgs[i], "role") == "tool") {
        matched &= calls.contains(field(msgs[i], "tool_call_id"));
        run.push_back(&msgs[i++]);
      }
      if (matched)
        std::stable_sort(run.begin(), run.end(), [&](const Json* a, const Json* b) {
          return calls.at(field(*a, "tool_call_id")) < calls.at(field(*b, "tool_call_id"));
        });
      for (const auto* tool : run) {
        enc.put("<|im_start|>tool\n", true);
        enc.content(tool->find("content"), false);
        enc.put("\n<|im_end|>\n", true);
      }
      continue;
    }
    enc.put("<|im_start|>" + std::string(role) + "\n", true);
    if (role == "assistant") {
      enc.put("<think>", true);
      if (i >= keep_from) {
        auto* r = msg.find("reasoning_content");
        enc.put(trim(reasoning_text(r ? r : msg.find("reasoning")), true, true), false);
      }
      enc.put("</think>", true);
      enc.content(msg.find("content"), true);
      calls.clear();
      if (const auto* tcs = msg.find("tool_calls")) {
        for (const auto& tc : tcs->items()) {
          if (auto id = field(tc, "id"); !id.empty()) calls.emplace(id, calls.size());
          enc.call(tc);
        }
      }
      enc.put("<|im_end|>", true);
      enc.put("\n", true);
    } else if (role == "system" || role == "user") {
      enc.content(msg.find("content"), false);
      enc.put("<|im_end|>\n", true);
    } else throw std::invalid_argument("unsupported Qwen4 message role");
    ++i;
  }
  enc.put("<|im_start|>assistant\n", true);
  enc.put("<think>", true);
  if (effort == "off") enc.put("</think>", true);
  return std::move(enc.tokens);
}
}  // namespace dgpp::text
