#include "product.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <set>

#include "util/json.h"

namespace inkling {
namespace {
using gem16::json::Value;
void require(bool condition, std::string text) {
  if (!condition) throw std::invalid_argument(std::move(text));
}
template <class T>
T number(std::string_view input) {
  T value;
  auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
  require(error == std::errc{} && end == input.data() + input.size(), "invalid numeric argument");
  return value;
}
void fields(const Value& object, std::initializer_list<std::string_view> allowed) {
  require(object.is_object(), "expected JSON object");
  for (const auto& [key, value] : object.as_object())
    require(std::find(allowed.begin(), allowed.end(), key) != allowed.end(), "unsupported Inkling field: " + key);
}
const std::string& string(const Value* v) {
  require(v && v->is_string(), "expected string");
  return v->as_string();
}
int64_t integer(const Value* v) {
  require(v && v->is_integer(), "expected integer");
  return v->as_integer();
}
bool boolean(const Value* v) {
  require(v && v->is_bool(), "expected boolean");
  return v->as_bool();
}
float real(const Value* v) {
  require(v && v->is_number() && std::isfinite(v->as_number()), "expected finite number");
  return static_cast<float>(v->as_number());
}

// Flush complete Unicode scalars. Byte-level BPE may split a character over several IDs.
void decode_bytes(std::string& bytes, bool finish, std::string& out) {
  out.clear();
  size_t start = 0;
  while (start < bytes.size()) {
    unsigned char b = bytes[start];
    size_t width = b < 128 ? 1 : b >= 194 && b <= 223 ? 2 : b >= 224 && b <= 239 ? 3 : b >= 240 && b <= 244 ? 4 : 0;
    if (!width) {
      out += "\xef\xbf\xbd";
      ++start;
      continue;
    }
    size_t n = 1;
    while (n < width && start + n < bytes.size()) {
      unsigned char c = bytes[start + n];
      if ((c & 192) != 128 || (n == 1 && ((b == 224 && c < 160) || (b == 237 && c >= 160) || (b == 240 && c < 144) ||
                                          (b == 244 && c >= 144))))
        break;
      ++n;
    }
    if (n == width)
      out.append(bytes, start, width);
    else if (!finish && start + n == bytes.size())
      break;
    else
      out += "\xef\xbf\xbd";
    start += n;
  }
  bytes.erase(0, start);
}
}  // namespace
bool selected(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string_view(argv[i]) == "--profile" && std::string_view(argv[i + 1]) == profile_id) return true;
  return false;
}
Options parse_options(int argc, char** argv, bool server) {
  Options o;
  std::random_device rng;
  o.sampling.seed = (uint64_t(rng()) << 32) | rng();
  std::set<std::string_view> seen;
  for (int i = 1; i < argc; ++i) {
    std::string_view key = argv[i];
    require(seen.insert(key).second, "duplicate flag: " + std::string(key));
    if (!server && key == "--render-only") {
      o.render_only = true;
      continue;
    }
    if (key == "--tensor-prefill") {
      o.prefill_backend = PrefillBackend::tensor_k3;
      continue;
    }
    if (key == "--direct-k3-decode") {
      o.decode_backend = DecodeBackend::direct_k3;
      continue;
    }
    if (key == "--greedy") {
      o.sampling.enabled = false;
      continue;
    }
    if (!server && key == "--json") {
      o.json = true;
      continue;
    }
    require(i + 1 < argc, "missing argument for " + std::string(key));
    std::string_view v = argv[++i];
    if (key == "--profile")
      require(v == profile_id, "unsupported Inkling profile");
    else if (key == "--model")
      o.model = v;
    else if (key == "--max-context")
      o.capacity = number<int>(v);
    else if (key == "--seed")
      o.sampling.seed = number<uint64_t>(v);
    else if (key == "--temperature")
      o.sampling.temperature = number<float>(v);
    else if (key == "--top-p")
      o.sampling.top_p = number<float>(v);
    else if (server && key == "--model-name")
      o.name = v;
    else if (server && key == "--host")
      o.host = v;
    else if (server && key == "--port")
      o.port = number<int>(v);
    else if (server && key == "--max-sessions")
      require(v == "1", "Inkling supports one resident slot");
    else if (!server && key == "--message")
      o.message = v;
    else if (!server && key == "--reasoning-effort")
      o.effort = v;
    else if (!server && key == "--max-tokens")
      o.limit = number<int>(v);
    else
      throw std::invalid_argument("unsupported Inkling flag: " + std::string(key));
  }
  require(!o.model.empty() && !o.name.empty(), "missing checkpoint or model name");
  require(o.capacity > 0 && o.capacity <= 1048576 && (!seen.contains("--max-tokens") || o.limit > 0),
          "invalid context or output limit");
  require(o.port > 0 && o.port <= 65535, "invalid port");
  require(o.sampling.enabled || (!seen.contains("--temperature") && !seen.contains("--top-p")),
          "sampling flags conflict with --greedy");
  auto validation = gem16::ValidateSamplingOptions(o.sampling, vocabulary);
  require(validation.ok(), validation.message());
  return o;
}
Runtime::Runtime(const Options& value)
    : options(value),
      tokenizer(value.model),
      checkpoint(value.model),
      session(checkpoint, value.capacity, value.sampling.enabled, value.prefill_backend, value.decode_backend) {}
Request Runtime::prepare(const std::vector<Message>& messages, std::string_view effort, int limit,
                         gem16::SamplingOptions sampling) const {
  auto ids = tokenizer.chat(messages, effort);
  require(ids.size() < size_t(options.capacity), "prompt fills or exceeds configured context");
  int remaining = options.capacity - int(ids.size());
  require(limit >= 0 && limit <= remaining, "requested output exceeds remaining context");
  auto valid = gem16::ValidateSamplingOptions(sampling, vocabulary);
  require(valid.ok(), valid.message());
  return {std::move(ids), limit ? limit : remaining, sampling};
}
Request Runtime::parse(std::string_view body) const {
  auto parsed = gem16::json::Parse(body, {64, 1000000, 16u << 20});
  require(parsed.ok(), "malformed chat JSON");
  const auto& data = parsed.value();
  fields(data, {"model", "messages", "max_tokens", "max_completion_tokens", "stream", "stream_options",
                "reasoning_effort", "n", "seed", "temperature", "top_p", "frequency_penalty", "presence_penalty"});
  require(string(data.find("model")) == options.name, "unknown served model");
  require(!data.find("n") || integer(data.find("n")) == 1, "one completion per request");
  auto array = data.find("messages");
  require(array && array->is_array(), "messages must be an array");
  std::vector<Message> messages;
  for (const auto& m : array->as_array()) {
    fields(m, {"role", "content", "reasoning_content"});
    Message message{string(m.find("role")), string(m.find("content")), {}};
    if (auto r = m.find("reasoning_content")) {
      require(message.role == "assistant", "only assistant history may contain reasoning");
      message.reasoning = string(r);
    }
    messages.push_back(std::move(message));
  }
  auto opts = options.sampling;
  if (auto v = data.find("seed")) {
    auto n = integer(v);
    require(n >= 0, "negative seed");
    opts.seed = n;
  }
  if (auto v = data.find("temperature")) {
    float temp = real(v);
    require(temp >= 0 && (opts.enabled || temp == 0), "sampling unavailable for this server");
    opts.enabled = temp > 0;
    if (opts.enabled) opts.temperature = temp;
  }
  if (auto v = data.find("top_p")) {
    require(opts.enabled, "top_p requires sampling");
    opts.top_p = real(v);
  }
  if (auto v = data.find("frequency_penalty")) opts.penalties.frequency = real(v);
  if (auto v = data.find("presence_penalty")) opts.penalties.presence = real(v);
  int64_t limit = 0;
  for (auto k : {"max_tokens", "max_completion_tokens"})
    if (auto v = data.find(k)) {
      auto n = integer(v);
      require(n > 0 && n <= options.capacity && (!limit || limit == n), "invalid or conflicting output limits");
      limit = n;
    }
  auto request = prepare(messages, data.find("reasoning_effort") ? string(data.find("reasoning_effort")) : "high",
                         static_cast<int>(limit), opts);
  if (auto v = data.find("stream")) request.stream = boolean(v);
  if (auto opt = data.find("stream_options")) {
    fields(*opt, {"include_usage"});
    require(request.stream, "stream_options requires streaming");
    if (auto u = opt->find("include_usage")) request.usage = boolean(u);
  }
  return request;
}
gem16::ChatGenerationResponse Runtime::generate(const Request& request, const std::function<bool()>& cancelled,
                                                const std::function<bool(bool, std::string_view)>& emit) {
  gem16::ChatGenerationResponse response;
  response.prompt_token_ids.assign(request.ids.begin(), request.ids.end());
  response.inference.output_token_ids.reserve(request.output);
  using Clock = std::chrono::steady_clock;
  enum class Channel { header, reasoning, text };
  Channel channel = Channel::header;
  std::string pending, fragment;
  auto max_bytes = tokenizer.max_piece_bytes() + 3;
  pending.reserve(max_bytes);
  fragment.reserve(3 * max_bytes);
  // A single invalid input byte can expand to three UTF-8 replacement bytes.
  response.assistant_text.reserve(size_t(request.output) * max_bytes * 3);
  response.reasoning_text.reserve(size_t(request.output) * max_bytes * 3);
  auto flush = [&](bool final) {
    decode_bytes(pending, final, fragment);
    if (fragment.empty()) return;
    bool thinking = channel == Channel::reasoning;
    (thinking ? response.reasoning_text : response.assistant_text) += fragment;
    if (!emit(thinking, fragment)) throw std::runtime_error("request cancelled");
  };
  session.reset();
  const auto start = Clock::now();
  auto first = start;
  auto stop = [](const void* p) { return (*static_cast<const std::function<bool()>*>(p))(); };
  if (cancelled() || !session.prefill_interruptible(request.ids, stop, &cancelled))
    throw std::runtime_error("request cancelled");
  for (int i = 0; i < request.output; ++i) {
    if (cancelled()) throw std::runtime_error("request cancelled");
    int id = session.sample(request.sampling, i);
    if (i == 0) first = Clock::now();
    response.inference.output_token_ids.push_back(id);
    if (id >= 199998) {
      flush(true);
      if (id == 200006) {
        response.finish_reason = gem16::GenerationFinishReason::kStop;
        break;
      }
      if (id == 200004)
        channel = Channel::text;
      else if (id == 200008)
        channel = Channel::reasoning;
      else if (id == 200001 || id == 200010)
        channel = Channel::header;
      else
        throw std::runtime_error("unsupported generated Inkling control ID " + std::to_string(id));
    } else {
      if (channel == Channel::header) throw std::runtime_error("unexpected generated Inkling header");
      pending += tokenizer.piece(id);
      flush(false);
    }
    if (i + 1 < request.output) session.prefill(std::span(&id, 1));
  }
  flush(true);
  response.inference.prompt_milliseconds = std::chrono::duration<double, std::milli>(first - start).count();
  response.inference.decode_milliseconds = std::chrono::duration<double, std::milli>(Clock::now() - first).count();
  return response;
}
int chat_main(int argc, char** argv) try {
  auto o = parse_options(argc, argv, false);
  if (o.render_only) {
    require(o.message.has_value(), "--render-only needs --message");
    const auto ids = Tokenizer(o.model).chat({{"user", *o.message, {}}}, o.effort);
    std::cout << "{\"prompt_token_ids\":[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "]}\n";
    return 0;
  }
  Runtime rt(o);
  std::vector<Message> messages;
  auto turn = [&](std::string text) {
    messages.push_back({"user", std::move(text), {}});
    auto req = rt.prepare(messages, o.effort, o.limit, o.sampling);
    auto r = rt.generate(
        req, [] { return false; },
        [&](bool thinking, std::string_view s) {
          if (!o.json) (thinking ? std::cerr : std::cout) << s << std::flush;
          return true;
        });
    if (o.json)
      std::cout << "{\"content\":" << gem16::json::Quote(r.assistant_text)
                << ",\"reasoning_content\":" << gem16::json::Quote(r.reasoning_text)
                << ",\"prompt_tokens\":" << req.ids.size()
                << ",\"completion_tokens\":" << r.inference.output_token_ids.size() << ",\"finish_reason\":\""
                << (r.finish_reason == gem16::GenerationFinishReason::kStop ? "stop" : "length") << "\"}";
    std::cout << '\n';
    messages.push_back({"assistant", std::move(r.assistant_text), std::move(r.reasoning_text)});
  };
  if (o.message)
    turn(*o.message);
  else
    for (std::string line; std::getline(std::cin, line);) {
      if (line == "/quit") break;
      if (line == "/reset") {
        messages.clear();
        rt.session.reset();
        continue;
      }
      if (!line.empty()) turn(line);
    }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
}  // namespace inkling
