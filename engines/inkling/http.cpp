#include <atomic>
#include <chrono>
#include <ctime>
#include <iostream>
#include <mutex>

#include "product.h"
#include "server/http_policy.h"
#include "server/http_streaming.h"
#include "server/openai_chat.h"
#include "server/secure_id.h"
#include "util/json.h"

namespace inkling {
namespace {
using namespace gem16::server;
using gem16::json::Quote;
void fail(httplib::Response& res, int status, std::string_view reason) {
  res.status = status;
  res.set_content(OpenAiErrorJson(reason, status >= 500 ? "server_error" : "invalid_request_error"),
                  "application/json");
}
struct Turn {
  std::string id;
  std::atomic<bool> cancel{};
};
// Admission must also cover the interval before httplib invokes its body provider.
struct Slot {
  std::mutex mutex;
  std::weak_ptr<Turn> active;
  std::shared_ptr<Turn> acquire(std::string id) {
    std::lock_guard lock(mutex);
    if (!active.expired()) return {};
    auto turn = std::make_shared<Turn>();
    turn->id = std::move(id);
    active = turn;
    return turn;
  }
  bool cancel(const std::string& id) {
    std::lock_guard lock(mutex);
    auto turn = active.lock();
    if (!turn || turn->id != id) return false;
    turn->cancel = true;
    return true;
  }
};
}  // namespace
int server_main(int argc, char** argv) try {
  using namespace gem16::server;
  auto o = parse_options(argc, argv, true);
  if (!IsLoopbackHost(o.host)) throw std::runtime_error("Inkling server requires loopback host");
  Runtime runtime(o);
  Slot slot;
  std::atomic<uint64_t> input{0}, decode_tokens{0}, prompt_us{0}, decode_us{0};
  auto account = [&](const gem16::ChatGenerationResponse& r) {
    input += r.prompt_token_ids.size();
    decode_tokens += r.inference.output_token_ids.size() - 1;
    prompt_us += static_cast<uint64_t>(1000 * r.inference.prompt_milliseconds);
    decode_us += static_cast<uint64_t>(1000 * r.inference.decode_milliseconds);
  };
  httplib::Server server;
  server.set_payload_max_length(16u << 20);
  server.set_pre_request_handler([&](const httplib::Request& req, httplib::Response& res) {
    auto id = MakeSecureId("req_inkling_");
    if (!id.ok()) {
      fail(res, 500, id.status().message());
      return httplib::Server::HandlerResponse::Handled;
    }
    res.set_header("X-Request-Id", id.value());
    auto problem = ValidateLocalHttpRequest(req, o.port);
    if (!problem.empty()) {
      fail(res, 400, problem);
      return httplib::Server::HandlerResponse::Handled;
    }
    return httplib::Server::HandlerResponse::Unhandled;
  });
  const auto health =
      "{\"status\":\"ok\",\"profile_id\":" + Quote(profile_id) +
      ",\"model_variant\":\"Inkling 2 Mini "
      "K3\",\"qualification_state\":\"experimental\",\"decode_mode\":\"ordinary\",\"text_only\":true,\"kv_cache\":"
      "\"int8\",\"resident_sessions\":1,\"session_limit\":1,\"mtp_draft_tokens\":0,\"max_context_tokens\":" +
      std::to_string(o.capacity) +
      ",\"prefill_backend\":" + Quote(o.prefill_backend == PrefillBackend::tensor_k3 ? "tensor-k3" : "strict") +
      ",\"decode_backend\":" + Quote(decode_backend_name(o.decode_backend)) +
      ",\"capabilities\":{\"vision\":false,\"audio\":false,\"mtp\":false,\"tools\":false,\"responses\":false},"
      "\"sampling\":{\"enabled\":" +
      (o.sampling.enabled ? "true" : "false") + "}}";
  for (auto route : {"/health", "/ready", "/live"})
    server.Get(route, [&](const auto&, auto& res) { res.set_content(health, "application/json"); });
  server.Get("/metrics", [&](const auto&, auto& res) {
    auto tokens = input.load();
    res.set_content("gem16_input_tokens_total " + std::to_string(tokens) + "\ngem16_cache_write_tokens_total " +
                        std::to_string(tokens) + "\ngem16_prompt_microseconds_total " +
                        std::to_string(prompt_us.load()) + "\ngem16_decode_microseconds_total " +
                        std::to_string(decode_us.load()) + "\ngem16_decode_measured_tokens_total " +
                        std::to_string(decode_tokens.load()) + "\n",
                    "text/plain");
  });
  server.Get("/v1/models", [&](const auto&, auto& res) {
    res.set_content(
        "{\"object\":\"list\",\"data\":[{\"object\":\"model\",\"id\":" + Quote(o.name) + ",\"owned_by\":\"local\"}]}",
        "application/json");
  });
  server.Post(R"(/v1/chat/completions/([^/]+)/cancel)", [&](const auto& req, auto& res) {
    if (slot.cancel(req.matches[1].str()))
      res.set_content("{\"cancelled\":true}", "application/json");
    else
      fail(res, 404, "unknown or completed request");
  });
  server.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
    auto turn = slot.acquire(res.get_header_value("X-Request-Id"));
    if (!turn) {
      fail(res, 429, "Inkling execution slot is occupied");
      return;
    }
    Request request;
    try {
      request = runtime.parse(req.body);
    } catch (const std::exception& e) {
      fail(res, 400, e.what());
      return;
    }
    OpenAiResponseIdentity identity{turn->id, o.name, std::time(nullptr), std::nullopt};
    auto cancelled = [turn, closed = req.is_connection_closed] { return turn->cancel.load() || closed(); };
    if (!request.stream) {
      try {
        auto result = runtime.generate(request, cancelled, [](bool, std::string_view) { return true; });
        account(result);
        res.set_content(ChatCompletionJson(identity, result, true), "application/json");
      } catch (const std::exception& e) {
        fail(res, cancelled() ? 409 : 500, e.what());
      }
      return;
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream", [&, request = std::move(request), identity, cancelled](size_t, httplib::DataSink& sink) {
          auto event = [&](std::string_view payload) {
            return sink.write("data: ", 6) && sink.write(payload.data(), payload.size()) && sink.write("\n\n", 2);
          };
          return RunStreamCallback(
              [&] {
                if (!event(ChatCompletionChunkJson(identity, "{\"role\":\"assistant\"}"))) return false;
                try {
                  auto keepalive = std::chrono::steady_clock::now();
                  auto interrupted = [&] {
                    if (cancelled()) return true;
                    auto now = std::chrono::steady_clock::now();
                    if (now - keepalive < std::chrono::seconds(10)) return false;
                    keepalive = now;
                    constexpr std::string_view ping = ": heartbeat\n\n";
                    return !sink.write(ping.data(), ping.size());
                  };
                  auto result = runtime.generate(request, interrupted, [&](bool thinking, std::string_view fragment) {
                    auto delta =
                        std::string(thinking ? "{\"reasoning_content\":" : "{\"content\":") + Quote(fragment) + "}";
                    return event(ChatCompletionChunkJson(identity, delta));
                  });
                  account(result);
                  if (!event(ChatCompletionChunkJson(identity, "{}", result.finish_reason))) return false;
                  if (request.usage && !event(ChatCompletionChunkJson(identity, "", std::nullopt, &result)))
                    return false;
                } catch (const std::exception& e) {
                  if (!event(OpenAiErrorJson(e.what(), cancelled() ? "cancelled" : "server_error"))) return false;
                }
                if (!event("[DONE]")) return false;
                sink.done();
                return true;
              },
              []() noexcept {});
        });
  });
  if (!server.listen(o.host, o.port)) throw std::runtime_error("could not listen on local Inkling port");
  return 0;
} catch (const std::exception& e) {
  std::cerr << "model_load_failed: " << e.what() << '\n';
  return 1;
}
}  // namespace inkling
