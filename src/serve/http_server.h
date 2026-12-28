#pragma once

// HTTP/SSE server exposing OpenAI Chat Completions (/v1/chat/completions, /v1/models, /health)
// and Anthropic Messages (/v1/messages, /v1/messages/count_tokens) over mengine::Engine.

#include "mengine/engine.h"
#include "serve/serve_options.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace mengine::serve {

class HttpServer {
public:
    explicit HttpServer(ServeOptions options);
    ~HttpServer();

    HttpServer(const HttpServer&)            = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool bind();
    void attach(Engine& engine);
    bool listen();
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return options_.model_id; }

private:
    void register_routes();
    bool check_auth(const httplib::Request& req, httplib::Response& res, bool anthropic) const;
    void apply_cors(const httplib::Request& req, httplib::Response& res) const;

    void handle_health(const httplib::Request& req, httplib::Response& res) const;
    void handle_metrics(const httplib::Request& req, httplib::Response& res) const;
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    void handle_model(const httplib::Request& req, httplib::Response& res) const;
    void handle_openai_chat(const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_messages(const httplib::Request& req, httplib::Response& res);
    void handle_anthropic_count_tokens(const httplib::Request& req, httplib::Response& res);

    void run_stats_reporter();
    void stop_stats_reporter();

    ServeOptions options_;
    Engine* engine_ = nullptr;
    httplib::Server server_;
    std::atomic<std::uint64_t> req_seq_{0};

    std::mutex stats_mu_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
};

} // namespace mengine::serve
