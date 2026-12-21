// mengine-serve: OpenAI + Anthropic HTTP/SSE inference server for Meta Muse Glimmer 1.5.

#include "mengine/engine.h"
#include "serve/cli_common.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>

namespace {

std::atomic<mengine::serve::HttpServer*> g_server{nullptr};

void handle_signal(int) {
    if (auto* s = g_server.load()) {
        s->stop();
    }
}

} // namespace

int main(int argc, char** argv) {
    mengine::serve::ServeOptions options;
    try {
        options = mengine::serve::parse_serve_options(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "mengine-serve: " << e.what() << '\n'
                  << mengine::serve::serve_usage_text(argv[0]);
        return 1;
    }
    if (options.help_requested) {
        std::cout << mengine::serve::serve_usage_text(argv[0]);
        return 0;
    }
    mengine::serve::configure_logging(options.log_level);

    try {
        // Bind socket before loading weights so port conflicts fail immediately.
        mengine::serve::HttpServer server(options);
        if (!server.bind()) {
            spdlog::error("cannot bind {}:{}", options.host, options.port);
            return 1;
        }

        mengine::Engine engine(options.engine);
        const auto load = engine.load_summary();
        const auto mem  = engine.memory_summary();
        constexpr double kGiB = double(1ULL << 30);
        spdlog::info(
            "engine ready: {} ({:.2f}s), VRAM {:.2f} GiB target + {:.2f} GiB dflash + {:.2f} GiB "
            "vision + {:.2f} GiB state/ws, max_ctx={}, kv={}",
            load.model_name, load.load_seconds, double(mem.target_weight_bytes) / kGiB,
            double(mem.dflash_weight_bytes) / kGiB, double(mem.vision_weight_bytes) / kGiB,
            double(mem.state_bytes + mem.workspace_bytes) / kGiB, mem.max_context,
            mengine::kv_cache_storage_name(mem.kv_cache));

        // Short warmup pass to capture CUDA graphs before accepting requests.
        {
            const auto t0 = std::chrono::steady_clock::now();
            mengine::PromptInput warm;
            warm.messages.push_back({.role = mengine::ChatRole::User, .content = "Hi"});
            mengine::RequestOptions req;
            req.execution.requested_output_tokens = 2;
            req.execution.allow_prefix_reuse      = false;
            req.execution.sampling.temperature    = 0.0F;
            (void)engine.generate(engine.prepare(std::move(warm)), std::move(req));
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            spdlog::info("warmup complete in {:.2f}s", sec);
        }

        server.attach(engine);
        g_server.store(&server);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        if (!options.api_key.empty()) {
            spdlog::info("bearer/x-api-key authentication enabled");
        }
        spdlog::info("listening on http://{}:{} (model='{}')", options.host, options.port,
                     options.model_id);
        spdlog::info("  OpenAI:    POST http://{}:{}/v1/chat/completions", options.host,
                     options.port);
        spdlog::info("  Anthropic: POST http://{}:{}/v1/messages", options.host, options.port);

        const bool ok = server.listen();
        g_server.store(nullptr);
        if (!ok) {
            spdlog::error("listen failed on {}:{}", options.host, options.port);
            return 1;
        }
        spdlog::info("server stopped");
        return 0;
    } catch (const mengine::StartupError& e) {
        g_server.store(nullptr);
        spdlog::critical("startup failed: {}", e.what());
        return e.exit_code();
    } catch (const std::exception& e) {
        g_server.store(nullptr);
        spdlog::critical("{}", e.what());
        return 1;
    }
}
