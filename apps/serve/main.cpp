// mengine-serve: OpenAI + Anthropic HTTP/SSE inference server for Meta Muse Glimmer 1.5.

#include "mengine/engine.h"
#include "serve/cli_common.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <exception>
#include <iostream>
#include <mutex>
#include <thread>

namespace {

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int) { g_stop_requested = 1; }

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
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        // Bind socket before loading weights so port conflicts fail immediately.
        mengine::serve::HttpServer server(options);
        if (!server.bind()) {
            spdlog::error("cannot bind {}:{}", options.host, options.port);
            return 1;
        }

        mengine::Engine engine(options.engine);
        if (g_stop_requested != 0) {
            spdlog::info("stop requested during load; exiting");
            return 0;
        }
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
        if (g_stop_requested != 0) {
            spdlog::info("stop requested during warmup; exiting");
            return 0;
        }

        server.attach(engine);
        if (!options.api_key.empty()) {
            spdlog::info("bearer/x-api-key authentication enabled");
        }
        spdlog::info("listening on http://{}:{} (model='{}')", options.host, options.port,
                     options.model_id);
        spdlog::info("  OpenAI:    POST http://{}:{}/v1/chat/completions", options.host,
                     options.port);
        spdlog::info("  Anthropic: POST http://{}:{}/v1/messages", options.host, options.port);

        // Bridge async-signal-safe flag into server.stop() from a normal thread context,
        // guaranteed to join before server/engine teardown.
        struct SignalWatcher {
            mengine::serve::HttpServer& srv;
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            std::thread worker;

            explicit SignalWatcher(mengine::serve::HttpServer& s)
                : srv(s), worker([this]() {
                      std::unique_lock<std::mutex> lk(mu);
                      while (!done) {
                          if (g_stop_requested != 0) {
                              lk.unlock();
                              srv.stop();
                              return;
                          }
                          cv.wait_for(lk, std::chrono::milliseconds(50),
                                      [this]() { return done; });
                      }
                  }) {}
            ~SignalWatcher() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_all();
                if (worker.joinable()) worker.join();
            }
        };

        bool ok = false;
        {
            SignalWatcher watcher(server);
            ok = server.listen();
        }
        if (!ok) {
            spdlog::error("listen failed on {}:{}", options.host, options.port);
            return 1;
        }
        spdlog::info("server stopped");
        return 0;
    } catch (const mengine::StartupError& e) {
        spdlog::critical("startup failed: {}", e.what());
        return e.exit_code();
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 1;
    }
}
