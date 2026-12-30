// Derived from qwengine:include/qwengine/types.h (Apache-2.0). See NOTICE.
// mengine: Meta Muse Glimmer 1.5 (30B dense NVFP4 + DFlash-2) public types.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mengine {

using TokenId = std::int32_t;

// Global NoPE layer KV cache storage (13 global layers; 39 SWA-2048 layers always stay BF16):
//   - NVFP4 (default, QAT-trained): unit-scale block-16 E2M1 + E4M3 (288 B/tok/layer = 3,744 B/tok total)
//   - BF16 (validation/reference): unquantized BF16 (1,024 B/tok/layer = 13,312 B/tok total)
enum class KvCacheStorage : std::uint8_t {
    NVFP4,
    BF16,
};

[[nodiscard]] constexpr std::string_view kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::NVFP4:
        return "nvfp4";
    case KvCacheStorage::BF16:
        return "bf16";
    }
    return {};
}

enum class SpeculativeBackend : std::uint8_t {
    None,
    DFlash,
    Lookup,
    Auto,
};

[[nodiscard]] constexpr std::string_view speculative_backend_name(SpeculativeBackend b) noexcept {
    switch (b) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::Lookup:
        return "lookup";
    case SpeculativeBackend::Auto:
        return "auto";
    }
    return {};
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::Auto;
    // Upper bounds per source: DFlash2 1..15 drafts, prompt lookup 1..15 drafts. Zero = source maximum.
    std::uint32_t max_dflash_drafts = 0;
    std::uint32_t max_lookup_drafts = 0;
    // Opt-in FLy entropy-gated relaxed verification (0 = strictly lossless default).
    float relaxed_tau     = 0.0F;
    float relaxed_entropy = 1.2F;
};

struct EngineOptions {
    std::filesystem::path model_dir;
    // Optional DFlash-2 block-16 drafter directory (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).
    std::filesystem::path dflash_dir;
    // Empty selects <model_dir>/chat_template.jinja.
    std::filesystem::path chat_template_path;
    int device                         = 0;
    std::uint32_t max_context          = 131072; // 0 = auto-size from free VRAM
    std::uint32_t max_pending_requests = 8;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 4096;
    KvCacheStorage kv_cache            = KvCacheStorage::NVFP4;
    SpeculativeOptions speculative;
    bool use_cuda_graph      = true;
    bool use_w4a4_mlp        = true; // native Blackwell W4A4 FP4 MMA for prefill MLPs when sm>=100
    bool enable_vision       = true; // auto-load native vision encoder when vision weights exist
    int read_threads         = 8;    // parallel safetensors loader threads
    std::uint32_t snapshots  = 6;
    // Optional RAM parked-branch budget override (nullopt = auto: min(avail/4, 8 GiB)).
    std::optional<std::uint64_t> ram_cache_max_bytes;
    std::uint32_t max_branches = 4;
    // Optional directory for disk-backed persistent KV prefix cache (empty = disabled).
    std::filesystem::path kv_cache_dir;
    std::uint64_t kv_cache_max_bytes = 8ULL << 30;
    std::optional<std::uint64_t> seed;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

struct SamplingPreset {
    float temperature       = 1.0F;
    std::int32_t top_k      = 64;
    float top_p             = 0.95F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Muse Glimmer 1.5 recommended defaults (matching generation_config.json).
inline constexpr ModelSamplingDefaults kMuseGlimmerSamplingDefaults{
    SamplingPreset{1.0F, 64, 0.95F, 0.0F, 0.0F, 0.0F},
    SamplingPreset{1.0F, 64, 0.95F, 0.0F, 0.0F, 0.0F},
};

struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

struct ResolvedSamplingParameters {
    float temperature       = 1.0F;
    std::int32_t top_k      = 64;
    float top_p             = 0.95F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ThinkingControlOptions {
    std::optional<std::uint32_t> budget;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    bool allow_disk_kv_cache              = true;
    ThinkingControlOptions thinking;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    std::uint32_t tool_name_max_length = 128;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

struct MessagePart {
    enum class Kind : std::uint8_t {
        Text,
        ImageUrl,
    };
    Kind kind = Kind::Text;
    std::string text;
    std::string image_url;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
    std::string name; // optional tool name for role==Tool
};

// Muse Glimmer 1.5 chat_template.jinja supports low (8), medium (32), high (256), xhigh (512, default).
// None/Minimal map cleanly to low when callers pass OpenAI/Anthropic minimal/off values.
enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "off";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

[[nodiscard]] constexpr std::optional<ReasoningEffort>
parse_reasoning_effort(std::string_view name) noexcept {
    if (name == "none" || name == "off") return ReasoningEffort::None;
    for (auto e : {ReasoningEffort::Minimal, ReasoningEffort::Low, ReasoningEffort::Medium,
                   ReasoningEffort::High, ReasoningEffort::XHigh, ReasoningEffort::Max}) {
        if (reasoning_effort_name(e) == name) {
            return e;
        }
    }
    return std::nullopt;
}

struct PromptOptions {
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    std::vector<std::string> tool_jsons;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidRequest,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t image_count   = 0;
    std::uint32_t image_tokens  = 0;
};

struct PromptPreparationStats {
    double seconds          = 0.0;
    double render_seconds   = 0.0;
    double tokenize_seconds = 0.0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested) : requested_(std::move(requested)) {}

    [[nodiscard]] bool requested() const { return requested_ && requested_(); }

private:
    std::function<bool()> requested_;
};

struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds         = 0.0;
    double first_token_seconds     = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend     = SpeculativeBackend::None;
    std::uint64_t rounds           = 0;
    std::uint64_t dflash_rounds    = 0;
    std::uint64_t lookup_rounds    = 0;
    std::uint64_t drafted_tokens   = 0;
    std::uint64_t accepted_tokens  = 0;
    std::uint64_t dflash_drafted   = 0;
    std::uint64_t dflash_accepted  = 0;
    std::uint64_t lookup_drafted   = 0;
    std::uint64_t lookup_accepted  = 0;
    std::uint64_t plain_steps      = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool applied                        = false;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    GenerationTimings timings;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
};

struct MemorySummary {
    int device                       = 0;
    std::uint32_t max_context        = 0;
    KvCacheStorage kv_cache          = KvCacheStorage::NVFP4;
    std::size_t device_total_bytes   = 0;
    std::size_t device_free_at_start = 0;
    std::size_t target_weight_bytes  = 0;
    std::size_t dflash_weight_bytes  = 0;
    std::size_t vision_weight_bytes  = 0;
    std::size_t state_bytes          = 0;
    std::size_t workspace_bytes      = 0;
    std::size_t host_pinned_bytes       = 0;
    std::uint32_t snapshot_slots        = 0;
    std::uint32_t snapshot_occupied     = 0;
    std::size_t ram_branch_budget_bytes = 0;
    std::size_t ram_branch_bytes        = 0;
    std::uint32_t ram_branch_max        = 0;
    std::uint32_t ram_branch_count      = 0;
    std::uint64_t disk_kv_max_bytes     = 0;
    std::uint64_t disk_kv_bytes         = 0;
    std::uint32_t disk_kv_entries       = 0;
};

struct RuntimeStats {
    std::uint64_t requests                = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;
    double prefill_seconds                = 0.0;
    double decode_seconds                 = 0.0;
    std::uint64_t dflash_rounds              = 0;
    std::uint64_t dflash_drafted_tokens      = 0;
    std::uint64_t dflash_accepted_tokens     = 0;
    std::uint64_t lookup_rounds              = 0;
    std::uint64_t lookup_drafted_tokens      = 0;
    std::uint64_t lookup_accepted_tokens     = 0;
    double accepted_tokens_per_round_dflash  = 0.0;
    double accepted_tokens_per_round_lookup  = 0.0;
    std::uint64_t snapshot_restores          = 0;
    std::uint32_t waiting_requests           = 0;
    bool active_request                      = false;
};

class StartupError final : public std::runtime_error {
public:
    explicit StartupError(std::string message, int exit_code = 2)
        : std::runtime_error(std::move(message)), exit_code_(exit_code) {}

    [[nodiscard]] int exit_code() const noexcept { return exit_code_; }

private:
    int exit_code_;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::filesystem::path model_dir;
    double load_seconds                = 0.0;
    std::uint64_t bytes_read           = 0;
    std::uint64_t host_to_device_bytes = 0;
};

}  // namespace mengine
