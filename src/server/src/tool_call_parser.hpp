// Internal: OpenAI & Anthropic tool calling parsers, incremental streaming
// tool-call tag parser, tool-call GBNF generator, multimodal base64 data-URI
// validator (zero-SSRF), and logprob JSON formatters. Pure functions.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "chat/tool_format_hermes.hpp"
#include "json_schema_gbnf.hpp"
#include "openai.hpp"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/error.hpp"
#include "sonder/inference/json.hpp"

namespace sonder::inference::server::detail {

// Strict multimodal security limits (base64 data URIs only — zero SSRF).
inline constexpr std::size_t kMaxImageDecodedBytes = 16u * 1024u * 1024u;
inline constexpr std::size_t kMaxImagesPerRequest = 8u;
inline constexpr std::size_t kMaxToolsPerRequest = 128u;

// True for 1..128 bytes without ASCII control characters (< 0x20 or 0x7F).
[[nodiscard]] bool is_valid_tool_call_id(std::string_view id) noexcept;

// True for image/png, image/jpeg, image/webp, image/gif.
[[nodiscard]] bool is_supported_image_mime(std::string_view mime) noexcept;

// Strict RFC 4648 base64 decoder (no whitespace/invalid chars, valid padding,
// non-empty, decoded length <= max_decoded_bytes).
[[nodiscard]] std::variant<std::vector<std::uint8_t>, ApiError> decode_strict_base64(
    std::string_view b64, std::size_t max_decoded_bytes, std::string_view param);

[[nodiscard]] std::string encode_base64(std::span<const std::uint8_t> bytes);

// Parses a data:image/<png|jpeg|webp|gif>;base64,... URI. Strictly rejects
// http://, https://, file://, and any non-allowlisted URI with 400 invalid_request.
[[nodiscard]] std::variant<MediaContent, ApiError> parse_data_image_uri(std::string_view url, std::string_view param);

// Parses an Anthropic {"type":"image","source":{"type":"base64",...}} block.
// Strictly rejects source.type != "base64" (zero SSRF).
[[nodiscard]] std::variant<MediaContent, ApiError> parse_anthropic_image_block(const json::Object& block,
                                                                               std::string_view param);

// Parses OpenAI Chat Completions `tools` (or flat `/v1/responses` function tool
// entries when `allow_flat_responses_format` is true).
[[nodiscard]] std::optional<ApiError> parse_openai_tools(const json::Value& value, std::vector<ToolDefinition>& out,
                                                         bool allow_flat_responses_format = false);

// Parses OpenAI `tool_choice` ("auto" | "none" | "required" | {"type":"function",...}).
[[nodiscard]] std::optional<ApiError> parse_openai_tool_choice(const json::Value& value,
                                                               const std::vector<ToolDefinition>& tools,
                                                               ToolChoice& out,
                                                               bool allow_flat_responses_format = false);

// Parses assistant message `tool_calls` array.
[[nodiscard]] std::optional<ApiError> parse_openai_message_tool_calls(const json::Value& value,
                                                                      std::vector<ToolCall>& out,
                                                                      std::string_view param);

// Parses Anthropic `/v1/messages` `tools` and `tool_choice`.
[[nodiscard]] std::optional<ApiError> parse_anthropic_tools(const json::Value& value, std::vector<ToolDefinition>& out);
[[nodiscard]] std::optional<ApiError> parse_anthropic_tool_choice(const json::Value& value,
                                                                  const std::vector<ToolDefinition>& tools,
                                                                  ToolChoice& out);

struct PreparedStructuredGrammar {
    std::shared_ptr<const CompiledGrammar> compiled;
    std::string grammar;
};

// Shared structured-grammar resolution helper used by both Chat and Responses handlers.
// Handles json_object, json_schema, explicit raw GBNF grammar, and forced tool_call synthesis.
[[nodiscard]] Result<PreparedStructuredGrammar> resolve_structured_grammar(
    std::string_view schema_param_prefix,
    std::string_view explicit_grammar,
    const std::optional<std::string>& response_format_type,
    const std::optional<json::Value>& pending_response_schema,
    const std::optional<std::string>& response_format_schema,
    const std::vector<ToolDefinition>& tools,
    const std::optional<ToolChoice>& tool_choice,
    bool backend_supports_structured_output,
    bool backend_native_tools,
    std::string_view backend_name,
    std::string_view tokenizer_identity,
    CompiledGrammarCache* cache = nullptr,
    const StructuredGrammarEngine& engine = default_structured_grammar_engine());

// Spec-compliant OpenAI logprobs JSON formatters.
[[nodiscard]] json::Object chat_token_logprob_json(const TokenLogprob& lp);
[[nodiscard]] json::Object chat_logprobs_json(const std::vector<TokenLogprob>& logprobs);
[[nodiscard]] json::Object completion_logprobs_json(const std::vector<TokenLogprob>& logprobs,
                                                    std::size_t base_offset = 0);

}  // namespace sonder::inference::server::detail
