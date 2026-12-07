// Internal: the sampled token ids behind the text the chat parser sees (SI #235, design
// wf/si-pin-token-ids-design-2026-12-07.md section 4.1).
//
// The upstream chat parsers match special tags (qwen3-coder "<tool_call>", "</think>", gpt-oss
// channels, Gemma 4 "<|tool_call>", ...) by token id, not by text: a plain-text spelling of a tag
// stays text. Upstream's server therefore feeds the parser `text + per-byte ids`, every sampled
// token's id on the first byte of its piece and LLAMA_TOKEN_NULL on the rest
// (common_chat_input::append(piece, token)). run_tokens delivers only text, through a budget gate
// and a stop filter that delay bytes, so this side channel records every TokenEvent before the
// gate and hands the chat adapter the ids of exactly the bytes each delivered chunk carries.
//
// Header-only, no llama.cpp include. kChatNoToken equals LLAMA_TOKEN_NULL (chat_format.cpp
// asserts that) and Token is std::int32_t like llama_token.
//
// Ownership: owns its byte and id buffers. Thread affinity: one thread at a time, not internally
// synchronised. run_tokens feeds it from the generation callback and the chat adapter takes from
// it inside the same callback, then run_tokens' resume step (after Generate returned) injects the
// budget closer; those hand-overs are sequential. Copyable and movable as a value type, but the
// backend keeps a raw pointer to the instance its ChatStreamChunkAdapter owns, so that instance must
// not move while a generation runs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sonder::inference::llamacpp_detail {

inline constexpr std::int32_t kChatNoToken = -1;  // == LLAMA_TOKEN_NULL

class ChatTokenTrack {
public:
    // One lc::TokenEvent, before any gate or filter: `token` is the sampled id (< 0 for the
    // runtime's end-of-generation UTF-8 flush), `text` what the event released and
    // `utf8_pending_bytes` the incomplete UTF-8 bytes still held after it.
    void OnEvent(std::int32_t token, std::string_view text, std::size_t utf8_pending_bytes) {
        (void)token;
        (void)text;
        (void)utf8_pending_bytes;
    }
    // Bytes delivered without a sampled event (the budget closer, restored stop-filter text): the
    // first byte carries `token`, the rest kChatNoToken.
    void AppendInjected(std::int32_t token, std::string_view piece) {
        (void)token;
        (void)piece;
    }
    // A token sequence injected as text (the budget closer's segments): when the pieces `piece`
    // renders for `tokens` spell `text` exactly, each token is recorded as AppendInjected(token,
    // piece); otherwise `text` goes in whole with the first token's id (kChatNoToken if none) on
    // its first byte. `piece(token, out)` returns false when it has no piece for the token.
    template <class PieceFn>
    void AppendInjectedTokens(std::string_view text, std::span<const std::int32_t> tokens, PieceFn&& piece) {
        (void)text;
        (void)tokens;
        (void)piece;
    }
    // Drops everything recorded and not yet taken (the bytes a budget trip discards) and starts
    // counting afresh, as a new Generate call does.
    void DiscardUndelivered() noexcept {}
    // The ids of the next text.size() recorded bytes, which must equal `text`. Empty when the
    // track is desynced (now or earlier): too few bytes recorded, or different bytes. The span
    // stays valid until the next Take.
    std::span<const std::int32_t> Take(std::string_view text) {
        (void)text;
        return {};
    }
    [[nodiscard]] bool desynced() const noexcept { return desynced_; }

private:
    bool desynced_ = false;
};

}  // namespace sonder::inference::llamacpp_detail
