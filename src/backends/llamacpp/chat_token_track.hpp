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
// Cost: per event, an append of the released bytes plus one id per byte (two small buffers that
// are emptied every time the adapter has taken everything, so they hold a token or two in steady
// state; a long hold by the stop filter or the budget gate keeps those bytes until delivered).
// Take copies the chunk's ids into a reused buffer. No allocation in steady state, no per-byte
// branches beyond the copy and one memcmp per chunk.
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
    //
    // The token's raw piece is text.size() + utf8_pending_bytes - (pending after the previous
    // event) bytes long (the identity BudgetTokenGate uses), and starts at the raw offset where the
    // previous piece ended. Its id is placed on that byte once the byte is released (at once, or
    // when a held UTF-8 character completes). An empty piece carries no id, as upstream.
    void OnEvent(std::int32_t token, std::string_view text, std::size_t utf8_pending_bytes) {
        if (desynced_) return;
        if (token < 0) {
            // The runtime's UTF-8 tail flush: the held bytes come out, the counters realign.
            Append(text);
            ApplyMarks();
            raw_total_ = released_total_;
            prev_pending_ = 0;
            return;
        }
        const auto raw_len = static_cast<std::int64_t>(text.size()) + static_cast<std::int64_t>(utf8_pending_bytes) -
                             static_cast<std::int64_t>(prev_pending_);
        if (raw_len < 0) {
            Desync();
            return;
        }
        const std::uint64_t start = raw_total_;
        raw_total_ += static_cast<std::uint64_t>(raw_len);
        Append(text);
        if (raw_len > 0) open_marks_.emplace_back(start, token);
        ApplyMarks();
        prev_pending_ = utf8_pending_bytes;
        if (raw_total_ - released_total_ != utf8_pending_bytes) Desync();
    }

    // Bytes delivered without a sampled event (the budget closer, restored stop-filter text): the
    // first byte carries `token`, the rest kChatNoToken. Precondition: a character boundary (no
    // UTF-8 bytes pending, no token start waiting for its byte), as the backend calls it; a call
    // anywhere else would put the bytes before the held ones, so it desyncs the track instead.
    void AppendInjected(std::int32_t token, std::string_view piece) {
        if (desynced_ || piece.empty()) return;
        if (!AtCharBoundary()) {
            Desync();
            return;
        }
        const std::size_t at = bytes_.size();
        Append(piece);
        ids_[at] = token;
        raw_total_ += piece.size();
    }

    // A token sequence injected as text (the budget closer's segments). `text` always goes in as
    // is; the ids are placed per token wherever the pieces `piece(token, out)` renders line up with
    // it (false = no piece for that token):
    //   * from the front, piece by piece, then from the back over the tokens the front pass did not
    //     reach, so one bad piece in the middle costs only the ids it covers ("</think>" keeps its
    //     id when the "\n" before it has no piece);
    //   * a piece with a leading space the text lacks matches without it: the space a tokenizer with
    //     add_space_prefix (SPM) puts before every raw-text fragment (the first one, and each one
    //     after a special token) is not in the text. A piece that is only that space, like an
    //     empty piece, carries no id.
    // When the pieces do not cover `text` exactly (a token without a piece, or pieces that spell
    // something else), the bytes they do not cover get kChatNoToken and ids_lost() turns true, so
    // the adapter can report it on a parser that matches by id instead of the miss being silent.
    // Precondition as AppendInjected (desyncs otherwise).
    template <class PieceFn>
    void AppendInjectedTokens(std::string_view text, std::span<const std::int32_t> tokens, PieceFn&& piece) {
        if (desynced_ || text.empty()) return;
        if (!AtCharBoundary()) {
            Desync();
            return;
        }
        const std::size_t n = tokens.size();
        std::vector<std::string> pieces(n);
        std::vector<char> have(n, 0);
        for (std::size_t i = 0; i < n; ++i) have[i] = piece(tokens[i], pieces[i]) ? 1 : 0;
        // Offsets within `text` of each placed id. Front marks lie below `lo`, back marks at or
        // above it, so no two land on the same byte.
        std::vector<std::pair<std::size_t, std::int32_t>> marks;
        marks.reserve(n);
        std::size_t lo = 0;
        std::size_t hi = text.size();
        const auto fits = [&](std::string_view p, std::size_t at) {
            return p.size() <= hi - at && text.compare(at, p.size(), p) == 0;
        };
        std::size_t i = 0;
        for (; i < n && have[i] != 0; ++i) {
            std::string_view p = pieces[i];
            if (!fits(p, lo)) {
                if (p.empty() || p.front() != ' ' || !fits(p.substr(1), lo)) break;
                p.remove_prefix(1);
            }
            if (!p.empty()) marks.emplace_back(lo, tokens[i]);
            lo += p.size();
        }
        std::size_t j = n;
        for (; j > i && have[j - 1] != 0; --j) {
            std::string_view p = pieces[j - 1];
            if (p.size() > hi - lo || !fits(p, hi - p.size())) {
                if (p.empty() || p.front() != ' ') break;
                p.remove_prefix(1);
                if (p.size() > hi - lo || !fits(p, hi - p.size())) break;
            }
            hi -= p.size();
            if (!p.empty()) marks.emplace_back(hi, tokens[j - 1]);
        }
        const std::size_t at = bytes_.size();
        Append(text);
        for (const auto& [offset, id] : marks) ids_[at + offset] = id;
        raw_total_ += text.size();
        if (i != j || lo != hi) ids_lost_ = true;
    }

    // Drops everything recorded and not yet taken (the bytes a budget trip discards) and starts
    // counting afresh, as a new Generate call does. A desync stays: the parser already got text
    // without ids.
    void DiscardUndelivered() noexcept {
        bytes_.clear();
        ids_.clear();
        open_marks_.clear();
        head_ = 0;
        raw_total_ = 0;
        released_total_ = 0;
        prev_pending_ = 0;
    }

    // The ids of the next text.size() recorded bytes, which must equal `text`. Empty when the
    // track is desynced (now or earlier): too few bytes recorded, or different bytes. The span
    // stays valid until the next Take.
    std::span<const std::int32_t> Take(std::string_view text) {
        if (desynced_) return {};
        if (text.empty()) {
            out_.clear();
            return {};
        }
        const std::size_t avail = bytes_.size() - head_;
        if (avail < text.size() || std::string_view(bytes_).compare(head_, text.size(), text) != 0) {
            Desync();
            return {};
        }
        out_.assign(ids_.begin() + static_cast<std::ptrdiff_t>(head_),
                    ids_.begin() + static_cast<std::ptrdiff_t>(head_ + text.size()));
        head_ += text.size();
        Compact();
        return out_;
    }

    [[nodiscard]] bool desynced() const noexcept { return desynced_; }
    // Some injected bytes went in without the ids of the tokens behind them (AppendInjectedTokens
    // could not line every piece up). Sticky, like a desync: the parser already got those bytes.
    [[nodiscard]] bool ids_lost() const noexcept { return ids_lost_; }

private:
    [[nodiscard]] bool AtCharBoundary() const noexcept { return prev_pending_ == 0 && open_marks_.empty(); }

    // Strong guarantee: bytes_ and ids_ keep equal sizes if either growth throws (std::string's
    // append has no effect when it throws; shrinking ids_ back does not reallocate).
    void Append(std::string_view text) {
        const std::size_t old_ids = ids_.size();
        ids_.resize(old_ids + text.size(), kChatNoToken);
        try {
            bytes_.append(text.data(), text.size());
        } catch (...) {
            ids_.resize(old_ids);
            throw;
        }
        released_total_ += text.size();
    }

    // Places each open token id whose first byte is now released. Marks are in raw-offset order.
    void ApplyMarks() {
        std::size_t done = 0;
        for (; done < open_marks_.size() && open_marks_[done].first < released_total_; ++done) {
            const std::uint64_t back = released_total_ - open_marks_[done].first;  // >= 1
            if (back > bytes_.size() - head_) {
                // The byte was released and taken already: cannot happen with the runtime's
                // events (a mark is placed in the event that releases its byte).
                Desync();
                return;
            }
            ids_[bytes_.size() - static_cast<std::size_t>(back)] = open_marks_[done].second;
        }
        open_marks_.erase(open_marks_.begin(), open_marks_.begin() + static_cast<std::ptrdiff_t>(done));
    }

    // Drops the taken prefix: always once everything is taken (the usual case, so buffers stay at
    // a token or two), and when the taken prefix is at least half of a large buffer.
    void Compact() {
        if (head_ == bytes_.size()) {
            bytes_.clear();
            ids_.clear();
            head_ = 0;
        } else if (head_ >= kCompactBytes && head_ * 2 >= bytes_.size()) {
            bytes_.erase(0, head_);
            ids_.erase(ids_.begin(), ids_.begin() + static_cast<std::ptrdiff_t>(head_));
            head_ = 0;
        }
    }

    void Desync() noexcept {
        desynced_ = true;
        bytes_.clear();
        ids_.clear();
        open_marks_.clear();
        head_ = 0;
    }

    static constexpr std::size_t kCompactBytes = 4096;

    std::string bytes_;                // released bytes; [head_, size) not taken yet
    std::vector<std::int32_t> ids_;    // parallel to bytes_
    std::size_t head_ = 0;
    std::vector<std::pair<std::uint64_t, std::int32_t>> open_marks_;  // (raw offset, id), not released yet
    std::uint64_t raw_total_ = 0;      // raw piece bytes of the events since the last discard
    std::uint64_t released_total_ = 0; // bytes appended since the last discard
    std::size_t prev_pending_ = 0;     // utf8_pending_bytes after the previous event
    std::vector<std::int32_t> out_;    // backing store of Take's span
    bool desynced_ = false;
    bool ids_lost_ = false;            // see ids_lost()
};

}  // namespace sonder::inference::llamacpp_detail
