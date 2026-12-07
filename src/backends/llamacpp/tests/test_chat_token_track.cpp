// ChatTokenTrack (SI #235): per-byte token ids for the chat parser, recorded from the runtime's
// TokenEvents (driven through its own PushTokenPiece / FlushUtf8Tail helpers) and handed out per
// delivered chunk. The reference is upstream's common_chat_input::append(piece, token): the
// token's id on its piece's first byte, -1 (LLAMA_TOKEN_NULL) on the others, empty pieces skipped.
// No model weights.
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat_token_track.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include <doctest/doctest.h>

using sonder::inference::llamacpp_detail::ChatTokenTrack;
using sonder::inference::llamacpp_detail::kChatNoToken;
namespace lc = sonder::backends::llamacpp;

namespace {

struct Piece {
    std::int32_t token;
    std::string bytes;
};

// What upstream's server would feed the parser for these sampled pieces.
std::vector<std::int32_t> ReferenceIds(const std::vector<Piece>& pieces) {
    std::vector<std::int32_t> ids;
    for (const Piece& p : pieces) {
        if (p.bytes.empty()) continue;
        ids.push_back(p.token);
        ids.insert(ids.end(), p.bytes.size() - 1, kChatNoToken);
    }
    return ids;
}

std::string Concat(const std::vector<Piece>& pieces) {
    std::string s;
    for (const Piece& p : pieces) s += p.bytes;
    return s;
}

// Feeds the pieces to `track` exactly as run_tokens sees them: each through the runtime's UTF-8
// buffer (one TokenEvent per sampled token), then the end-of-generation tail flush (token -1).
// Returns the concatenated event text (what the gate receives).
std::string Drive(ChatTokenTrack& track, const std::vector<Piece>& pieces, bool flush = true) {
    std::string released;
    lc::Utf8StreamBuffer utf8;
    const lc::TokenCallback on_token = [&](const lc::TokenEvent& ev) {
        track.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
        released += ev.text;
        return true;
    };
    std::int32_t index = 0;
    for (const Piece& p : pieces) {
        lc::TokenEvent ev;
        ev.token = p.token;
        ev.index = index++;
        lc::PushTokenPiece(utf8, p.bytes, ev);
        on_token(ev);
    }
    if (flush) lc::FlushUtf8Tail(utf8, &on_token, index);
    return released;
}

std::vector<std::int32_t> ToVector(std::span<const std::int32_t> s) { return {s.begin(), s.end()}; }

constexpr std::int32_t N = kChatNoToken;

}  // namespace

TEST_CASE("chat token track: every token's id lands on its piece's first byte") {
    ChatTokenTrack track;
    const std::vector<Piece> pieces = {{5, "ab"}, {151668, "</think>"}, {7, "\n\n"}, {8, "x"}};
    const std::string text = Drive(track, pieces);
    REQUIRE(text == Concat(pieces));
    const std::vector<std::int32_t> ids = ToVector(track.Take(text));
    CHECK(ids == ReferenceIds(pieces));
    CHECK(ids == std::vector<std::int32_t>{5, N, 151668, N, N, N, N, N, N, N, 7, N, 8});
    CHECK_FALSE(track.desynced());
}

TEST_CASE("chat token track: a character split across tokens keeps each token's id") {
    ChatTokenTrack track;
    // U+00E9 as two pieces, the second also carrying "x".
    const std::vector<Piece> pieces = {{7, "\xC3"}, {8, "\xA9x"}};
    const std::string text = Drive(track, pieces);
    REQUIRE(text == "\xC3\xA9x");
    CHECK(ToVector(track.Take(text)) == std::vector<std::int32_t>{7, 8, N});
}

TEST_CASE("chat token track: a special followed by a held multibyte character") {
    ChatTokenTrack track;
    // U+65E5 split 1 + 2 bytes right after the tag: the tag is released at once, the character
    // two events later, and the held token keeps its own id.
    const std::vector<Piece> pieces = {{9, "</think>"}, {10, "\xE6"}, {11, "\x97\xA5"}, {12, "!"}};
    const std::string text = Drive(track, pieces);
    CHECK(ToVector(track.Take(text)) == ReferenceIds(pieces));
    CHECK(ReferenceIds(pieces) == std::vector<std::int32_t>{9, N, N, N, N, N, N, N, 10, 11, N, 12});
}

TEST_CASE("chat token track: chunks that cut across tokens get the matching ids") {
    ChatTokenTrack track;
    const std::vector<Piece> pieces = {{1, "abc"}, {2, "def"}, {3, "g"}};
    Drive(track, pieces);
    // The gate and the stop filter re-chunk the bytes; ids follow the bytes, not the events.
    CHECK(ToVector(track.Take("ab")) == std::vector<std::int32_t>{1, N});
    CHECK(ToVector(track.Take("cd")) == std::vector<std::int32_t>{N, 2});
    CHECK(ToVector(track.Take("efg")) == std::vector<std::int32_t>{N, N, 3});
    CHECK_FALSE(track.desynced());
    // Interleaved: a chunk is taken before later events arrive.
    ChatTokenTrack t2;
    t2.OnEvent(1, "abc", 0);
    CHECK(ToVector(t2.Take("a")) == std::vector<std::int32_t>{1});
    t2.OnEvent(2, "de", 0);
    CHECK(ToVector(t2.Take("bcd")) == std::vector<std::int32_t>{N, N, 2});
    CHECK(ToVector(t2.Take("e")) == std::vector<std::int32_t>{N});
    CHECK_FALSE(t2.desynced());
}

TEST_CASE("chat token track: a budget trip discards the undelivered tail and injects the closer with ids") {
    ChatTokenTrack track;
    // Phase 1: "abc</th" sampled; the gate delivered "abc" and withheld "</th" (dropped at the trip),
    // and a character was still open in the UTF-8 buffer.
    track.OnEvent(1, "abc", 0);
    track.OnEvent(2, "</th", 0);
    track.OnEvent(3, "", 1);
    CHECK(ToVector(track.Take("abc")) == std::vector<std::int32_t>{1, N, N});
    track.DiscardUndelivered();
    // The closer: "\n" and "</think>" and "\n\n" as three tokens.
    track.AppendInjected(198, "\n");
    track.AppendInjected(151668, "</think>");
    track.AppendInjected(271, "\n\n");
    CHECK(ToVector(track.Take("\n</think>\n\n")) == std::vector<std::int32_t>{198, 151668, N, N, N, N, N, N, N, 271, N});
    // Phase 2 starts a fresh Generate: a fresh UTF-8 buffer, so pending bytes count from 0 again.
    const std::vector<Piece> answer = {{40, "\xC3"}, {41, "\xA9"}, {42, "ok"}};
    const std::string text = Drive(track, answer);
    CHECK(ToVector(track.Take(text)) == ReferenceIds(answer));
    CHECK_FALSE(track.desynced());
}

TEST_CASE("chat token track: AppendInjected puts its id on the first byte only") {
    ChatTokenTrack track;
    track.AppendInjected(kChatNoToken, "restored ");
    track.AppendInjected(77, "\n</think>\n\n");
    CHECK(ToVector(track.Take("restored \n")) == std::vector<std::int32_t>{N, N, N, N, N, N, N, N, N, 77});
    CHECK(ToVector(track.Take("</think>\n\n")) == std::vector<std::int32_t>(10, N));
}

TEST_CASE("chat token track: per-token closer pieces are recorded when they spell the segment") {
    const auto piece_of = [](std::int32_t tok, std::string& out) {
        switch (tok) {
            case 1: out = "\n"; return true;
            case 2: out = "</think>"; return true;
            case 3: out = "\n\n"; return true;
            default: return false;
        }
    };
    {
        ChatTokenTrack track;
        const std::int32_t toks[] = {1, 2, 3};
        track.AppendInjectedTokens("\n</think>\n\n", toks, piece_of);
        CHECK(ToVector(track.Take("\n</think>\n\n")) == std::vector<std::int32_t>{1, 2, N, N, N, N, N, N, N, 3, N});
    }
    {
        // A token without a piece in the middle: the ids before it (front pass) and after it (back
        // pass) are still placed, only its own bytes go without, and the loss is reported.
        ChatTokenTrack track;
        const std::int32_t toks[] = {1, 9, 3};
        track.AppendInjectedTokens("\n</think>\n\n", toks, piece_of);
        CHECK(ToVector(track.Take("\n</think>\n\n")) == std::vector<std::int32_t>{1, N, N, N, N, N, N, N, N, 3, N});
        CHECK(track.ids_lost());
        CHECK_FALSE(track.desynced());
    }
    {
        // No tokens at all: the bytes go in without ids, which is a loss.
        ChatTokenTrack track;
        track.AppendInjectedTokens("abc", std::span<const std::int32_t>{}, piece_of);
        CHECK(ToVector(track.Take("abc")) == std::vector<std::int32_t>{N, N, N});
        CHECK(track.ids_lost());
    }
    {
        ChatTokenTrack track;
        const std::int32_t toks[] = {1, 2, 3};
        track.AppendInjectedTokens("\n</think>\n\n", toks, piece_of);
        CHECK_FALSE(track.ids_lost());
    }
}

TEST_CASE("chat token track: closer pieces with an SPM space prefix or a failed piece still place </think>") {
    // An add_space_prefix (SPM) tokenizer puts a space before every raw-text fragment, the first
    // and each one after a special token: "\n</think>\n\n" comes back as " \n", "</think>",
    // " \n\n" (or as a lone " " token before byte tokens). The text has no such space.
    constexpr std::int32_t kTh = 151668;
    {
        const auto piece_of = [](std::int32_t tok, std::string& out) {
            switch (tok) {
                case 1: out = " \n"; return true;
                case kTh: out = "</think>"; return true;
                case 3: out = " \n\n"; return true;
                default: return false;
            }
        };
        ChatTokenTrack track;
        const std::int32_t toks[] = {1, kTh, 3};
        track.AppendInjectedTokens("\n</think>\n\n", toks, piece_of);
        CHECK(ToVector(track.Take("\n</think>\n\n")) == std::vector<std::int32_t>{1, kTh, N, N, N, N, N, N, N, 3, N});
        CHECK_FALSE(track.ids_lost());
        CHECK_FALSE(track.desynced());
    }
    {
        // A lone prefix-space token renders as nothing the text has: no id, no loss.
        const auto piece_of = [](std::int32_t tok, std::string& out) {
            switch (tok) {
                case 29871: out = " "; return true;
                case 13: out = "\n"; return true;
                case kTh: out = "</think>"; return true;
                default: return false;
            }
        };
        ChatTokenTrack track;
        const std::int32_t toks[] = {29871, 13, kTh, 29871, 13, 13};
        track.AppendInjectedTokens("\n</think>\n\n", toks, piece_of);
        CHECK(ToVector(track.Take("\n</think>\n\n")) == std::vector<std::int32_t>{13, kTh, N, N, N, N, N, N, N, 13, 13});
        CHECK_FALSE(track.ids_lost());
    }
    {
        // TokenToPiece fails for the first token: the back pass still gives "</think>" its id (it
        // used to get none, the whole segment carrying only the first token's id), and the bytes
        // nobody covers are a reported loss rather than a silent one.
        const auto piece_of = [](std::int32_t tok, std::string& out) {
            switch (tok) {
                case kTh: out = "</think>"; return true;
                case 3: out = " \n\n"; return true;
                default: return false;
            }
        };
        ChatTokenTrack track;
        const std::int32_t toks[] = {1, kTh, 3};
        track.AppendInjectedTokens("\n</think>\n\n", toks, piece_of);
        CHECK(ToVector(track.Take("\n</think>\n\n")) == std::vector<std::int32_t>{N, kTh, N, N, N, N, N, N, N, 3, N});
        CHECK(track.ids_lost());
        CHECK_FALSE(track.desynced());
    }
    {
        // Pieces that spell something else entirely: no id is guessed, the loss is reported.
        const auto piece_of = [](std::int32_t, std::string& out) {
            out = "zz";
            return true;
        };
        ChatTokenTrack track;
        const std::int32_t toks[] = {1, 2};
        track.AppendInjectedTokens("\n</think>", toks, piece_of);
        CHECK(ToVector(track.Take("\n</think>")) == std::vector<std::int32_t>(9, N));
        CHECK(track.ids_lost());
    }
}

TEST_CASE("chat token track: injecting while a character is held desyncs instead of misplacing bytes") {
    {
        ChatTokenTrack track;
        track.OnEvent(1, "a", 0);
        track.OnEvent(2, "", 1);  // one byte of a character held
        track.AppendInjected(3, "x");
        CHECK(track.desynced());
        CHECK(track.Take("a").empty());
    }
    {
        ChatTokenTrack track;
        track.OnEvent(1, "", 2);
        const std::int32_t toks[] = {5};
        track.AppendInjectedTokens("y", toks, [](std::int32_t, std::string& out) {
            out = "y";
            return true;
        });
        CHECK(track.desynced());
    }
    {
        // After a discard (the trip) the counters are on a boundary again.
        ChatTokenTrack track;
        track.OnEvent(1, "", 1);
        track.DiscardUndelivered();
        track.AppendInjected(3, "x");
        CHECK_FALSE(track.desynced());
        CHECK(ToVector(track.Take("x")) == std::vector<std::int32_t>{3});
    }
}

TEST_CASE("chat token track: different bytes or too few bytes desync it for good") {
    {
        ChatTokenTrack track;
        track.OnEvent(1, "ab", 0);
        CHECK(track.Take("zz").empty());
        CHECK(track.desynced());
        CHECK(track.Take("ab").empty());  // sticky
        track.OnEvent(2, "cd", 0);
        CHECK(track.Take("cd").empty());
    }
    {
        ChatTokenTrack track;
        track.OnEvent(1, "ab", 0);
        CHECK(track.Take("abc").empty());
        CHECK(track.desynced());
    }
    {
        // An event whose pending count goes down by more than it released cannot come from the
        // runtime's UTF-8 buffer.
        ChatTokenTrack track;
        track.OnEvent(1, "", 2);
        track.OnEvent(2, "", 0);
        CHECK(track.desynced());
    }
    {
        // Nothing recorded at all (the track was never fed): the first chunk desyncs.
        ChatTokenTrack track;
        CHECK(track.Take("x").empty());
        CHECK(track.desynced());
    }
}

TEST_CASE("chat token track: the end-of-generation UTF-8 flush keeps the open token's id") {
    ChatTokenTrack track;
    // max_tokens ends the run inside a character: the runtime flushes the open bytes as token -1.
    const std::vector<Piece> pieces = {{1, "a"}, {2, "\xE2\x82"}};
    const std::string text = Drive(track, pieces, /*flush=*/true);
    REQUIRE(text == "a\xE2\x82");
    CHECK(ToVector(track.Take(text)) == std::vector<std::int32_t>{1, 2, N});
    CHECK_FALSE(track.desynced());
    // The counters are back on a character boundary: a following event lines up again.
    track.OnEvent(3, "z", 0);
    CHECK(ToVector(track.Take("z")) == std::vector<std::int32_t>{3});
}

TEST_CASE("chat token track: random pieces match upstream's per-byte ids under random chunking") {
    std::mt19937 rng(0x5A235u);
    const std::string alphabet[] = {"a", "b", "<", ">", "/", "\n", "\xC3", "\xA9", "\xE6", "\x97", "\xA5", "\xF0",
                                    "\x9F", "\x98", "\x80", "\xFF", ""};
    for (int round = 0; round < 200; ++round) {
        std::vector<Piece> pieces;
        const int n = 1 + static_cast<int>(rng() % 24u);
        for (int i = 0; i < n; ++i) {
            Piece p;
            p.token = 1000 + i;
            const int len = static_cast<int>(rng() % 4u);
            for (int k = 0; k < len; ++k) p.bytes += alphabet[rng() % std::size(alphabet)];
            pieces.push_back(std::move(p));
        }
        ChatTokenTrack track;
        const std::string text = Drive(track, pieces);
        REQUIRE(text == Concat(pieces));
        const std::vector<std::int32_t> want = ReferenceIds(pieces);
        std::vector<std::int32_t> got;
        std::size_t pos = 0;
        while (pos < text.size()) {
            const std::size_t len = std::min<std::size_t>(text.size() - pos, 1u + rng() % 5u);
            const std::span<const std::int32_t> ids = track.Take(std::string_view(text).substr(pos, len));
            REQUIRE(ids.size() == len);
            got.insert(got.end(), ids.begin(), ids.end());
            pos += len;
        }
        CAPTURE(round);
        CHECK(got == want);
        CHECK_FALSE(track.desynced());
    }
}
