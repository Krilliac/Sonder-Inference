// Hardening of the chat_format seam before any request path uses it (PR3 prerequisites 2-6 in
// docs/design/NAT-02-abort-barrier.md section 5):
//   - request byte and nesting limits (ValidateChatFmtRequest), at the limit, one past it, and
//     100k levels deep (both builds for the validator, PlanChat with the templates built);
//   - no request text on stderr from the JSON-schema converter's incomplete-conversion warning;
//   - ChatFmtStream::Finish reports what it could not deliver instead of returning Ok;
//   - ChatFmtStream::Feed's upstream parse count stays bounded over a 64 KiB response;
//   - PlanChat keeps the model alive against a concurrent Unload (deterministic, no sleeps);
//   - G0028: the seam barrier (MergeChatFmtPromptParts) and layer 1, the literal-marker allowlist
//     (ChatFmtMarkerFilter): template text yields only the control tokens the template writes
//     verbatim (plus BOS / EOS).
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include "chat_format_test_util.hpp"
#include "request_guards.hpp"
#include <doctest/doctest.h>

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
// Upstream common/ headers, external directories set by tests/CMakeLists.txt: the converter and the
// log threshold, for the SI patch 0002 check.
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "json.h"
#include "log.h"
#endif

using namespace chat_format_test;

namespace {

ChatFmtRequest OneUserTurn() {
    ChatFmtRequest r;
    r.messages = {{"user", "Tell me about Paris.", "", {}, "", ""}};
    r.extract_reasoning = true;
    return r;
}

// `depth` nested JSON objects: {"k":{"k":...{"k":"SECRET-MARK"}...}}.
std::string NestedObjects(std::size_t depth) {
    std::string s;
    s.reserve(depth * 6 + 16);
    for (std::size_t i = 0; i < depth; ++i) s += "{\"k\":";
    s += "\"SECRET-MARK\"";
    s.append(depth, '}');
    return s;
}

// `depth` nested arrays: [[[...]]].
std::string NestedArrays(std::size_t depth) { return std::string(depth, '[') + std::string(depth, ']'); }

void CheckRejectedWithoutEcho(const Status& s) {
    CHECK(s.code == ErrorCode::kInvalidArgument);
    CHECK(s.message.size() <= kMaxErrorMessageBytes);
    CHECK(s.message.find("SECRET") == std::string::npos);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Prerequisite 2: request limits (validator, both builds)
// ---------------------------------------------------------------------------------------------

TEST_CASE("chat_format limits: JSON nesting depth at the limit, one past it, and 100k deep") {
    struct Site {
        const char* name;
        void (*set)(ChatFmtRequest&, const std::string&);
    };
    const Site sites[] = {
        {"tool parameters", [](ChatFmtRequest& r, const std::string& j) { r.tools = {{"f", "d", j}}; }},
        {"tool-call arguments",
         [](ChatFmtRequest& r, const std::string& j) {
             ChatFmtMessage a;
             a.role = "assistant";
             a.tool_calls = {{"abc123def", "f", j}};
             r.messages.push_back(a);
         }},
        {"json_schema", [](ChatFmtRequest& r, const std::string& j) { r.json_schema = j; }},
    };
    for (const Site& site : sites) {
        const std::string site_name = site.name;
        CAPTURE(site_name);
        for (const bool arrays : {false, true}) {
            CAPTURE(arrays);
            const auto make = [&](std::size_t depth) { return arrays ? NestedArrays(depth) : NestedObjects(depth); };
            ChatFmtRequest at = OneUserTurn();
            site.set(at, make(kMaxChatFmtJsonDepth));
            CHECK(ValidateChatFmtRequest(at).ok());
            ChatFmtRequest past = OneUserTurn();
            site.set(past, make(kMaxChatFmtJsonDepth + 1));
            const Status sp = ValidateChatFmtRequest(past);
            CheckRejectedWithoutEcho(sp);
            CHECK(sp.message.find("depth") != std::string::npos);
            ChatFmtRequest deep = OneUserTurn();
            site.set(deep, make(100000));
            CheckRejectedWithoutEcho(ValidateChatFmtRequest(deep));
        }
    }
}

TEST_CASE("chat_format limits: brackets inside JSON strings do not count as nesting") {
    ChatFmtRequest r = OneUserTurn();
    // 1000 brackets and an escaped quote inside one string: depth 1.
    const std::string in_string = "{\"k\":\"" + std::string(500, '[') + "\\\"" + std::string(500, '{') + "\"}";
    r.tools = {{"f", "d", in_string}};
    CHECK(ValidateChatFmtRequest(r).ok());
    // The escaped quote does not end the string, so the 129 brackets after it are still inside it.
    r.tools = {{"f", "d", "{\"k\":\"\\\"" + NestedArrays(kMaxChatFmtJsonDepth + 1) + "\"}"}};
    CHECK(ValidateChatFmtRequest(r).ok());
    // Closing the string first makes them structure.
    r.tools = {{"f", "d", "{\"k\":\"x\"," + std::string("\"a\":") + NestedArrays(kMaxChatFmtJsonDepth) + "}"}};
    CheckRejectedWithoutEcho(ValidateChatFmtRequest(r));
}

TEST_CASE("chat_format limits: per-field byte limits at the limit and one past it") {
    const std::string at(kMaxChatFmtFieldBytes, 'x');
    const std::string past(kMaxChatFmtFieldBytes + 1, 'x');
    {
        ChatFmtRequest r = OneUserTurn();
        r.tools = {{"f", at, ""}};
        CHECK(ValidateChatFmtRequest(r).ok());
        r.tools = {{"f", past, ""}};
        CheckRejectedWithoutEcho(ValidateChatFmtRequest(r));
    }
    {
        // A JSON string padded to exactly the limit.
        const std::string at_json = "\"" + std::string(kMaxChatFmtFieldBytes - 2, 'x') + "\"";
        const std::string past_json = "\"" + std::string(kMaxChatFmtFieldBytes - 1, 'x') + "\"";
        ChatFmtRequest r = OneUserTurn();
        r.tools = {{"f", "d", at_json}};
        CHECK(ValidateChatFmtRequest(r).ok());
        r.tools = {{"f", "d", past_json}};
        CheckRejectedWithoutEcho(ValidateChatFmtRequest(r));

        ChatFmtRequest h = OneUserTurn();
        ChatFmtMessage a;
        a.role = "assistant";
        a.tool_calls = {{"abc123def", "f", at_json}};
        h.messages.push_back(a);
        CHECK(ValidateChatFmtRequest(h).ok());
        h.messages.back().tool_calls[0].arguments_json = past_json;
        CheckRejectedWithoutEcho(ValidateChatFmtRequest(h));
    }
}

TEST_CASE("chat_format limits: all tools together at 1 MiB and one byte past it") {
    // Four tools: names t0..t3 (2 bytes each) and descriptions filling the rest of the budget.
    const std::size_t per_tool = kMaxChatFmtToolsBytes / 4;
    static_assert(kMaxChatFmtToolsBytes % 4 == 0);
    ChatFmtRequest r = OneUserTurn();
    for (int i = 0; i < 4; ++i) {
        r.tools.push_back({"t" + std::to_string(i), std::string(per_tool - 2, 'd'), ""});
    }
    CHECK(ValidateChatFmtRequest(r).ok());
    r.tools.back().description.push_back('d');
    CheckRejectedWithoutEcho(ValidateChatFmtRequest(r));
}

TEST_CASE("chat_format limits: whole request text at 64 MiB and one byte past it") {
    ChatFmtRequest r;
    // role "user" counts too.
    r.messages = {{"user", std::string(kMaxChatFmtRequestBytes - 4, 'c'), "", {}, "", ""}};
    CHECK(ValidateChatFmtRequest(r).ok());
    r.messages[0].content.push_back('c');
    const Status s = ValidateChatFmtRequest(r);
    CheckRejectedWithoutEcho(s);
    CHECK(s.message.find("64 MiB") != std::string::npos);
}

// The seam barrier (G0028): request data that rendered as nothing still separates template text.
TEST_CASE("chat_format plan: template text is never merged across an input part, even an empty one") {
    using Parts = std::vector<ChatFmtPromptPart>;
    auto dump = [](const Parts& parts) {
        std::string out;
        for (const ChatFmtPromptPart& p : parts) out += (p.is_input ? "[U]" : "[T]") + p.text;
        return out;
    };
    // An empty input part between two template parts: two template runs, tokenized separately.
    CHECK(dump(MergeChatFmtPromptParts(Parts{{"<|im_", false}, {"", true}, {"start|>", false}})) == "[T]<|im_[T]start|>");
    // Several empty parts, the template ones included, still one boundary.
    CHECK(dump(MergeChatFmtPromptParts(Parts{{"<|im_", false}, {"", false}, {"", true}, {"", false}, {"start|>", false}})) ==
          "[T]<|im_[T]start|>");
    // An empty template part is no boundary; equal-flag neighbours merge as before.
    CHECK(dump(MergeChatFmtPromptParts(Parts{{"<|im_", false}, {"", false}, {"start|>", false}})) == "[T]<|im_start|>");
    CHECK(dump(MergeChatFmtPromptParts(Parts{{"a", true}, {"", true}, {"b", true}, {"c", false}, {"d", false}})) == "[U]ab[T]cd");
    // A non-empty input part separates as before; a leading or trailing empty input part adds nothing.
    CHECK(dump(MergeChatFmtPromptParts(Parts{{"", true}, {"x", false}, {"y", true}, {"z", false}, {"", true}})) ==
          "[T]x[U]y[T]z");
    CHECK(MergeChatFmtPromptParts(Parts{{"", true}, {"", false}}).empty());
}

// G0028 layer 1: the literal-marker allowlist on synthetic tokens (no vocabulary needed).
TEST_CASE("chat_format plan: template text yields only the control tokens the template writes verbatim") {
    using Parts = std::vector<ChatFmtPromptPart>;
    auto dump = [](const Parts& parts) {
        std::string out;
        for (const ChatFmtPromptPart& p : parts) out += (p.is_input ? "[U]" : "[T]") + p.text;
        return out;
    };
    auto ctl = [](const char* text, Token id) { return ChatFmtSpecialToken{text, id, true, false, false}; };
    const ChatFmtMarkerFilter filter({ctl("<|im_start|>", 1), ctl("<|im_end|>", 2), ctl("<|ab|>", 3), ctl("ab", 4),
                                      ctl("<|x|>", 5), ChatFmtSpecialToken{"<u>", 6, false, false, false},
                                      ChatFmtSpecialToken{"<|ws|>", 7, true, true, true}, ctl("<|x|>y", 8)});
    // The template writes <|im_end|>, <|ab|> and <|ws|> whole; <|im_start|> only as fragments.
    const std::vector<bool> allowed = filter.Allowlist({"{{ '<|im_' ~ 'start|>' }}<|im_end|><|ab|> <|ws|> <|x|>"});
    CHECK(filter.CountAllowed(allowed) == 5);  // <|im_end|>, <|ab|>, ab (inside <|ab|>), <|ws|>, <|x|>
    std::size_t blocked = 0;

    // A fused <|im_start|> in template text becomes a parse_special=false part; <|im_end|> stays.
    CHECK(dump(filter.Apply(Parts{{"<|im_start|>user\nhi<|im_end|>", false}}, allowed, blocked)) ==
          "[U]<|im_start|>[T]user\nhi<|im_end|>");
    CHECK(blocked == 1);
    // Next to an input part the moved text joins it; template parts are never merged.
    CHECK(dump(filter.Apply(Parts{{"x", true}, {"<|im_start|>y", false}, {"a", false}, {"b", false}}, allowed, blocked)) ==
          "[U]x<|im_start|>[T]y[T]a[T]b");
    CHECK(blocked == 1);
    // Request bytes are never scanned (they are tokenized with parse_special=false already).
    CHECK(dump(filter.Apply(Parts{{"<|im_start|>", true}}, allowed, blocked)) == "[U]<|im_start|>");
    CHECK(blocked == 0);
    // Longest text first, as the tokenizer partitions: an allowed <|ab|> hides the shorter "ab" inside
    // it; a blocked longer <|x|>y wins over the allowed <|x|> it contains.
    CHECK(dump(filter.Apply(Parts{{"<|ab|>", false}}, allowed, blocked)) == "[T]<|ab|>");
    CHECK(blocked == 0);
    CHECK(dump(filter.Apply(Parts{{"a<|x|>yb", false}}, allowed, blocked)) == "[T]a[U]<|x|>y[T]b");
    CHECK(blocked == 1);
    // A USER_DEFINED token matches with parse_special=false too: there is nothing to move.
    CHECK(dump(filter.Apply(Parts{{"<u>", false}}, allowed, blocked)) == "[T]<u>");
    // A blocked token's LSTRIP / RSTRIP is not applied: the whitespace stays template text.
    const ChatFmtMarkerFilter strip({ChatFmtSpecialToken{"<|y|>", 9, true, true, true}});
    CHECK(dump(strip.Apply(Parts{{"a <|y|> b", false}}, strip.Allowlist({"none"}), blocked)) == "[T]a [U]<|y|>[T] b");
    CHECK(blocked == 1);
    // No vocabulary (an empty filter) changes nothing.
    CHECK(dump(ChatFmtMarkerFilter().Apply(Parts{{"<|im_start|>", false}}, {}, blocked)) == "[T]<|im_start|>");
    CHECK(blocked == 0);
    // An allowlist of the wrong size fails closed: no template text keeps parse_special.
    CHECK(dump(filter.Apply(Parts{{"<|im_start|>", false}, {"u", true}, {"plain", false}}, {}, blocked)) ==
          "[U]<|im_start|>uplain");
    CHECK(blocked == 2);
}

// G0028 layer 1 without a ceiling, under every equal-length order, for every token of a shared text.
TEST_CASE("chat_format plan: the marker filter fails closed on long runs, ties and shared texts") {
    using Parts = std::vector<ChatFmtPromptPart>;
    auto dump = [](const Parts& parts) {
        std::string out;
        for (const ChatFmtPromptPart& p : parts) out += (p.is_input ? "[U]" : "[T]") + p.text;
        return out;
    };
    auto ctl = [](const char* text, Token id) { return ChatFmtSpecialToken{text, id, true, false, false}; };
    std::size_t blocked = 0;

    SUBCASE("100 trusted newlines of a CONTROL|RSTRIP newline token that is not allowlisted") {
        // The template source writes backslash-n, never a newline; the request only decides how
        // many messages (an excluded implicit flow), so every rendered newline is template text.
        const ChatFmtMarkerFilter filter({ChatFmtSpecialToken{"\n", 1, true, false, true}, ctl("<s>", 2), ctl("</s>", 3)});
        const std::vector<bool> allowed = filter.Allowlist({"{% for m in messages %}{{ '\\n' }}{% endfor %}", "<s>", "</s>"});
        CHECK_FALSE(allowed[0]);
        const Parts out = filter.Apply(Parts{{std::string(100, '\n'), false}}, allowed, blocked);
        CHECK(dump(out) == "[U]" + std::string(100, '\n'));
        CHECK(blocked == 100);
        // the same with text around the run: none of the newlines stays template text
        const Parts mixed = filter.Apply(Parts{{"a" + std::string(100, '\n') + "b", false}}, allowed, blocked);
        CHECK(dump(mixed) == "[T]a[U]" + std::string(100, '\n') + "[T]b");
        CHECK(blocked == 100);
    }

    SUBCASE("an equal-length overlap moves the blocked text whatever the order") {
        // <|q is allowlisted, q|> is not; on a fused <|q|> upstream's unstable sort may try q|> first.
        for (const bool allowed_first : {true, false}) {
            CAPTURE(allowed_first);
            const ChatFmtMarkerFilter filter(allowed_first ? std::vector<ChatFmtSpecialToken>{ctl("<|q", 1), ctl("q|>", 2)}
                                                           : std::vector<ChatFmtSpecialToken>{ctl("q|>", 1), ctl("<|q", 2)});
            const std::vector<bool> allowed = filter.Allowlist({"<|q"});
            CHECK(dump(filter.Apply(Parts{{"<|q|>", false}}, allowed, blocked)) == "[T]<|[U]q|>");
            CHECK(blocked == 1);
            // both allowlisted: nothing to move
            CHECK(dump(filter.Apply(Parts{{"<|q|>", false}}, filter.Allowlist({"<|q q|>"}), blocked)) == "[T]<|q|>");
            CHECK(blocked == 0);
        }
    }

    SUBCASE("several ids sharing one text") {
        const ChatFmtMarkerFilter filter({ctl("<x>", 1), ctl("<x>", 2), ctl("<y>", 3)});
        const std::vector<bool> allowed = filter.Allowlist({"<x>"});
        CHECK(allowed == std::vector<bool>{true, true, false});  // a text allows every id that has it
        CHECK(filter.CountAllowed(allowed) == 2);
        CHECK(dump(filter.Apply(Parts{{"<x><y>", false}}, allowed, blocked)) == "[T]<x>[U]<y>");
        CHECK(blocked == 1);
        // one id of the text not allowed blocks the text, whichever id upstream tries first
        CHECK(dump(filter.Apply(Parts{{"a<x>b", false}}, {true, false, false}, blocked)) == "[T]a[U]<x>[T]b");
        CHECK(blocked == 1);
        CHECK(dump(filter.Apply(Parts{{"a<x>b", false}}, {false, true, false}, blocked)) == "[T]a[U]<x>[T]b");
        CHECK(blocked == 1);
    }

    SUBCASE("a text shared by a USER_DEFINED and a CONTROL token") {
        // The lower id is the USER_DEFINED one; upstream may still try the CONTROL one first.
        const ChatFmtMarkerFilter filter({ChatFmtSpecialToken{"<m>", 1, false, false, false}, ctl("<m>", 2)});
        CHECK(dump(filter.Apply(Parts{{"a<m>b", false}}, filter.Allowlist({"none"}), blocked)) == "[T]a[U]<m>[T]b");
        CHECK(blocked == 1);
        CHECK(dump(filter.Apply(Parts{{"a<m>b", false}}, filter.Allowlist({"<m>"}), blocked)) == "[T]a<m>b");
        CHECK(blocked == 0);
    }

    SUBCASE("a longer match certain under every order still hides a blocked text inside it") {
        const ChatFmtMarkerFilter filter({ctl("<|ab|>", 1), ctl("ab", 2)});
        CHECK(dump(filter.Apply(Parts{{"<|ab|>", false}}, {true, false}, blocked)) == "[T]<|ab|>");
        CHECK(blocked == 0);
    }

    SUBCASE("a piece around a moved text is checked again") {
        // wxyz (blocked) wins over uvw, which then cannot hide the blocked uv: two passes.
        const ChatFmtMarkerFilter filter({ctl("uvw", 1), ctl("wxyz", 2), ctl("uv", 3)});
        CHECK(dump(filter.Apply(Parts{{"tuvwxyz", false}}, {true, false, false}, blocked)) == "[T]t[U]uvwxyz");
        CHECK(blocked == 2);
    }

    // The first three groups below reach the certainty check: no longer class holds a blocked text, so
    // whether a blocked text is hidden depends on which longer matches every upstream order makes. The
    // equal-length strip case after them returns at its first class; it is a regression guard only.
    SUBCASE("an ambiguous equal-length pair does not hide a shorter blocked text") {
        // <|q and q|> allowed, |> blocked, on <|q|>. If <|q goes first, q|> cannot match and |> is
        // emitted from the rest; if q|> goes first it covers |>. Some order emits it, so it moves.
        for (const bool lower_first : {true, false}) {
            CAPTURE(lower_first);
            const ChatFmtMarkerFilter filter(lower_first
                                                 ? std::vector<ChatFmtSpecialToken>{ctl("<|q", 1), ctl("q|>", 2), ctl("|>", 3)}
                                                 : std::vector<ChatFmtSpecialToken>{ctl("q|>", 1), ctl("<|q", 2), ctl("|>", 3)});
            CHECK(dump(filter.Apply(Parts{{"<|q|>", false}}, {true, true, false}, blocked)) == "[T]<|q[U]|>");
            CHECK(blocked == 1);
        }
    }

    SUBCASE("a match a longer ambiguous pair may pre-empt does not hide a blocked text") {
        // abcd and cdef overlap; efg sits on cdef's tail; gh is blocked. If cdef goes first, efg
        // cannot match and gh is emitted; if abcd goes first, efg covers g. gh moves.
        const ChatFmtMarkerFilter filter({ctl("abcd", 1), ctl("cdef", 2), ctl("efg", 3), ctl("gh", 4)});
        CHECK(dump(filter.Apply(Parts{{"abcdefgh", false}}, {true, true, true, false}, blocked)) == "[T]abcdef[U]gh");
        CHECK(blocked == 1);
    }

    SUBCASE("a strip that reaches an equal-length match does not let it hide a blocked text") {
        // RSTRIP: <a strips the space " b" starts with. If <a goes first, " b" cannot match and the
        // blocked b is emitted from the rest; if " b" goes first it covers b. b moves.
        const ChatFmtMarkerFilter rstrip({ChatFmtSpecialToken{"<a", 1, true, false, true}, ctl(" b", 2), ctl("b", 3)});
        CHECK(dump(rstrip.Apply(Parts{{"<a b", false}}, {true, true, false}, blocked)) == "[T]<a [U]b");
        CHECK(blocked == 1);
        // LSTRIP, mirrored: <a strips the space "b " ends with.
        const ChatFmtMarkerFilter lstrip({ChatFmtSpecialToken{"<a", 1, true, true, false}, ctl("b ", 2), ctl("b", 3)});
        CHECK(dump(lstrip.Apply(Parts{{"b <a", false}}, {true, true, false}, blocked)) == "[U]b[T] <a");
        CHECK(blocked == 1);
        // Without the strip attribute nothing reaches " b": it is certain and hides b.
        const ChatFmtMarkerFilter plain({ctl("<a", 1), ctl(" b", 2), ctl("b", 3)});
        CHECK(dump(plain.Apply(Parts{{"<a b", false}}, {true, true, false}, blocked)) == "[T]<a b");
        CHECK(blocked == 0);
    }

    SUBCASE("an equal-length blocked text that a strip may remove still moves") {
        // A (CONTROL|RSTRIP) allowed, a single-space CONTROL token blocked, on "xA b". If A goes
        // first its strip removes the space; if the space goes first it is emitted. It moves.
        for (const bool a_first : {true, false}) {
            CAPTURE(a_first);
            const ChatFmtSpecialToken a{"A", 1, true, false, true};
            const ChatFmtSpecialToken space{" ", 2, true, false, false};
            const ChatFmtMarkerFilter filter(a_first ? std::vector<ChatFmtSpecialToken>{a, space}
                                                     : std::vector<ChatFmtSpecialToken>{space, a});
            const std::vector<bool> allowed = a_first ? std::vector<bool>{true, false} : std::vector<bool>{false, true};
            CHECK(dump(filter.Apply(Parts{{"xA b", false}}, allowed, blocked)) == "[T]xA[U] [T]b");
            CHECK(blocked == 1);
        }
    }
}

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

namespace {

const TemplateCase& FindCase(const char* name) {
    for (const TemplateCase& tc : Templates()) {
        if (std::string(tc.name) == name) return tc;
    }
    FAIL("unknown template " << name);
    return Templates().front();
}

// Redirects file descriptor 2 to a temporary file for its lifetime and returns what was written.
// The C runtime's stderr writes through descriptor 2, so upstream fprintf(stderr, ...) lands here.
class StderrCapture {
public:
    StderrCapture() {
        path_ = (std::filesystem::temp_directory_path() /
                 ("sonder_stderr_capture_" + std::to_string(reinterpret_cast<std::uintptr_t>(this)) + ".txt"))
                    .string();
        std::fflush(stderr);
#if defined(_WIN32)
        file_ = std::fopen(path_.c_str(), "w+b");
        REQUIRE(file_ != nullptr);
        saved_ = _dup(2);
        REQUIRE(saved_ >= 0);
        REQUIRE(_dup2(_fileno(file_), 2) == 0);
#else
        file_ = std::fopen(path_.c_str(), "w+b");
        REQUIRE(file_ != nullptr);
        saved_ = dup(2);
        REQUIRE(saved_ >= 0);
        REQUIRE(dup2(fileno(file_), 2) >= 0);
#endif
    }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    // Restores descriptor 2 and returns the captured bytes. Call once.
    std::string Finish() {
        std::fflush(stderr);
#if defined(_WIN32)
        _dup2(saved_, 2);
        _close(saved_);
#else
        dup2(saved_, 2);
        close(saved_);
#endif
        saved_ = -1;
        std::fclose(file_);
        file_ = nullptr;
        std::ifstream in(path_, std::ios::binary);
        std::string out((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        return out;
    }

    ~StderrCapture() {
        if (saved_ >= 0) (void)Finish();
    }

private:
    std::string path_;
    std::FILE* file_ = nullptr;
    int saved_ = -1;
};

std::string WithPattern(const std::string& pattern_json_escaped) {
    return R"({"type":"object","properties":{"code":{"type":"string","pattern":")" + pattern_json_escaped +
           R"("}},"required":["code"]})";
}

}  // namespace

namespace {

// Loads a vocab fixture and initialises `src` as the template override; "" on success.
std::string LoadTemplate(const char* vocab, const std::string& src, LlamaCppBackend& be) {
    LoadOptions opts;
    opts.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-" + vocab + ".gguf";
    opts.vocab_only = true;
    if (Status s = be.Load(opts); !s.ok()) return "cannot load vocab: " + s.message;
    if (Status s = be.InitChatTemplates(src); !s.ok()) return "InitChatTemplates: " + s.message;
    return {};
}

// The ids of the plan's parts tokenized as the backend will: parse_special for template parts
// only, add_special on the first part.
void TokenizePlan(LlamaCppBackend& be, const ChatFmtPlan& plan, std::vector<Token>& template_ids,
                  std::vector<Token>& input_ids) {
    for (std::size_t i = 0; i < plan.parts.size(); ++i) {
        std::vector<Token> toks;
        REQUIRE(be.Tokenize(plan.parts[i].text, i == 0, toks, !plan.parts[i].is_input).ok());
        std::vector<Token>& dst = plan.parts[i].is_input ? input_ids : template_ids;
        dst.insert(dst.end(), toks.begin(), toks.end());
    }
}

Token SingleControlId(LlamaCppBackend& be, const std::string& text) {
    std::vector<Token> toks;
    REQUIRE(be.Tokenize(text, false, toks, true).ok());
    REQUIRE(toks.size() == 1);
    return toks[0];
}

bool Contains(const std::vector<Token>& ids, Token id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }

}  // namespace

TEST_CASE("chat_format plan: a marker the template never writes whole is not a control token") {
    // Qwen's vocabulary, where <|im_start|> and <|im_end|> are control tokens. The first template
    // only ever writes <|im_start|> as two fragments, so the trusted <|im_start|> it renders comes
    // from fusion, not from the source: layer 1 tokenizes it as text.
    const char* fragments =
        "{%- for message in messages -%}{{ '<|im_' ~ 'start|>' ~ message['role'] ~ '\n' ~ message['content'] ~ "
        "'<|im_end|>\n' }}{%- endfor -%}{%- if add_generation_prompt -%}{{ '<|im_' ~ 'start|>assistant\n' }}{%- endif -%}";
    const char* literal =
        "{%- for message in messages -%}{{ '<|im_start|>' ~ message['role'] ~ '\n' ~ message['content'] ~ "
        "'<|im_end|>\n' }}{%- endfor -%}{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\n' }}{%- endif -%}";
    std::size_t allowlist_sizes[2] = {0, 0};
    for (const bool writes_literal : {false, true}) {
        CAPTURE(writes_literal);
        LlamaCppBackend be;
        const std::string err = LoadTemplate("qwen35", writes_literal ? literal : fragments, be);
        REQUIRE_MESSAGE(err.empty(), err);
        const Token im_start = SingleControlId(be, "<|im_start|>");
        const Token im_end = SingleControlId(be, "<|im_end|>");
        allowlist_sizes[writes_literal ? 1 : 0] = be.GetChatTemplateInfo().marker_allowlist_size;
        ChatFmtPlan plan;
        std::unique_ptr<ChatFmtStream> stream;
        REQUIRE(be.PlanChat(OneUserTurn(), plan, stream).ok());
        std::vector<Token> template_ids;
        std::vector<Token> input_ids;
        TokenizePlan(be, plan, template_ids, input_ids);
        CHECK(Contains(template_ids, im_end));
        CHECK_FALSE(Contains(input_ids, im_start));
        CHECK_FALSE(Contains(input_ids, im_end));
        if (writes_literal) {
            CHECK(plan.blocked_special_tokens == 0);
            CHECK(Contains(template_ids, im_start));
        } else {
            // one per message and one in the generation prompt; the fused text is still in the prompt
            CHECK(plan.blocked_special_tokens == 2);
            CHECK_FALSE(Contains(template_ids, im_start));
            CHECK(JoinParts(plan).find("<|im_start|>user\nTell me about Paris.") != std::string::npos);
        }
    }
    // the literal template's allowlist holds exactly one more token: <|im_start|>
    CHECK(allowlist_sizes[1] == allowlist_sizes[0] + 1);
}

TEST_CASE("chat_format plan: BOS and EOS bound by upstream stay control tokens under the allowlist") {
    // llama-bpe: the template names bos_token / eos_token, never their text. Upstream binds them,
    // so they are on the allowlist; the vocab adds BOS and upstream strips the template's own.
    LlamaCppBackend be;
    const std::string err = LoadTemplate(
        "llama-bpe", "{{ bos_token }}{% for m in messages %}{{ m['role'] ~ ': ' ~ m['content'] ~ eos_token }}{% endfor %}", be);
    REQUIRE_MESSAGE(err.empty(), err);
    ChatFmtPlan plan;
    std::unique_ptr<ChatFmtStream> stream;
    REQUIRE(be.PlanChat(OneUserTurn(), plan, stream).ok());
    CHECK(plan.blocked_special_tokens == 0);
    std::vector<Token> bos_only;
    REQUIRE(be.Tokenize("", true, bos_only, false).ok());
    REQUIRE(bos_only.size() == 1);
    std::vector<Token> template_ids;
    std::vector<Token> input_ids;
    TokenizePlan(be, plan, template_ids, input_ids);
    // exactly one BOS overall (add_special on the first part; the template's own BOS text stripped)
    CHECK(std::count(template_ids.begin(), template_ids.end(), bos_only[0]) +
              std::count(input_ids.begin(), input_ids.end(), bos_only[0]) ==
          1);
    const bool has_eos = Contains(template_ids, SingleControlId(be, "<|end_of_text|>")) ||
                         Contains(template_ids, SingleControlId(be, "<|eot_id|>"));
    CHECK(has_eos);
}

TEST_CASE("chat_format plan: gemma 4 USER_DEFINED markers match without parse_special (outside layer 1)") {
    // The tokens NAT-02 and the patch manifest name as producible from request text: USER_DEFINED
    // in the Gemma 4 fixture after loading, so parse_special=false still yields the single token.
    LlamaCppBackend be;
    std::string src;
    REQUIRE(ReadFileLf(std::string(SONDER_LLAMACPP_TEMPLATES_DIR) + "/google-gemma-4-31B-it.jinja", src));
    const std::string err = LoadTemplate("gemma-4", src, be);
    REQUIRE_MESSAGE(err.empty(), err);
    for (const std::string text : {"<|tool_call>", "<tool_call|>", "<tool_response|>", "<|channel>", "<channel|>", "<|\"|>"}) {
        CAPTURE(text);
        std::vector<Token> as_text;
        REQUIRE(be.Tokenize(text, false, as_text, false).ok());
        REQUIRE(as_text.size() == 1);
        CHECK(as_text[0] == SingleControlId(be, text));
    }
    // <|tool_response> is USER_DEFINED in the GGUF too, but the loader adds CONTROL to it (it is on
    // upstream's EOG text list), so it needs parse_special like <|turn>.
    for (const std::string text : {"<|tool_response>", "<|turn>"}) {
        CAPTURE(text);
        std::vector<Token> as_text;
        REQUIRE(be.Tokenize(text, false, as_text, false).ok());
        CHECK(as_text.size() > 1);
    }
}

TEST_CASE("chat_format plan: handler prompt literals are allowlisted where upstream adds them") {
    SUBCASE("gemma4 appends <|turn>model\\n after a turn that ends with <turn|>\\n") {
        LlamaCppBackend be;
        std::string src;
        REQUIRE(ReadFileLf(std::string(SONDER_LLAMACPP_TEMPLATES_DIR) + "/google-gemma-4-31B-it.jinja", src));
        const std::string err = LoadTemplate("gemma-4", src, be);
        REQUIRE_MESSAGE(err.empty(), err);
        REQUIRE(be.GetChatTemplateInfo().handler == "gemma4");
        ChatFmtRequest r = OneUserTurn();
        ChatFmtMessage a;
        a.role = "assistant";
        a.content = "Let me check.";
        a.tool_calls = {{"call0", "get_weather", R"({"location":"Paris"})"}};
        r.messages.push_back(a);
        ChatFmtMessage t;
        t.role = "tool";
        t.content = "18 degrees";
        t.tool_call_id = "call0";
        t.tool_name = "get_weather";
        r.messages.push_back(t);
        r.tools = TwoTools();
        ChatFmtPlan plan;
        std::unique_ptr<ChatFmtStream> stream;
        REQUIRE(be.PlanChat(r, plan, stream).ok());
        // After a tool response the template itself adds no model turn (its generation branch skips
        // prev_message_type 'tool_response') and ends with "<turn|>" and a newline, so the handler's
        // append runs:
        // it also sets the generation prompt, which the template alone leaves empty here.
        const std::string prompt = JoinParts(plan);
        const std::string tail = "<tool_response|>Let me check.<turn|>\n<|turn>model\n";
        REQUIRE(prompt.size() >= tail.size());
        CHECK(prompt.compare(prompt.size() - tail.size(), tail.size(), tail) == 0);
        CHECK(plan.generation_prompt == "<|turn>model\n");
        CHECK(plan.blocked_special_tokens == 0);
        REQUIRE_FALSE(plan.parts.empty());
        CHECK_FALSE(plan.parts.back().is_input);
        std::vector<Token> template_ids;
        std::vector<Token> input_ids;
        TokenizePlan(be, plan, template_ids, input_ids);
        std::vector<Token> model_nl;
        REQUIRE(be.Tokenize("model\n", false, model_nl, true).ok());
        REQUIRE(template_ids.size() > model_nl.size());
        // the appended text tokenizes to the <|turn> control token followed by "model\n"
        CHECK(template_ids[template_ids.size() - model_nl.size() - 1] == SingleControlId(be, "<|turn>"));
        CHECK(std::equal(model_nl.begin(), model_nl.end(), template_ids.end() - static_cast<std::ptrdiff_t>(model_nl.size())));
    }

    SUBCASE("gpt-oss replaces the last <|return|> with <|end|> when add_generation_prompt is false") {
        // phi-3's vocabulary, where <|end|> is a CONTROL token (the golden's llama-bpe stand-in has none).
        LlamaCppBackend be;
        std::string src;
        REQUIRE(ReadFileLf(std::string(SONDER_LLAMACPP_TEMPLATES_DIR) + "/openai-gpt-oss-120b.jinja", src));
        const std::string err = LoadTemplate("phi-3", src, be);
        REQUIRE_MESSAGE(err.empty(), err);
        REQUIRE(be.GetChatTemplateInfo().handler == "gpt-oss");
        ChatFmtRequest r = OneUserTurn();
        r.messages.push_back({"assistant", "Paris is the capital of France.", "", {}, "", ""});
        r.add_generation_prompt = false;
        ChatFmtPlan plan;
        std::unique_ptr<ChatFmtStream> stream;
        REQUIRE(be.PlanChat(r, plan, stream).ok());
        // The template ends the last assistant message with <|return|> when add_generation_prompt is
        // false; upstream's replace_last turned it into <|end|>.
        const std::string prompt = JoinParts(plan);
        const std::string tail = "<|message|>Paris is the capital of France.<|end|>";
        REQUIRE(prompt.size() >= tail.size());
        CHECK(prompt.compare(prompt.size() - tail.size(), tail.size(), tail) == 0);
        CHECK(prompt.find("<|return|>") == std::string::npos);
        CHECK(plan.blocked_special_tokens == 0);
        REQUIRE_FALSE(plan.parts.empty());
        CHECK_FALSE(plan.parts.back().is_input);
        std::vector<Token> template_ids;
        std::vector<Token> input_ids;
        TokenizePlan(be, plan, template_ids, input_ids);
        REQUIRE_FALSE(template_ids.empty());
        CHECK(template_ids.back() == SingleControlId(be, "<|end|>"));
    }

    SUBCASE("llm-jp-harmony replaces the last <|return|> with <|end|> when add_generation_prompt is false") {
        // The LLM-jp 4.1 template selects the llm-jp-harmony handler by its chat_format comment;
        // phi-3's vocabulary has <|end|> as a CONTROL token.
        LlamaCppBackend be;
        std::string src;
        REQUIRE(ReadFileLf(std::string(SONDER_LLAMACPP_TEMPLATES_DIR) + "/llm-jp-llm-jp-4.1-8b-thinking.jinja", src));
        const std::string err = LoadTemplate("phi-3", src, be);
        REQUIRE_MESSAGE(err.empty(), err);
        REQUIRE(be.GetChatTemplateInfo().handler == "llm-jp-harmony");
        ChatFmtRequest r = OneUserTurn();
        r.messages.push_back({"assistant", "Paris is the capital of France.", "", {}, "", ""});
        r.add_generation_prompt = false;
        ChatFmtPlan plan;
        std::unique_ptr<ChatFmtStream> stream;
        REQUIRE(be.PlanChat(r, plan, stream).ok());
        const std::string prompt = JoinParts(plan);
        const std::string tail = "<|message|>Paris is the capital of France.<|end|>";
        REQUIRE(prompt.size() >= tail.size());
        CHECK(prompt.compare(prompt.size() - tail.size(), tail.size(), tail) == 0);
        CHECK(prompt.find("<|return|>") == std::string::npos);
        CHECK(plan.blocked_special_tokens == 0);
        REQUIRE_FALSE(plan.parts.empty());
        CHECK_FALSE(plan.parts.back().is_input);
        std::vector<Token> template_ids;
        std::vector<Token> input_ids;
        TokenizePlan(be, plan, template_ids, input_ids);
        REQUIRE_FALSE(template_ids.empty());
        CHECK(template_ids.back() == SingleControlId(be, "<|end|>"));
    }
}

// Both G0028 layers assume that parse_special=false never yields a CONTROL or UNKNOWN id: request
// parts and moved texts rely on it. SPM's bigram merge (llama-vocab.cpp try_add_bigram) looks up
// any vocabulary text without checking its attributes, so check every CONTROL / UNKNOWN text of
// every SPM fixture vocabulary (and Gemma 4's) as plain text.
TEST_CASE("chat_format plan: parse_special=false yields no control id on the SPM fixture vocabularies") {
    std::size_t spm_vocabs = 0;
    for (const auto& entry : std::filesystem::directory_iterator(SONDER_LLAMACPP_VOCAB_DIR)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("ggml-vocab-", 0) != 0 || entry.path().extension() != ".gguf") continue;
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model* model = llama_model_load_from_file(entry.path().string().c_str(), mp);
        REQUIRE_MESSAGE(model != nullptr, name);
        const llama_vocab* vocab = llama_model_get_vocab(model);
        const bool spm = llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM;
        if (spm || name == "ggml-vocab-gemma-4.gguf") {
            spm_vocabs += spm ? 1 : 0;
            std::size_t checked = 0;
            const llama_token n = llama_vocab_n_tokens(vocab);
            for (llama_token id = 0; id < n; ++id) {
                if ((llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN)) == 0) continue;
                const std::string text = llama_vocab_get_text(vocab, id);
                if (text.empty()) continue;
                ++checked;
                std::vector<llama_token> toks(text.size() + 8);
                const int got = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), toks.data(),
                                               static_cast<int32_t>(toks.size()), false, false);
                REQUIRE(got >= 0);
                for (int i = 0; i < got; ++i) {
                    const bool control = (llama_vocab_get_attr(vocab, toks[static_cast<std::size_t>(i)]) &
                                          (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN)) != 0;
                    CHECK_MESSAGE(!control, name << ": text of id " << id << " gave control id " << toks[static_cast<std::size_t>(i)]);
                }
            }
            MESSAGE(name << ": " << checked << " control/unknown texts checked" << (spm ? " (SPM)" : " (BPE)"));
            CHECK(checked > 0);
        }
        llama_model_free(model);
    }
    CHECK(spm_vocabs >= 3);  // llama-spm, phi-3, baichuan
}

TEST_CASE("chat_format limits: PlanChat rejects 100k-deep JSON before upstream and survives the limit") {
    LlamaCppBackend be;
    std::string src;
    const std::string err = LoadCase(FindCase("hermes-3-tool-use"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    ChatFmtPlan plan;
    std::unique_ptr<ChatFmtStream> stream;

    ChatFmtRequest r = OneUserTurn();
    r.tools = {{"f", "d", NestedObjects(100000)}};
    CheckRejectedWithoutEcho(be.PlanChat(r, plan, stream));
    CHECK(stream == nullptr);

    r = OneUserTurn();
    ChatFmtMessage a;
    a.role = "assistant";
    a.tool_calls = {{"abc123def", "get_weather", NestedArrays(100000)}};
    r.messages.push_back(a);
    r.tools = TwoTools();
    CheckRejectedWithoutEcho(be.PlanChat(r, plan, stream));

    r = OneUserTurn();
    r.json_schema = NestedObjects(100000);
    CheckRejectedWithoutEcho(be.PlanChat(r, plan, stream));

    // At the limit the request reaches upstream, whose own recursion limits (128) may reject it:
    // either way it returns a bounded status instead of overflowing the stack.
    r = OneUserTurn();
    r.tools = {{"f", "d", NestedObjects(kMaxChatFmtJsonDepth)}};
    const Status at = be.PlanChat(r, plan, stream);
    CHECK((at.ok() || at.code == ErrorCode::kInvalidArgument));
    CHECK(at.message.find("SECRET") == std::string::npos);
    r = OneUserTurn();
    a.tool_calls = {{"abc123def", "get_weather", NestedArrays(kMaxChatFmtJsonDepth)}};
    r.messages.push_back(a);
    r.tools = TwoTools();
    const Status at_args = be.PlanChat(r, plan, stream);
    CHECK((at_args.ok() || at_args.code == ErrorCode::kInvalidArgument));
}

// ---------------------------------------------------------------------------------------------
// Prerequisite 3: no request text on stderr
// ---------------------------------------------------------------------------------------------

// Positive control for the stderr checks below: without it an "empty stderr" result could mean the
// capture never saw descriptor 2 at all. A known string written the ways upstream writes (C stdio
// fprintf / fputs on stderr, and a raw descriptor-2 write) must come back from Finish(), and nothing
// written after Finish() may.
TEST_CASE("chat_format stderr: the capture sees fprintf(stderr) (positive control)") {
    std::string written;
    {
        StderrCapture capture;
        std::fprintf(stderr, "SONDER-STDERR-PROBE-%d\n", 1);
        std::fputs("SONDER-STDERR-PROBE-2\n", stderr);
        const char raw[] = "SONDER-STDERR-PROBE-3\n";
#if defined(_WIN32)
        REQUIRE(_write(2, raw, static_cast<unsigned int>(sizeof(raw) - 1)) == static_cast<int>(sizeof(raw) - 1));
#else
        REQUIRE(write(2, raw, sizeof(raw) - 1) == static_cast<ssize_t>(sizeof(raw) - 1));
#endif
        written = capture.Finish();
    }
    CHECK_MESSAGE(written.find("SONDER-STDERR-PROBE-1") != std::string::npos, "stderr: " << Escape(written));
    CHECK_MESSAGE(written.find("SONDER-STDERR-PROBE-2") != std::string::npos, "stderr: " << Escape(written));
    CHECK_MESSAGE(written.find("SONDER-STDERR-PROBE-3") != std::string::npos, "stderr: " << Escape(written));

    // After Finish() descriptor 2 is restored: a second capture starts empty.
    StderrCapture second;
    CHECK(second.Finish().empty());
}

TEST_CASE("chat_format stderr: an unsupported schema pattern is rejected and nothing reaches stderr") {
    // hermes-3 builds its tool grammar from the tool schemas (the converter runs for tools);
    // every template converts json_schema.
    for (const char* name : {"hermes-3-tool-use", "qwen3.5-4b", "gpt-oss-120b"}) {
        const std::string tname = name;
        CAPTURE(tname);
        LlamaCppBackend be;
        std::string src;
        const std::string err = LoadCase(FindCase(name), be, src);
        REQUIRE_MESSAGE(err.empty(), err);
        ChatFmtPlan plan;
        std::unique_ptr<ChatFmtStream> stream;

        // Unanchored (upstream: "not anchored"), \d (unsupported escape), a lookahead
        // (unsupported group), an empty and a three-value repetition (unsupported bounds).
        for (const char* pattern : {"SECRET-PAT-[0-9]+", "^SECRET\\\\d+$", "^(?=SECRET)x$", "^SECRETa{}$",
                                    "^SECRETa{1,2,3}$"}) {
            const std::string p = pattern;
            CAPTURE(p);
            ChatFmtRequest tools_req = OneUserTurn();
            tools_req.tools = TwoTools();
            tools_req.tools[0].parameters_json = WithPattern(pattern);
            ChatFmtRequest schema_req = OneUserTurn();
            schema_req.json_schema = WithPattern(pattern);

            StderrCapture capture;
            const Status ts = be.PlanChat(tools_req, plan, stream);
            const Status ss = be.PlanChat(schema_req, plan, stream);
            const std::string written = capture.Finish();
            CHECK_MESSAGE(written.find("SECRET") == std::string::npos, "stderr: " << Escape(written));
            CHECK_MESSAGE(written.find("JSON schema conversion") == std::string::npos, "stderr: " << Escape(written));
            CheckRejectedWithoutEcho(ts);
            CheckRejectedWithoutEcho(ss);
            CHECK(ts.message.find("pattern") != std::string::npos);
            CHECK(ss.message.find("pattern") != std::string::npos);
        }

        // Patterns upstream converts stay accepted, and still print nothing.
        for (const char* pattern : {"^[A-Z]{2}-[0-9]+$", "^(?:ab|cd)*$", "^\\\\x41{2,}\\\\.txt$", "^a\\\\-b?$"}) {
            const std::string p = pattern;
            CAPTURE(p);
            ChatFmtRequest tools_req = OneUserTurn();
            tools_req.tools = TwoTools();
            tools_req.tools[0].parameters_json = WithPattern(pattern);
            ChatFmtRequest schema_req = OneUserTurn();
            schema_req.json_schema = WithPattern(pattern);
            StderrCapture capture;
            const Status ts = be.PlanChat(tools_req, plan, stream);
            const Status ss = be.PlanChat(schema_req, plan, stream);
            const std::string written = capture.Finish();
            CHECK_MESSAGE(written.empty(), "stderr: " << Escape(written));
            CHECK_MESSAGE(ts.ok(), ts.message);
            CHECK_MESSAGE(ss.ok(), ss.message);
        }
    }
}

// SI patch 0002 (third_party/ggml-patches/0002-json-schema-warning-to-log.patch): the converter's
// incomplete-conversion warning goes through common_log, whose threshold the seam sets to -1, instead
// of fprintf(stderr). PlanChat rejects such patterns before the converter runs (above), so this calls
// the converter directly to run the warning path itself.
TEST_CASE("chat_format stderr: the converter's incomplete-conversion warning goes through common_log") {
    LlamaCppBackend be;
    std::string src;
    // InitChatTemplates sets the seam's upstream log threshold (once per process).
    const std::string err = LoadCase(FindCase("hermes-3-tool-use"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    REQUIRE_MESSAGE(common_log_get_verbosity_thold() < LOG_LEVEL_WARN,
                    "SONDER_LLAMACPP_COMMON_LOG raises the upstream log threshold: unset it for this test");

    StderrCapture capture;
    std::string grammar;
    bool threw = false;
    try {
        // \d has no grammar equivalent upstream: _visit_pattern records a warning and converts loosely.
        grammar = json_schema_to_grammar(common_json::parse(WithPattern("^SECRET\\\\d+$")));
    } catch (const std::exception&) {
        threw = true;
    }
    const std::string written = capture.Finish();
    CHECK_MESSAGE(written.empty(), "stderr: " << Escape(written));
    CHECK_FALSE(threw);
    CHECK_FALSE(grammar.empty());
    // The warning path did run: the unsupported pattern fell back to the string primitive for the
    // `code` property, so the pattern's literal text is not in the grammar. A supported pattern with
    // the same literal converts strictly and keeps it, so the fallback is what removed it.
    CAPTURE(grammar);
    CHECK(grammar.find("code ::= string") != std::string::npos);
    CHECK(grammar.find("SECRET") == std::string::npos);
    const std::string strict = json_schema_to_grammar(common_json::parse(WithPattern("^SECRET[0-9]+$")));
    CAPTURE(strict);
    CHECK(strict.find("SECRET") != std::string::npos);
    CHECK(strict.find("code ::= string") == std::string::npos);
}

// ---------------------------------------------------------------------------------------------
// Prerequisite 4: Finish reports loss
// ---------------------------------------------------------------------------------------------

namespace {

// The template's own serialisation of one assistant turn with `calls`, cut at the generation
// prompt and with the end-of-turn marker removed.
std::string RenderAssistant(LlamaCppBackend& be, const ChatFmtRequest& base, const ChatFmtMessage& assistant) {
    ChatFmtPlan a;
    ChatFmtPlan b;
    std::unique_ptr<ChatFmtStream> unused;
    REQUIRE(be.PlanChat(base, a, unused).ok());
    ChatFmtRequest hist = base;
    hist.messages.push_back(assistant);
    hist.add_generation_prompt = false;
    REQUIRE(be.PlanChat(hist, b, unused).ok());
    const std::string pa = JoinParts(a);
    const std::string pb = JoinParts(b);
    REQUIRE(pb.compare(0, pa.size(), pa) == 0);
    std::string out = pb.substr(pa.size());
    for (const char* end : {"<|im_end|>\n", "<|im_end|>"}) {
        const std::string e = end;
        if (out.size() >= e.size() && out.compare(out.size() - e.size(), e.size(), e) == 0) out.resize(out.size() - e.size());
    }
    return out;
}

struct Delivered {
    std::string content;
    std::string reasoning;
    std::vector<ChatFmtToolCall> calls;
};

void Absorb(const ChatFmtDelta& d, Delivered& got) {
    got.content += d.content;
    got.reasoning += d.reasoning;
    for (const ChatFmtToolDelta& t : d.tool_calls) {
        if (!t.name.empty()) {
            REQUIRE(t.index == got.calls.size());
            got.calls.push_back({t.id, t.name, t.arguments_delta});
        } else {
            REQUIRE(t.index < got.calls.size());
            got.calls[t.index].arguments_json += t.arguments_delta;
        }
    }
}

// qwen3.5-4b output with `n` parallel get_weather calls (the template's own call block repeated).
std::string ManyCalls(LlamaCppBackend& be, std::size_t n) {
    ChatFmtRequest base = OneUserTurn();
    base.tools = TwoTools();
    ChatFmtMessage assistant;
    assistant.role = "assistant";
    assistant.tool_calls = {{"abc123def", "get_weather", R"({"location":"Paris"})"}};
    const std::string one = RenderAssistant(be, base, assistant);
    const std::size_t open = one.find("<tool_call>");
    REQUIRE(open != std::string::npos);
    const std::string block = one.substr(open);
    std::string out = one;
    for (std::size_t i = 1; i < n; ++i) out += "\n" + block;
    return out;
}

}  // namespace

TEST_CASE("chat_format finish: 128 tool calls are delivered, a 129th is reported as dropped") {
    LlamaCppBackend be;
    std::string src;
    const std::string err = LoadCase(FindCase("qwen3.5-4b"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    ChatFmtRequest req = OneUserTurn();
    req.tools = TwoTools();

    for (const std::size_t n : {kMaxChatFmtStreamToolCalls, kMaxChatFmtStreamToolCalls + 1}) {
        CAPTURE(n);
        const std::string output = ManyCalls(be, n);
        ChatFmtPlan plan;
        std::unique_ptr<ChatFmtStream> stream;
        REQUIRE(be.PlanChat(req, plan, stream).ok());
        Delivered got;
        ChatFmtDelta d;
        REQUIRE(stream->Feed(output, d).ok());
        Absorb(d, got);
        const Status fin = stream->Finish(d);
        Absorb(d, got);
        CHECK(got.calls.size() == kMaxChatFmtStreamToolCalls);
        if (n == kMaxChatFmtStreamToolCalls) {
            CHECK_MESSAGE(fin.ok(), fin.message);
            CHECK_FALSE(stream->loss().any());
        } else {
            CHECK(fin.code == ErrorCode::kDecodeFailed);
            CHECK(fin.message.find("128") != std::string::npos);
            CHECK(stream->loss().tool_calls_dropped);
            CHECK_FALSE(stream->loss().diverged);
        }
        CHECK(stream->raw_text() == output);
    }
}

TEST_CASE("chat_format finish: no tool-call name is announced before it is final, nothing diverges") {
    // Tools whose names are prefixes of each other. For every prefix of the template's own
    // serialisation of a call to the longer name (and that prefix followed by garbage, which makes
    // the complete parse fail and Finish fall back to the last partial parse), every announced
    // name is the full name, never the shorter one or a fragment, and the final parse extends
    // what Feed delivered. Regression guard: at the pinned upstream the parsers match tool names
    // literally and partial parses are monotonic, so neither a partial name nor a divergence could
    // be produced from real template output; the seam's name rule and loss reporting cover a
    // future pin or parser where they can.
    for (const char* name : {"qwen3.5-4b", "hermes-3-tool-use", "mistral-nemo", "gpt-oss-120b", "glm-4.6"}) {
        const std::string tname = name;
        CAPTURE(tname);
        LlamaCppBackend be;
        std::string src;
        const std::string err = LoadCase(FindCase(name), be, src);
        REQUIRE_MESSAGE(err.empty(), err);
        ChatFmtRequest req = OneUserTurn();
        req.tools = TwoTools();
        req.tools.push_back({"search", "Search.", R"({"type":"object","properties":{"q":{"type":"string"}}})"});
        ChatFmtMessage assistant;
        assistant.role = "assistant";
        assistant.tool_calls = {{"abc123def", "search_web", R"({"query":"x"})"}};
        const std::string output = RenderAssistant(be, req, assistant);
        int announced = 0;
        for (std::size_t len = 1; len <= output.size(); ++len) {
            for (const bool garbage : {false, true}) {
                const std::string in = output.substr(0, len) + (garbage ? std::string(" ]]garbage{{") : std::string());
                ChatFmtPlan plan;
                std::unique_ptr<ChatFmtStream> stream;
                REQUIRE(be.PlanChat(req, plan, stream).ok());
                ChatFmtDelta d;
                std::vector<ChatFmtToolDelta> all;
                for (const char c : in) {
                    REQUIRE(stream->Feed(std::string(1, c), d).ok());
                    all.insert(all.end(), d.tool_calls.begin(), d.tool_calls.end());
                }
                const Status fin = stream->Finish(d);
                CHECK((fin.ok() || fin.code == ErrorCode::kDecodeFailed));
                CHECK_FALSE(stream->loss().diverged);
                all.insert(all.end(), d.tool_calls.begin(), d.tool_calls.end());
                for (const ChatFmtToolDelta& t : all) {
                    if (t.name.empty()) continue;
                    CHECK_MESSAGE(t.name == "search_web", "announced " << t.name << " for " << Escape(in));
                    ++announced;
                }
            }
        }
        // The sweep must reach the call at least for the complete output.
        CHECK(announced > 0);
    }
}

// ---------------------------------------------------------------------------------------------
// Prerequisite 5: bounded Feed cost
// ---------------------------------------------------------------------------------------------

TEST_CASE("chat_format feed: a 64 KiB response costs a bounded number of upstream parses") {
    LlamaCppBackend be;
    std::string src;
    const std::string err = LoadCase(FindCase("qwen3.5-4b"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    ChatFmtRequest req = OneUserTurn();
    req.tools = TwoTools();
    ChatFmtPlan plan;
    std::unique_ptr<ChatFmtStream> stream;
    REQUIRE(be.PlanChat(req, plan, stream).ok());

    // Reasoning, the end of the think block, then content: 64 KiB in 16-byte chunks (4096 Feeds,
    // about one token each).
    constexpr std::size_t kTotal = std::size_t{64} << 10;
    constexpr std::size_t kChunk = 16;
    std::string output = "Considering the question about Paris.\n</think>\n\n";
    const std::string sentence = "Paris is the capital of France and sits on the Seine. ";
    while (output.size() < kTotal) output += sentence;
    output.resize(kTotal);
    Delivered got;
    ChatFmtDelta d;
    std::size_t feeds = 0;
    for (std::size_t pos = 0; pos < output.size(); pos += kChunk) {
        REQUIRE(stream->Feed(std::string_view(output).substr(pos, kChunk), d).ok());
        Absorb(d, got);
        ++feeds;
    }
    const std::size_t feed_parses = stream->upstream_parse_count();
    const Status fin = stream->Finish(d);
    Absorb(d, got);
    CHECK_MESSAGE(fin.ok(), fin.message);
    CHECK_FALSE(stream->loss().any());
    CHECK(stream->upstream_parse_count() == feed_parses + 1);
    // Bound from the gate: every Feed parses while the text is shorter than divisor * chunk
    // (4 KiB here, 256 parses), then sizes grow by 1/divisor per parse:
    // divisor * ln(64 KiB / 4 KiB) ~ 710 more. An ungated stream parses on all 4096 Feeds.
    MESSAGE("feeds=" << feeds << " upstream parses=" << feed_parses);
    CHECK(feeds == kTotal / kChunk);
    CHECK(feed_parses <= 1000u);
    CHECK(feed_parses >= 256u);
    // Nothing is lost to the gating: everything arrives, as reasoning then content.
    CHECK(got.reasoning == "Considering the question about Paris.");
    CHECK(got.content == output.substr(output.find("\n\n") + 2));
}

// ---------------------------------------------------------------------------------------------
// Prerequisite 6: PlanChat against Unload
// ---------------------------------------------------------------------------------------------

TEST_CASE("chat_format plan: Unload waits for a PlanChat in flight before freeing the model") {
    LlamaCppBackend be;
    std::string src;
    const std::string err = LoadCase(FindCase("qwen3.5-4b"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    ChatFmtRequest req = OneUserTurn();
    req.tools = TwoTools();

    std::mutex mu;
    std::condition_variable cv;
    bool plan_entered = false;
    bool release_plan = false;
    bool unload_waiting = false;
    bool model_freed = false;
    bool freed_before_plan_released = false;
    std::thread::id planner_id;

    struct ObserverGuard {
        ~ObserverGuard() { SetChatSeamTestObserverForTest({}); }
    } guard;
    SetChatSeamTestObserverForTest([&](ChatSeamTestEvent ev) {
        std::unique_lock<std::mutex> lock(mu);
        switch (ev) {
            case ChatSeamTestEvent::kPlanEntered:
                if (std::this_thread::get_id() != planner_id) return;
                plan_entered = true;
                cv.notify_all();
                cv.wait(lock, [&] { return release_plan || model_freed; });
                // Without the lock in PlanChat the model is already gone here: stop before
                // upstream reads the freed vocabulary (the exception becomes Plan's status).
                if (model_freed) throw std::runtime_error("model freed while Plan was running");
                return;
            case ChatSeamTestEvent::kUnloadWaitingForPlans:
                unload_waiting = true;
                cv.notify_all();
                return;
            case ChatSeamTestEvent::kModelFreeing:
                model_freed = true;
                freed_before_plan_released = !release_plan;
                cv.notify_all();
                return;
        }
    });

    ChatFmtPlan plan;
    std::unique_ptr<ChatFmtStream> stream;
    Status plan_status;
    std::thread planner([&] {
        {
            std::lock_guard<std::mutex> lock(mu);
            planner_id = std::this_thread::get_id();
        }
        plan_status = be.PlanChat(req, plan, stream);
    });
    {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return plan_entered; });
    }
    std::thread unloader([&] { be.Unload(); });
    {
        // The unloader either reports that it waits for the plan (fixed) or frees the model
        // under it (the race); either way the plan is released only then, so the order is fixed.
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return unload_waiting || model_freed; });
        release_plan = true;
        cv.notify_all();
    }
    planner.join();
    unloader.join();

    CHECK(unload_waiting);
    CHECK_FALSE(freed_before_plan_released);
    CHECK(model_freed);
    CHECK_MESSAGE(plan_status.ok(), plan_status.message);
    CHECK_FALSE(plan.parts.empty());
    CHECK(stream != nullptr);
    // After the unload: no templates, and the stream from the plan still works.
    ChatFmtPlan after;
    std::unique_ptr<ChatFmtStream> after_stream;
    CHECK(be.PlanChat(req, after, after_stream).code == ErrorCode::kUnsupported);
    if (stream) {
        ChatFmtDelta d;
        CHECK(stream->Feed("done</think>\n\nParis.", d).ok());
        CHECK(stream->Finish(d).ok());
    }
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT
