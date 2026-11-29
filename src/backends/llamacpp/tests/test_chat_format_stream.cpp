// Streaming parse round trips through ChatFmtStream (design section 7, "Streaming round trips").
//
// For each template and each case (content only; reasoning then content; one tool call; two
// parallel calls; reasoning then a tool call; a call whose string argument holds newlines,
// quotes, </parameter> look-alikes and non-ASCII), the expected assistant message is serialised in
// the model's own format by rendering it as history through the same template and cutting at the
// generation prompt (or, when the template rewrites the last turn in history and the generation
// prompt already opens a think block, built from the plan's own thinking tags), then fed back
// under four chunkings: whole, per byte, per UTF-8 character, and
// one seeded random chunking with up to 200 split points. Every chunking must give back the
// message: content, reasoning, and per tool-call index the name and JSON-equal arguments. No
// content fragment may expose tool or think markup, Feed after Finish and a second Finish must
// fail without aborting, and truncated or trailing-garbage output must not throw.
#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "chat_format_test_util.hpp"
#include "sonder/inference/json.hpp"
#include <doctest/doctest.h>

using namespace chat_format_test;
namespace sjson = sonder::inference::json;

namespace {

struct Expected {
    const char* id;
    std::string content;
    std::string reasoning;
    std::vector<ChatFmtToolCall> calls;
    bool needs_reasoning = false;
    bool needs_tools = false;
};

// Tool call ids are nine alphanumeric characters: Mistral templates reject any other id.
std::vector<Expected> Cases() {
    std::vector<Expected> v;
    v.push_back({"content_only", "The capital of France is Paris.", "", {}, false, false});
    v.push_back({"reasoning_then_content", "Paris.", "The user asks for a capital. France's capital is Paris.", {},
                 true, false});
    v.push_back({"one_tool_call", "", "", {{"abc123def", "get_weather", R"({"location":"Paris","unit":"celsius"})"}}, false,
                 true});
    v.push_back({"two_parallel_calls",
                 "",
                 "",
                 {{"abc123def", "get_weather", R"({"location":"Paris"})"}, {"ghi456jkl", "search_web", R"({"query":"Paris news"})"}},
                 false,
                 true});
    v.push_back({"reasoning_then_tool_call", "", "I need the weather first.",
                 {{"mno789pqr", "get_weather", R"({"location":"Berlin","unit":"fahrenheit"})"}}, true, true});
    v.push_back({"tricky_string_argument",
                 "",
                 "",
                 {{"stu012vwx", "search_web",
                   "{\"query\":\"line one\\nline two \\\"quoted\\\" </param> </parameter-x> na\\u00efve \\u65e5\\u672c "
                   "\\u2713\"}"}},
                 false,
                 true});
    return v;
}

bool EndsWith(const std::string& s, const std::string& suffix) {
    return !suffix.empty() && s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string Trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

// Canonical JSON text: object members sorted by key, so argument order and spacing do not matter.
std::string Canonical(const sjson::Value& v) {
    switch (v.type()) {
        case sjson::Type::object: {
            std::vector<std::pair<std::string, std::string>> members;
            for (const auto& m : v.as_object()) members.emplace_back(m.first, Canonical(m.second));
            std::sort(members.begin(), members.end());
            std::string out = "{";
            for (std::size_t i = 0; i < members.size(); ++i) {
                if (i) out += ",";
                sjson::append_escaped(out, members[i].first);
                out += ":" + members[i].second;
            }
            return out + "}";
        }
        case sjson::Type::array: {
            std::string out = "[";
            const auto& a = v.as_array();
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (i) out += ",";
                out += Canonical(a[i]);
            }
            return out + "]";
        }
        default:
            return v.dump();
    }
}

bool CanonicalJson(const std::string& text, std::string& out) {
    auto parsed = sjson::parse(text);
    if (!parsed.ok()) return false;
    out = Canonical(parsed.value());
    return true;
}

// Strips the end-of-turn marker the template closes an assistant turn with: the model stops on
// that token, it is not part of the streamed text.
std::string CutEndOfTurn(std::string s) {
    static const char* kEnds[] = {"<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "<|return|>", "</s>",
                                  "<|endoftext|>", "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"};
    bool changed = true;
    while (changed) {
        changed = false;
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        for (const char* end : kEnds) {
            const std::string e(end);
            if (s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0) {
                s.resize(s.size() - e.size());
                changed = true;
            }
        }
    }
    return s;
}

std::vector<std::size_t> Utf8Boundaries(const std::string& s) {
    std::vector<std::size_t> cuts;
    for (std::size_t i = 1; i < s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0u) != 0x80u) cuts.push_back(i);
    }
    return cuts;
}

std::vector<std::vector<std::size_t>> Chunkings(const std::string& out) {
    std::vector<std::vector<std::size_t>> all;
    all.push_back({});  // whole
    std::vector<std::size_t> bytes;
    for (std::size_t i = 1; i < out.size(); ++i) bytes.push_back(i);
    all.push_back(bytes);
    all.push_back(Utf8Boundaries(out));
    std::mt19937 rng(0xC0FFEEu);
    std::vector<std::size_t> random_cuts = bytes;
    std::shuffle(random_cuts.begin(), random_cuts.end(), rng);
    if (random_cuts.size() > 200u) random_cuts.resize(200u);
    std::sort(random_cuts.begin(), random_cuts.end());
    all.push_back(random_cuts);
    return all;
}

struct Collected {
    std::string content;
    std::string reasoning;
    std::map<std::uint32_t, ChatFmtToolCall> calls;
    std::vector<std::string> content_fragments;
    int headers_out_of_order = 0;
    int duplicate_headers = 0;
    Status finish_status;
};

void Absorb(const ChatFmtDelta& d, Collected& c) {
    c.content += d.content;
    if (!d.content.empty()) c.content_fragments.push_back(d.content);
    c.reasoning += d.reasoning;
    for (const ChatFmtToolDelta& t : d.tool_calls) {
        auto it = c.calls.find(t.index);
        if (it == c.calls.end()) {
            if (t.index != c.calls.size()) ++c.headers_out_of_order;
            c.calls[t.index] = ChatFmtToolCall{t.id, t.name, t.arguments_delta};
        } else {
            if (!t.name.empty()) ++c.duplicate_headers;
            it->second.arguments_json += t.arguments_delta;
        }
    }
}

Collected FeedChunked(ChatFmtStream& stream, const std::string& out, const std::vector<std::size_t>& cuts) {
    Collected c;
    ChatFmtDelta d;
    std::size_t pos = 0;
    for (std::size_t cut : cuts) {
        REQUIRE(stream.Feed(std::string_view(out).substr(pos, cut - pos), d).ok());
        Absorb(d, c);
        pos = cut;
    }
    REQUIRE(stream.Feed(std::string_view(out).substr(pos), d).ok());
    Absorb(d, c);
    c.finish_status = stream.Finish(d);
    Absorb(d, c);
    return c;
}

ChatFmtRequest UserTurn(bool with_tools) {
    ChatFmtRequest r;
    r.messages = {{"user", "Tell me about Paris.", "", {}, "", ""}};
    if (with_tools) r.tools = TwoTools();
    r.extract_reasoning = true;
    return r;
}

std::vector<std::string> MarkupFor(const ChatFmtPlan& plan) {
    std::vector<std::string> m = {"<tool_call>", "</tool_call>", "<function=", "<parameter=", "<think>", "</think>",
                                  "<|channel|>", "<|message|>", "[TOOL_CALLS]", "<|python_tag|>",
                                  "<|tool_call_begin|>", "<arg_key>"};
    if (!plan.thinking_start_tag.empty()) m.push_back(plan.thinking_start_tag);
    for (const std::string& e : plan.thinking_end_tags) {
        if (!Trim(e).empty()) m.push_back(Trim(e));
    }
    return m;
}

// Outputs the pinned upstream parser rejects although the template itself renders them.
// Mistral-Small-3.2 at llama.cpp v1.0.0: the differential autoparser records func_name_suffix
// "[ARGS]" and a call id between name and arguments ("[CALL_ID]" ... "[ARGS]"), so the generated
// parser wants "name[ARGS]" before the optional "[CALL_ID]id[ARGS]" and rejects the template's own
// "[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}" (seen in the parser dump with
// SONDER_LLAMACPP_COMMON_LOG=5; build_func_parser in common/chat-auto-parser-generator.cpp).
bool IsKnownParserDefect(const char* template_name, const Expected& ex) {
    return std::string(template_name) == "mistral-small-3.2" && !ex.calls.empty();
}

// Pinned outcome per template: how many of the six Cases() run to completion and how many end in
// the known-upstream-defect branch (the rest are skipped for a template reason listed in
// skip_notes). exact = false marks a template whose counts have not been pinned yet: only
// `ran > 0` is enforced for it. Each pin must be read off a run (the MESSAGE line "stream cases
// ran=.. skipped=.. known_defects=.." prints with `--success` or on failure) before it is trusted.
struct StreamExpectation {
    bool exact;
    int ran;
    int known_defects;
};

StreamExpectation ExpectedStreamCounts(const char* template_name) {
    const std::string n = template_name;
    if (n == "qwen3.5-4b" || n == "qwen3.8-27b" || n == "sonder-reasoning-standin") return {true, 6, 0};
    // Qwen3-Coder's template has no think block: the two reasoning cases are skipped.
    if (n == "qwen3-coder") return {true, 4, 0};
    if (n == "r1-distill-llama-8b" || n == "r1-distill-qwen-32b") return {true, 2, 0};
    if (n == "glm-4.6" || n == "ministral-3") return {true, 6, 0};
    if (n == "glm-4.7-flash" || n == "llama-3.1-8b" || n == "llama-3.3-70b") return {true, 3, 0};
    if (n == "gpt-oss-120b") return {true, 5, 0};
    if (n == "mistral-nemo" || n == "hermes-3-tool-use" || n == "qwen2.5-7b") return {true, 4, 0};
    // Mistral-Small-3.2: 3 of its 4 tool-call cases hit a pinned upstream parser defect; 2 cases skip.
    if (n == "mistral-small-3.2") return {true, 1, 3};
    return {false, 0, 0};
}

void RunStreamTemplate(const TemplateCase& tc) {
    const std::string tc_name = tc.name;
    CAPTURE(tc_name);
    LlamaCppBackend be;
    std::string src;
    const std::string load_error = LoadCase(tc, be, src);
    REQUIRE_MESSAGE(load_error.empty(), load_error);
    const ChatTemplateInfo info = be.GetChatTemplateInfo();

    int ran = 0;
    int skipped = 0;
    int synthesised = 0;
    int known_defects = 0;
    std::string skip_notes;
    for (const Expected& ex : Cases()) {
        const std::string case_id = ex.id;
        CAPTURE(case_id);
        // Tools are declared in every case so every case shares one prompt prefix.
        constexpr bool with_tools = true;
        ChatFmtPlan base;
        std::unique_ptr<ChatFmtStream> unused;
        const Status bs = be.PlanChat(UserTurn(with_tools), base, unused);
        if (!bs.ok()) {
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(plan: " + bs.message + ")";
            continue;
        }
        if (ex.needs_reasoning && !base.supports_thinking) {
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(no thinking tags)";
            continue;
        }
        if (ex.needs_tools && !info.supports_tool_calls) {
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(template has no tool calls)";
            continue;
        }
        if (ex.calls.size() > 1u && base.parser_format == "Content-only") {
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(content-only parser)";
            continue;
        }

        // Serialise the expected message as the template renders assistant history.
        ChatFmtRequest hist = UserTurn(with_tools);
        ChatFmtMessage assistant;
        assistant.role = "assistant";
        assistant.content = ex.content;
        assistant.reasoning_content = ex.reasoning;
        assistant.tool_calls = ex.calls;
        hist.messages.push_back(assistant);
        hist.add_generation_prompt = false;
        ChatFmtPlan rendered;
        const Status hs = be.PlanChat(hist, rendered, unused);
        const std::string prompt_a = JoinParts(base);
        const std::string prompt_b = hs.ok() ? JoinParts(rendered) : std::string();
        std::string output;
        if (hs.ok() && prompt_b.compare(0, prompt_a.size(), prompt_a) == 0) {
            output = CutEndOfTurn(prompt_b.substr(prompt_a.size()));
        } else if (ex.calls.empty() && base.supports_thinking && !base.thinking_end_tags.empty() &&
                   EndsWith(Trim(base.generation_prompt), Trim(base.thinking_start_tag))) {
            // The generation prompt already opens a think block and the template rewrites the
            // last turn in history (R1 and GLM drop its reasoning), so history cannot serialise
            // the output. Build it from the plan's own tags: reasoning, end tag, content.
            output = ex.reasoning + base.thinking_end_tags.front() + ex.content;
            ++synthesised;
        } else if (!hs.ok()) {
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(history render: " + hs.message + ")";
            continue;
        } else {
            // The template renders history differently from what its generation prompt opens:
            // no faithful serialisation.
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(history does not extend the generation prompt)";
            continue;
        }
        const std::string escaped_output = Escape(output);
        CAPTURE(escaped_output);
        if (!ex.reasoning.empty() && output.find(ex.reasoning) == std::string::npos) {
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(template drops reasoning from history)";
            continue;
        }
        if (std::any_of(ex.calls.begin(), ex.calls.end(),
                        [&](const ChatFmtToolCall& c) { return output.find(c.name) == std::string::npos; })) {
            // gpt-oss renders one call per assistant message and drops the rest from history.
            ++skipped;
            skip_notes += std::string(" ") + ex.id + "(template drops a call from history)";
            continue;
        }
        if (IsKnownParserDefect(tc.name, ex)) {
            // Pinned upstream behaviour, not a pass: the complete parse fails, every byte stays in
            // raw_text() and no call is reported. If upstream starts parsing this, these checks
            // fail and the entry in IsKnownParserDefect must go.
            ChatFmtPlan plan;
            std::unique_ptr<ChatFmtStream> stream;
            REQUIRE(be.PlanChat(UserTurn(with_tools), plan, stream).ok());
            const Collected got = FeedChunked(*stream, output, {});
            CHECK(got.finish_status.code == ErrorCode::kDecodeFailed);
            CHECK(got.calls.empty());
            CHECK(stream->raw_text() == output);
            ++known_defects;
            skip_notes += std::string(" ") + ex.id + "(known upstream parser defect, pinned)";
            continue;
        }

        const std::vector<std::string> markup = MarkupFor(base);
        const char* chunking_names[] = {"whole", "per_byte", "per_utf8_char", "random_200"};
        const auto chunkings = Chunkings(output);
        for (std::size_t ci = 0; ci < chunkings.size(); ++ci) {
            const std::string chunking = chunking_names[ci];
            CAPTURE(chunking);
            ChatFmtPlan plan;
            std::unique_ptr<ChatFmtStream> stream;
            REQUIRE(be.PlanChat(UserTurn(with_tools), plan, stream).ok());
            REQUIRE(stream != nullptr);
            const Collected got = FeedChunked(*stream, output, chunkings[ci]);
            CHECK_MESSAGE(got.finish_status.ok(), got.finish_status.message);
            CHECK(Trim(got.content) == Trim(ex.content));
            CHECK(Trim(got.reasoning) == Trim(ex.reasoning));
            CHECK(got.headers_out_of_order == 0);
            CHECK(got.duplicate_headers == 0);
            REQUIRE(got.calls.size() == ex.calls.size());
            for (std::size_t i = 0; i < ex.calls.size(); ++i) {
                const ChatFmtToolCall& call = got.calls.at(static_cast<std::uint32_t>(i));
                CHECK(call.name == ex.calls[i].name);
                std::string want;
                std::string have;
                REQUIRE(CanonicalJson(ex.calls[i].arguments_json, want));
                CHECK_MESSAGE(CanonicalJson(call.arguments_json, have), "arguments are not JSON: " << call.arguments_json);
                CHECK(have == want);
            }
            CHECK(stream->saw_tool_call() == !ex.calls.empty());
            for (const std::string& frag : got.content_fragments) {
                for (const std::string& m : markup) {
                    CHECK_MESSAGE(frag.find(m) == std::string::npos, "markup " << m << " in content fragment");
                }
            }
            // Finish is final: Feed and a second Finish fail without aborting.
            ChatFmtDelta d;
            CHECK(stream->Feed("more", d).code == ErrorCode::kInvalidArgument);
            CHECK(stream->Finish(d).code == ErrorCode::kInvalidArgument);
            CHECK(d.empty());
            CHECK(stream->finished());
            CHECK(stream->raw_text() == output);
        }
        ++ran;
    }

    // Negative cases on a single tool call: output cut mid-arguments, and garbage after the
    // call. Neither may throw (both entry points are noexcept: an escaping exception would
    // terminate the test binary). A failed complete parse reports kDecodeFailed and keeps every
    // byte in raw_text() for the caller to deliver as content.
    int negative = 0;
    if (info.supports_tool_calls) {
        ChatFmtPlan base;
        std::unique_ptr<ChatFmtStream> unused;
        ChatFmtRequest hist = UserTurn(true);
        ChatFmtMessage assistant;
        assistant.role = "assistant";
        assistant.tool_calls = {{"abc123def", "get_weather", R"({"location":"Paris","unit":"celsius"})"}};
        hist.messages.push_back(assistant);
        hist.add_generation_prompt = false;
        ChatFmtPlan rendered;
        if (be.PlanChat(UserTurn(true), base, unused).ok() && be.PlanChat(hist, rendered, unused).ok()) {
            const std::string a = JoinParts(base);
            const std::string b = JoinParts(rendered);
            if (b.compare(0, a.size(), a) == 0) {
                const std::string call = CutEndOfTurn(b.substr(a.size()));
                const std::size_t mid = call.find("Paris");
                for (const std::string& bad : {call.substr(0, mid == std::string::npos ? call.size() / 2 : mid + 3),
                                               call + "\ntrailing garbage {]"}) {
                    const std::string escaped_bad = Escape(bad);
                    CAPTURE(escaped_bad);
                    ChatFmtPlan plan;
                    std::unique_ptr<ChatFmtStream> stream;
                    REQUIRE(be.PlanChat(UserTurn(true), plan, stream).ok());
                    Collected got = FeedChunked(*stream, bad, Utf8Boundaries(bad));
                    CHECK((got.finish_status.ok() || got.finish_status.code == ErrorCode::kDecodeFailed));
                    CHECK(got.finish_status.message.size() <= 256u);
                    CHECK(stream->raw_text() == bad);
                    MESSAGE(tc_name << " negative case: finish=" << ToString(got.finish_status.code)
                                    << " content_bytes=" << got.content.size() << " calls=" << got.calls.size());
                    ++negative;
                }
            }
        }
    }

    // const char* operands print as booleans through doctest's MESSAGE: keep every operand a
    // std::string or a number.
    const std::string skips_label = skip_notes.empty() ? std::string() : std::string(" skips:");
    MESSAGE(tc_name << ": stream cases ran=" << ran << " (synthesised from tags " << synthesised << ") skipped="
                    << skipped << " known_defects=" << known_defects << " negative=" << negative << skips_label
                    << skip_notes);
    // Every case lands in exactly one bucket, so a regression that silently moves cases into
    // "skipped" cannot hide behind a still-positive `ran`.
    CHECK(ran + skipped + known_defects == static_cast<int>(Cases().size()));
    const StreamExpectation want = ExpectedStreamCounts(tc.name);
    if (want.exact) {
        CHECK_MESSAGE(ran == want.ran, tc_name << ": ran=" << ran << " skipped=" << skipped << " known_defects="
                                              << known_defects << skip_notes);
        CHECK(known_defects == want.known_defects);
    } else {
        CHECK(ran > 0);
    }
}

const TemplateCase& Find(const char* name) {
    for (const TemplateCase& tc : Templates()) {
        if (std::string(tc.name) == name) return tc;
    }
    FAIL("unknown template " << name);
    return Templates().front();
}

}  // namespace

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

TEST_CASE("chat_format stream: qwen3.5-4b") { RunStreamTemplate(Find("qwen3.5-4b")); }
TEST_CASE("chat_format stream: qwen3-coder") { RunStreamTemplate(Find("qwen3-coder")); }
TEST_CASE("chat_format stream: sonder-reasoning-standin") { RunStreamTemplate(Find("sonder-reasoning-standin")); }
TEST_CASE("chat_format stream: qwen3.8-27b") { RunStreamTemplate(Find("qwen3.8-27b")); }
TEST_CASE("chat_format stream: r1-distill-llama-8b") { RunStreamTemplate(Find("r1-distill-llama-8b")); }
TEST_CASE("chat_format stream: r1-distill-qwen-32b") { RunStreamTemplate(Find("r1-distill-qwen-32b")); }
TEST_CASE("chat_format stream: glm-4.6") { RunStreamTemplate(Find("glm-4.6")); }
TEST_CASE("chat_format stream: glm-4.7-flash") { RunStreamTemplate(Find("glm-4.7-flash")); }
TEST_CASE("chat_format stream: gpt-oss-120b") { RunStreamTemplate(Find("gpt-oss-120b")); }
TEST_CASE("chat_format stream: llama-3.1-8b") { RunStreamTemplate(Find("llama-3.1-8b")); }
TEST_CASE("chat_format stream: llama-3.3-70b") { RunStreamTemplate(Find("llama-3.3-70b")); }
TEST_CASE("chat_format stream: mistral-nemo") { RunStreamTemplate(Find("mistral-nemo")); }
TEST_CASE("chat_format stream: mistral-small-3.2") { RunStreamTemplate(Find("mistral-small-3.2")); }
TEST_CASE("chat_format stream: ministral-3") { RunStreamTemplate(Find("ministral-3")); }
TEST_CASE("chat_format stream: hermes-3-tool-use") { RunStreamTemplate(Find("hermes-3-tool-use")); }
TEST_CASE("chat_format stream: qwen2.5-7b") { RunStreamTemplate(Find("qwen2.5-7b")); }

TEST_CASE("chat_format stream: moved-from and empty feeds") {
    LlamaCppBackend be;
    std::string src;
    const std::string err = LoadCase(Find("qwen3.5-4b"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    ChatFmtPlan plan;
    std::unique_ptr<ChatFmtStream> stream;
    REQUIRE(be.PlanChat(UserTurn(false), plan, stream).ok());
    ChatFmtDelta d;
    CHECK(stream->Feed("", d).ok());
    CHECK(d.empty());
    ChatFmtStream moved(std::move(*stream));
    CHECK(stream->Feed("x", d).code == ErrorCode::kInvalidArgument);
    CHECK(stream->finished());
    CHECK(stream->raw_text().empty());
    CHECK(moved.Feed("partial reasoning", d).ok());
    CHECK(moved.raw_text() == "partial reasoning");
    // The stream does not reference the backend: it keeps working after the model is unloaded.
    be.Unload();
    CHECK(moved.Feed("</think>\n\ndone", d).ok());
    CHECK(moved.Finish(d).ok());
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT
