// Hermes-style tool format (core): the `<tool_call>{json}</tool_call>` system prompt, the forced-choice
// GBNF, the incremental stream parser and the one-shot extractor. Moved verbatim from the server
// module (src/server/src/tool_call_parser.cpp); the server header forwards here.
#include "chat/tool_format_hermes.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "chat/json_schema_gbnf.hpp"

namespace sonder::inference::server::detail {

namespace {

bool is_fence_open_boundary(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '{' || c == '[';
}

std::string_view trim_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) {
        s.remove_suffix(1);
    }
    return s;
}

constexpr std::string_view kXmlOpen = "<tool_call>";
constexpr std::string_view kXmlClose = "</tool_call>";
constexpr std::string_view kFenceOpen = "```tool_call";
constexpr std::string_view kFenceClose = "```";

// Longest suffix of `s` that is a proper prefix of either opening tag.
std::size_t trailing_partial_open_len(std::string_view s) noexcept {
    std::size_t best = 0;
    for (const std::string_view tag : {kXmlOpen, kFenceOpen}) {
        const std::size_t max_k = std::min(s.size(), tag.size() - 1);
        for (std::size_t k = max_k; k > best; --k) {
            if (s.compare(s.size() - k, k, tag.data(), k) == 0) {
                best = k;
                break;
            }
        }
    }
    return best;
}

// Parses one tool call JSON object {"name": "...", "arguments": ...} or array of them.
bool parse_tool_call_objects(std::string_view payload, std::vector<std::pair<std::string, std::string>>& out) {
    const std::string_view trimmed = trim_ws(payload);
    if (trimmed.empty()) {
        return false;
    }
    auto parsed = json::parse(trimmed, json::ParseLimits{64, 16384});
    if (!parsed.ok()) {
        return false;
    }
    auto extract_one = [&](const json::Value& obj) -> bool {
        if (!obj.is_object()) return false;
        const json::Value* name = obj.find("name");
        if (name == nullptr || !name->is_string() || !is_valid_tool_name(name->as_string())) return false;
        const json::Value* args = obj.find("arguments");
        std::string args_str = "{}";
        if (args != nullptr && !args->is_null()) {
            if (args->is_string()) {
                auto parsed_args = json::parse(args->as_string(), json::ParseLimits{64, 16384});
                if (!parsed_args.ok() || !parsed_args.value().is_object()) {
                    return false;
                }
                args_str = args->as_string();
            } else if (args->is_object()) {
                args_str = args->dump();
            } else {
                return false;
            }
        }
        out.emplace_back(name->as_string(), std::move(args_str));
        return true;
    };
    if (parsed.value().is_object()) {
        return extract_one(parsed.value());
    }
    if (parsed.value().is_array() && !parsed.value().as_array().empty() &&
        parsed.value().as_array().size() <= kMaxToolCallsPerMessage) {
        for (const auto& item : parsed.value().as_array()) {
            if (!extract_one(item)) {
                out.clear();
                return false;
            }
        }
        return true;
    }
    return false;
}

}  // namespace

bool is_valid_tool_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128) {
        return false;
    }
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '-' || c == '.';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::string format_tools_system_prompt(const std::vector<ToolDefinition>& tools,
                                       const std::optional<ToolChoice>& choice,
                                       std::optional<bool> parallel_tool_calls) {
    if (tools.empty()) {
        return {};
    }
    std::string out = "You may call the following functions when helpful. To invoke a function, respond with:\n"
                      "<tool_call>{\"name\": \"<function_name>\", \"arguments\": {<json_arguments>}}</tool_call>\n\n"
                      "Available tools:\n";
    for (const auto& t : tools) {
        out += "- ";
        out += t.name;
        if (!t.description.empty()) {
            out += ": ";
            out += t.description;
        }
        if (!t.parameters_json.empty()) {
            out += "\n  parameters: ";
            out += t.parameters_json;
        }
        out += "\n";
    }
    const bool suppress_calls = choice && choice->mode == ToolChoiceMode::none;
    if (choice) {
        switch (choice->mode) {
            case ToolChoiceMode::none:
                out += "\nDo not call any tool in this response.\n";
                break;
            case ToolChoiceMode::required:
                out += "\nYou MUST call at least one of the available tools in this response.\n";
                break;
            case ToolChoiceMode::function:
                out += "\nYou MUST call the function \"" + choice->function_name + "\" in this response.\n";
                break;
            case ToolChoiceMode::auto_choice:
                break;
        }
    }
    if (!suppress_calls && parallel_tool_calls && !*parallel_tool_calls) {
        out += "\nCall at most one tool in this response; do not emit multiple or parallel tool calls.\n";
    }
    return out;
}

namespace {

std::string canonical_tool_parameters(const ToolDefinition& tool) {
    if (tool.parameters_json.empty()) {
        return R"({"type":"object"})";
    }
    auto parsed = json::parse(tool.parameters_json);
    if (parsed.ok()) {
        return canonical_json_dump(parsed.value());
    }
    return tool.parameters_json;
}

std::string build_tool_call_cache_key(const std::vector<ToolDefinition>& tools, const ToolChoice& choice) {
    json::Array tool_entries;
    auto push_tool = [&](const ToolDefinition& t) {
        tool_entries.emplace_back(json::Object{
            {"name", t.name},
            {"parameters", canonical_tool_parameters(t)},
            {"strict", t.strict ? json::Value(*t.strict) : json::Value(nullptr)},
        });
    };
    if (choice.mode == ToolChoiceMode::function) {
        for (const auto& t : tools) {
            if (t.name == choice.function_name) {
                push_tool(t);
                break;
            }
        }
    } else {
        tool_entries.reserve(tools.size());
        for (const auto& t : tools) {
            push_tool(t);
        }
    }
    json::Object key_doc{
        {"mode", choice.mode == ToolChoiceMode::function ? "function" : "required"},
        {"function_name", choice.function_name},
        {"tools", std::move(tool_entries)},
    };
    return canonical_json_dump(json::Value(std::move(key_doc)));
}

Result<json::Value> validate_tool_params_for_engine(const ToolDefinition& tool, bool relax_nonstrict,
                                                  const StructuredGrammarEngine& engine, bool& relaxed_any) {
    const bool is_strict = tool.strict.value_or(false);
    if (tool.parameters_json.empty()) {
        return json::Value(json::Object{{"type", "object"}});
    }
    auto parsed = json::parse(tool.parameters_json);
    if (!parsed.ok() || !parsed.value().is_object()) {
        if (is_strict) {
            return Status(ErrorCode::invalid_argument,
                          "strict tool '" + tool.name + "' parameters schema is not a valid JSON object");
        }
        relaxed_any = true;
        return json::Value(json::Object{{"type", "object"}});
    }
    if (relax_nonstrict && !is_strict) {
        relaxed_any = true;
        return json::Value(json::Object{{"type", "object"}});
    }
    auto compiled = engine.compile_json_schema(parsed.value());
    if (!compiled.ok()) {
        if (is_strict) {
            return Status(ErrorCode::invalid_argument,
                          "strict tool '" + tool.name + "' parameters schema could not be compiled to strict grammar: " +
                              compiled.status().message());
        }
        relaxed_any = true;
        return json::Value(json::Object{{"type", "object"}});
    }
    return std::move(parsed).value();
}

void hoist_single_branch_defs(const json::Value& params_schema, json::Object& wrapper) {
    if (!params_schema.is_object()) return;
    const auto& p_obj = params_schema.as_object();
    for (const char* def_key : {"$defs", "definitions"}) {
        if (const json::Value* defs = p_obj.find(def_key); defs != nullptr && defs->is_object()) {
            wrapper.set(def_key, *defs);
        }
    }
}

Result<CompiledGrammar> compile_tool_call_grammar_uncached(const std::vector<ToolDefinition>& tools,
                                                           const ToolChoice& choice,
                                                           std::string_view canonical_key,
                                                           std::string_view tokenizer_identity,
                                                           const StructuredGrammarEngine& engine) {
    if (!engine.capabilities().active || !engine.capabilities().supports_json_schema) {
        return Status(ErrorCode::unsupported, engine.capabilities().detail);
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool relaxed_any = false;

    auto make_call_schema = [&](const ToolDefinition& tool, bool relax_nonstrict,
                                bool hoist_defs) -> Result<json::Value> {
        auto params = validate_tool_params_for_engine(tool, relax_nonstrict, engine, relaxed_any);
        if (!params.ok()) {
            return params.status();
        }
        json::Object wrapper{
            {"type", "object"},
            {"required", json::Array{"name", "arguments"}},
            {"additionalProperties", false}};
        if (hoist_defs) {
            hoist_single_branch_defs(params.value(), wrapper);
        }
        wrapper.set("properties",
                    json::Object{{"name", json::Object{{"const", tool.name}}},
                                 {"arguments", std::move(params).value()}});
        return json::Value(std::move(wrapper));
    };

    bool any_strict = false;
    bool any_nonstrict = false;
    auto build_call_schema = [&](bool relax_nonstrict) -> Result<json::Value> {
        any_strict = false;
        any_nonstrict = false;
        if (choice.mode == ToolChoiceMode::function) {
            const ToolDefinition* found = nullptr;
            for (const auto& t : tools) {
                if (t.name == choice.function_name) {
                    found = &t;
                    break;
                }
            }
            if (found == nullptr) {
                return Status(ErrorCode::invalid_argument,
                              "tool_choice function '" + choice.function_name + "' not found");
            }
            any_strict = found->strict.value_or(false);
            any_nonstrict = !any_strict;
            return make_call_schema(*found, relax_nonstrict, /*hoist_defs=*/true);
        }
        json::Array branches;
        branches.reserve(tools.size());
        const bool single = tools.size() == 1;
        for (const auto& t : tools) {
            if (t.strict.value_or(false)) any_strict = true;
            else any_nonstrict = true;
            auto branch = make_call_schema(t, relax_nonstrict, /*hoist_defs=*/single);
            if (!branch.ok()) {
                return branch.status();
            }
            branches.push_back(std::move(branch).value());
        }
        return branches.size() == 1 ? std::move(branches.front())
                                    : json::Value(json::Object{{"anyOf", std::move(branches)}});
    };

    auto call_schema = build_call_schema(/*relax_nonstrict=*/false);
    if (!call_schema.ok()) {
        return call_schema.status();
    }
    auto base = engine.compile_json_schema(call_schema.value());
    if (!base.ok()) {
        if (!any_nonstrict) {
            return Status(ErrorCode::invalid_argument,
                          "strict tool schema grammar compilation failed: " + base.status().message());
        }
        // Retry relaxing only non-strict tools while preserving strict:true schemas.
        auto relaxed_schema = build_call_schema(/*relax_nonstrict=*/true);
        if (!relaxed_schema.ok()) {
            return relaxed_schema.status();
        }
        base = engine.compile_json_schema(relaxed_schema.value());
        if (!base.ok()) {
            if (any_strict) {
                return Status(ErrorCode::invalid_argument,
                              "strict tool schema grammar compilation failed: " + base.status().message());
            }
            return base.status();
        }
        relaxed_any = true;
    }

    CompiledGrammar out = std::move(base).value();
    const std::size_t nl = out.gbnf.find('\n');
    if (nl == std::string::npos || out.gbnf.rfind("root ::= ", 0) != 0) {
        return Status(ErrorCode::internal, "unexpected GBNF root layout");
    }
    const std::string root_rhs = out.gbnf.substr(9, nl - 9);
    out.gbnf = std::string("root ::= \"<tool_call>\" space (") + root_rhs + ") \"</tool_call>\" space\n" +
               out.gbnf.substr(nl + 1);
    out.payload = out.gbnf;
    out.constraint_kind = GrammarConstraintKind::tool_call;
    out.normalized_schema_key = std::string(canonical_key);
    out.normalized_schema_hash = normalized_schema_hash(GrammarConstraintKind::tool_call, canonical_key);
    out.tokenizer_identity =
        tokenizer_identity.empty() ? std::string("default") : std::string(tokenizer_identity);
    out.capabilities.constraint_kind = GrammarConstraintKind::tool_call;
    out.capabilities.enforces_strict_schema = !relaxed_any;
    out.capabilities.uses_fallback_relaxation = relaxed_any;
    out.compile_duration = std::chrono::steady_clock::now() - t0;
    return out;
}

}  // namespace

Status validate_strict_tool_schemas(const std::vector<ToolDefinition>& tools, const std::optional<ToolChoice>& choice,
                                    const StructuredGrammarEngine& engine) {
    if (tools.empty() || (choice && choice->mode == ToolChoiceMode::none)) {
        return Status::success();
    }
    bool unused_relaxed = false;
    for (const auto& t : tools) {
        if (!t.strict.value_or(false)) continue;
        auto validated = validate_tool_params_for_engine(t, /*relax_nonstrict=*/false, engine, unused_relaxed);
        if (!validated.ok()) {
            return validated.status();
        }
    }
    return Status::success();
}

Result<std::shared_ptr<const CompiledGrammar>> build_tool_call_grammar(
    const std::vector<ToolDefinition>& tools, const ToolChoice& choice,
    CompiledGrammarCache* cache, std::string_view tokenizer_identity,
    const StructuredGrammarEngine& engine) {
    if (tools.empty()) {
        return Status(ErrorCode::invalid_argument, "cannot build tool call grammar without tools");
    }
    if (choice.mode != ToolChoiceMode::required && choice.mode != ToolChoiceMode::function) {
        return Status(ErrorCode::invalid_argument,
                      "tool call grammar is only built for required or named function tool_choice");
    }
    const std::string canonical_key = build_tool_call_cache_key(tools, choice);
    const std::string tok_id =
        tokenizer_identity.empty() ? std::string("default") : std::string(tokenizer_identity);
    if (cache != nullptr) {
        CompiledGrammarCacheKey key;
        key.engine = engine.kind();
        key.constraint_kind = GrammarConstraintKind::tool_call;
        key.tokenizer_identity = tok_id;
        key.normalized_schema_key = canonical_key;
        key.options_key = GrammarCompileOptions{}.cache_key_fragment();
        return cache->get_or_compile(key, [&]() {
            return compile_tool_call_grammar_uncached(tools, choice, canonical_key, tok_id, engine);
        });
    }
    auto compiled = compile_tool_call_grammar_uncached(tools, choice, canonical_key, tok_id, engine);
    if (!compiled.ok()) {
        return compiled.status();
    }
    return std::make_shared<const CompiledGrammar>(std::move(compiled).value());
}

Result<std::string> build_tool_call_gbnf(const std::vector<ToolDefinition>& tools, const ToolChoice& choice) {
    auto compiled = build_tool_call_grammar(tools, choice);
    if (!compiled.ok()) {
        return compiled.status();
    }
    return compiled.value()->gbnf;
}

// ================================================================= ToolCallStreamParser

ToolCallStreamParser::ToolCallStreamParser(std::string id_prefix, bool allow_parallel)
    : id_prefix_(std::move(id_prefix)), allow_parallel_(allow_parallel) {}

std::string ToolCallStreamParser::next_call_id() {
    return id_prefix_ + std::to_string(next_index_);
}

void ToolCallStreamParser::try_emit_payload(std::string_view payload, std::string_view raw_close,
                                            ToolCallStreamOutput& out) {
    std::vector<std::pair<std::string, std::string>> calls;
    if (!parse_tool_call_objects(payload, calls)) {
        // Fail-safe: never drop model output that failed JSON tool-call validation.
        out.visible_text += raw_open_;
        out.visible_text += payload;
        out.visible_text += raw_close;
        return;
    }
    const std::size_t allowed =
        allow_parallel_ ? calls.size() : std::min<std::size_t>(calls.size(), next_index_ == 0u ? 1u : 0u);
    for (std::size_t i = 0; i < allowed; ++i) {
        ParsedToolEvent ev;
        ev.index = next_index_;
        ev.id = next_call_id();
        ++next_index_;
        ev.name = std::move(calls[i].first);
        ev.arguments_json = std::move(calls[i].second);
        completed_.push_back(ToolCall{ev.id, ev.name, ev.arguments_json});
        out.tool_calls.push_back(std::move(ev));
    }
}

ToolCallStreamOutput ToolCallStreamParser::feed(std::string_view chunk) {
    ToolCallStreamOutput out;
    if (chunk.empty()) {
        return out;
    }
    buf_.append(chunk.data(), chunk.size());

    for (;;) {
        if (state_ == State::text) {
            const std::size_t xml_pos = buf_.find(kXmlOpen);
            const std::size_t fence_pos = buf_.find(kFenceOpen);
            std::size_t open_pos = std::string::npos;
            bool is_xml = false;
            if (xml_pos != std::string::npos && (fence_pos == std::string::npos || xml_pos <= fence_pos)) {
                open_pos = xml_pos;
                is_xml = true;
            } else if (fence_pos != std::string::npos) {
                open_pos = fence_pos;
                is_xml = false;
            }

            if (open_pos == std::string::npos) {
                const std::size_t keep = trailing_partial_open_len(buf_);
                if (buf_.size() > keep) {
                    out.visible_text.append(buf_.data(), buf_.size() - keep);
                    buf_.erase(0, buf_.size() - keep);
                }
                break;
            }

            if (!is_xml) {
                const std::size_t after_fence = open_pos + kFenceOpen.size();
                if (after_fence == buf_.size()) {
                    // Wait for 1 more byte to distinguish ```tool_call\n from ```tool_call_notes.
                    if (open_pos > 0) {
                        out.visible_text.append(buf_.data(), open_pos);
                        buf_.erase(0, open_pos);
                    }
                    break;
                }
                if (!is_fence_open_boundary(buf_[after_fence])) {
                    // Ordinary markdown fence like ```tool_call_example: emit as plain text.
                    out.visible_text.append(buf_.data(), after_fence);
                    buf_.erase(0, after_fence);
                    continue;
                }
            }

            if (open_pos > 0) {
                out.visible_text.append(buf_.data(), open_pos);
            }
            if (is_xml) {
                raw_open_ = std::string(kXmlOpen);
                buf_.erase(0, open_pos + kXmlOpen.size());
                state_ = State::in_xml;
            } else {
                raw_open_ = std::string(kFenceOpen);
                buf_.erase(0, open_pos + kFenceOpen.size());
                state_ = State::in_fence;
            }
            reset_scan_state();
            continue;
        }

        // Incremental O(N) scan for closing tag (`</tool_call>` or `` ``` ``)
        // outside JSON double-quoted string literals so embedded closing markers
        // inside tool arguments do not prematurely truncate the payload and
        // byte-by-byte streaming stays strictly linear time.
        const std::string_view close_tag = (state_ == State::in_xml) ? kXmlClose : kFenceClose;
        const char lead = close_tag.front();
        std::size_t close_pos = std::string::npos;
        const std::size_t scan_limit = std::min(buf_.size(), kMaxToolCallPayloadBytes + 1u);
        while (scan_pos_ < scan_limit) {
            const char c = buf_[scan_pos_];
            if (in_str_) {
                if (esc_) {
                    esc_ = false;
                } else if (c == '\\') {
                    esc_ = true;
                } else if (c == '"') {
                    in_str_ = false;
                }
                ++scan_pos_;
                continue;
            }
            if (c == '"') {
                in_str_ = true;
                ++scan_pos_;
                continue;
            }
            if (c == lead) {
                const std::size_t rem = buf_.size() - scan_pos_;
                if (rem < close_tag.size()) {
                    if (close_tag.compare(0, rem, buf_.data() + scan_pos_, rem) == 0) {
                        // Partial closing marker right at the chunk boundary: pause here.
                        break;
                    }
                } else if (std::string_view(buf_).substr(scan_pos_, close_tag.size()) == close_tag) {
                    close_pos = scan_pos_;
                    break;
                }
            }
            ++scan_pos_;
        }

        if (close_pos == std::string::npos) {
            if (scan_pos_ > kMaxToolCallPayloadBytes) {
                // Payload exceeded kMaxToolCallPayloadBytes without closing: flush only
                // the bounded overflow prefix as plain text and re-enter text mode on
                // the remainder so subsequent tool calls in the same chunk still parse.
                out.visible_text += raw_open_;
                out.visible_text.append(buf_.data(), kMaxToolCallPayloadBytes);
                buf_.erase(0, kMaxToolCallPayloadBytes);
                raw_open_.clear();
                reset_scan_state();
                state_ = State::text;
                continue;
            }
            break;
        }
        const std::string payload = buf_.substr(0, close_pos);
        buf_.erase(0, close_pos + close_tag.size());
        try_emit_payload(payload, close_tag, out);
        raw_open_.clear();
        reset_scan_state();
        state_ = State::text;
    }

    return out;
}

ToolCallStreamOutput ToolCallStreamParser::flush() {
    ToolCallStreamOutput out;
    if (state_ == State::text) {
        if (!buf_.empty()) {
            out.visible_text += buf_;
            buf_.clear();
        }
    } else {
        if (!buf_.empty()) {
            try_emit_payload(buf_, "", out);
            buf_.clear();
        } else if (!raw_open_.empty()) {
            out.visible_text += raw_open_;
        }
        raw_open_.clear();
        reset_scan_state();
        state_ = State::text;
    }
    return out;
}

ExtractedToolOutput extract_tool_calls(std::string_view full_text, std::string id_prefix, bool allow_parallel) {
    ToolCallStreamParser parser(std::move(id_prefix), allow_parallel);
    const ToolCallStreamOutput part1 = parser.feed(full_text);
    const ToolCallStreamOutput part2 = parser.flush();
    ExtractedToolOutput out;
    out.visible_text = part1.visible_text + part2.visible_text;
    out.tool_calls = parser.completed_calls();
    return out;
}

}  // namespace sonder::inference::server::detail
