// Sonder Inference - template-aware chat formatting seam (see chat_format.h).
//
// The only SI translation unit that includes llama.cpp's common/chat.h. Every call into upstream
// code runs inside RunGuarded (NAT-02): upstream throws on template, schema and parse errors, and
// its exception texts can carry template source or model output, so only bounded, classified
// messages leave this file. The upstream aborts reachable from here are guarded by checks made
// before the call (docs/design/NAT-02-abort-barrier.md, "common chat seam").
//
// Upstream logging (common/log.h) is switched off before the first upstream call: with the
// threshold at -1 no LOG_* macro evaluates its arguments, and the log worker thread is never
// started. SONDER_LLAMACPP_COMMON_LOG=0..5 raises the threshold for debugging (upstream then logs
// prompts and model output to stderr from its own thread).
#include "sonder/backends/llamacpp/chat_format.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "request_guards.hpp"

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
// common/ is on the include path of this file only, as a system/external directory (see
// src/backends/llamacpp/CMakeLists.txt), so SI's warning level does not apply to upstream headers.
#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include "chat.h"
#include "common.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#include "parsers/parsers.h"
#include "sampling.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#endif

namespace sonder::backends::llamacpp {

bool HasChatTemplateBuildSupport() noexcept {
#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
    return true;
#else
    return false;
#endif
}

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

namespace {

constexpr std::size_t kMaxReasoningEffortBytes = 32;
constexpr std::size_t kMaxStreamToolCalls = 128;

void ConfigureUpstreamLogOnce() noexcept {
    static std::once_flag once;
    try {
        std::call_once(once, [] {
            int threshold = -1;
            if (const char* env = std::getenv("SONDER_LLAMACPP_COMMON_LOG");
                env != nullptr && env[0] >= '0' && env[0] <= '5' && env[1] == '\0') {
                threshold = env[0] - '0';
            }
            // Written once, before any upstream common/ code runs in this process (call_once
            // happens-before every later call), so the unsynchronised global is never raced.
            common_log_set_verbosity_thold(threshold);
        });
    } catch (...) {
        // std::call_once can only fail with std::system_error; the default threshold then stays.
    }
}

// Names the dedicated handler upstream picked for a template (common/parsers/parsers.h). The
// LFM2 handlers are file-static in chat.cpp and report as "specialized".
std::string HandlerName(const common_chat_template& tmpl) {
    if (tmpl.params_init != nullptr) {
        struct Entry {
            common_chat_params_init_fn fn;
            const char* name;
        };
        static constexpr Entry kHandlers[] = {
            {common_chat_params_init_cohere2moe, "cohere2moe"},
            {common_chat_params_init_deepseek_v3_2, "deepseek-v3.2"},
            {common_chat_params_init_functionary_v3_2, "functionary-v3.2"},
            {common_chat_params_init_gemma4, "gemma4"},
            {common_chat_params_init_gigachat_v3, "gigachat-v3"},
            {common_chat_params_init_gpt_oss, "gpt-oss"},
            {common_chat_params_init_harmony_xml, "harmony-xml"},
            {common_chat_params_init_k2_horizon, "k2-horizon"},
            {common_chat_params_init_kimi_k2, "kimi-k2"},
            {common_chat_params_init_kimi_k3, "kimi-k3"},
            {common_chat_params_init_ling3, "ling3"},
            {common_chat_params_init_llm_jp_harmony, "llm-jp-harmony"},
            {common_chat_params_init_minicpm5, "minicpm5"},
            {common_chat_params_init_minimax_m3, "minimax-m3"},
            {common_chat_params_init_ministral_3, "ministral3"},
            {common_chat_params_init_muse_glimmer, "muse-glimmer"},
            {common_chat_params_init_muse_spark, "muse-spark"},
            {common_chat_params_init_qwen3_coder, "qwen3-coder"},
            {common_chat_params_init_translate_gemma, "translate-gemma"},
        };
        for (const Entry& e : kHandlers) {
            if (e.fn == tmpl.params_init) return e.name;
        }
        return "specialized";
    }
    if (tmpl.analysis) return "autoparser";
    return {};
}

bool IsKnownRole(std::string_view role) noexcept {
    return role == "system" || role == "developer" || role == "user" || role == "assistant" || role == "tool";
}

bool IsReasoningEffortToken(std::string_view s) noexcept {
    if (s.empty() || s.size() > kMaxReasoningEffortBytes) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

Status ValidateRequest(const ChatFmtRequest& req) {
    if (req.messages.empty()) return Status::Error(ErrorCode::kInvalidArgument, "chat request has no messages");
    if (req.messages.size() > kMaxChatFmtMessages) {
        return Status::Error(ErrorCode::kInvalidArgument, "chat request has too many messages");
    }
    for (const ChatFmtMessage& m : req.messages) {
        if (!IsKnownRole(m.role)) return Status::Error(ErrorCode::kInvalidArgument, "chat message has an unknown role");
        if (m.tool_calls.size() > kMaxStreamToolCalls) {
            return Status::Error(ErrorCode::kInvalidArgument, "chat message has too many tool calls");
        }
        for (const ChatFmtToolCall& tc : m.tool_calls) {
            if (tc.name.empty()) return Status::Error(ErrorCode::kInvalidArgument, "tool call in history has no name");
        }
    }
    if (req.tools.size() > kMaxChatFmtTools) {
        return Status::Error(ErrorCode::kInvalidArgument, "too many tools (maximum is 128)");
    }
    for (const ChatFmtTool& t : req.tools) {
        if (t.name.empty()) return Status::Error(ErrorCode::kInvalidArgument, "tool has no name");
    }
    if (!req.reasoning_effort.empty() && !IsReasoningEffortToken(req.reasoning_effort)) {
        return Status::Error(ErrorCode::kInvalidArgument, "reasoning_effort must be a short identifier");
    }
    if (req.json_schema.size() > kMaxGrammarBytes) {
        return Status::Error(ErrorCode::kInvalidArgument, "json_schema exceeds the grammar size limit");
    }
    return Status::Ok();
}

common_chat_tool_choice ToUpstream(ChatFmtToolChoice c) noexcept {
    switch (c) {
        case ChatFmtToolChoice::kNone:
            return COMMON_CHAT_TOOL_CHOICE_NONE;
        case ChatFmtToolChoice::kRequired:
            return COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        case ChatFmtToolChoice::kAuto:
        default:
            return COMMON_CHAT_TOOL_CHOICE_AUTO;
    }
}

common_chat_templates_inputs BuildInputs(const ChatFmtRequest& req) {
    common_chat_templates_inputs in;
    in.use_jinja = true;
    in.add_generation_prompt = req.add_generation_prompt;
    in.messages.reserve(req.messages.size());
    for (const ChatFmtMessage& m : req.messages) {
        common_chat_msg cm;
        cm.role = m.role;
        cm.content = m.content;
        cm.reasoning_content = m.reasoning_content;
        cm.tool_call_id = m.tool_call_id;
        cm.tool_name = m.tool_name;
        cm.tool_calls.reserve(m.tool_calls.size());
        for (const ChatFmtToolCall& tc : m.tool_calls) {
            common_chat_tool_call call;
            call.name = tc.name;
            // Templates that take object arguments parse this text; "" is not JSON.
            call.arguments = tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json;
            call.id = tc.id;
            cm.tool_calls.push_back(std::move(call));
        }
        in.messages.push_back(std::move(cm));
    }
    in.tools.reserve(req.tools.size());
    for (const ChatFmtTool& t : req.tools) {
        common_chat_tool tool;
        tool.name = t.name;
        tool.description = t.description;
        // An empty {} schema means "no parameters" upstream (common_chat_tool_parameters).
        tool.parameters = t.parameters_json.empty() ? std::string("{}") : t.parameters_json;
        in.tools.push_back(std::move(tool));
    }
    in.tool_choice = ToUpstream(req.tool_choice);
    in.parallel_tool_calls = req.parallel_tool_calls;
    in.reasoning_format = req.extract_reasoning ? COMMON_REASONING_FORMAT_AUTO : COMMON_REASONING_FORMAT_NONE;
    in.enable_thinking = req.enable_thinking.value_or(true);
    // Same mapping as llama-server (tools/server/server-common.cpp, "reasoning_effort").
    if (req.reasoning_effort == "none") {
        in.enable_thinking = false;
    } else if (!req.reasoning_effort.empty()) {
        // Validated as [A-Za-z0-9_-]+, so quoting is the whole JSON encoding.
        in.chat_template_kwargs["reasoning_effort"] = "\"" + req.reasoning_effort + "\"";
    }
    in.json_schema = req.json_schema;
    return in;
}

// Trigger conversion exactly as common/sampling.cpp builds the lazy grammar sampler.
void ConvertTriggers(const std::vector<common_grammar_trigger>& triggers, ChatFmtPlan& plan) {
    for (const common_grammar_trigger& t : triggers) {
        switch (t.type) {
            case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                plan.trigger_patterns.push_back(regex_escape(t.value));
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                plan.trigger_patterns.push_back(t.value);
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                const std::string& p = t.value;
                std::string anchored = "^$";
                if (!p.empty()) {
                    anchored = (p.front() != '^' ? "^" : "") + p + (p.back() != '$' ? "$" : "");
                }
                plan.trigger_patterns.push_back(std::move(anchored));
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                plan.trigger_tokens.push_back(static_cast<Token>(t.token));
                break;
        }
    }
}

bool IsSpaceByte(char c) noexcept { return std::isspace(static_cast<unsigned char>(c)) != 0; }

// Prefill tokens exactly as common/sampling.cpp computes them from the generation prompt: special
// tokens parsed, and a leading space-only piece the text did not start with is dropped.
std::vector<Token> PrefillTokens(const llama_vocab* vocab, const std::string& generation_prompt) {
    std::vector<Token> out;
    if (generation_prompt.empty()) return out;
    const std::vector<llama_token> toks = common_tokenize(vocab, generation_prompt, false, true);
    for (std::size_t i = 0; i < toks.size(); ++i) {
        if (i == 0) {
            const std::string piece = common_token_to_piece(vocab, toks[i], true);
            if (!piece.empty() && IsSpaceByte(piece[0]) && !IsSpaceByte(generation_prompt[0])) continue;
        }
        out.push_back(static_cast<Token>(toks[i]));
    }
    return out;
}

// Appends to `delta` what `cur` adds beyond `sent`, if `cur` extends it. A parse that went
// backwards delivers nothing and keeps `sent`: text already delivered is never retracted.
bool AppendIfExtends(std::string& sent, const std::string& cur, std::string& delta) {
    if (cur.size() < sent.size() || cur.compare(0, sent.size(), sent) != 0) return false;
    if (cur.size() == sent.size()) return true;
    delta.append(cur, sent.size(), std::string::npos);
    sent.append(cur, sent.size(), std::string::npos);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// ChatFmtStream
// ---------------------------------------------------------------------------------------------

struct ChatFmtStream::State {
    explicit State(common_chat_session s) : session(std::move(s)) {}

    struct SentCall {
        bool header = false;  // id + name delivered
        std::string arguments;
    };

    common_chat_session session;
    std::string raw;  // every byte fed
    std::string sent_content;
    std::string sent_reasoning;
    std::vector<SentCall> sent_calls;
    bool finished = false;
    bool saw_tool_call = false;

    // Delivers the part of `cur` not delivered yet. A tool call's first fragment waits until its
    // name can no longer grow: arguments started, a later call exists, or the parse is final.
    void Emit(const common_chat_msg& cur, bool final_pass, ChatFmtDelta& out) {
        AppendIfExtends(sent_reasoning, cur.reasoning_content, out.reasoning);
        AppendIfExtends(sent_content, cur.content, out.content);
        const std::size_t n = std::min(cur.tool_calls.size(), kMaxStreamToolCalls);
        if (sent_calls.size() < n) sent_calls.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const common_chat_tool_call& tc = cur.tool_calls[i];
            SentCall& sc = sent_calls[i];
            if (!sc.header) {
                const bool name_final = !tc.arguments.empty() || i + 1 < cur.tool_calls.size() || final_pass;
                if (tc.name.empty() || !name_final) break;  // later calls wait for this one
                ChatFmtToolDelta d;
                d.index = static_cast<std::uint32_t>(i);
                d.id = tc.id;
                d.name = tc.name;
                d.arguments_delta = tc.arguments;
                sc.header = true;
                sc.arguments = tc.arguments;
                saw_tool_call = true;
                out.tool_calls.push_back(std::move(d));
                continue;
            }
            std::string add;
            if (AppendIfExtends(sc.arguments, tc.arguments, add) && !add.empty()) {
                ChatFmtToolDelta d;
                d.index = static_cast<std::uint32_t>(i);
                d.arguments_delta = std::move(add);
                out.tool_calls.push_back(std::move(d));
            }
        }
    }
};

ChatFmtStream::ChatFmtStream(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}
ChatFmtStream::~ChatFmtStream() = default;
ChatFmtStream::ChatFmtStream(ChatFmtStream&&) noexcept = default;
ChatFmtStream& ChatFmtStream::operator=(ChatFmtStream&&) noexcept = default;

namespace {
void ClearDelta(ChatFmtDelta& out) noexcept {
    out.content.clear();
    out.reasoning.clear();
    out.tool_calls.clear();
}
}  // namespace

Status ChatFmtStream::Feed(std::string_view text, ChatFmtDelta& out) noexcept {
    ClearDelta(out);
    if (!state_) return Status::Error(ErrorCode::kInvalidArgument, "chat stream is empty (moved from)");
    if (state_->finished) return Status::Error(ErrorCode::kInvalidArgument, "chat stream: Feed after Finish");
    if (text.empty()) return Status::Ok();
    return RunGuarded(ErrorCode::kDecodeFailed, "chat_stream_feed", [&]() -> Status {
        state_->raw.append(text);
        try {
            // session.feed() appends before parsing, so text survives a failed partial parse.
            const common_chat_msg& cur = state_->session.feed(common_chat_input(std::string(text)));
            state_->Emit(cur, /*final_pass=*/false, out);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception&) {
            // The partial output does not parse yet: nothing new is visible.
            ClearDelta(out);
        }
        return Status::Ok();
    });
}

Status ChatFmtStream::Finish(ChatFmtDelta& out) noexcept {
    ClearDelta(out);
    if (!state_) return Status::Error(ErrorCode::kInvalidArgument, "chat stream is empty (moved from)");
    // Guards upstream's GGML_ASSERT(!finished) in common_chat_session::finish (chat.cpp).
    if (state_->finished) return Status::Error(ErrorCode::kInvalidArgument, "chat stream: Finish called twice");
    state_->finished = true;
    return RunGuarded(ErrorCode::kDecodeFailed, "chat_stream_finish", [&]() -> Status {
        try {
            const common_chat_msg& cur = state_->session.finish();
            state_->Emit(cur, /*final_pass=*/true, out);
            return Status::Ok();
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception&) {
            // The complete parse failed; msg() is still the last successful partial parse.
            ClearDelta(out);
            state_->Emit(state_->session.msg(), /*final_pass=*/true, out);
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "chat_stream_finish: model output does not match the template's format");
        }
    });
}

bool ChatFmtStream::saw_tool_call() const noexcept { return state_ && state_->saw_tool_call; }
bool ChatFmtStream::finished() const noexcept { return !state_ || state_->finished; }
const std::string& ChatFmtStream::raw_text() const noexcept {
    static const std::string kEmpty;
    return state_ ? state_->raw : kEmpty;
}

// ---------------------------------------------------------------------------------------------
// ChatTemplateSet
// ---------------------------------------------------------------------------------------------

struct ChatTemplateSet::Impl {
    common_chat_templates_ptr tmpls;
    const llama_vocab* vocab = nullptr;
    ChatTemplateInfo info;
    std::string handler_default;
    std::string handler_tool_use;
    bool has_tool_use = false;
};

ChatTemplateSet::ChatTemplateSet(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ChatTemplateSet::~ChatTemplateSet() = default;

const ChatTemplateInfo& ChatTemplateSet::info() const noexcept { return impl_->info; }

Status ChatTemplateSet::Create(const void* model_handle, std::string_view template_override_source,
                               std::shared_ptr<const ChatTemplateSet>& out, ChatTemplateInfo& info) noexcept {
    out.reset();
    info = ChatTemplateInfo{};
    auto fail = [&info](Status s) {
        try {
            info.error = s.message;
        } catch (...) {
        }
        return s;
    };
    if (model_handle == nullptr) return fail(Status::Error(ErrorCode::kNotLoaded, "no model loaded"));
    if (template_override_source.size() > kMaxChatTemplateSourceBytes) {
        return fail(Status::Error(ErrorCode::kInvalidArgument, "chat template override exceeds 256 KiB"));
    }
    if (template_override_source.find('\0') != std::string_view::npos) {
        return fail(Status::Error(ErrorCode::kInvalidArgument, "chat template override contains a NUL byte"));
    }
    ConfigureUpstreamLogOnce();
    const auto* model = static_cast<const llama_model*>(model_handle);

    std::unique_ptr<Impl> impl;
    Status s = RunGuarded(
        ErrorCode::kLoadFailed, "chat_templates_init",
        [&]() -> Status {
            impl = std::make_unique<Impl>();
            impl->vocab = llama_model_get_vocab(model);
            if (impl->vocab == nullptr) return Status::Error(ErrorCode::kLoadFailed, "model has no vocabulary");
            // Non-null model: upstream's GGML_ASSERT(model != nullptr) for an empty override holds.
            impl->tmpls = common_chat_templates_init(model, std::string(template_override_source));
            if (!impl->tmpls) return Status::Error(ErrorCode::kLoadFailed, "chat template initialisation failed");

            ChatTemplateInfo& ti = impl->info;
            ti.overridden = !template_override_source.empty();
            ti.has_explicit_template = common_chat_templates_was_explicit(impl->tmpls.get());
            const std::string src_default = common_chat_templates_source(impl->tmpls.get());
            const std::string src_tool_use = common_chat_templates_source(impl->tmpls.get(), "tool_use");
            ti.source_sha256 = hash_sha256_hex(src_default.data(), src_default.size());

            // The handler and caps are private to upstream's template set; re-parse the effective
            // sources once to read them (common_chat_template's constructor runs the same
            // detection and, without a dedicated handler, the same autoparser analysis).
            const llama_vocab* vocab = impl->vocab;
            const auto piece_or_empty = [vocab](llama_token t) {
                return t == LLAMA_TOKEN_NULL ? std::string() : common_token_to_piece(vocab, t, true);
            };
            const std::string bos = piece_or_empty(llama_vocab_bos(vocab));
            const std::string eos = piece_or_empty(llama_vocab_eos(vocab));
            const common_chat_template probe_default(src_default, bos, eos);
            impl->handler_default = HandlerName(probe_default);
            const common_chat_template* tools_probe = &probe_default;
            std::unique_ptr<common_chat_template> probe_tool_use;
            if (!src_tool_use.empty()) {
                try {
                    probe_tool_use = std::make_unique<common_chat_template>(src_tool_use, bos, eos);
                    impl->has_tool_use = true;
                    impl->handler_tool_use = HandlerName(*probe_tool_use);
                    tools_probe = probe_tool_use.get();
                } catch (const std::bad_alloc&) {
                    throw;
                } catch (const std::exception&) {
                    // Upstream ignores an unparsable tool_use variant the same way.
                    impl->has_tool_use = false;
                }
            }
            ti.handler = impl->handler_default;
            ti.supports_tools = tools_probe->original_caps().supports_tools;
            ti.supports_tool_calls = tools_probe->original_caps().supports_tool_calls;
            try {
                ti.supports_enable_thinking = common_chat_templates_support_enable_thinking(impl->tmpls.get());
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception&) {
                ti.supports_enable_thinking = false;
            }
            ti.available = true;
            return Status::Ok();
        },
        ErrorCode::kLoadFailed);
    if (!s.ok()) return fail(std::move(s));
    try {
        info = impl->info;
        out = std::shared_ptr<const ChatTemplateSet>(new ChatTemplateSet(std::move(impl)));
    } catch (...) {
        out.reset();
        return fail(Status::Error(ErrorCode::kLoadFailed, "chat_templates_init: out of memory"));
    }
    return Status::Ok();
}

Status ChatTemplateSet::Plan(const ChatFmtRequest& request, ChatFmtPlan& plan,
                             std::unique_ptr<ChatFmtStream>& stream) const noexcept {
    stream.reset();
    plan = ChatFmtPlan{};
    if (Status v = ValidateRequest(request); !v.ok()) return v;
    if (!impl_ || !impl_->tmpls) {
        // Guards upstream's GGML_ASSERT(tmpls != nullptr) in common_chat_templates_apply.
        return Status::Error(ErrorCode::kUnsupported, "chat templates not initialised");
    }
    return RunGuarded(
        ErrorCode::kInvalidArgument, "chat_template_plan",
        [&]() -> Status {
            const common_chat_templates_inputs in = BuildInputs(request);
            common_chat_session session(impl_->tmpls.get(), impl_->vocab, in);
            common_params_sampling sampling;
            session.apply_sampling(sampling);

            for (const common_chat_prompt_part& part : session.prompt().parts) {
                if (part.text.empty()) continue;
                if (!plan.parts.empty() && plan.parts.back().is_input == part.is_input) {
                    plan.parts.back().text += part.text;
                } else {
                    plan.parts.push_back(ChatFmtPromptPart{part.text, part.is_input});
                }
            }
            const bool uses_tool_use = !request.tools.empty() && impl_->has_tool_use;
            plan.format = uses_tool_use ? impl_->handler_tool_use : impl_->handler_default;
            plan.parser_format = common_chat_format_name(session.format());
            plan.generation_prompt = session.generation_prompt();
            plan.grammar = session.grammar();
            plan.grammar_lazy = !plan.grammar.empty() && sampling.grammar_lazy;
            ConvertTriggers(sampling.grammar_triggers, plan);

            // std::set iterates ascending, so the ids come out sorted. Keep only texts that
            // tokenize back to exactly their id: SI's sampler rejects any other preserved text.
            for (const llama_token id : sampling.preserved_tokens) {
                std::string text = common_token_to_piece(impl_->vocab, id, true);
                const std::vector<llama_token> back = common_tokenize(impl_->vocab, text, false, true);
                if (back.size() == 1 && back[0] == id) {
                    plan.preserved_tokens.push_back(std::move(text));
                    plan.preserved_token_ids.push_back(static_cast<Token>(id));
                }
            }

            plan.additional_stops = session.additional_stops();
            plan.thinking_start_tag = session.thinking_start_tag();
            plan.thinking_end_tags = session.thinking_end_tags();
            plan.supports_thinking = !plan.thinking_start_tag.empty() || !plan.thinking_end_tags.empty();

            const bool drop_grammar = request.grammar_mode == ChatFmtGrammarMode::kOff ||
                                      (request.grammar_mode == ChatFmtGrammarMode::kForcedOnly &&
                                       request.tool_choice == ChatFmtToolChoice::kAuto);
            if (drop_grammar || plan.grammar.empty()) {
                plan.grammar.clear();
                plan.grammar_lazy = false;
                plan.trigger_patterns.clear();
                plan.trigger_tokens.clear();
            } else if (!plan.grammar_lazy) {
                // Template-built grammar (tool calls or json_schema output): prefilled like
                // common_sampler_init does for TOOL_CALLS / OUTPUT_FORMAT grammars.
                plan.grammar_prefill = PrefillTokens(impl_->vocab, plan.generation_prompt);
            }

            stream = std::unique_ptr<ChatFmtStream>(
                new ChatFmtStream(std::make_unique<ChatFmtStream::State>(std::move(session))));
            return Status::Ok();
        },
        ErrorCode::kDecodeFailed);
}

#else  // !SONDER_LLAMACPP_HAS_COMMON_CHAT

namespace {
Status NotBuilt() {
    return Status::Error(ErrorCode::kUnsupported,
                         "chat templates not built (configure with -DSONDER_LLAMACPP_CHAT_TEMPLATES=ON)");
}
}  // namespace

struct ChatFmtStream::State {};
ChatFmtStream::ChatFmtStream(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}
ChatFmtStream::~ChatFmtStream() = default;
ChatFmtStream::ChatFmtStream(ChatFmtStream&&) noexcept = default;
ChatFmtStream& ChatFmtStream::operator=(ChatFmtStream&&) noexcept = default;
Status ChatFmtStream::Feed(std::string_view, ChatFmtDelta& out) noexcept {
    out.content.clear();
    out.reasoning.clear();
    out.tool_calls.clear();
    return NotBuilt();
}
Status ChatFmtStream::Finish(ChatFmtDelta& out) noexcept { return Feed({}, out); }
bool ChatFmtStream::saw_tool_call() const noexcept { return false; }
bool ChatFmtStream::finished() const noexcept { return true; }
const std::string& ChatFmtStream::raw_text() const noexcept {
    static const std::string kEmpty;
    return kEmpty;
}

struct ChatTemplateSet::Impl {
    ChatTemplateInfo info;
};
ChatTemplateSet::ChatTemplateSet(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ChatTemplateSet::~ChatTemplateSet() = default;
const ChatTemplateInfo& ChatTemplateSet::info() const noexcept { return impl_->info; }
Status ChatTemplateSet::Create(const void*, std::string_view, std::shared_ptr<const ChatTemplateSet>& out,
                               ChatTemplateInfo& info) noexcept {
    out.reset();
    info = ChatTemplateInfo{};
    Status s = NotBuilt();
    try {
        info.error = s.message;
    } catch (...) {
    }
    return s;
}
Status ChatTemplateSet::Plan(const ChatFmtRequest&, ChatFmtPlan& plan, std::unique_ptr<ChatFmtStream>& stream) const
    noexcept {
    stream.reset();
    plan = ChatFmtPlan{};
    return NotBuilt();
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT

}  // namespace sonder::backends::llamacpp
