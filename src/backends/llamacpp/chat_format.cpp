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
//
// At the pin one upstream write bypassed common_log: json-schema-to-grammar.cpp's check_errors()
// printed "WARNING: JSON schema conversion was incomplete: <pattern> ..." with fprintf(stderr)
// whenever a regex `pattern` has no grammar equivalent, and the text is request data. SI patch 0002
// (third_party/ggml-patches) sends it through common_log, which is silenced above. Plan still
// rejects such patterns before the session is built: it reads every tool schema and json_schema
// with upstream's own schema reader and returns kInvalidArgument (no request text) when any
// pattern would take that path (CheckSchemaPatterns), because upstream then "accepts any string"
// and the grammar would no longer enforce the pattern. SI's own GBNF engine rejects unsupported
// patterns the same way.
#include "sonder/backends/llamacpp/chat_format.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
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
#include "json-schema.h"
#include "json.h"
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

static_assert(kMaxChatFmtToolsBytes == kMaxGrammarBytes, "tool budget is documented as kMaxGrammarBytes");
static_assert(kMaxChatFmtFieldBytes <= kMaxChatFmtToolsBytes && kMaxChatFmtToolsBytes <= kMaxChatFmtRequestBytes,
              "per-field <= all tools <= whole request");

// ---------------------------------------------------------------------------------------------
// Request validation (both builds)
// ---------------------------------------------------------------------------------------------

namespace {

constexpr std::size_t kMaxReasoningEffortBytes = 32;

bool IsKnownRole(std::string_view role) noexcept {
    return role == "system" || role == "developer" || role == "user" || role == "assistant" || role == "tool";
}

bool IsReasoningEffortToken(std::string_view s) noexcept {
    if (s.empty() || s.size() > kMaxReasoningEffortBytes) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

// True when the deepest `[` / `{` nesting of `text`, read as JSON outside string literals, is at
// most `limit`. One pass, no recursion, stops at the first level past the limit. Not a validator:
// malformed text is left to upstream's parser, which reads string boundaries the same way for
// every prefix it accepts, so it never builds anything deeper than this scan measured.
bool JsonDepthWithin(std::string_view text, std::size_t limit) noexcept {
    std::size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char c : text) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            case '"':
                in_string = true;
                break;
            case '[':
            case '{':
                if (++depth > limit) return false;
                break;
            case ']':
            case '}':
                if (depth > 0) --depth;
                break;
            default:
                break;
        }
    }
    return true;
}

// Running byte total checked against a ceiling without overflow: each Take compares the new field
// with the room left, so the sum is never formed past the ceiling.
class ByteBudget {
public:
    explicit ByteBudget(std::size_t ceiling) noexcept : left_(ceiling) {}
    [[nodiscard]] bool Take(std::size_t n) noexcept {
        if (n > left_) return false;
        left_ -= n;
        return true;
    }

private:
    std::size_t left_;
};

Status Invalid(const char* fixed_message) { return Status::Error(ErrorCode::kInvalidArgument, fixed_message); }

}  // namespace

std::vector<ChatFmtPromptPart> MergeChatFmtPromptParts(std::vector<ChatFmtPromptPart> rendered) {
    std::vector<ChatFmtPromptPart> out;
    out.reserve(rendered.size());
    bool input_since_last = false;  // an (empty) input part was dropped after out.back()
    for (ChatFmtPromptPart& part : rendered) {
        if (part.text.empty()) {
            input_since_last = input_since_last || part.is_input;
            continue;
        }
        const bool barrier = input_since_last && !part.is_input;
        if (!out.empty() && out.back().is_input == part.is_input && !barrier) {
            out.back().text += part.text;
        } else {
            out.push_back(std::move(part));
        }
        input_since_last = false;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// ChatFmtMarkerFilter (G0028 layer 1, both builds)
// ---------------------------------------------------------------------------------------------

ChatFmtMarkerFilter::ChatFmtMarkerFilter(std::vector<ChatFmtSpecialToken> tokens) : tokens_(std::move(tokens)) {
    nodes_.emplace_back();
    for (std::size_t ti = 0; ti < tokens_.size(); ++ti) {
        const ChatFmtSpecialToken& tok = tokens_[ti];
        if (tok.text.empty()) continue;
        std::int32_t node = 0;
        for (const char ch : tok.text) {
            const auto c = static_cast<unsigned char>(ch);
            std::int32_t child = Child(node, c);
            if (child < 0) {
                child = static_cast<std::int32_t>(nodes_.size());
                nodes_.emplace_back();
                auto& next = nodes_[static_cast<std::size_t>(node)].next;
                next.insert(std::lower_bound(next.begin(), next.end(), std::make_pair(c, std::int32_t{-1})),
                            std::make_pair(c, child));
            }
            node = child;
        }
        Node& end = nodes_[static_cast<std::size_t>(node)];
        if (end.term < 0) {
            end.term = static_cast<std::int32_t>(groups_.size());
            groups_.push_back(Group{tok.text.size(), {}, false, false});
        }
        // Every token with the text is kept: upstream's cache order among them is unspecified.
        Group& g = groups_[static_cast<std::size_t>(end.term)];
        g.tokens.push_back(static_cast<std::int32_t>(ti));
        g.lstrip_any = g.lstrip_any || tok.lstrip;
        g.rstrip_any = g.rstrip_any || tok.rstrip;
    }
    // Fail and output links, breadth first.
    std::vector<std::int32_t> queue;
    queue.reserve(nodes_.size());
    for (const auto& [c, child] : nodes_[0].next) {
        (void)c;
        nodes_[static_cast<std::size_t>(child)].fail = 0;
        queue.push_back(child);
    }
    for (std::size_t qi = 0; qi < queue.size(); ++qi) {
        const std::int32_t u = queue[qi];
        const std::size_t n_children = nodes_[static_cast<std::size_t>(u)].next.size();
        for (std::size_t k = 0; k < n_children; ++k) {
            const auto [c, v] = nodes_[static_cast<std::size_t>(u)].next[k];
            std::int32_t f = nodes_[static_cast<std::size_t>(u)].fail;
            while (f != 0 && Child(f, c) < 0) f = nodes_[static_cast<std::size_t>(f)].fail;
            const std::int32_t fc = Child(f, c);
            const std::int32_t fail = (fc >= 0 && fc != v) ? fc : 0;
            Node& vn = nodes_[static_cast<std::size_t>(v)];
            vn.fail = fail;
            const Node& fn = nodes_[static_cast<std::size_t>(fail)];
            vn.out = fn.term >= 0 ? fail : fn.out;
            queue.push_back(v);
        }
    }
}

std::int32_t ChatFmtMarkerFilter::Child(std::int32_t node, unsigned char c) const noexcept {
    const auto& next = nodes_[static_cast<std::size_t>(node)].next;
    const auto it = std::lower_bound(next.begin(), next.end(), std::make_pair(c, std::int32_t{-1}));
    return (it != next.end() && it->first == c) ? it->second : -1;
}

void ChatFmtMarkerFilter::Scan(std::string_view text, std::vector<Occurrence>& out) const {
    out.clear();
    if (nodes_.size() <= 1) return;
    std::int32_t state = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        while (state != 0 && Child(state, c) < 0) state = nodes_[static_cast<std::size_t>(state)].fail;
        const std::int32_t next = Child(state, c);
        state = next >= 0 ? next : 0;
        std::int32_t n = nodes_[static_cast<std::size_t>(state)].term >= 0 ? state : nodes_[static_cast<std::size_t>(state)].out;
        while (n >= 0) {
            const std::int32_t gi = nodes_[static_cast<std::size_t>(n)].term;
            const std::size_t len = groups_[static_cast<std::size_t>(gi)].len;
            out.push_back(Occurrence{i + 1 - len, len, gi});
            n = nodes_[static_cast<std::size_t>(n)].out;
        }
    }
}

std::vector<bool> ChatFmtMarkerFilter::Allowlist(const std::vector<std::string_view>& sources) const {
    std::vector<bool> allowed(tokens_.size(), false);
    std::vector<Occurrence> occ;
    for (const std::string_view src : sources) {
        Scan(src, occ);
        for (const Occurrence& o : occ) {
            for (const std::int32_t ti : groups_[static_cast<std::size_t>(o.group)].tokens) {
                allowed[static_cast<std::size_t>(ti)] = true;
            }
        }
    }
    return allowed;
}

std::size_t ChatFmtMarkerFilter::CountAllowed(const std::vector<bool>& allowed) const {
    std::size_t n = 0;
    for (std::size_t i = 0; i < tokens_.size() && i < allowed.size(); ++i) {
        if (allowed[i] && tokens_[i].needs_parse_special) ++n;
    }
    return n;
}

bool ChatFmtMarkerFilter::GroupBlocked(std::int32_t group, const std::vector<bool>& allowed) const {
    for (const std::int32_t ti : groups_[static_cast<std::size_t>(group)].tokens) {
        if (tokens_[static_cast<std::size_t>(ti)].needs_parse_special && !allowed[static_cast<std::size_t>(ti)]) {
            return true;
        }
    }
    return false;
}

namespace {

// The whitespace test of LSTRIP / RSTRIP. Upstream calls isspace on a plain char; the cast to
// unsigned char gives the same answer in the C locale (the locale upstream's tokenizer runs in)
// and avoids the undefined negative argument for bytes >= 0x80.
bool IsTokenizerSpace(char c) noexcept { return std::isspace(static_cast<unsigned char>(c)) != 0; }

void PushPart(std::vector<ChatFmtPromptPart>& out, std::string&& text, bool is_input) {
    if (text.empty()) return;
    // A moved special-token text joins a neighbouring input part; template parts stay apart (the
    // seam barrier may have separated them).
    if (is_input && !out.empty() && out.back().is_input) {
        out.back().text += text;
        return;
    }
    out.push_back(ChatFmtPromptPart{std::move(text), is_input});
}

}  // namespace

std::size_t ChatFmtMarkerFilter::Cuts(std::string_view text, const std::vector<bool>& allowed,
                                      std::vector<Occurrence>& occ,
                                      std::vector<std::pair<std::size_t, std::size_t>>& cuts) const {
    cuts.clear();
    Scan(text, occ);
    if (std::none_of(occ.begin(), occ.end(), [&](const Occurrence& o) { return GroupBlocked(o.group, allowed); })) {
        return 0;
    }
    // tokenizer_st_partition takes the special tokens longest text first, each one's matches left to
    // right in the bytes earlier matches left, and LSTRIP / RSTRIP drop the whitespace next to a
    // match. Upstream's sort leaves the order within one length unspecified, so this walks the
    // length classes longest first and tracks, per byte, what every order has removed before the
    // current class (kCertain) and what some order may have removed (kMaybe).
    constexpr unsigned char kCertain = 1;
    constexpr unsigned char kMaybe = 2;
    std::vector<unsigned char> removed(text.size(), 0);
    std::vector<unsigned char> claims(text.size(), 0);  // per class: candidates reaching the byte, max 2
    std::sort(occ.begin(), occ.end(), [](const Occurrence& a, const Occurrence& b) {
        if (a.len != b.len) return a.len > b.len;
        return a.begin < b.begin;
    });
    const auto any_removed = [&](std::size_t b, std::size_t e, unsigned char bits) {
        for (std::size_t j = b; j < e; ++j) {
            if ((removed[j] & bits) != 0) return true;
        }
        return false;
    };
    // The bytes [l, r) a candidate's match may remove: its text and the whitespace that any token
    // with the text may strip (a strip stops at a byte already removed).
    const auto reach = [&](const Occurrence& o) {
        const Group& g = groups_[static_cast<std::size_t>(o.group)];
        std::size_t l = o.begin;
        std::size_t r = o.begin + o.len;
        if (g.lstrip_any) {
            while (l > 0 && (removed[l - 1] & kCertain) == 0 && IsTokenizerSpace(text[l - 1])) --l;
        }
        if (g.rstrip_any) {
            while (r < text.size() && (removed[r] & kCertain) == 0 && IsTokenizerSpace(text[r])) ++r;
        }
        return std::make_pair(l, r);
    };
    std::vector<Occurrence> cls;
    std::vector<char> certain;
    std::size_t i = 0;
    while (i < occ.size()) {
        const std::size_t len = occ[i].len;
        // Candidates: the occurrences of this length that no longer class certainly removed.
        cls.clear();
        for (; i < occ.size() && occ[i].len == len; ++i) {
            if (!any_removed(occ[i].begin, occ[i].begin + len, kCertain)) cls.push_back(occ[i]);
        }
        // Some order lets a blocked candidate win (whatever overlaps it at this length may come
        // later), so every one is moved. The pieces around them are checked again from scratch,
        // which covers the shorter classes.
        std::size_t n_cut = 0;
        for (const Occurrence& o : cls) {
            if (GroupBlocked(o.group, allowed)) {
                cuts.emplace_back(o.begin, o.begin + len);
                ++n_cut;
            }
        }
        if (n_cut != 0) {
            // sorted by begin already; blocked occurrences may overlap or touch, so merge them
            std::size_t w = 0;
            for (std::size_t r = 0; r < cuts.size(); ++r) {
                if (w > 0 && cuts[r].first <= cuts[w - 1].second) {
                    cuts[w - 1].second = std::max(cuts[w - 1].second, cuts[r].second);
                } else {
                    cuts[w++] = cuts[r];
                }
            }
            cuts.resize(w);
            return n_cut;
        }
        // No blocked candidate. A candidate is matched under every order when no other candidate of
        // this length (its text or strip) reaches its bytes and no longer class may have removed
        // them. Strips are never counted as certain: fewer certain bytes only means more checking.
        for (const Occurrence& o : cls) {
            const auto [l, r] = reach(o);
            for (std::size_t j = l; j < r; ++j) claims[j] = static_cast<unsigned char>(claims[j] < 2 ? claims[j] + 1 : 2);
        }
        certain.assign(cls.size(), 0);
        for (std::size_t k = 0; k < cls.size(); ++k) {
            const Occurrence& o = cls[k];
            bool sure = !any_removed(o.begin, o.begin + len, kMaybe);
            for (std::size_t j = o.begin; sure && j < o.begin + len; ++j) sure = claims[j] == 1;
            certain[k] = static_cast<char>(sure ? 1 : 0);
        }
        for (std::size_t k = 0; k < cls.size(); ++k) {
            const auto [l, r] = reach(cls[k]);
            for (std::size_t j = l; j < r; ++j) {
                claims[j] = 0;
                removed[j] = static_cast<unsigned char>(removed[j] | kMaybe);
            }
        }
        for (std::size_t k = 0; k < cls.size(); ++k) {
            if (certain[k] == 0) continue;
            for (std::size_t j = cls[k].begin; j < cls[k].begin + len; ++j) {
                removed[j] = static_cast<unsigned char>(removed[j] | kCertain);
            }
        }
    }
    return 0;
}

void ChatFmtMarkerFilter::SplitPart(std::string text, const std::vector<bool>& allowed,
                                    std::vector<ChatFmtPromptPart>& out, std::size_t& blocked) const {
    std::vector<Occurrence> occ;
    std::vector<std::pair<std::size_t, std::size_t>> cuts;
    std::size_t n = Cuts(text, allowed, occ, cuts);
    if (n == 0) {
        PushPart(out, std::move(text), false);
        return;
    }
    blocked += n;
    // An explicit worklist, leftmost piece first, with no depth limit: each piece around a moved
    // text is tokenized on its own, so it is checked again from scratch (moving a text can expose
    // a match that was hidden before). Every pass moves at least one byte out of its piece, so the
    // loop ends; the worst case is quadratic in the part's length.
    struct Item {
        std::size_t begin;
        std::size_t end;
        bool moved;
    };
    std::vector<Item> stack;
    const auto push_pieces = [&](std::size_t b, std::size_t e) {
        // pushed right to left so the leftmost item is popped first
        std::size_t pos = e;
        for (auto it = cuts.rbegin(); it != cuts.rend(); ++it) {
            const std::size_t cb = b + it->first;
            const std::size_t ce = b + it->second;
            if (ce < pos) stack.push_back(Item{ce, pos, false});
            stack.push_back(Item{cb, ce, true});
            pos = cb;
        }
        if (b < pos) stack.push_back(Item{b, pos, false});
    };
    push_pieces(0, text.size());
    while (!stack.empty()) {
        const Item item = stack.back();
        stack.pop_back();
        if (item.moved) {
            PushPart(out, text.substr(item.begin, item.end - item.begin), true);
            continue;
        }
        const std::string_view piece = std::string_view(text).substr(item.begin, item.end - item.begin);
        n = Cuts(piece, allowed, occ, cuts);
        if (n == 0) {
            PushPart(out, std::string(piece), false);
        } else {
            blocked += n;
            push_pieces(item.begin, item.end);
        }
    }
}

std::vector<ChatFmtPromptPart> ChatFmtMarkerFilter::Apply(std::vector<ChatFmtPromptPart> parts,
                                                          const std::vector<bool>& allowed, std::size_t& blocked) const {
    blocked = 0;
    if (tokens_.empty()) return parts;
    std::vector<ChatFmtPromptPart> out;
    out.reserve(parts.size());
    if (allowed.size() != tokens_.size()) {
        // Fail closed: without an allowlist for this vocabulary no template text is trusted with
        // parse_special. Each template part counts as one blocked text.
        for (ChatFmtPromptPart& part : parts) {
            if (!part.is_input) ++blocked;
            PushPart(out, std::move(part.text), true);
        }
        return out;
    }
    for (ChatFmtPromptPart& part : parts) {
        if (part.is_input) {
            PushPart(out, std::move(part.text), true);
        } else {
            SplitPart(std::move(part.text), allowed, out, blocked);
        }
    }
    return out;
}

Status ValidateChatFmtRequest(const ChatFmtRequest& req) {
    if (req.messages.empty()) return Invalid("chat request has no messages");
    if (req.messages.size() > kMaxChatFmtMessages) return Invalid("chat request has too many messages");
    if (req.tools.size() > kMaxChatFmtTools) return Invalid("too many tools (maximum is 128)");
    if (!req.reasoning_effort.empty() && !IsReasoningEffortToken(req.reasoning_effort)) {
        return Invalid("reasoning_effort must be a short identifier");
    }

    ByteBudget request_budget(kMaxChatFmtRequestBytes);
    constexpr const char* kRequestTooLarge = "chat request text exceeds 64 MiB";
    constexpr const char* kTooDeep = "JSON nesting exceeds the depth limit of 128";
    for (const ChatFmtMessage& m : req.messages) {
        if (!IsKnownRole(m.role)) return Invalid("chat message has an unknown role");
        if (m.tool_calls.size() > kMaxChatFmtStreamToolCalls) return Invalid("chat message has too many tool calls");
        if (!request_budget.Take(m.role.size()) || !request_budget.Take(m.content.size()) ||
            !request_budget.Take(m.reasoning_content.size()) || !request_budget.Take(m.tool_call_id.size()) ||
            !request_budget.Take(m.tool_name.size())) {
            return Invalid(kRequestTooLarge);
        }
        for (const ChatFmtToolCall& tc : m.tool_calls) {
            if (tc.name.empty()) return Invalid("tool call in history has no name");
            if (tc.arguments_json.size() > kMaxChatFmtFieldBytes) {
                return Invalid("tool call arguments in history exceed 256 KiB");
            }
            if (!request_budget.Take(tc.id.size()) || !request_budget.Take(tc.name.size()) ||
                !request_budget.Take(tc.arguments_json.size())) {
                return Invalid(kRequestTooLarge);
            }
            if (!JsonDepthWithin(tc.arguments_json, kMaxChatFmtJsonDepth)) return Invalid(kTooDeep);
        }
    }

    ByteBudget tools_budget(kMaxChatFmtToolsBytes);
    for (const ChatFmtTool& t : req.tools) {
        if (t.name.empty()) return Invalid("tool has no name");
        if (t.parameters_json.size() > kMaxChatFmtFieldBytes) return Invalid("tool parameters exceed 256 KiB");
        if (t.description.size() > kMaxChatFmtFieldBytes) return Invalid("tool description exceeds 256 KiB");
        if (!tools_budget.Take(t.name.size()) || !tools_budget.Take(t.description.size()) ||
            !tools_budget.Take(t.parameters_json.size())) {
            return Invalid("tool definitions exceed 1 MiB in total");
        }
        if (!request_budget.Take(t.name.size()) || !request_budget.Take(t.description.size()) ||
            !request_budget.Take(t.parameters_json.size())) {
            return Invalid(kRequestTooLarge);
        }
        if (!JsonDepthWithin(t.parameters_json, kMaxChatFmtJsonDepth)) return Invalid(kTooDeep);
    }

    if (req.json_schema.size() > kMaxGrammarBytes) return Invalid("json_schema exceeds the grammar size limit");
    if (!request_budget.Take(req.json_schema.size())) return Invalid(kRequestTooLarge);
    if (!JsonDepthWithin(req.json_schema, kMaxChatFmtJsonDepth)) return Invalid(kTooDeep);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// Test synchronisation points (both builds)
// ---------------------------------------------------------------------------------------------

namespace {

struct TestObserverSlot {
    std::mutex mu;
    ChatSeamTestObserver observer;
    std::atomic<bool> installed{false};
};

TestObserverSlot& GetTestObserverSlot() {
    static TestObserverSlot slot;
    return slot;
}

}  // namespace

void SetChatSeamTestObserverForTest(ChatSeamTestObserver observer) {
    TestObserverSlot& slot = GetTestObserverSlot();
    std::lock_guard<std::mutex> lock(slot.mu);
    slot.installed.store(static_cast<bool>(observer), std::memory_order_relaxed);
    slot.observer = std::move(observer);
}

void NotifyChatSeamTestEvent(ChatSeamTestEvent event) {
    TestObserverSlot& slot = GetTestObserverSlot();
    if (!slot.installed.load(std::memory_order_relaxed)) return;
    ChatSeamTestObserver copy;
    {
        std::lock_guard<std::mutex> lock(slot.mu);
        copy = slot.observer;
    }
    if (copy) copy(event);
}

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

namespace {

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

// --- Regex patterns the grammar converter cannot express ----------------------------------------
//
// Mirror of common_chat_schema_converter::_pattern_to_rule (common/json-schema-to-grammar.cpp at
// the pin). Upstream throws unsupported_pattern there, which _visit_pattern turns into the
// warning check_errors() prints to stderr, or invalid_pattern, which becomes a conversion error.
// This walk follows the same character dispatch but builds no rules and keeps one flag per open
// group instead of recursing; it returns false at every site where upstream throws either
// exception, so a pattern it accepts converts cleanly. Re-check against upstream on a pin bump
// (the function is file-static there, so it cannot be called).

// common/json-schema-to-grammar.cpp gbnf_escape_length (file-static upstream).
std::size_t UpstreamGbnfEscapeLength(const std::string& pattern, std::size_t pos) noexcept {
    if (pos + 1 >= pattern.length() || pattern[pos] != '\\') return 0;
    std::size_t n_hex = 0;
    switch (pattern[pos + 1]) {
        case 'x':
            n_hex = 2;
            break;
        case 'u':
            n_hex = 4;
            break;
        case 'U':
            n_hex = 8;
            break;
        case 't':
        case 'r':
        case 'n':
        case '\\':
        case '"':
        case '[':
        case ']':
        case '-':
            return 2;
        default:
            return 0;
    }
    if (pos + 2 + n_hex > pattern.length()) return 0;
    for (std::size_t i = pos + 2; i < pos + 2 + n_hex; ++i) {
        const char h = pattern[i];
        if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return 0;
    }
    return 2 + n_hex;
}

// NON_LITERAL_SET and ESCAPED_IN_REGEXPS_BUT_NOT_IN_LITERALS upstream (the same 13 characters).
bool IsRegexMeta(char c) noexcept {
    switch (c) {
        case '|':
        case '.':
        case '(':
        case ')':
        case '[':
        case ']':
        case '{':
        case '}':
        case '*':
        case '+':
        case '?':
        case '^':
        case '$':
            return true;
        default:
            return false;
    }
}

// The `{m}` / `{m,n}` / `{m,}` / `{,n}` bounds as upstream reads them: string_split on "," (one
// part more than there are commas) and std::stoi on each non-empty part, any std::logic_error
// being "unsupported".
bool UpstreamCurlyBoundsParse(const std::string& inner) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    for (std::size_t comma = inner.find(','); comma != std::string::npos; comma = inner.find(',', start)) {
        parts.push_back(inner.substr(start, comma - start));
        start = comma + 1;
    }
    parts.push_back(inner.substr(start));
    if (parts.size() != 1 && parts.size() != 2) return false;
    try {
        if (parts.size() == 1) {
            (void)std::stoi(parts[0]);
        } else {
            if (!parts[0].empty()) (void)std::stoi(parts[0]);
            if (!parts[1].empty()) (void)std::stoi(parts[1]);
        }
    } catch (const std::logic_error&) {
        return false;
    }
    return true;
}

bool PatternConvertsCleanly(const std::string& pattern) {
    if (pattern.length() < 2 || pattern.front() != '^' || pattern.back() != '$') return false;
    const std::string sub = pattern.substr(1, pattern.length() - 2);
    const std::size_t length = sub.length();
    // One entry per open group, the outermost first: whether that group's sequence has an item
    // ("nothing to repeat" is checked against it). Upstream's paren_depth is size() - 1.
    std::vector<bool> seq_has_item{false};
    std::size_t i = 0;
    while (i < length) {
        const char c = sub[i];
        if (c == '.') {
            seq_has_item.back() = true;
            ++i;
        } else if (c == '(') {
            ++i;
            if (i < length && sub[i] == '?') {
                if (i + 1 < length && sub[i + 1] == ':') {
                    i += 2;
                } else {
                    return false;  // unsupported group syntax
                }
            }
            if (seq_has_item.size() > static_cast<std::size_t>(COMMON_RECURSIVE_LIMIT)) return false;  // nesting
            seq_has_item.push_back(false);
        } else if (c == ')') {
            ++i;
            if (seq_has_item.size() == 1) return false;  // unbalanced (invalid)
            seq_has_item.pop_back();
            seq_has_item.back() = true;  // the parent appends the group
        } else if (c == '^' || c == '$') {
            return false;  // anchor inside the pattern
        } else if (c == '[') {
            ++i;
            while (i < length && sub[i] != ']') {
                if (sub[i] == '\\') {
                    const std::size_t n = UpstreamGbnfEscapeLength(sub, i);
                    if (n == 0) return false;  // unsupported escape in a class
                    i += n;
                } else {
                    ++i;
                }
            }
            if (i >= length) return false;  // unterminated class (invalid)
            ++i;
            seq_has_item.back() = true;
        } else if (c == '|') {
            seq_has_item.back() = true;
            ++i;
        } else if (c == '*' || c == '+' || c == '?') {
            if (!seq_has_item.back()) return false;  // nothing to repeat (invalid)
            ++i;
        } else if (c == '{') {
            ++i;
            const std::size_t inner_start = i;
            while (i < length && sub[i] != '}') ++i;
            if (i >= length) return false;  // unterminated curly brackets
            const std::string inner = sub.substr(inner_start, i - inner_start);
            ++i;
            if (!UpstreamCurlyBoundsParse(inner)) return false;
            if (!seq_has_item.back()) return false;  // nothing to repeat (invalid)
        } else {
            bool literal = false;
            while (i < length) {
                if (sub[i] == '\\') {
                    if (i == length - 1) return false;  // trailing backslash (invalid)
                    if (IsRegexMeta(sub[i + 1])) {
                        i += 2;
                    } else {
                        const std::size_t n = UpstreamGbnfEscapeLength(sub, i);
                        if (n == 0) return false;  // unsupported escape
                        i += n;
                    }
                    literal = true;
                } else if (sub[i] == '"') {
                    literal = true;
                    ++i;
                } else if (!IsRegexMeta(sub[i]) &&
                           (i == length - 1 || !literal || sub[i + 1] == '.' || !IsRegexMeta(sub[i + 1]))) {
                    literal = true;
                    ++i;
                } else {
                    break;
                }
            }
            if (!literal) return false;  // a stray ']' or '}'
            seq_has_item.back() = true;
        }
    }
    return seq_has_item.size() == 1;  // unbalanced parentheses (invalid) otherwise
}

// Every string node of a parsed schema (root and $ref targets, which the document owns), walked
// with an explicit stack: true when each `pattern` converts cleanly.
bool SchemaPatternsConvert(const common_chat_schema_document& doc) {
    std::vector<const common_chat_schema*> todo;
    if (doc.root) todo.push_back(doc.root.get());
    for (const auto& ref : doc.refs) {
        if (ref.second) todo.push_back(ref.second.get());
    }
    const auto push = [&todo](const common_chat_schema_ptr& p) {
        if (p) todo.push_back(p.get());
    };
    while (!todo.empty()) {
        const common_chat_schema* node = todo.back();
        todo.pop_back();
        switch (node->kind()) {
            case common_chat_schema::KIND_STRING: {
                const auto& s = static_cast<const common_chat_schema_string&>(*node);
                if (!s.pattern.empty() && !PatternConvertsCleanly(s.pattern)) return false;
                break;
            }
            case common_chat_schema::KIND_ANY_OF:
                for (const auto& c : static_cast<const common_chat_schema_any_of&>(*node).children) push(c);
                break;
            case common_chat_schema::KIND_ALL_OF:
                for (const auto& c : static_cast<const common_chat_schema_all_of&>(*node).children) push(c);
                break;
            case common_chat_schema::KIND_ARRAY:
                push(static_cast<const common_chat_schema_array&>(*node).items);
                break;
            case common_chat_schema::KIND_TUPLE:
                for (const auto& c : static_cast<const common_chat_schema_tuple&>(*node).items) push(c);
                break;
            case common_chat_schema::KIND_OBJECT: {
                const auto& o = static_cast<const common_chat_schema_object&>(*node);
                for (const auto& prop : o.properties) push(prop.schema);
                push(o.additional_properties);
                break;
            }
            default:  // $ref (targets are in doc.refs), const, enum and the scalar kinds
                break;
        }
    }
    return true;
}

// True when `schema_json` reads (through upstream's own schema reader, as the converter does) into
// a schema whose patterns all convert cleanly. Text that does not parse, or a schema the reader
// rejects, never reaches the converter, so it cannot print; upstream reports it on its own path.
bool SchemaTextPatternsConvert(const std::string& schema_json, bool tool_parameters) {
    common_json parsed;
    try {
        parsed = common_json::parse(schema_json);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception&) {
        return true;
    }
    try {
        if (tool_parameters) {
            // The same normalisation the handlers apply (null or {} means "no parameters").
            common_json function = common_json::object();
            function["parameters"] = parsed;
            return SchemaPatternsConvert(common_chat_schema_from_json(common_chat_tool_parameters(function)));
        }
        return SchemaPatternsConvert(common_chat_schema_from_json(parsed));
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception&) {
        return true;
    }
}

Status CheckSchemaPatterns(const ChatFmtRequest& req) {
    for (const ChatFmtTool& t : req.tools) {
        if (t.parameters_json.empty()) continue;  // upstream substitutes {}: no pattern
        if (!SchemaTextPatternsConvert(t.parameters_json, /*tool_parameters=*/true)) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "a tool parameters schema has a regex pattern the grammar converter cannot express");
        }
    }
    if (!req.json_schema.empty() && !SchemaTextPatternsConvert(req.json_schema, /*tool_parameters=*/false)) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "json_schema has a regex pattern the grammar converter cannot express");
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
    State(common_chat_session s, std::vector<std::string> names)
        : session(std::move(s)), declared_names(std::move(names)) {}

    struct SentCall {
        bool header = false;  // id + name delivered
        std::string name;
        std::string arguments;
    };

    // How Emit reads a parse: a partial parse (Feed), the successful complete parse, or the last
    // partial parse after the complete parse failed (Finish's fallback).
    enum class Pass { kPartial, kComplete, kFailedFinal };

    common_chat_session session;
    std::vector<std::string> declared_names;  // the request's tool names
    std::string raw;            // every byte fed
    common_chat_input pending;  // fed since the last upstream parse (not yet in session), with ids
    std::string sent_content;
    std::string sent_reasoning;
    std::vector<SentCall> sent_calls;
    std::size_t parses = 0;
    ChatFmtStreamLoss loss;
    bool finished = false;
    bool saw_tool_call = false;
    bool needs_token_ids = false;    // ChatFmtPlan::parser_needs_token_ids
    bool token_ids_missing = false;  // text without ids reached a parser that needs them

    // Feed's parse gate (chat_format.h, kChatFmtStreamParseDivisor): parse once the unparsed bytes
    // reach 1/divisor of everything fed. While raw is shorter than the divisor the threshold is 0,
    // so every Feed parses.
    [[nodiscard]] bool ParseDue() const noexcept {
        return pending.text.size() >= raw.size() / kChatFmtStreamParseDivisor;
    }

    // Whether call `i` of `cur` can be announced (id + name): its name can no longer change.
    [[nodiscard]] bool NameIsFinal(const common_chat_msg& cur, std::size_t i, Pass pass) const noexcept {
        if (pass == Pass::kComplete) return true;
        if (i + 1 < cur.tool_calls.size()) return true;  // the parser has moved past this call
        // Partial parse, last call: final only when it is a declared tool name that no other
        // declared name extends (a parser matching names literally can still be inside a longer
        // one). An undeclared name waits for a later call or the complete parse.
        const std::string& name = cur.tool_calls[i].name;
        bool declared = false;
        for (const std::string& d : declared_names) {
            if (d == name) {
                declared = true;
            } else if (d.size() > name.size() && d.compare(0, name.size(), name) == 0) {
                return false;
            }
        }
        return declared;
    }

    // Delivers the part of `cur` not delivered yet. On the final passes, records in `loss` what
    // the parse holds that the deltas cannot reproduce.
    void Emit(const common_chat_msg& cur, Pass pass, ChatFmtDelta& out) {
        const bool final_pass = pass != Pass::kPartial;
        const bool reasoning_extends = AppendIfExtends(sent_reasoning, cur.reasoning_content, out.reasoning);
        const bool content_extends = AppendIfExtends(sent_content, cur.content, out.content);
        if (final_pass && (!reasoning_extends || !content_extends)) loss.diverged = true;

        const std::size_t n = std::min(cur.tool_calls.size(), kMaxChatFmtStreamToolCalls);
        if (final_pass) {
            if (cur.tool_calls.size() > kMaxChatFmtStreamToolCalls) loss.tool_calls_dropped = true;
            for (std::size_t i = n; i < sent_calls.size(); ++i) {
                if (sent_calls[i].header) loss.diverged = true;  // a delivered call is gone
            }
        }
        if (sent_calls.size() < n) sent_calls.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const common_chat_tool_call& tc = cur.tool_calls[i];
            SentCall& sc = sent_calls[i];
            if (!sc.header) {
                if (tc.name.empty() || !NameIsFinal(cur, i, pass)) {
                    // Later calls wait for this one, so indices are announced in order.
                    if (pass == Pass::kComplete) loss.tool_calls_dropped = true;
                    break;
                }
                ChatFmtToolDelta d;
                d.index = static_cast<std::uint32_t>(i);
                d.id = tc.id;
                d.name = tc.name;
                d.arguments_delta = tc.arguments;
                sc.header = true;
                sc.name = tc.name;
                sc.arguments = tc.arguments;
                saw_tool_call = true;
                out.tool_calls.push_back(std::move(d));
                continue;
            }
            if (final_pass && tc.name != sc.name) loss.diverged = true;
            std::string add;
            const bool args_extend = AppendIfExtends(sc.arguments, tc.arguments, add);
            if (final_pass && !args_extend) loss.diverged = true;
            if (!add.empty()) {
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

// SI's Token is llama_token and -1 is LLAMA_TOKEN_NULL, so the ids pass to the parser unchanged
// (ChatTokenTrack's kChatNoToken relies on the same value).
static_assert(sizeof(Token) == sizeof(llama_token));
static_assert(LLAMA_TOKEN_NULL == -1);

Status ChatFmtStream::Feed(std::string_view text, ChatFmtDelta& out) noexcept {
    return Feed(text, std::span<const Token>{}, out);
}

Status ChatFmtStream::Feed(std::string_view text, std::span<const Token> token_ids, ChatFmtDelta& out) noexcept {
    ClearDelta(out);
    if (!state_) return Status::Error(ErrorCode::kInvalidArgument, "chat stream is empty (moved from)");
    if (state_->finished) return Status::Error(ErrorCode::kInvalidArgument, "chat stream: Feed after Finish");
    if (!token_ids.empty() && token_ids.size() != text.size()) {
        return Status::Error(ErrorCode::kInvalidArgument, "chat stream: token_ids must be empty or one per byte of text");
    }
    if (text.empty()) return Status::Ok();
    return RunGuarded(ErrorCode::kDecodeFailed, "chat_stream_feed", [&]() -> Status {
        State& st = *state_;
        // pending.text and pending.tokens must stay the same length (upstream indexes one by the
        // other): an allocation failure part way rolls all three buffers back (shrinking never throws).
        const std::size_t raw_size = st.raw.size();
        const std::size_t text_size = st.pending.text.size();
        const std::size_t tokens_size = st.pending.tokens.size();
        try {
            if (token_ids.empty()) {
                st.pending.tokens.resize(tokens_size + text.size(), LLAMA_TOKEN_NULL);
            } else {
                st.pending.tokens.insert(st.pending.tokens.end(), token_ids.begin(), token_ids.end());
            }
            st.pending.text.append(text);
            st.raw.append(text);
        } catch (...) {
            st.pending.tokens.resize(tokens_size);
            st.pending.text.resize(text_size);
            st.raw.resize(raw_size);
            throw;
        }
        if (token_ids.empty() && st.needs_token_ids) st.token_ids_missing = true;
        if (!st.ParseDue()) return Status::Ok();
        // The bytes leave `pending` before the call: session.feed() appends them to its own input
        // before parsing, so they are kept for Finish even when the partial parse throws.
        common_chat_input chunk;
        std::swap(chunk, st.pending);
        ++st.parses;
        try {
            const common_chat_msg& cur = st.session.feed(chunk);
            st.Emit(cur, State::Pass::kPartial, out);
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
        State& st = *state_;
        common_chat_input chunk;
        std::swap(chunk, st.pending);
        ++st.parses;
        try {
            const common_chat_msg& cur = st.session.finish(chunk);
            st.Emit(cur, State::Pass::kComplete, out);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception&) {
            // The complete parse failed; msg() is still the last successful partial parse, which
            // is read as partial: a call's name is announced only if it cannot change.
            ClearDelta(out);
            st.Emit(st.session.msg(), State::Pass::kFailedFinal, out);
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "chat_stream_finish: model output does not match the template's format");
        }
        if (st.loss.diverged) {
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "chat_stream_finish: the complete parse diverged from the delivered deltas");
        }
        if (st.loss.tool_calls_dropped) {
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "chat_stream_finish: tool calls beyond 128 (or without a name) were not delivered");
        }
        return Status::Ok();
    });
}

bool ChatFmtStream::saw_tool_call() const noexcept { return state_ && state_->saw_tool_call; }
bool ChatFmtStream::finished() const noexcept { return !state_ || state_->finished; }
const std::string& ChatFmtStream::raw_text() const noexcept {
    static const std::string kEmpty;
    return state_ ? state_->raw : kEmpty;
}
ChatFmtStreamLoss ChatFmtStream::loss() const noexcept { return state_ ? state_->loss : ChatFmtStreamLoss{}; }
std::size_t ChatFmtStream::upstream_parse_count() const noexcept { return state_ ? state_->parses : 0; }
bool ChatFmtStream::needs_token_ids() const noexcept { return state_ && state_->needs_token_ids; }
bool ChatFmtStream::token_ids_missing() const noexcept { return state_ && state_->token_ids_missing; }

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
    ChatFmtMarkerFilter markers;           // the vocabulary's special tokens (G0028 layer 1)
    std::vector<bool> allowed_default;     // per markers.tokens(): on the template's allowlist
    std::vector<bool> allowed_tool_use;
};

namespace {

// Every token tokenizer_st_partition considers (CONTROL, UNKNOWN or USER_DEFINED), with the
// attributes that change how it matches.
std::vector<ChatFmtSpecialToken> VocabSpecialTokens(const llama_vocab* vocab) {
    std::vector<ChatFmtSpecialToken> out;
    const std::int32_t n = llama_vocab_n_tokens(vocab);
    for (llama_token id = 0; id < n; ++id) {
        const auto attr = static_cast<std::uint32_t>(llama_vocab_get_attr(vocab, id));
        constexpr std::uint32_t kSpecial = LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN;
        if ((attr & kSpecial) == 0) continue;
        const char* text = llama_vocab_get_text(vocab, id);
        if (text == nullptr || *text == '\0') continue;
        ChatFmtSpecialToken t;
        t.text = text;
        t.id = static_cast<Token>(id);
        t.needs_parse_special = (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN)) != 0;
        t.lstrip = (attr & LLAMA_TOKEN_ATTR_LSTRIP) != 0;
        t.rstrip = (attr & LLAMA_TOKEN_ATTR_RSTRIP) != 0;
        out.push_back(std::move(t));
    }
    return out;
}

// Special-token text upstream's C++ adds to the prompt outside the template on the paths SI's Plan
// reaches (SI never sets continue_final_message, so the continuation appends in common/parsers/*.cpp
// and chat-auto-parser-generator.cpp never run). The allowlist includes exactly these:
//  - gemma4 (common/parsers/gemma4.cpp): appends "<|turn>model\n" when add_generation_prompt is set
//    and the rendered prompt ends with "<turn|>\n";
//  - gpt-oss / llm-jp-harmony (common/parsers/gpt-oss.cpp, llm-jp-harmony.cpp): replace_last turns
//    the last "<|return|>" of template text into "<|end|>" when is_inference (upstream's default)
//    and add_generation_prompt is false.
std::vector<std::string_view> HandlerPromptLiterals(const std::string& handler) {
    if (handler == "gemma4") return {"<|turn>model\n"};
    if (handler == "gpt-oss" || handler == "llm-jp-harmony") return {"<|end|>"};
    return {};
}

// True when the arena holds a parser that matches by token id: common_peg_parser_builder::token()
// builds one when the vocabulary has the piece as a CONTROL or USER_DEFINED token (else it falls
// back to a literal), and token(pieces, negate) builds the token-not form. until() delimiters are
// parser ids into the same arena, so a token delimiter shows up here as well.
bool ParserMatchesTokenIds(const common_peg_arena& arena) {
    for (common_peg_parser_id i = 0; i < arena.size(); ++i) {
        const common_peg_parser_variant& v = arena.get(i);
        if (std::holds_alternative<common_peg_token_parser>(v) || std::holds_alternative<common_peg_token_not_parser>(v)) {
            return true;
        }
    }
    return false;
}

}  // namespace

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

            // G0028 layer 1: per template, the special tokens whose text the source contains
            // verbatim, plus the BOS / EOS texts upstream binds as bos_token / eos_token and the
            // handler's own prompt literals (HandlerPromptLiterals).
            impl->markers = ChatFmtMarkerFilter(VocabSpecialTokens(vocab));
            const auto allowlist_for = [&](const std::string& src, const std::string& handler) {
                std::vector<std::string_view> sources = {src, bos, eos};
                for (const std::string_view lit : HandlerPromptLiterals(handler)) sources.push_back(lit);
                return impl->markers.Allowlist(sources);
            };
            impl->allowed_default = allowlist_for(src_default, impl->handler_default);
            ti.marker_allowlist_size = impl->markers.CountAllowed(impl->allowed_default);
            if (impl->has_tool_use) {
                impl->allowed_tool_use = allowlist_for(src_tool_use, impl->handler_tool_use);
                ti.marker_allowlist_size_tool_use = impl->markers.CountAllowed(impl->allowed_tool_use);
            }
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
    if (Status v = RunGuarded(ErrorCode::kInvalidArgument, "chat_request_validate",
                              [&]() -> Status { return ValidateChatFmtRequest(request); });
        !v.ok()) {
        return v;
    }
    if (!impl_ || !impl_->tmpls) {
        // Guards upstream's GGML_ASSERT(tmpls != nullptr) in common_chat_templates_apply.
        return Status::Error(ErrorCode::kUnsupported, "chat templates not initialised");
    }
    return RunGuarded(
        ErrorCode::kInvalidArgument, "chat_template_plan",
        [&]() -> Status {
            NotifyChatSeamTestEvent(ChatSeamTestEvent::kPlanEntered);
            // Before the session: its grammar build would print an unsupported pattern to stderr.
            if (Status p = CheckSchemaPatterns(request); !p.ok()) return p;
            const common_chat_templates_inputs in = BuildInputs(request);
            common_chat_session session(impl_->tmpls.get(), impl_->vocab, in);
            common_params_sampling sampling;
            session.apply_sampling(sampling);

            std::vector<ChatFmtPromptPart> rendered;
            rendered.reserve(session.prompt().parts.size());
            for (const common_chat_prompt_part& part : session.prompt().parts) {
                rendered.push_back(ChatFmtPromptPart{part.text, part.is_input});
            }
            const bool uses_tool_use = !request.tools.empty() && impl_->has_tool_use;
            // Layer 1: template text can only produce allowlisted control tokens.
            const std::vector<bool>& allowed = uses_tool_use ? impl_->allowed_tool_use : impl_->allowed_default;
            if (allowed.size() != impl_->markers.tokens().size()) {
                // Create builds both from the same vocabulary; refuse rather than trust template text.
                return Status::Error(ErrorCode::kLoadFailed, "chat template marker allowlist does not match the vocabulary");
            }
            plan.parts = impl_->markers.Apply(MergeChatFmtPromptParts(std::move(rendered)), allowed,
                                              plan.blocked_special_tokens);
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

            plan.parser_needs_token_ids = ParserMatchesTokenIds(session.parser());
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

            std::vector<std::string> names;
            names.reserve(request.tools.size());
            for (const ChatFmtTool& t : request.tools) names.push_back(t.name);
            auto state = std::make_unique<ChatFmtStream::State>(std::move(session), std::move(names));
            state->needs_token_ids = plan.parser_needs_token_ids;
            stream = std::unique_ptr<ChatFmtStream>(new ChatFmtStream(std::move(state)));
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
Status ChatFmtStream::Feed(std::string_view, std::span<const Token>, ChatFmtDelta& out) noexcept {
    return Feed(std::string_view{}, out);
}
Status ChatFmtStream::Finish(ChatFmtDelta& out) noexcept { return Feed(std::string_view{}, out); }
bool ChatFmtStream::saw_tool_call() const noexcept { return false; }
bool ChatFmtStream::finished() const noexcept { return true; }
const std::string& ChatFmtStream::raw_text() const noexcept {
    static const std::string kEmpty;
    return kEmpty;
}
ChatFmtStreamLoss ChatFmtStream::loss() const noexcept { return {}; }
std::size_t ChatFmtStream::upstream_parse_count() const noexcept { return 0; }
bool ChatFmtStream::needs_token_ids() const noexcept { return false; }
bool ChatFmtStream::token_ids_missing() const noexcept { return false; }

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
