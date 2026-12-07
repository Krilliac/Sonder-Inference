// Shared fixtures for the chat_format seam tests (test_chat_format_golden.cpp,
// test_chat_format_stream.cpp). No weights and no network: templates come from the pinned
// llama.cpp tree (models/templates) or from tests/golden/chat_format/templates, vocabularies from
// the vocab-only GGUFs llama.cpp bundles (models/ggml-vocab-*.gguf).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gguf.h"
#include "sonder/backends/llamacpp/chat_format.h"
#include "sonder/backends/llamacpp/llamacpp_backend.h"

#ifndef SONDER_LLAMACPP_VOCAB_DIR
#error "SONDER_LLAMACPP_VOCAB_DIR must be defined by the build"
#endif
#ifndef SONDER_LLAMACPP_TEMPLATES_DIR
#error "SONDER_LLAMACPP_TEMPLATES_DIR must be defined by the build"
#endif
#ifndef SONDER_CHAT_FORMAT_GOLDEN_DIR
#error "SONDER_CHAT_FORMAT_GOLDEN_DIR must be defined by the build"
#endif

namespace chat_format_test {

using namespace sonder::backends::llamacpp;

// One template under test. `local` templates live in tests/golden/chat_format/templates (an
// Apache-2.0 template copied from GGUF metadata, and SI's own stand-in, both recorded with their
// SHA-256); the rest are the pinned tree's models/templates. A real template whose licence is
// unverified is never vendored: it is read from a local GGUF by an opt-in test only. Vocab
// fixtures are the closest bundled tokenizer: "(stand-in)" marks a template whose own tokenizer
// llama.cpp does not bundle, where token-level assertions only exercise the segment boundaries,
// not the model's real control tokens. The qwen35 rows are not marked stand-in, but the bundled
// qwen35 vocabulary has "[PAD<id>]" placeholders where Qwen has <tool_call>, </tool_call>, <think>
// and </think>, so on it the parser matches those tags as literals (needs_token_ids=0 in the
// goldens); MakeQwenTagVocab() below restores the real texts for the token-id tests.
struct TemplateCase {
    const char* name;
    const char* file;
    bool local;
    const char* vocab;
    bool vocab_is_stand_in;
    const char* expected_handler;  // nullptr: recorded in the golden file only
    const char* expected_sha256;   // local templates only (LF-normalised bytes)
};

inline const std::vector<TemplateCase>& Templates() {
    static const std::vector<TemplateCase> kCases = {
        {"qwen3.5-4b", "Qwen3.5-4B.jinja", false, "qwen35", false, "qwen3-coder", nullptr},
        {"qwen3-coder", "Qwen3-Coder.jinja", false, "qwen35", false, "qwen3-coder", nullptr},
        {"sonder-reasoning-standin", "sonder-reasoning-standin.jinja", true, "qwen35", false, "qwen3-coder",
         "7a0c0206aed22067d4a792e43a08bc88278ad57d8a1b526efc38704eaf49943f"},
        {"qwen3.8-27b", "Qwen3.8-27B.jinja", true, "qwen35", false, "qwen3-coder",
         "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce"},
        {"r1-distill-llama-8b", "deepseek-ai-DeepSeek-R1-Distill-Llama-8B.jinja", false, "llama-bpe", true, nullptr,
         nullptr},
        {"r1-distill-qwen-32b", "deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja", false, "qwen2", true, nullptr,
         nullptr},
        {"glm-4.6", "GLM-4.6.jinja", false, "qwen2", true, nullptr, nullptr},
        {"glm-4.7-flash", "GLM-4.7-Flash.jinja", false, "qwen2", true, nullptr, nullptr},
        {"gpt-oss-120b", "openai-gpt-oss-120b.jinja", false, "llama-bpe", true, "gpt-oss", nullptr},
        {"llama-3.1-8b", "meta-llama-Llama-3.1-8B-Instruct.jinja", false, "llama-bpe", false, nullptr, nullptr},
        {"llama-3.3-70b", "meta-llama-Llama-3.3-70B-Instruct.jinja", false, "llama-bpe", false, nullptr, nullptr},
        {"mistral-nemo", "mistralai-Mistral-Nemo-Instruct-2407.jinja", false, "llama-spm", true, nullptr, nullptr},
        {"mistral-small-3.2", "Mistral-Small-3.2-24B-Instruct-2506.jinja", false, "llama-spm", true, nullptr,
         nullptr},
        {"ministral-3", "mistralai-Ministral-3-14B-Reasoning-2512.jinja", false, "llama-spm", true, "ministral3",
         nullptr},
        {"hermes-3-tool-use", "NousResearch-Hermes-3-Llama-3.1-8B-tool_use.jinja", false, "llama-bpe", false,
         nullptr, nullptr},
        {"qwen2.5-7b", "Qwen-Qwen2.5-7B-Instruct.jinja", false, "qwen2", false, nullptr, nullptr},
    };
    return kCases;
}

// Reads a file as bytes with CRLF folded to LF (a Windows checkout may have converted the line
// endings of the local templates and goldens). Returns false when the file cannot be read.
inline bool ReadFileLf(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    out.clear();
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n') continue;
        out.push_back(raw[i]);
    }
    return true;
}

inline std::string TemplatePath(const TemplateCase& tc) {
    return tc.local ? std::string(SONDER_CHAT_FORMAT_GOLDEN_DIR) + "/templates/" + tc.file
                    : std::string(SONDER_LLAMACPP_TEMPLATES_DIR) + "/" + tc.file;
}

inline std::string VocabPath(const TemplateCase& tc) {
    return std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-" + tc.vocab + ".gguf";
}

// Loads a vocab-only GGUF and initialises `template_path` as an override. Returns the reason on
// failure, "" on success.
inline std::string LoadVocabAndTemplate(const std::string& vocab_path, const std::string& template_path,
                                        LlamaCppBackend& be, std::string& template_src) {
    if (!ReadFileLf(template_path, template_src)) return "cannot read template " + template_path;
    LoadOptions opts;
    opts.model_path = vocab_path;
    opts.vocab_only = true;
    if (Status s = be.Load(opts); !s.ok()) return "cannot load vocab " + opts.model_path + ": " + s.message;
    if (Status s = be.InitChatTemplates(template_src); !s.ok()) return "InitChatTemplates: " + s.message;
    return {};
}

// Loads the vocab fixture and initialises the template as an override. Returns the reason on
// failure, "" on success.
inline std::string LoadCase(const TemplateCase& tc, LlamaCppBackend& be, std::string& template_src) {
    return LoadVocabAndTemplate(VocabPath(tc), TemplatePath(tc), be, template_src);
}

// The qwen35 fixture as the real Qwen3.5 vocabulary has it (SI #235). The bundled
// ggml-vocab-qwen35.gguf carries "[PAD<id>]" placeholders (USER_DEFINED, type 4) at the ids of
// <tool_call> (151657), </tool_call> (151658), <think> (151667) and </think> (151668), so upstream's
// p.token() falls back to literals there and plain-text feeding parses. This copy renames those
// four tokens to the real tag texts (gguf_set_arr_str on tokenizer.ggml.tokens; nothing else
// changes), so parsers match the tags by id, as with a real model. Built once per process into a
// unique temp file that is removed at exit. `error` is non-empty when it could not be built.
struct QwenTagVocab {
    std::string path;
    std::string error;
    QwenTagVocab() = default;
    QwenTagVocab(const QwenTagVocab&) = delete;
    QwenTagVocab& operator=(const QwenTagVocab&) = delete;
    ~QwenTagVocab() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::path(path), ec);
        }
    }
};

inline constexpr std::pair<std::int32_t, const char*> kQwenTagTokens[] = {
    {151657, "<tool_call>"}, {151658, "</tool_call>"}, {151667, "<think>"}, {151668, "</think>"}};

inline void BuildQwenTagVocab(QwenTagVocab& out) {
    const std::string src = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-qwen35.gguf";
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context* ctx = gguf_init_from_file(src.c_str(), params);
    if (ctx == nullptr) {
        out.error = "cannot read " + src;
        return;
    }
    struct Free {
        gguf_context* c;
        ~Free() { gguf_free(c); }
    } guard{ctx};
    const std::int64_t tokens_key = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    const std::int64_t types_key = gguf_find_key(ctx, "tokenizer.ggml.token_type");
    if (tokens_key < 0 || types_key < 0 || gguf_get_arr_type(ctx, types_key) != GGUF_TYPE_INT32) {
        out.error = "unexpected token arrays in " + src;
        return;
    }
    const std::size_t n = gguf_get_arr_n(ctx, tokens_key);
    if (gguf_get_arr_n(ctx, types_key) != n) {
        out.error = "token and type arrays differ in size in " + src;
        return;
    }
    const auto* types = static_cast<const std::int32_t*>(gguf_get_arr_data(ctx, types_key));
    std::vector<std::string> texts(n);
    for (std::size_t i = 0; i < n; ++i) texts[i] = gguf_get_arr_str(ctx, tokens_key, i);
    for (const auto& [id, tag] : kQwenTagTokens) {
        const auto i = static_cast<std::size_t>(id);
        const std::string placeholder = "[PAD" + std::to_string(id) + "]";
        if (i >= n || texts[i] != placeholder || types[i] != 4) {
            out.error = "ggml-vocab-qwen35.gguf no longer has " + placeholder + " (USER_DEFINED) at id " + std::to_string(id);
            return;
        }
        texts[i] = tag;
    }
    std::vector<const char*> ptrs;
    ptrs.reserve(n);
    for (const std::string& t : texts) ptrs.push_back(t.c_str());
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", ptrs.data(), n);

    std::random_device rd;
    const auto salt = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()) ^
                      static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    char name[64];
    std::snprintf(name, sizeof(name), "sonder-qwen-tag-vocab-%016llx.gguf", static_cast<unsigned long long>(salt));
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec) {
        out.error = "no temp directory: " + ec.message();
        return;
    }
    const std::string path = (dir / name).string();
    if (!gguf_write_to_file(ctx, path.c_str(), /*only_meta=*/false)) {
        out.error = "cannot write " + path;
        return;
    }
    out.path = path;
}

inline const QwenTagVocab& MakeQwenTagVocab() {
    static QwenTagVocab vocab;
    static const bool built = (BuildQwenTagVocab(vocab), true);
    (void)built;
    return vocab;
}

// Generated output as the runtime would sample it: `text` tokenized (parse_special as given), each
// token rendered with TokenToPiece(special=true), and per byte the id upstream's server feeds the
// chat parser (the token's id on its piece's first byte, -1 on the rest). Appends to the fields;
// returns "" or the reason it failed.
struct TokenizedOutput {
    std::string text;                 // the concatenated pieces
    std::vector<std::string> pieces;  // one per token
    std::vector<Token> tokens;
    std::vector<Token> byte_ids;      // text.size() entries
};

inline std::string AppendTokenized(const LlamaCppBackend& be, std::string_view text, bool parse_special,
                                   TokenizedOutput& out) {
    std::vector<Token> toks;
    if (Status s = be.Tokenize(text, false, toks, parse_special); !s.ok()) return "Tokenize: " + s.message;
    for (const Token t : toks) {
        std::string piece;
        if (Status s = be.TokenToPiece(t, piece, true); !s.ok()) return "TokenToPiece: " + s.message;
        if (piece.empty()) continue;
        out.byte_ids.push_back(t);
        out.byte_ids.insert(out.byte_ids.end(), piece.size() - 1, Token{-1});
        out.text += piece;
        out.pieces.push_back(std::move(piece));
        out.tokens.push_back(t);
    }
    return {};
}

// One line per value: backslash, CR, LF, TAB and other control bytes escaped; UTF-8 kept.
inline std::string Escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02x", c);
                    out += buf;
                } else {
                    out.push_back(ch);
                }
        }
    }
    return out;
}

// Templates that print today's date (strftime_now, date_string) would make goldens depend on
// the clock: dates in the three formats upstream and the bundled templates use become <DATE>.
inline std::string NormalizeDates(const std::string& s) {
    static const std::regex kDates(
        R"((\b\d{1,2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b)|)"
        R"((\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b)|)"
        R"((\b\d{4}-\d{2}-\d{2}\b))");
    return std::regex_replace(s, kDates, "<DATE>");
}

inline std::string Fnv1a64Hex(std::string_view s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

inline std::string JoinParts(const ChatFmtPlan& plan) {
    std::string s;
    for (const ChatFmtPromptPart& p : plan.parts) s += p.text;
    return s;
}

inline std::string TemplateParts(const ChatFmtPlan& plan) {
    std::string s;
    for (const ChatFmtPromptPart& p : plan.parts) {
        if (!p.is_input) s += p.text;
    }
    return s;
}

// Tool definitions shared by both suites.
inline std::vector<ChatFmtTool> TwoTools() {
    return {
        {"get_weather", "Get the current weather for a city.",
         R"({"type":"object","properties":{"location":{"type":"string","description":"City name"},)"
         R"("unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]})"},
        {"search_web", "Search the web.",
         R"({"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer"}},)"
         R"("required":["query"]})"},
    };
}

}  // namespace chat_format_test
