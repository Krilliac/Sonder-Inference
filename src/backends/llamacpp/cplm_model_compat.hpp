// CPLM companion compatibility for models with post-final-RMSNorm embeddings.
#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <system_error>

namespace sonder::backends::llamacpp {

inline bool CplmSupportsNormalizedEmbeddings(std::string_view architecture) noexcept {
    // Both bundled llama.cpp graphs assign the final RMSNorm result to res->t_embd.
    return architecture == "qwen3" || architecture == "glm4moe";
}

struct CplmCompanionMetadata {
    std::string_view architecture;
    std::int32_t model_hidden = 0;
    std::int32_t model_vocab = 0;
    std::size_t sidecar_hidden = 0;
    std::size_t sidecar_vocab = 0;
    std::int32_t sidecar_sep = -1;  // sidecar orrery_bos_token_id / document boundary
    std::string_view gguf_hidden;   // glm4moe.embedding_length
    std::string_view gguf_vocab;    // glm4moe.vocab_size
    std::string_view gguf_bos;      // tokenizer.ggml.bos_token_id
    std::string_view gguf_fim_sep;  // tokenizer.ggml.fim_sep_token_id
    std::string_view gguf_nextn;    // glm4moe.nextn_predict_layers
};

inline bool CplmParseU32(std::string_view text, std::uint32_t& out) noexcept {
    if (text.empty() || text.front() < '0' || text.front() > '9') return false;
    std::uint32_t parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size()) return false;
    out = parsed;
    return true;
}

inline bool CplmCompanionMatchesModel(const CplmCompanionMetadata& meta) noexcept {
    if (!CplmSupportsNormalizedEmbeddings(meta.architecture) ||
        meta.model_hidden <= 0 || meta.model_vocab <= 0 ||
        meta.sidecar_hidden != static_cast<std::size_t>(meta.model_hidden) ||
        meta.sidecar_vocab != static_cast<std::size_t>(meta.model_vocab)) {
        return false;
    }
    // Existing qwen3 sidecars have no GLM-specific tokenizer metadata requirement.
    if (meta.architecture == "qwen3") return true;

    // The Orrery glm4moe export writes these keys and has no NextN heads. Require
    // the sidecar document boundary to agree with both GGUF token IDs; a missing,
    // malformed, or disagreeing value cannot silently attach to another tokenizer.
    std::uint32_t hidden = 0, vocab = 0, bos = 0, fim_sep = 0, nextn = 0;
    return meta.sidecar_sep >= 0 && meta.sidecar_sep < meta.model_vocab &&
           CplmParseU32(meta.gguf_hidden, hidden) &&
           CplmParseU32(meta.gguf_vocab, vocab) &&
           CplmParseU32(meta.gguf_bos, bos) &&
           CplmParseU32(meta.gguf_fim_sep, fim_sep) &&
           CplmParseU32(meta.gguf_nextn, nextn) &&
           hidden == static_cast<std::uint32_t>(meta.model_hidden) &&
           vocab == static_cast<std::uint32_t>(meta.model_vocab) &&
           bos == static_cast<std::uint32_t>(meta.sidecar_sep) &&
           fim_sep == bos && nextn == 0;
}

}  // namespace sonder::backends::llamacpp
