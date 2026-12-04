// Fill-in-the-middle prompt assembly for the direct llama.cpp backend.
//
// Pure: nothing here loads a model or calls llama.cpp. The caller supplies the vocabulary's FIM
// control-token ids and a tokenizer for plain text. Request text is always tokenized through that
// callback (the backend binds it to parse_special=false), and the control tokens are inserted by
// id, so no request text can inject <|fim_*|>, <|file_sep|> or any other control token.
// Internal to the module (not installed).
#pragma once

#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

#include "sonder/inference/backend.hpp"
#include "sonder/inference/error.hpp"

namespace sonder::inference::llamacpp_detail {

// FIM control-token ids of one vocabulary; -1 = absent.
struct FimVocab {
    std::int32_t pre = -1;
    std::int32_t suf = -1;
    std::int32_t mid = -1;
    std::int32_t rep = -1;  // <|repo_name|>
    std::int32_t sep = -1;  // <|file_sep|>
    std::int32_t bos = -1;
    bool add_bos = false;
    // Prompt-style FIM needs prefix, suffix and middle.
    [[nodiscard]] bool usable() const noexcept { return pre >= 0 && suf >= 0 && mid >= 0; }
};

// Tokenizes `text` as plain text (no control-token parsing, no BOS/EOS) into `out`.
using FimTokenizeFn = std::function<Status(std::string_view text, std::vector<std::int32_t>& out)>;

// Assembles, by token id:
//   [bos if add_bos]
//   [<rep> project "\n"]                         only when fim.extra is non-empty and rep exists
//   [<sep> filename "\n" text] per extra chunk   (without a sep token: a plain-text snippet divider)
//   [<sep> current_filename "\n"]                only when fim.extra is non-empty and sep exists
//   <pre> prefix <suf> suffix <mid>
// invalid_argument "model has no FIM tokens" when the vocabulary lacks pre/suf/mid; a tokenizer
// failure is returned unchanged.
[[nodiscard]] Result<std::vector<std::int32_t>> AssembleFimPrompt(const FimVocab& vocab, const FimPrompt& fim,
                                                                 const FimTokenizeFn& tokenize);

}  // namespace sonder::inference::llamacpp_detail
