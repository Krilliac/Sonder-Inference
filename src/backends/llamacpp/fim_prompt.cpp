// Fill-in-the-middle prompt assembly (see fim_prompt.hpp).
#include "fim_prompt.hpp"

#include <string>
#include <utility>

namespace sonder::inference::llamacpp_detail {

namespace {

// Plain-text divider used between extra chunks when the vocabulary has no <|file_sep|> token
// (the same text llama.cpp's /infill uses).
constexpr std::string_view kSnippetDivider = "\n\n--- snippet ---\n\n";

Status AppendText(const FimTokenizeFn& tokenize, std::string_view text, std::vector<std::int32_t>& out) {
    if (text.empty()) return Status::success();
    std::vector<std::int32_t> piece;
    if (Status s = tokenize(text, piece); !s.ok()) return s;
    out.insert(out.end(), piece.begin(), piece.end());
    return Status::success();
}

}  // namespace

Result<std::vector<std::int32_t>> AssembleFimPrompt(const FimVocab& vocab, const FimPrompt& fim,
                                                    const FimTokenizeFn& tokenize) {
    if (!vocab.usable()) {
        return Status(ErrorCode::invalid_argument, "model has no FIM tokens");
    }
    if (!tokenize) {
        return Status(ErrorCode::invalid_argument, "FIM assembly needs a tokenizer");
    }
    std::vector<std::int32_t> out;
    if (vocab.add_bos && vocab.bos >= 0) out.push_back(vocab.bos);

    if (!fim.extra.empty()) {
        if (vocab.rep >= 0) {
            out.push_back(vocab.rep);
            if (Status s = AppendText(tokenize, fim.project_name + "\n", out); !s.ok()) return s;
        }
        for (const FimExtraChunk& chunk : fim.extra) {
            if (vocab.sep >= 0) {
                out.push_back(vocab.sep);
                if (Status s = AppendText(tokenize, chunk.filename + "\n", out); !s.ok()) return s;
            } else if (Status s = AppendText(tokenize, kSnippetDivider, out); !s.ok()) {
                return s;
            }
            if (Status s = AppendText(tokenize, chunk.text, out); !s.ok()) return s;
        }
        if (vocab.sep >= 0) {
            out.push_back(vocab.sep);
            if (Status s = AppendText(tokenize, fim.current_filename + "\n", out); !s.ok()) return s;
        }
    }

    out.push_back(vocab.pre);
    if (Status s = AppendText(tokenize, fim.prefix, out); !s.ok()) return s;
    out.push_back(vocab.suf);
    if (Status s = AppendText(tokenize, fim.suffix, out); !s.ok()) return s;
    out.push_back(vocab.mid);
    return out;
}

}  // namespace sonder::inference::llamacpp_detail
