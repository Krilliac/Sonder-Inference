# Serving an Orrery GGUF

Orrery checkpoints are exported byte-compatible with the Qwen2.5 / Qwen3 conventions, so Sonder
Inference's direct `llamacpp` backend serves them with no Orrery-specific code. This note lists what
the export must provide and how each part is served. The format spec is Orrery's; this repository only
consumes it.

## Architecture

Dense GQA Orrery presets map exactly to the `qwen3` GGUF architecture
(`general.architecture = qwen3`, HF `Qwen3ForCausalLM`). llama.cpp loads that architecture natively.
`logit_softcap` is 0 for these presets. Serve it like any GGUF:

```
sonder-infer serve --backend llamacpp --model ./orrery-1b-q8_0.gguf
```

### Value residual (ResFormer)

An Orrery preset with a value residual (`v = lam*v + (1-lam)*v_first`, `v_first` being layer 0's V,
before the mix) is exported on `qwen3` (dense GQA) or `glm4moe` (FlexOlmo MoE with shared expert)
using this contract, which stock llama.cpp does not know. Sonder Inference carries it as SI patch
0004 (`third_party/ggml-patches/0004-qwen3-value-residual.patch`) for `qwen3` and SI patch 0008
(`third_party/ggml-patches/0008-glm4moe-value-residual.patch`) for `glm4moe`; a build without those
patches refuses such files.

- GGUF bool `<arch>.attention.value_residual = true` (`<arch>` is `qwen3` or `glm4moe`).
- One F32 tensor `blk.<i>.attn_v_residual.weight` of shape `[1]` (rank 1) for every layer `i = 1..L-1`
  (layer 0 has none): the scalar `lam` of that layer. The attention uses
  `v = lam*v + (1-lam)*v_first`, so `lam = 1` is plain attention.
- The loader refuses: a missing, extra, wrong-type, wrong-shape, wrong-rank or non-finite coefficient;
  a V or fused QKV bias; fewer than 2 layers; `nextn_predict_layers > 0`; and (for `qwen3`) the flag
  or the tensors on the `qwen3` subclass `vllm-decision2`. The quantizer keeps the scalars F32 and
  refuses pruning layers, `value_residual` / `block_count` overrides and conflicting duplicate
  overrides on such a model.
- Checkpoints with features that do not map to `qwen3` or `glm4moe` and are not covered by this
  contract are refused by Orrery's exporter, never silently converted.

## Tokens

Special tokens are control tokens with fixed ids (`<pad>` 0, `<bos>` 1, `<eos>` 2, `<unk>` 3,
`<|im_start|>` 4, `<|im_end|>` 5; the FIM, repo, tool and think tokens follow). Request text is always
tokenized as text, so `<|im_start|>` typed by a user is never the control token.

## Chat (ChatML) and tools (Hermes)

- Chat is plain ChatML with text role names: `<|im_start|>{role}\n{content}<|im_end|>\n`, generation
  prompt `<|im_start|>assistant\n`, turn end `<|im_end|>`.
- Tools use the Hermes / Qwen2.5 convention: tool schemas in the system turn inside `<tools></tools>`,
  calls as `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, results as a user turn wrapped in
  `<tool_response>`. Optional reasoning is `<think>...</think>`.
- The GGUF carries this as `tokenizer.chat_template`. llama.cpp's built-in matcher recognises plain
  ChatML but not every variant of the template; when it does not, the backend now uses the Jinja engine
  instead of the generic `User:` prompt (see [llamacpp.md](llamacpp.md), "Fallback for templates the
  legacy matcher cannot match"). For template-native tool calls set `chat_template_engine=auto` (or
  `SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE=auto`) and `native_tools` (`SONDER_LLAMACPP_NATIVE_TOOLS=1`);
  otherwise the server renders tools into the prompt itself and parses `<tool_call>` output.

## Fill-in-the-middle

The vocabulary exposes `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, `<|fim_pad|>`,
`<|repo_name|>` and `<|file_sep|>`, which llama.cpp maps to its FIM token ids (`llama_vocab_fim_*`).
Prompt order is Qwen2.5-Coder PSM: `<|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>`; the model
model emits the middle.

**Termination: there is no learned end-of-middle token.** Orrery pretraining teaches none (see
Orrery's RUNTIME-FORMAT.md, FIM section). The middle usually runs straight into the next packed
document's `<bos>`; `<eos>` follows in only about 3% of PSM rows. In llama.cpp `<bos>` is not an
end-of-generation token (the EOG set is `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>` plus eos/eot/eom,
and has no bos), so generation does not stop there on its own. Sonder does not add a `<bos>` stop for
these vocabularies (not decided or tested here), so a FIM caller must bound the completion itself:

- Set a small `n_predict` (`/infill`) or `max_tokens` (`/v1/completions`). When absent or -1, `/infill`
  falls back to the server default (`kDefaultMaxTokens`, 1024), and the completion then runs past the
  middle into unrelated text.
- Add text-level stop sequences suited to the language (for example a blank line or a closing
  delimiter). A `stop` string cannot be relied on to match `<bos>`: it is a control token and its
  piece is not part of the generated text (UNVERIFIED against the llamacpp backend's detokenization of
  control tokens; do not depend on it).
- Trim the result client-side as well.

- `POST /v1/completions` with `suffix`, or the llama.cpp-compatible `POST /infill`
  (`input_prefix`, `input_suffix`, `input_extra`), see [SERVER.md](../SERVER.md#post-infill-and-suffix-fill-in-the-middle).
  Editor plugins that speak `/infill` (llama.vscode and similar) use the same request shape, but they
  must send a small `n_predict` and stop sequences; plugins that rely on the model ending the middle
  itself will overrun with an Orrery model.
- Scheduler KV accounting for a FIM request counts prefix, suffix and every `input_extra` chunk
  (approximate word-based estimate plus control-token overhead), not just the prefix.
- `input_extra` chunks use the repo-level layout `<|repo_name|>name`, `<|file_sep|>path` + code per chunk,
  then the current file's `<|file_sep|>` header, before the FIM prompt.
- `GET /v1/sonder/health`, `GET /v1/models` and `GET /v1/sonder/identity` report `fim` for a model whose
  vocabulary has the three FIM tokens; a model without them answers FIM requests with 400
  "model has no FIM tokens".

## What is not covered here

- Orrery pretraining documents are separated by `<eos>` (id 2); base (non-chat) use needs no template.
- This repository has no Orrery weights and its tests use vocab-only GGUF fixtures and fakes; serving a
  real Orrery GGUF end to end was not exercised here.
