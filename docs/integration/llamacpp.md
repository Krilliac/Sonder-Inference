# Integration notes: llama.cpp backend (`feat/llamacpp-backend`)

> **Historical integration note (2026-11-20).** This describes the original
> branch hand-off. For current setup see [SETUP.md](../SETUP.md) and the
> [README build section](../../README.md#build).

Owner paths in this branch: `src/backends/llamacpp/**` and this file. No root,
core, docs, or other-module files are modified. Everything below that touches
root/docs is for the lead to apply.

## 1. Root CMake change required (one edit)

The root already lists `src/backends/llamacpp` in `SONDER_MODULE_DIRS`, and the
module gates itself on the existing root option `SONDER_WITH_LLAMA_CPP`
(default OFF). The only blocker is the reservation guard in the root
`CMakeLists.txt`, which must be replaced:

```cmake
# before
option(SONDER_WITH_LLAMA_CPP "Build the direct llama.cpp backend (not implemented yet)" OFF)
if(SONDER_WITH_LLAMA_CPP)
    message(FATAL_ERROR "SONDER_WITH_LLAMA_CPP is reserved; the llama.cpp backend is not implemented yet.")
endif()

# after
# Direct llama.cpp/GGML backend (src/backends/llamacpp). OFF by default: when ON,
# llama.cpp is fetched at a pinned tag and compiled (CPU; accelerators via GGML_*).
option(SONDER_WITH_LLAMA_CPP "Build the direct llama.cpp backend" OFF)
```

No `add_subdirectory` line is needed (module loop already covers it). The
option name is `SONDER_WITH_LLAMA_CPP` (the root's), not `SONDER_WITH_LLAMACPP`.

Optional, recommended: a non-blocking or nightly CI job
`-DSONDER_WITH_LLAMA_CPP=ON -DGGML_NATIVE=OFF` (about 1.5 min at `-j 4` on
Linux). The default CI presets stay unchanged and never fetch llama.cpp.

## 2. What the module provides when ON

- `sonder_backend_llamacpp` (static): policy-free wrapper over the llama.cpp C API,
  `src/backends/llamacpp/include/sonder/backends/llamacpp/llamacpp_backend.h`.
  Load/unload GGUF (full or vocab-only), tokenize/detokenize, chunked prefill
  (`n_batch`), streaming decode with UTF-8-safe text chunks, cancellation polled
  between tokens *and* inside `llama_decode` (llama.cpp abort callback), stop
  reasons, prefill/decode timings, ggml device enumeration (CPU; CUDA/Vulkan/
  Metal devices show up automatically if enabled through `GGML_*`), and
  telemetry hooks (model loaded/unloaded, prefill done, per-token, generation
  done). No llama.cpp header leaks out of the .cpp files.
- Core adapter compiled into `sonder_inference`:
  `sonder::inference::make_llamacpp_backend(LlamaCppBackendOptions)` in
  `sonder/inference/backends/llamacpp.hpp`, backend name `"llamacpp"`.
  Capabilities: tokenization, streaming, batched_prefill, deterministic.
  `load_model` takes a GGUF path (or a file name inside `model_dirs`);
  `device_id` `cpu:*` = no offload, `gpu:*` = offload `gpu_layers` (error
  `unsupported` if the build has no GPU backend). Maps SamplingConfig
  (temperature/top_k/top_p/min_p/repeat_penalty/seed/max_tokens/stop) onto a
  llama.cpp sampler chain; stop sequences are cut in the adapter and never
  emitted. Cancellation returns `ErrorCode::cancelled` like the mock backend;
  callback-false returns `StopReason::callback`. Reports backend token counts
  and prompt/eval ns.
- `SONDER_HAS_LLAMACPP_BACKEND=1` public define on `sonder_inference`, so the
  CLI/engine can register it with `#ifdef` (not done here: CLI/engine are core).

### 2a. Template-native chat formatting seam (`SONDER_LLAMACPP_CHAT_TEMPLATES`)

Design: `wf/si-design-chat-templates-2026-11-29.md`. The core adapter (`llamacpp_core_backend.cpp`)
initialises templates on load when `chat_template_engine` is `auto` or `jinja`, and routes Jinja
chat turns, template-native / `sonder-hermes` tool plans (`chat_plan.cpp`), and tool-grammar
preflight (`tool_grammar_preflight.cpp`) through `PlanChat`. `LlamaCppBackendOptions` keeps
`chat_template_engine = "legacy"` and `native_tools = false` by default, so default request
handling stays on the legacy path unless opted in via options or environment overrides:

- `SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE`: exact lowercase `auto`, `jinja`, or `legacy`
  (`ParseChatTemplateEngine`). Read once when the backend is created (`ApplyChatEnvOverrides`);
  applies only while `LlamaCppBackendOptions::chat_template_engine` still has its `"legacy"`
  default, so an explicit host option always wins. Unrecognised values log one diagnostic line and
  are ignored.
- `SONDER_LLAMACPP_NATIVE_TOOLS`: ASCII case-insensitive `1` / `true` / `on` (enables
  `native_tools = true`) or `0` / `false` / `off` (leaves it `false`). Read once when the backend
  is created; applies only while `LlamaCppBackendOptions::native_tools` is still at its `false`
  default. Unrecognised values log one diagnostic line and are ignored.

- **Fallback for templates the legacy matcher cannot match.** `llama_chat_apply_template` only knows a
  fixed list of template shapes; a model whose GGUF `tokenizer.chat_template` is none of them (a new
  model family, an Orrery export) used to get the generic `User:` / `Assistant:` prompt. On a build with
  the Jinja engine (`SONDER_LLAMACPP_CHAT_TEMPLATES` ON, `HasChatTemplateBuildSupport()`), when
  `chat_template_engine` is the default `legacy`, the model has a template (GGUF or `chat_template_file`),
  and the legacy matcher fails to render it, `load_model` initialises the Jinja templates; if that
  succeeds the model uses the Jinja engine for its chat turns instead of the generic prompt. One diagnostic
  line is logged per such model load. Models the legacy matcher already handles are untouched, and
  `auto` / `jinja` keep their own rules (`DecideChatEngine`). The decision is
  `llamacpp_detail::ShouldFallBackToJinja` (`chat_plan.cpp`). With `native_tools` off the Jinja route is
  taken for requests without tools or tool history, as for any model on the Jinja engine; a model that
  needs template-native tool calls should also set `native_tools` (see `SONDER_LLAMACPP_NATIVE_TOOLS`).
  An explicit `chat_template_engine=legacy` cannot be told apart from the default, so it falls back too.
- **Fill-in-the-middle** (`Capability::fim`). `GenerateRequest::fim` carries prefix, suffix and optional
  repo-level chunks. The core adapter assembles the prompt by token id with `llamacpp_detail::AssembleFimPrompt`
  (`fim_prompt.cpp`): `[bos] [<fim_rep> project, <fim_sep> file text ...] <fim_prefix> prefix <fim_suffix>
  suffix <fim_middle>`, tokenizing all user text with `parse_special=false` so request text cannot inject a
  control token. `LlamaCppBackend::GetFimTokens()` reads the ids (`llama_vocab_fim_*`); a vocabulary
  without prefix, suffix and middle fails the request with `invalid_argument` "model has no FIM tokens".
  `ModelDescriptor::fim` reports it per model and the backend advertises `fim` while a loaded model has
  FIM tokens. Generation stops on `llama_vocab_is_eog`, which includes `<fim_pad>`, `<fim_rep>` and
  `<fim_sep>` besides EOS/EOT. HTTP side: `suffix` on `/v1/completions` and `POST /infill`
  (docs/SERVER.md).
- Option `SONDER_LLAMACPP_CHAT_TEMPLATES` (default ON since the licence record in
  docs/LICENSE_REVIEW.md was approved on 2026-11-29; only read when
  `SONDER_WITH_LLAMA_CPP=ON`). Opt out with `-DSONDER_LLAMACPP_CHAT_TEMPLATES=OFF`. ON adds the public define `SONDER_LLAMACPP_HAS_COMMON_CHAT=1`; OFF builds the same API with
  every entry point returning `kUnsupported` and `HasChatTemplateBuildSupport()` false.
- Target `sonder_llama_chat` (`cmake/SonderLlamaChat.cmake`): STATIC, `EXCLUDE_FROM_ALL`, C++17,
  50 TUs of the pinned `common/` (list and link-closure note in the file) plus a generated
  `build-info.cpp`. `LLAMA_BUILD_COMMON` stays OFF; `arg.cpp`, `download.cpp` and cpp-httplib are
  not compiled. Upstream warnings are off (`/w`, `-w`); MSVC adds `/utf-8 /bigobj /EHs /EHc-`
  (keeps `s`, drops `c`, like `sonder_backend_llamacpp`) and `_CRT_SECURE_NO_WARNINGS`.
  `LLAMA_USE_LLGUIDANCE` is not defined, so upstream's `llguidance.cpp` compiles empty. Links
  `llama` and `Threads` publicly, upstream's `vendor::hash` and `vendor::nlohmann` privately (so
  llama.cpp's `vendor/` include root does not reach other backend TUs). A pin bump that drops a
  listed file fails at configure time.
- Seam: `src/backends/llamacpp/include/sonder/backends/llamacpp/chat_format.h` (SI types only, no
  upstream header) and `src/backends/llamacpp/chat_format.cpp`, the only SI file that includes
  upstream `chat.h`. `common/` is a private include directory of `sonder_llama_chat`;
  `src/backends/llamacpp/chat_format.cpp` alone sees it (and the `vendor/` root for `hash/hash.h`),
  as external includes (`/external:I` + `/external:W0` on MSVC, `-isystem` elsewhere), so SI's
  warning flags stay on for the seam itself. Upstream's `common_log` is silenced (threshold -1, so
  no log thread is started) unless `SONDER_LLAMACPP_COMMON_LOG=0..5` is set in the environment.
- Backend API (`src/backends/llamacpp/include/sonder/backends/llamacpp/llamacpp_backend.h`):
  `InitChatTemplates(override = {})`, `GetChatTemplateInfo()`, `PlanChat(request, plan, stream)`,
  `TokenToPiece(token, out, special = false)`, and `GenerateRequest::render_special_tokens` (sorted
  ids whose text is emitted in `TokenEvent::text` instead of being dropped). The template set is
  held by `shared_ptr<const>` under a mutex and released on `Unload()`. Every upstream call in the
  seam runs inside the NAT-02 guard (`RunGuarded`); see docs/design/NAT-02-abort-barrier.md,
  "Common chat seam".
- Tests (`src/backends/llamacpp/tests`, no weights, no network): `test_chat_format_golden.cpp`
  renders 7 conversations through 16 templates (pinned `models/templates/*.jinja`, one
  Apache-2.0 GGUF-extracted template and SI's own `sonder-reasoning-standin.jinja` in
  `src/backends/llamacpp/tests/golden/chat_format/templates/`) against the bundled vocab-only GGUFs
  (8 of the 16 templates use a stand-in vocabulary: 8 templates across 3 vocab files, qwen2,
  llama-bpe and llama-spm, marked "(stand-in)" in their golden headers) and compares with
  `src/backends/llamacpp/tests/golden/chat_format/*.golden`; regenerate only with
  `SONDER_UPDATE_GOLDEN=1`. `test_chat_format_stream.cpp` round-trips assistant output through
  `ChatFmtStream` under four chunkings (whole, per byte, per UTF-8 character, 200 seeded random
  cuts). Built with the option OFF these tests assert `kUnsupported` /
  `HasChatTemplateBuildSupport() == false` and the rest compile out. Opt-in real-template check:
  `SONDER_TEST_BONSAI_GGUF=<Ternary-Bonsai GGUF>` runs the reasoning-template shape checks against
  the GGUF's own template (skipped when unset); the Bonsai template is not vendored (licence
  unverified).
- PR3 prerequisites: see docs/design/NAT-02-abort-barrier.md section 5, "PR3 prerequisites".
  Open: `tojson` input-mark loss. Resolved (`test_chat_format_hardening.cpp`): request byte and
  nesting limits, the converter's stderr warning, `ChatFmtStream::Finish` loss reporting, the
  bounded `Feed` parse cost, and `PlanChat` vs `Unload`.
- Cold cost (MSVC 14.44 Debug, Ninja `-j 4`, sccache forced to recompile, 2026-11-29): 50 TUs,
  70.0 s summed compile time, 18.3 s wall, archive 0.6 s; system commit rose from 55.7 GB to a
  57.4 GB peak during the build.

Suggested CLI hook for the lead (core file, not edited here):

```cpp
#ifdef SONDER_HAS_LLAMACPP_BACKEND
#include "sonder/inference/backends/llamacpp.hpp"
engine.register_backend(sonder::inference::make_llamacpp_backend());
#endif
```

## 3. Tests

- `sonder.llamacpp.*` (doctest via `sonder_add_module_tests`), 16 cases, no model
  weights: UTF-8 stream splitting, sampling validation/mapping, stop-sequence
  filter, error paths, pinned version, CPU device present, and real tokenization
  against llama.cpp's bundled vocab-only fixture `models/ggml-vocab-llama-spm.gguf`
  (tokenizer metadata only, shipped inside the llama.cpp source tarball).
- `sonder.llamacpp.integration`: runs only with `SONDER_TEST_GGUF=<file.gguf>`,
  otherwise exits 77 and CTest reports it as **Skipped** (never as passed).
  Optional `SONDER_TEST_THREADS`. Covers wrapper prefill/decode, greedy
  determinism, cancellation, callback stop, context overflow, seeded sampling,
  the core Backend adapter (stop sequences, cancellation) and Engine + Session
  with Observatory telemetry.

Historical record from the previous pin (not re-run at the current pin). Verified on Linux against main `0c0b054` (preset `ci-linux`, GCC, Ninja,
`SONDER_WARNINGS_AS_ERRORS=ON`, `GGML_NATIVE=OFF`, root guard removed
locally): full suite 108 tests, 107 passed + `sonder.llamacpp.integration`
skipped (16 llamacpp unit cases among them). Sources also compile warning-free
with clang `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion`. With
`SONDER_TEST_GGUF` set the integration passed on `stories260K.gguf` and
`stories15M-q4_0.gguf` (ggml-org/models tinyllamas, 1.1 MiB / 17.5 MiB, used
by llama.cpp's own CI; not committed). stories15M Q4_0, 4 threads, AVX2:
decode ~1.6-2.0k tok/s (1 thread: ~0.9-1.0k), prefill ~4-5k tok/s on a
shared, loaded box (tiny test model; not a benchmark claim). Also verified:
the OFF build does not fetch llama.cpp. Not verified on MSVC in this slice.

Known noise: when a request is cancelled mid-`llama_decode`, llama.cpp logs
`llama_decode: failed to decode, ret = 2` at error level. That is the expected
abort path. Set `SONDER_LLAMACPP_VERBOSE=1` to see llama.cpp's info logs.
KV rotation policy also honours upstream's `LLAMA_ATTN_ROT_DISABLE` (`std::atoi != 0` marks Hadamard
K-rotation unsupported and refuses `q4_0` K-cache loads; see [KV_CACHE.md](../KV_CACHE.md#llama_attn_rot_disable-and-q4_0-k-cache-rotation-policy-llamacpp)).

Offline builds: `-DSONDER_LLAMACPP_URL=/path/to/llama.cpp-v1.1.1.tar.gz` (a local copy of the
pinned archive; FetchContent still verifies the manifest SHA-256 and applies all SI patches).

The single engine pin lives in `cmake/llamacpp-pin.json` (`mainline` track only; separate forks
and local checkout overrides are retired and refused at configure time), paired with SI's own
hash-manifested patch series in `third_party/ggml-patches/` (verified and applied at configure
time by `cmake/ApplyGgmlPatches.cmake`). `python -I scripts/llamacpp_pin.py check` validates
the manifest, patch hashes, and documentation consistency, and `python -I scripts/llamacpp_pin.py
verify --tarball T --git-dir G --commit C` compares every tarball file against the git tree and
verifies clean patch application.

## 4. Entry for docs/LICENSE_REVIEW.md

```markdown
### llama.cpp / GGML
- repository: https://github.com/ggml-org/llama.cpp (ggml vendored in-tree under `ggml/`)
- revision/tag: `v1.1.1` (commit `1579b02545274244eb159d204218d8dfab37baf0`); fetched by
  CMake FetchContent from the GitHub tag tarball, SHA-256
  `fc070bab744397dba8bff7caf1b14346ff6305418da6a456ac5b74e293e4ed7b`
- pin manifest: `cmake/llamacpp-pin.json` is the single source of the tag, commit and SHA-256 above;
  `python -I scripts/llamacpp_pin.py check` fails when this entry disagrees with it
- evaluated: 2026-09-26 (first pin); re-checked 2026-11-26 for the move to this tag
- license: MIT ("Copyright (c) 2023-2026 The ggml authors"), top-level `LICENSE` at that tag
  (byte-identical to the first pin's); ggml has no separate license file in-tree (covered by
  the same MIT license)
- intended use: first native execution backend (`src/backends/llamacpp`), optional,
  `SONDER_WITH_LLAMA_CPP=OFF` by default
- linkage/process boundary: in-process static linking of `llama` and `ggml` (+ ggml-cpu)
  libraries built from source; no llama.cpp code copied into this repository
- subdependencies: only the `llama`, `ggml`, `ggml-base` and `ggml-cpu` archives are built
  and linked (`llama` links `ggml` and the platform thread library). llama.cpp's `vendor/`
  (nlohmann/json MIT,
  miniaudio, stb, sheredom, hash libs; cpp-httplib skipped) is configured but not
  compiled into or linked with those archives, with
  `LLAMA_BUILD_COMMON/TOOLS/SERVER/EXAMPLES/TESTS=OFF` and `LLAMA_OPENSSL=OFF`. ggml uses the toolchain's OpenMP
  runtime when available (libgomp: GPL-3.0 with GCC Runtime Library Exception; MSVC vcomp:
  Visual C++ redistributable terms); set `GGML_OPENMP=OFF` to avoid it. Optional accelerator
  backends (CUDA, Vulkan, Metal, ...) are off unless enabled and bring their SDK terms
- notices required: include the llama.cpp MIT license text and copyright notice in any binary
  distribution that contains the statically linked libraries
- model weights: separate from engine licensing; no weights are committed. Test models are
  supplied at runtime via `SONDER_TEST_GGUF` and carry their own licenses (the tinyllamas
  stories models used for local verification come from karpathy/llama2.c, MIT)
- security/maintenance notes: fast-moving upstream (tagged builds several times a day); pin is
  bumped deliberately by changing tag, commit, URL and SHA-256 together in `cmake/llamacpp-pin.json`
  and verifying the tarball with `python -I scripts/llamacpp_pin.py verify`.
  The ggml RPC server is not built here (`GGML_RPC` off); this tag predates upstream's
  server-side RPC request validation (see docs/BACKENDS.md), so any separately built
  `rpc-server` from it stays on a private link.
  GGUF files are untrusted input parsed by llama.cpp; load only trusted model files.
  GitHub tag tarballs are pinned by hash; if GitHub regenerates an archive the hash check fails
  closed (update hash after verifying the tag commit)
- approved: pending lead sign-off
```

## Status on main (applied by the integrator)

- §1 applied: the root `FATAL_ERROR` guard is replaced by a plain
  `option(SONDER_WITH_LLAMA_CPP "Build the direct llama.cpp backend" OFF)`.
- §2 CLI hook applied: `tools/sonder-infer` registers `make_llamacpp_backend()`
  under `#if defined(SONDER_HAS_LLAMACPP_BACKEND)`.
- §4 applied: the dependency record is in `docs/LICENSE_REVIEW.md`
  (approved 2026-09-26).
- CI: blocking jobs `llamacpp-windows` (windows-latest, MSVC) and `llamacpp-linux`
  (ubuntu-latest, GCC, warnings as errors), both `SONDER_WITH_LLAMA_CPP=ON` and
  `GGML_NATIVE=OFF`, with the
  pinned source tarball cached and passed as a plain local path through
  `SONDER_LLAMACPP_URL`, so FetchContent re-checks the manifest SHA-256. (A
  `file:///D:/...` URL fails on Windows: CMake's verify step looks for
  `/D:/...`.)
  The default ubuntu/windows jobs keep the option OFF.
