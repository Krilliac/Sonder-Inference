# Sonder Inference `ggml` / `llama.cpp` Patch Series

Sonder Inference compiles a single SHA-256-pinned `ggml-org/llama.cpp` source
archive (`cmake/llamacpp-pin.json`) into `sonder-infer` and applies its own
hash-verified patch series from this directory at configure time via
`cmake/ApplyGgmlPatches.cmake`. Separate `llama.cpp` forks, standalone
`llama-server` binaries, and external local-checkout overrides are retired.

## Rules for patches in this directory

1. **File naming and ordering:** `NNNN-<slug>.patch`, where `NNNN` is a strictly
   increasing 4-digit sequence (`0001`, `0002`, ...) and `<slug>` uses lowercase
   ASCII letters, digits, `.`, `_`, or `-`.
2. **Manifest registration (`cmake/llamacpp-pin.json`):** every `.patch` file in
   this directory must be listed in `tracks.mainline.patches` in exact `NNNN`
   order with:
   - `"file"`: filename in `third_party/ggml-patches/`;
   - `"sha256"`: 64-character lowercase SHA-256 digest of the `.patch` file;
   - `"summary"`: concise explanation of what changes and why;
   - `"upstream"`: upstream PR/issue URL (so the patch can be dropped on a
     future pin bump) or `"sonder-owned"` for SI-specific kernels.
   Unlisted `.patch` files, digest mismatches, path traversal (`..`, absolute
   paths, `.git/`), symlink modes (`120000`), and binary patches fail closed in
   both `cmake/ApplyGgmlPatches.cmake` and `python -I scripts/llamacpp_pin.py check`.
3. **Verification:**
   - `python -I scripts/llamacpp_pin.py check` verifies the manifest, patch
     hashes, directory hygiene, and documentation consistency.
   - `python -I scripts/llamacpp_pin.py verify --tarball <tar.gz> --git-dir <repo> --commit <sha>`
     verifies every blob in the upstream archive against the pinned git commit
     and verifies that the entire patch series applies cleanly (`git apply --check -p1`).
   - Every patched kernel or model loader behavior must be accompanied by a
     deterministic C++ unit or numeric parity test under `src/backends/llamacpp/tests/`.
4. **Licensing (`docs/LICENSE_REVIEW.md`):** upstream `llama.cpp`/`ggml` files
   remain MIT (`NOTICE`). SI's patch series is Apache-2.0 (owner approval
   recorded in `docs/LICENSE_REVIEW.md` on 2026-11-29); a patch carries only
   SI-authored changes. Any git subtree vendoring still requires a review and
   explicit owner approval recorded in `docs/LICENSE_REVIEW.md`. Do not copy third-party fork code without
   verifying its exact revision and license and recording owner approval there.

## Current series

Three SI-owned patches (`"upstream": "sonder-owned"`), all on llama.cpp's `common/` chat subset
compiled into `sonder_llama_chat`; the ggml/llama kernels and loaders are unpatched.

| Patch | Files | What and why | Tests |
|---|---|---|---|
| `0001-jinja-preserve-input-provenance.patch` | `common/jinja/string.{h,cpp}`, `value.{h,cpp}`, `runtime.{h,cpp}` | Request data enters the Jinja engine marked as input, and SI tokenizes input parts with `parse_special=false`. At the pin `tojson`, nested JSON object keys, `join`, `split`/`rsplit`, `replace`, `format`, string slicing and indexing, `indent`, `strftime_now` and array/object string forms dropped that mark, and numbers, booleans and null had none, so tool definitions, tool results and tool-call arguments rendered through them were tokenized as template text with special tokens enabled (prompt-structure injection). Threat model: the template is trusted, the request is adversarial. Two layers, both required, and neither backs up the other's scope. Layer 1 (SI's seam, `ChatFmtMarkerFilter`, not this patch): text in template parts can only produce allowlisted control tokens (the CONTROL / UNKNOWN tokens whose text the template source contains verbatim, plus BOS / EOS and handler literals). Layer 2 (this patch): request bytes never land in template parts; layer 2 alone stops request bytes from spelling an allowlisted marker. USER_DEFINED tokens match with `parse_special=false` too (upstream tokenizer behaviour), so neither layer stops request text from producing them: in the Gemma 4 fixture vocabulary `<\|tool_call>`, `<tool_call\|>`, `<tool_response\|>`, `<\|channel>`, `<channel\|>` and `<\|"\|>` (`<\|tool_response>` is USER_DEFINED in the GGUF but gains CONTROL at load, as an EOG text). Both layers assume that tokenizing with `parse_special=false` never yields a CONTROL or UNKNOWN id (SPM's `try_add_bigram` does not check attributes; a test checks the SPM fixture vocabularies). Guaranteed by this patch: no request byte is tokenized with `parse_special=true`, and request data cannot make trusted bytes fuse across a removed, interpreted or empty request value; excluded (implicit flow): control flow on input, choosing whole template values by input, filtering or ordering by input item values (input arguments to those filters do set `structural_input`), repetition counts, `loop.index`/`first`, the quote style of a container repr, and markers a template writes as fragments and recombines by data-dependent operations unless a barrier catches them. The GGUF and its chat template are assumed trusted; SI enforces no template allowlist or hash today (`ChatTemplateInfo::source_sha256` is recorded, not checked), so templates from untrusted models need an operational control. Strings keep provenance per byte through those transforms plus an input origin. Request data that renders as nothing (empty string, null, undefined, missing key) leaves a zero-length input part, and the seam (`MergeChatFmtPromptParts`) never merges template text across it. Missing-value fallbacks decided by request data are input undefined / none (`mk_missing_undefined` / `mk_missing_none`): a missing identifier, member access on an input receiver or by an input key, `get` without a default, `first`/`last`/`min`/`max` of an empty input-sized array, a missing attribute on an input item; `x\|default('')`, `x or ''`, `x if x else ''`, `get(k, default)` and `map(default=...)` are template choices (excluded). `join` of an array whose size is input (a request array, or `+` with an input operand) puts a boundary around every item, and so does printing it directly (a structural array printed directly is input; template punctuation between request items is tokenized in its own runs). Methods bound to input receivers or selected by input keys are input; a request spread (`**o`, `*xs`) makes missing arguments and the defaults chosen for them input. Keys from `**` expansion keep their provenance (`dict(**o)`, `namespace(**o)`, keyword binding). A transform that interprets request bytes (a `replace` match or `split` delimiter holding one, a `format` placeholder holding one, an unanchored slice cut or an index after one, a leading newline `indent` drops) marks its whole result input; so do an input `replace` old only when it matched, an input split delimiter or maxsplit, slice bounds or index, repeat count, `tojson` `ensure_ascii`, and the string form of bound methods and undefined values. An input `tojson` indent marks only the whitespace it inserts; `strip` leaves a boundary at each edge where request bytes were stripped; `indent` marks the indentation after a request newline (or all of it for an input width/first/blank). Non-string request values carry `value_t::is_input`; `value_t::structural_input` marks containers whose items input chose or ordered (input slice step/bounds, `pop` index, `sort`/`dictsort`/`select`/`reject`/`map`/`unique` arguments, input object-literal / `dict()` keys), which `join`, `\|string` and `~` render as input and whose string and tuple loop items bind as input (dict items keep their own provenance). A UTF-8 codepoint cut by a trust boundary becomes wholly input. Flattened output is byte-identical to upstream except `tojson(ensure_ascii=true)` with a custom separator holding `"`. `common/chat-tts-norm.cpp` (task-template builtins, never registered on the chat path) is not patched. Details: `docs/design/NAT-02-abort-barrier.md` section 5. | `test_jinja_input_provenance.cpp`, `test_chat_format_hardening.cpp`, `test_chat_format_golden.cpp` case (g) |
| `0002-json-schema-warning-to-log.patch` | `common/json-schema-to-grammar.cpp` | The "JSON schema conversion was incomplete" warning, which can carry a request's regex pattern, goes through `common_log` (silenced by the chat seam) instead of `fprintf(stderr)`. | `test_chat_format_hardening.cpp` |
| `0003-peg-gbnf-deterministic-rule-names.patch` | `common/peg-parser.cpp` | `until-`/`ac-` GBNF rule names are numbered in walk order and `rules_` is walked in name order, so grammar text no longer varies with the compiler's operand evaluation order (GCC vs MSVC). | `test_chat_format.cpp` goldens |

Stock `v1.0.0` already includes `GGML_TYPE_Q2_0`
(group 64), `GGML_TYPE_Q1_0`, `GGML_TYPE_NVFP4`, `GGML_TYPE_F8_E4M3`, the
`prism.hadamard.*` loader, and CPU/CUDA/Vulkan FWHT kernels; `PQ2_0` (group 128)
checkpoints convert losslessly to stock `Q2_0` via `sonder-infer reblock-pq2`.

Existing build trees: a pristine `_deps/llamacpp-src` (no `.sonder-patches-applied` stamp) gets
the series applied at the next configure (`src/backends/llamacpp/CMakeLists.txt` runs
`ApplyGgmlPatches.cmake` on it before FetchContent). A tree whose stamp records a different series
fails that configure: delete its `_deps/llamacpp-src` and `_deps/llamacpp-subbuild` so FetchContent
re-extracts the pristine archive and applies the current series.
