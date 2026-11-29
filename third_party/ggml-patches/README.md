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

Two SI-owned patches (`"upstream": "sonder-owned"`), both on llama.cpp's `common/` chat subset
compiled into `sonder_llama_chat`; the ggml/llama kernels and loaders are unpatched.

| Patch | Files | What and why | Tests |
|---|---|---|---|
| `0001-jinja-preserve-input-provenance.patch` | `common/jinja/string.{h,cpp}`, `value.{h,cpp}`, `runtime.{h,cpp}` | Request data enters the Jinja engine marked as input, and SI tokenizes input parts with `parse_special=false`. At the pin `tojson`, nested JSON object keys, `join`, `split`/`rsplit`, `replace`, `format`, string slicing and indexing, `indent`, `strftime_now` and array/object string forms dropped that mark, and numbers, booleans and null had none, so tool definitions, tool results and tool-call arguments rendered through them were tokenized as template text with special tokens enabled (prompt-structure injection). Strings now keep provenance per byte through those transforms (request bytes stay input; template bytes, control markers included, stay template text while no request byte is removed), plus an input origin that keeps empty results decided by input marked. A transform that removes or interprets request bytes (a `replace` match or `split` delimiter holding one, a `format` placeholder holding one, a stripped one, an unanchored slice cut or an index after one, a leading newline `indent` drops) marks its whole result input, so deleting request text cannot fuse template fragments into a trusted marker; so do input steering arguments (`replace` old, strip chars, split delimiter or maxsplit, slice bounds or index, `tojson` indent, repeat count) and the string form of bound methods and undefined values. An input `indent` width/first/blank marks only the inserted indentation. A UTF-8 codepoint cut by a trust boundary becomes wholly input. Non-string request values carry `value_t::is_input` through conversions, `length`/`count`, arithmetic, comparisons, tests, `startswith`/`endswith`, `range`, the count-derived loop values (input loop filters included) and the containers built from input (`select`/`reject`, `map`, `sort`, `reverse`, `unique`, `keys`/`values`/`items`, `dict()`/`namespace()`), empty ones included. Not tracked: implicit flows (control flow on input, selecting a whole template value by an input key or index, `loop.index`) and markers the template splits itself (around an empty request string, or two anchored slices). Flattened output is byte-identical to upstream except `tojson(ensure_ascii=true)` with a custom separator holding `"`. `common/chat-tts-norm.cpp` (task-template builtins, never registered on the chat path) is not patched. | `test_jinja_input_provenance.cpp`, `test_chat_format_golden.cpp` case (g) |
| `0002-json-schema-warning-to-log.patch` | `common/json-schema-to-grammar.cpp` | The "JSON schema conversion was incomplete" warning, which can carry a request's regex pattern, goes through `common_log` (silenced by the chat seam) instead of `fprintf(stderr)`. | `test_chat_format_hardening.cpp` |

Stock `v1.0.0` already includes `GGML_TYPE_Q2_0`
(group 64), `GGML_TYPE_Q1_0`, `GGML_TYPE_NVFP4`, `GGML_TYPE_F8_E4M3`, the
`prism.hadamard.*` loader, and CPU/CUDA/Vulkan FWHT kernels; `PQ2_0` (group 128)
checkpoints convert losslessly to stock `Q2_0` via `sonder-infer reblock-pq2`.

Existing build trees: a pristine `_deps/llamacpp-src` (no `.sonder-patches-applied` stamp) gets
the series applied at the next configure (`src/backends/llamacpp/CMakeLists.txt` runs
`ApplyGgmlPatches.cmake` on it before FetchContent). A tree whose stamp records a different series
fails that configure: delete its `_deps/llamacpp-src` and `_deps/llamacpp-subbuild` so FetchContent
re-extracts the pristine archive and applies the current series.
