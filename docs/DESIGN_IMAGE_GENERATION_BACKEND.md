# Design: Native Image Generation Backend (`stable-diffusion.cpp` / GGML)

- **Status:** Proposed (Design Document Only — no code changes)
- **Date:** 2026-11-30
- **Baseline commits verified against:**
  - `Sonder-Inference` (`origin/main`): `fed787c62d4ec97edf36c9d364f8b6a03054f7e9`
  - `Sonder-runtime` (`origin/main`, read-only audit): inspected via `git show origin/main:...`
- **Extends:** [ARCHITECTURE.md](ARCHITECTURE.md), [BACKENDS.md](BACKENDS.md), [SERVER.md](SERVER.md), [PLACEMENT.md](PLACEMENT.md), [TELEMETRY.md](TELEMETRY.md), [GPU_SUPPORT.md](GPU_SUPPORT.md), [LICENSE_REVIEW.md](LICENSE_REVIEW.md), [ROADMAP_SI_ONLY.md](ROADMAP_SI_ONLY.md), [design/ARCH-01-multiprocess.md](design/ARCH-01-multiprocess.md), [integration/federation-worker-contract.md](integration/federation-worker-contract.md)

---

## 1. Executive Summary & Architectural Goals

Sonder Inference (SI) is consolidating onto a single local inference engine (`docs/ROADMAP_SI_ONLY.md`) that owns scheduling, memory residency, and Observatory telemetry end-to-end. Today, `Sonder-runtime` has retired local Ollama image-model discovery (`_probe_ollama_tags()` returns `[]` and `_call_ollama_image()` raises `RuntimeError` in `sonder_runtime/adapters/image_generation.py`) and relies on either an external OpenAI-compatible image server (`SONDER_IMAGE_API_URL`, port `11440`) or a local procedural raster fallback (`sonder-assetgen`).

Running an unmanaged external diffusion server alongside SI creates the exact failure mode SI was built to eliminate: **split VRAM ownership** on a 16 GiB discrete GPU (workstation RTX 5070 Ti + 31 GiB system RAM) where a resident 27B LLM and a diffusion model collide into OOM or silent shared-RAM spillover.

This document specifies an implementation-ready design for native diffusion image generation in SI:

1. **`stable-diffusion.cpp` / GGML backend integration** (`src/backends/sdcpp/`) following SI's SHA-pinned manifest + patch-series discipline, with **ARCH-01 isolated worker process execution** as the default strategy to eliminate `ggml` ABI/symbol collisions with `llama.cpp` `v1.0.0`, contain `GGML_ABORT` faults, and guarantee 100% deterministic VRAM release on eviction.
2. **OpenAI-compatible `POST /v1/images/generations`** with Sonder extensions, bounded parsing, strict size/pixel/step/output caps, disconnect-aware cancellation, and federation-safe error semantics.
3. **Unified VRAM residency and anti-thrash coordination** between 27B LLMs and diffusion bundles inside `ModelResidency` (`src/server/src/residency.hpp` / `residency.cpp`), paired with a pure diffusion placement planner (`plan_diffusion_placement()`).
4. **Non-blocking Observatory telemetry** (`sonder.observatory.event/1`) with strict prompt/pixel redaction, plus `sonder_inference_image_*` / `sonder_inference_model_*` metric families added to the always-on Prometheus text-format `GET /metrics` endpoint that a separate branch is introducing (this design adds no endpoint of its own).
5. **First-class `"image"` tier in `Sonder-runtime`** (`runtime_policy.json`, `SonderInferenceGateway` capability discovery, `/image` and chat media routing, structured turn-fact honesty receipts, and unified hosted-account gating).

---

## 2. `stable-diffusion.cpp` / GGML Backend Integration

### 2.1 Pinning, Vendoring, and License Gate

Per `AGENTS.md` and `docs/LICENSE_REVIEW.md`, **no upstream code may be vendored, fetched, or linked until its exact repository, commit/tag, license, and subdependencies are verified and approved in `docs/LICENSE_REVIEW.md` and `NOTICE`**.

The `sdcpp` backend mirrors `src/backends/llamacpp/CMakeLists.txt`, `cmake/llamacpp-pin.json`, `cmake/ApplyGgmlPatches.cmake`, and `scripts/llamacpp_pin.py` exactly:

| Mechanism | Existing `llamacpp` pattern | Proposed `sdcpp` equivalent |
| --- | --- | --- |
| Root CMake option (`CMakeLists.txt`) | `option(SONDER_WITH_LLAMA_CPP ... OFF)` | `option(SONDER_WITH_STABLE_DIFFUSION_CPP "Build the stable-diffusion.cpp image generation backend" OFF)` |
| Auto-included module (`CMakeLists.txt:SONDER_MODULE_DIRS`) | `src/backends/llamacpp` | `src/backends/sdcpp` |
| Compile definition on `sonder_inference` | `SONDER_HAS_LLAMACPP_BACKEND=1` | `SONDER_HAS_SDCPP_BACKEND=1` |
| Single-track SHA-pinned manifest | `cmake/llamacpp-pin.json` (`schema: 1`, `default_track: "mainline"`) | `cmake/sdcpp-pin.json` (`schema: 1`, `default_track: "mainline"`) |
| Offline tarball mirror override | `-DSONDER_LLAMACPP_URL=/path/to/archive.tar.gz` (hash-verified) | `-DSONDER_SDCPP_URL=/path/to/archive.tar.gz` (hash-verified) |
| Refused unverified local checkouts | `SONDER_LLAMACPP_SOURCE_DIR`, `FETCHCONTENT_SOURCE_DIR_LLAMACPP` | `SONDER_SDCPP_SOURCE_DIR`, `FETCHCONTENT_SOURCE_DIR_SDCPP` (fail-closed) |
| SI-authored patch series | `third_party/ggml-patches/` + `cmake/ApplyGgmlPatches.cmake` | `third_party/sdcpp-patches/` + `cmake/ApplySdcppPatches.cmake` |
| CI consistency verifier | `python -I scripts/llamacpp_pin.py check` (`.github/workflows/ci.yml`) | `python -I scripts/sdcpp_pin.py check` (or shared `scripts/pin_verify.py` helper invoked by both) |
| Build presets (`CMakePresets.json`) | `windows-cuda-blackwell`, `windows-cuda-blackwell-120f`, `windows-cuda-rtx`, `windows-rocm-xt`, `windows-vulkan-xt`, `linux-llamacpp` | Opt-in `-DSONDER_WITH_STABLE_DIFFUSION_CPP=ON` flag (or sibling `*-with-sdcpp` presets; default CI presets keep it `OFF` so default builds never fetch upstream archives) |

**Upstream license & subdependency review items (required before Phase 2 coding):**
- `leejet/stable-diffusion.cpp`: MIT license (verify exact commit `LICENSE`).
- Bundled/vendored subdependencies inside `stable-diffusion.cpp`: `ggml` (MIT), `stb_image.h` / `stb_image_write.h` / `stb_image_resize2.h` (MIT / Public Domain), `zip` (Unlicense), `nlohmann/json` (MIT, if compiled). Image/video codec subdependencies are conditional: `libwebp` (BSD-3-Clause) if `SD_WEBP` is enabled and `libwebm` (BSD-3-Clause) if `SD_WEBM` is enabled; each is added to `docs/LICENSE_REVIEW.md` and `NOTICE` only if its option is on in the pinned build. **Build options must be verified, not assumed:** the exact `option()` names at the pinned commit are a Phase 0 check (names such as `SD_BUILD_SERVER` / `SD_BUILD_TESTS` are not real options at stable-diffusion.cpp master). The options reported by review are `SD_BUILD_EXAMPLES` (set `OFF` to drop the upstream CLI/example targets), `SD_WEBP`, `SD_WEBM`, `SD_USE_SYSTEM_GGML`, and the `SD_GGML_SOURCE_DIR` cache path; `GGML_RPC=OFF` is a ggml option and is likewise verified at the pin. `SD_USE_SYSTEM_GGML` / `SD_GGML_SOURCE_DIR` are the hooks for the shared-`ggml` Option B in §2.2. sd.cpp master also has `SD_USE_UPSTREAM_GGML` (default `OFF`), so sd.cpp builds against its own patched `ggml` by default; this strengthens Option A and makes Option B (§2.2, OD-6), sharing SI's `ggml`, harder.
- If `stable-diffusion.cpp` fetches `ggml` via a git submodule rather than in-tree source, the GitHub tag/commit tarball omits empty submodule directories; therefore `cmake/sdcpp-pin.json` must either pin a release source archive that includes `ggml` OR explicitly pin the companion `ggml` commit/URL/SHA-256 in a second manifest entry verified by `scripts/sdcpp_pin.py` (when building the isolated worker binary).

### 2.2 `ggml` Symbol, ABI, and Accelerator Context Coexistence

Today `src/backends/llamacpp/CMakeLists.txt` statically links `llama`, `ggml`, `ggml-base`, `ggml-cpu`, and accelerator archives (`ggml-cuda` / `ggml-hip` / `ggml-vulkan`) from `llama.cpp v1.0.0` (`b1b770d`), forces `GGML_BACKEND_DL=OFF` (`CMakeLists.txt:255`), forces `GGML_RPC=OFF` (`CMakeLists.txt:54`), and injects a CUDA pre-include hook (`sonder_ggml_cuda_stream_priority.cuh` + `sonder_cuda_prio_state` at `CMakeLists.txt:322-334`).

`stable-diffusion.cpp` moves on its own release cadence and frequently pins a **different `ggml` commit** than `llama.cpp v1.0.0`. Linking both libraries directly into `sonder-infer` creates four concrete hazards:
1. **Static link ODR collisions:** Duplicate `ggml_*`, `ggml_backend_*`, `ggml_cuda_*`, and `ggml_vk_*` symbols fail linking (`LNK2005` on MSVC; duplicate symbol errors on lld/ld).
2. **Op/ABI skew if sharing one `ggml`:** Diffusion relies on ops (`ggml_conv_2d`, `ggml_conv_2d_direct`, `ggml_conv_transpose_2d_p0`, `ggml_group_norm`, `ggml_im2col`, `ggml_timestep_embedding`, SDPA/FlashAttention layouts) whose signatures and kernel coverage change independently of `llama.cpp`.
3. **Fault blast radius:** `stable-diffusion.cpp` calls `GGML_ASSERT` / `GGML_ABORT` on malformed weights, unsupported tensor layouts, or CUDA OOM. In-process execution would crash the entire `sonder-infer serve` process and abort every active LLM chat session.
4. **CUDA/Vulkan allocator retention across eviction:** Even after `free_sd_ctx()`, CUDA/Vulkan driver caching allocators and primary context overhead (~300–600 MiB) can remain fragmented inside a shared process, preventing a 27B LLM from cleanly reclaiming the full 14.5 GiB usable VRAM on a 16 GiB RTX 5070 Ti.

#### Strategy Comparison

| Dimension | Option A: Isolated Worker Binary (`sonder-infer-sd-worker`) over ARCH-01 IPC **(Recommended)** | Option B: Shared In-Process `ggml` (`llamacpp`'s `ggml` target) | Option C: Dynamic Plugin (`sonder_backend_sdcpp.dll/.so` with hidden `ggml`) |
| --- | --- | --- | --- |
| `ggml` symbol / ABI collision | **Impossible** (separate executable links its own pinned `ggml`) | Fragile: every `llama.cpp` or `sd.cpp` bump must maintain op/ABI lockstep | Avoided via symbol visibility, but brittle on Windows MSVC exports |
| `GGML_ABORT` / GPU fault isolation | **Full process isolation** (matches `docs/design/ARCH-01-multiprocess.md`) | None — kills `sonder-infer serve` + all LLM sessions | None — kills host process |
| VRAM release on eviction | **100% deterministic** (process exit returns all driver contexts & heaps to OS) | Partial (shared CUDA/Vulkan allocator fragmentation persists) | Worst (two independent CUDA/Vulkan runtimes in one process = +300–600 MiB overhead) |
| CUDA/Vulkan context collision | **None** while serialized via `ModelResidency` | Requires process-wide mutex or coordinated stream management with `sonder_cuda_prio_state` | Dual driver contexts in same process |
| IPC overhead per image | Negligible (~2–15 ms for 1–8 MiB PNG over local named pipe / AF_UNIX vs 3,000–30,000 ms diffusion) | 0 ms | 0 ms |
| Deployment footprint | One sibling executable `sonder-infer-sd-worker` beside `sonder-infer` (resolved via OS executable path, same rule as ARCH-01) | Single binary | Single binary + runtime plugin `.dll`/`.so` |

**Architectural Decision (Recommended Default): Option A — Isolated Worker Binary (`sonder-infer-sd-worker`) over Extended ARCH-01 IPC.**

- `sonder-infer` itself links **only** `llama.cpp`'s `ggml` (when `SONDER_WITH_LLAMA_CPP=ON`).
- When `SONDER_WITH_STABLE_DIFFUSION_CPP=ON`, `src/backends/sdcpp/CMakeLists.txt` builds:
  1. `sonder-infer-sd-worker` (standalone executable linking `stable-diffusion.cpp` and its own pinned `ggml` + the stable-diffusion.cpp GPU switches (`SD_CUDA` / `SD_VULKAN` / `SD_HIPBLAS` at sd.cpp master, not `GGML_CUDA` / `GGML_VULKAN` / `GGML_HIP`; these names must be re-checked at the pinned commit), with `GGML_RPC=OFF` and `GGML_BACKEND_DL=OFF`).
  2. `sonder_backend_sdcpp` (compiled into `sonder_inference` with **zero** `ggml` or `sd.cpp` headers/symbols): implements `sonder::inference::Backend` (`name() == "sdcpp"`) by supervising `sonder-infer-sd-worker` over the exact ARCH-01 security boundary (`src/worker/ipc.hpp`, `src/worker/process.hpp`):
     - Windows: cryptographically random local named pipe with protected current-user-only DACL, `PIPE_REJECT_REMOTE_CLIENTS`, child suspended + kill-on-close Job Object, handle inheritance disabled, strict allowlisted environment (`SystemRoot`, `NoDefaultCurrentDirectoryInExePath=1`, plus explicit validated GPU device selector when configured).
     - Linux: private `0700` dir under `/tmp`, `0600` `AF_UNIX` socket with peer UID check, `close_range`, `PR_SET_PDEATHSIG(SIGKILL)`, strict allowlisted environment (`LANG=C.UTF-8`).
     - **Binary image payload transport:** ARCH-01 v1 caps JSON control frames at `1 MiB` (`docs/design/ARCH-01-multiprocess.md:93`). Rather than base64-encoding a 16 MiB PNG through the 1 MiB JSON pipe, introduce **ARCH-01 protocol v2 (or sidecar binary frame)** for `image_generate` responses: either chunked raw binary frames (`type: "image_chunk"`, `offset`, `total_bytes`, max 512 KiB per frame, aggregate capped at `kMaxSingleImageBytes = 16 MiB`) OR an anonymous OS shared-memory handle / memfd passed strictly out-of-band. **Chunked binary frames on the existing authenticated pipe** are preferred for Phase 2 because they require zero handle inheritance on Windows, zero temp files on disk, and enforce exact byte budgets on the parent reader before allocating!
- Because the C++ `Backend` / `BackendModel` contract is completely backend-neutral, an in-process shared-`ggml` build (Option B) remains possible later as an opt-in build mode (`SONDER_SDCPP_IN_PROCESS=ON`) without changing any server, residency, or HTTP code.

### 2.3 Backend Interface, Capabilities, and Multi-Backend `Server` Refactor

#### Capability Flag
Extend `enum class Capability : std::uint32_t` in `include/sonder/inference/backend.hpp:30-55` (currently bits `0..23`):

```cpp
// include/sonder/inference/backend.hpp
image_generation = 1u << 24,  // supports text-to-image diffusion synthesis (generate_image)
```

Update:
- `BackendCapabilities::names()` in `src/backends/backend.cpp` -> emits `"image_generation"`.
- `health_features_impl()` and `server_capabilities()` in `src/server/src/health_features.cpp` -> emits `"image_generation"` in `sonder.features` and `"image_generation": true` in `capabilities` whenever any registered backend advertises `Capability::image_generation`.

#### `BackendModel` Extension vs. Sibling Interface
`BackendModel` (`include/sonder/inference/backend.hpp:676-766`) already hosts optional, capability-gated methods (`embed()`, `rerank()`, `score()`, `open_token_stream()`, `capture_recurrent_state()`, `capture_execution_state()`) that default to `Status(ErrorCode::unsupported, ...)`. Meanwhile, `Model` (`include/sonder/inference/model.hpp`), `Engine` (`include/sonder/inference/engine.hpp`), `Session` (`include/sonder/inference/session.hpp`), and `ModelResidency` (`src/server/src/residency.hpp`) all manage a uniform `std::shared_ptr<Model>` handle.

**Decision:** Extend `BackendModel` with an optional virtual `generate_image()` method rather than creating a parallel `MediaBackendModel` / `MediaResidency` stack. On an image-only `BackendModel` (`sdcpp`), `generate()` returns `Status(ErrorCode::unsupported, "model supports image generation only")`, while `generate_image()` executes the diffusion pipeline. This gives image models automatic participation in `Engine::load_model`/`unload_model`, `ModelResidency` pinning/eviction/byte-budgets, `/v1/models`, and `/v1/sonder/health` with zero duplicated lifecycle state machines.

```cpp
// Proposed additive types in include/sonder/inference/backend.hpp (C++20; C ABI untouched / ABI v1 preserved)

inline constexpr std::size_t kMaxImagePromptBytes = 8192u;
inline constexpr std::size_t kMaxImageNegativePromptBytes = 4096u;
inline constexpr std::uint32_t kMinImageDimension = 256u;
inline constexpr std::uint32_t kMaxImageDimensionHardCap = 2048u;
inline constexpr std::uint32_t kMaxImageBatchHardCap = 8u;
inline constexpr std::uint32_t kMaxImageStepsHardCap = 100u;
inline constexpr std::size_t kMaxImageLoras = 4u;
inline constexpr std::size_t kMaxSingleImageOutputBytes = 16u * 1024u * 1024u;

enum class ImageOutputFormat : std::uint8_t { png = 0, jpeg = 1, webp = 2 };

struct ImageLoraSpec {
    std::string name;      // allowlisted alias or relative filename resolved under lora_roots via safe_file
    float scale = 1.0f;    // finite, bounded e.g. [-2.0, 2.0]
};

struct ImageGenerateRequest {
    std::string request_id;
    std::string prompt;
    std::string negative_prompt;
    std::uint32_t width = 1024;
    std::uint32_t height = 1024;
    std::uint32_t count = 1;                       // OpenAI `n`
    std::optional<std::uint32_t> steps;            // unset => model profile default
    std::optional<float> cfg_scale;                // unset => model profile default
    std::optional<float> guidance;                 // Flux distilled guidance (e.g. 3.5)
    std::optional<std::int64_t> seed;              // unset or < 0 => backend CSPRNG
    std::string sampler;                           // empty => model profile default
    std::string scheduler;                         // empty => model profile default
    ImageOutputFormat output_format = ImageOutputFormat::png;
    std::uint32_t output_compression = 90;         // 1..100 (jpeg/webp only)
    std::vector<ImageLoraSpec> loras;
    std::optional<RequestPriority> priority_class;
    bool local_only = false;
    bool enable_stage_profiling = false;
};

struct ImageProgressEvent {
    std::uint32_t image_index = 0;
    std::uint32_t step = 0;
    std::uint32_t total_steps = 0;
    double step_ms = 0.0;
    std::string stage;  // "text_encode", "denoise", "vae_decode", "image_encode"
};

// Return false to stop early (maps to StopReason::callback / ErrorCode::cancelled).
using ImageProgressCallback = std::function<bool(const ImageProgressEvent&)>;

struct ImageArtifact {
    std::uint32_t index = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::int64_t seed_used = 0;
    std::string mime_type;                 // "image/png", "image/jpeg", "image/webp"
    std::vector<std::uint8_t> bytes;       // encoded image bytes (bounded <= kMaxSingleImageOutputBytes)
};

struct ImageStageTimings {
    std::optional<double> load_ms;
    std::optional<double> text_encode_ms;
    std::optional<double> denoise_ms;
    std::optional<double> vae_decode_ms;
    std::optional<double> image_encode_ms;
    std::optional<double> total_ms;
};

struct ImageGenerateResult {
    std::vector<ImageArtifact> images;
    std::uint32_t steps_executed = 0;
    float cfg_scale_used = 0.0f;
    std::string sampler_used;
    std::string scheduler_used;
    ImageStageTimings timings;
    std::optional<std::uint64_t> peak_vram_bytes;  // measured only; nullopt when unknown
    std::string model;
};
```

And on `BackendModel`:

```cpp
virtual Result<ImageGenerateResult> generate_image(
    const ImageGenerateRequest& request,
    const CancellationToken& cancel,
    const ImageProgressCallback& on_progress = {}) {
    (void)request; (void)cancel; (void)on_progress;
    return Status(ErrorCode::unsupported, "backend does not expose image generation");
}
```

#### Critical Prerequisite: Multi-Backend Registration in `Server::Impl`
Auditing `src/server/src/server.cpp` revealed a key structural constraint:
- `Engine` (`include/sonder/inference/engine.hpp:219`) already maintains `std::map<std::string, std::shared_ptr<Backend>> backends_`, and `ModelResidency::Entry` (`src/server/src/residency.hpp:244`) already stores a per-model `std::string backend`.
- However, `Server::Impl` (`src/server/src/server.cpp:99`) currently holds only a **single** `std::shared_ptr<Backend> backend`, and `ServerOptions` (`src/server/include/sonder/inference/server.hpp:106`) holds only a single `BackendSetup backend`.

To allow one `sonder-infer serve` instance to serve both a 27B LLM on `llamacpp` AND a diffusion model on `sdcpp` under **one shared `ModelResidency`** (essential for atomic VRAM mutual exclusion on a single 16 GiB GPU):
- Extend `ServerOptions` with `std::vector<BackendSetup> extra_backends;` (or generalize `backends` while keeping `ServerOptions::backend` as the primary default for backwards compatibility) and add `std::string backend;` to `ModelProfileBinding` (`src/server/include/sonder/inference/server.hpp:81-94`).
- Refactor `Server::Impl::backend` -> `std::map<std::string, std::shared_ptr<Backend>> backends` (keeping a primary `default_backend` pointer for legacy single-backend behavior), updating `load_served_model(id)` (`server.cpp:176`) to look up the model's registered `backend` name from `ModelResidency` / `ModelProfileBinding`, and updating `build_health_body()` (`server_endpoints.cpp:521-542`) to emit **all** registered backends in `backends[]` (which is already a JSON array!).
- Also update `observe_model_footprint()` (`server.cpp:200-240`) to query the specific model's backend `runtime_status()` rather than assuming a single backend.

### 2.4 Supported Model Families & Component Bundles

Unlike single-file LLM GGUFs, modern diffusion architectures require **multi-component model bundles** (diffusion backbone + 1–3 text encoders + VAE + optional LoRAs). All component paths must be opened through SI's handle-anchored no-follow helpers (`src/common/safe_file.hpp`) scoped to configured `model_dirs` / `lora_roots`, matching the symlink-escape refusal in `resolve_model_in_dirs()` (`src/server/src/server_endpoints.cpp:178-215`).

| Model Family | Backbone Format | Required Components | Typical Default Params | Key `stable-diffusion.cpp` Runtime Flags |
| --- | --- | --- | --- | --- |
| **SDXL** (1.0 / Lightning / Turbo) | Single `.safetensors` or `.gguf` (`Q8_0`/`Q4_K_M`/`F16`) | UNet + CLIP-L + OpenCLIP-G + FP16-fixed VAE (bundled or separate `vae`) | `1024x1024`, `steps=25` (4–8 for Lightning/Turbo), `cfg_scale=7.0`, `euler_a` / `dpm++2m` + `karras` | `vae_tiling`, `clip_on_cpu` (optional), `diffusion_flash_attn` |
| **Flux.1** (`schnell`, `dev`) & **Flux.2** (`flux2-klein`) | Split DiT `.gguf` (`Q4_K_S`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`) | `diffusion_model` + `clip_l` + `t5xxl` (GGUF `Q4_K_M`/`Q5_K_M`/`Q8_0`) + `vae` (`ae.safetensors`) | `1024x1024`, `steps=4` (`schnell`) / `20` (`dev`), `cfg_scale=1.0`, `guidance=3.5`, `euler` + `discrete` | `clip_on_cpu=true` (recommended on 16 GiB), `vae_tiling=true`, `diffusion_flash_attn=true`, `offload_params_to_cpu` (for Q8_0 on 16 GiB) |
| **SD 3.5** (`medium`, `large`, `large-turbo`) | Split MMDiT `.gguf` or `.safetensors` | `diffusion_model` + `clip_l` + `clip_g` + `t5xxl` + SD3 `vae` | `1024x1024`, `steps=28` (4 for turbo), `cfg_scale=4.5`, `euler` + `discrete` | `clip_on_cpu=true`, `vae_tiling=true`, `diffusion_flash_attn=true` |
| **Z-Image / `z-image-turbo`** *(contingent on pinned `sd.cpp` support)* | Split DiT `.gguf` | `diffusion_model` + text encoder + `vae` (exact slots verified against pinned `stable-diffusion.cpp` commit) | `1024x1024`, `steps=4–8`, `cfg_scale=1.0` | Verified during Phase 0 pin evaluation (note: `z-image-turbo` is currently #1 in `sonder_runtime/application/image_generation.py:_PREFERENCE_TOKENS`) |

**Typed `LaunchProfile` extension (`src/server/include/sonder/inference/launch_profile.hpp`):**
Add `kLaunchProfileBackendSdCpp = "sdcpp"` and a typed `std::optional<ImageProfileSettings> image;` block on `LaunchProfile`:
- `family`: `"sdxl" | "flux" | "sd35" | "z-image" | "auto"`
- `diffusion_model`: path (when split from monolithic `model`)
- `vae`, `clip_l`, `clip_g`, `t5xxl`, `taesd`: optional component paths (all validated inside `model_dirs`)
- `lora_roots`: optional allowlist of LoRA directories
- `weight_type`: optional quantization hint (`"f16"`, `"q8_0"`, `"q4_k"`, etc.)
- `clip_on_cpu`, `vae_on_cpu`, `vae_tiling`, `offload_params_to_cpu`, `diffusion_flash_attn`: typed booleans
- `default_width`, `default_height`, `max_width`, `max_height`, `default_steps`, `max_steps`, `default_cfg_scale`, `default_guidance`, `default_sampler`, `default_scheduler`
- `idle_ttl_ms`: optional per-model residency idle TTL override (see Section 4.2)

---

## 3. HTTP Endpoint: `POST /v1/images/generations`

### 3.1 Routing, Security Middleware, and Admission

Extend `Route` in `src/server/src/server_policy.hpp:47-67` with `Route::images_generations` and register it in `lookup_route()` (`src/server/src/server_policy.cpp:30-50`):

```cpp
if (path == "/v1/images/generations") return {Route::images_generations, "POST"};
```

Every request passes through the exact uniform pre-dispatch guard chain in `run_request_guards()` (`src/server/src/server_policy.cpp:386-512`):
1. **Loopback DNS-rebinding defense:** `Host` header must name `127.x.y.z`, `localhost`, or `[::1]` on loopback binds (`403 forbidden_host`).
2. **CORS policy:** `POST /v1/images/generations` is **not** read-only, so browser origins require an explicit `--cors-origin` entry or a configured `--token-file` (`403 forbidden_origin`).
3. **Authentication:** Constant-time SHA-256 Bearer token verification (`401 unauthorized`, `WWW-Authenticate: Bearer`) whenever `--token-file` is set (mandatory for non-loopback binds).
4. **Method & Framing:** `GET` returns `405 method_not_allowed` (`Allow: POST, OPTIONS`); chunked bodies or missing `Content-Length` return `411 length_required`.
5. **Route-specific body cap:** Add `inline constexpr std::size_t kImageGenMaxBodyBytes = 64u * 1024u;` in `server_policy.hpp` (mirroring `kPlanMaxBodyBytes = 64 KiB` at `server_policy.hpp:70`). Any body exceeding `std::min(opts.max_body_bytes, kImageGenMaxBodyBytes)` is rejected with `413 payload_too_large` before reading the payload.
6. **JSON `ParseGate`:** Bounded concurrent parse admission (`server_policy.hpp:168-238`, 2 s timeout -> `503 overloaded`, `Retry-After: 1`) with strict `json::ParseLimits{32, 4096}`.
7. **Correlation & Policy Headers (`parse_correlation()` in `openai.hpp`):** Accepts `X-Sonder-Run-Id`, `X-Sonder-Parent-Request-Id`, `X-Sonder-Agent-Id`, `X-Sonder-Task-Id`, `X-Sonder-Workload`, `X-Sonder-Priority`, `X-Sonder-Deadline-Ms`, `X-Sonder-No-Capture`, and `X-Sonder-Local-Only`.
8. **Concurrency & Priority Admission (`PriorityAdmission`, `src/server/src/priority_admission.hpp`):**
   - Diffusion workloads have no cross-request continuous batching; `SdCppBackend::max_concurrent_requests()` returns `1` per worker GPU.
   - Requests acquire a `PriorityAdmission::Ticket` (`interactive > subagent > background`) with a configurable queue cap (`max_queue_per_class`, recommended default `4` for image backends so callers fail fast with `429 overloaded` + `Retry-After` instead of piling up 10-minute queues).
   - `PriorityAdmission` + `State::ready` checks happen **before** model load/execution so `429 overloaded`, `503 not_ready`, and `504 deadline_exceeded` strictly obey the **"nothing executed" contract** in `docs/integration/federation-worker-contract.md`.

### 3.2 Request Schema & Validation Rules

| Field | Type | Required | Validation & Bounds | Default |
| --- | --- | --- | --- | --- |
| `prompt` | `string` | Yes | Valid UTF-8, non-empty after trim, no NUL bytes, `<= 8192` bytes | — |
| `model` | `string` | No | Served model ID (or `"default"`). Must resolve to a model whose backend declares `Capability::image_generation` (else `400 unsupported_model_capability`). Unknown model -> `404 model_not_found`. | Default image model if unambiguous; else `"default"` |
| `n` | `integer` | No | `[1, min(server_max_n, 8)]` (server default `server_max_n = 4`) | `1` |
| `size` | `string` | No | Exact `"<W>x<H>"` digits only. `W, H` in `[256, profile.max_width/height]` (hard cap `2048`), both multiples of `64`, AND total pixel budget `W * H * n <= max_total_pixels` (default `4,194,304` px = four `1024x1024` or one `2048x2048`). | Profile default (e.g. `"1024x1024"`) |
| `response_format` | `string` | No | `"b64_json"` (always supported) or `"url"` (rejected `400 unsupported_parameter` by default unless `--image-allow-url` is explicitly configured; see §3.3). | `"b64_json"` |
| `output_format` *(OpenAI/Sonder)* | `string` | No | `"png"`, `"jpeg"`, or `"webp"` | `"png"` |
| `output_compression` *(OpenAI/Sonder)* | `integer` | No | `[1, 100]`; ignored for `png`, rejected if non-integer or out of range | `90` |
| `negative_prompt` *(Sonder)* | `string` | No | Valid UTF-8, no NUL bytes, `<= 4096` bytes | `""` |
| `steps` *(Sonder)* | `integer` | No | `[1, min(profile.max_steps, 100)]` | Profile default |
| `cfg_scale` *(Sonder)* | `number` | No | Finite float in `[0.0, 30.0]` | Profile default |
| `guidance` *(Sonder)* | `number` | No | Finite float in `[0.0, 30.0]` (Flux distilled guidance) | Profile default |
| `seed` *(Sonder)* | `integer` | No | `[-1, INT64_MAX]` (`-1` or omitted = backend CSPRNG) | `-1` (random) |
| `sampler` *(Sonder)* | `string` | No | Allowlisted enum (`euler`, `euler_a`, `heun`, `dpm2`, `dpm++2s_a`, `dpm++2m`, `dpm++2mv2`, `ipndm`, `lcm`, `ddim_trailing`, `tcd`) | Profile default |
| `scheduler` *(Sonder)* | `string` | No | Allowlisted enum (`discrete`, `karras`, `exponential`, `ays`, `gits`) | Profile default |
| `loras` *(Sonder)* | `array` | No | `<= 4` items of `{"name": str, "scale": num in [-2.0, 2.0]}`. Each `name` must be a safe basename (no `/`, `\`, `..`, `:`) resolving inside `lora_roots` via `safe_file` no-follow open; otherwise `400 invalid_request`. | `[]` |
| `quality`, `style` *(OpenAI compat)* | `string` | No | Optional compatibility handling: `"standard"` / `"hd"` and `"vivid"` / `"natural"` either rejected with `400 unsupported_parameter` OR mapped explicitly if enabled (Open Decision OD-3). | Unset |
| `user` *(OpenAI compat)* | `string` | No | Accepted and ignored (matches `parse_chat_request` in `src/server/src/openai.hpp:145`). | Ignored |

Unknown top-level keys follow `openai.hpp` convention (ignored unless they collide with explicitly rejected unsupported OpenAI parameters like `mask` or `image` on `/generations`, which return `400 unsupported_parameter`).

### 3.3 `response_format`: `b64_json` vs `url` and Output Size Caps

- **`b64_json` (Default & Recommended):** Returns inline base64-encoded image bytes inside `data[i].b64_json`. This matches `Sonder-runtime`'s existing client (`_call_openai_image_api()` in `sonder_runtime/adapters/image_generation.py:372-377`), which always sends `"response_format": "b64_json"`, enforces `_MAX_HTTP_IMAGE_RESPONSE_BYTES = 24 MiB`, persists the file under `<state_home>/generated-images/` with a 1 GiB rolling quota (`_enforce_generated_images_quota()`), and downscales/re-encodes if needed to stay under `MAX_INLINE_IMAGE_BYTES = 1_500_000` (Flutter's 2 MiB `markdownDataImageMaxBytes`).
- **Response byte caps in SI:**
  - Single encoded image cap: `kMaxSingleImageOutputBytes = 16 MiB` (after PNG/JPEG/WebP encoding; if exceeded, fail closed with `500 output_too_large` rather than allocating unbounded JSON strings).
  - Aggregate HTTP response cap: `kMaxImageResponseBodyBytes = 24 MiB` (matching `Sonder-runtime`'s `_MAX_HTTP_IMAGE_RESPONSE_BYTES`).
- **`url` (Disabled by Default):** SI is designed as a stateless inference worker (`ADR-021`). Serving `url` requires an authenticated artifact store (`GET /v1/images/artifacts/<opaque-id>`), TTL expiration, disk/RAM byte quota, and token-scoped authorization so hosted users cannot read each other's generated images. Because `Sonder-runtime` already owns persistent image storage and rolling quota management, SI returns `400 unsupported_parameter` (`param: "response_format"`) for `"url"` by default. An opt-in RAM-backed TTL artifact store is deferred to Phase 5 only if external third-party OpenAI SDK clients require `url`.

### 3.4 Timeouts & Cancellation

- **Default generation deadline:** `180,000 ms` (`--image-request-timeout-ms`, aligned with `_DEFAULT_GENERATE_TIMEOUT_SECONDS = 180.0` in `sonder_runtime/application/image_generation.py:20`). When `X-Sonder-Deadline-Ms` is present, the effective deadline is `min(image_request_timeout_ms, X-Sonder-Deadline-Ms)`.
- **Client disconnect & drain watcher:** Reuses the watcher-thread pattern from `src/server/src/chat_handler.cpp` / `chat_handler.hpp`: monitors the TCP socket for peer FIN/RST, `hard_stop` (shutdown grace expiry), and deadline expiry, triggering `CancellationToken::cancel()`.
- **Cooperative + hard abort inside `sdcpp` worker:**
  1. Parent sends ARCH-01 `cancel` frame to `sonder-infer-sd-worker`.
  2. Worker sets its local `CancellationToken`; the `stable-diffusion.cpp` step callback checks cancellation at every denoising step and between stages (`text_encode` -> `denoise` -> `vae_decode` -> `image_encode`).
  3. If the worker is inside a non-interruptible kernel (e.g. a multi-second VAE decode or hung GPU kernel) and does not acknowledge cancellation within a short grace period (`5,000 ms`), the parent **terminates the worker process** (reclaiming the GPU immediately) and returns `504 deadline_exceeded` (if deadline expired) or closes cleanly (if client disconnected).

### 3.5 Response Schema & Error Mapping

#### Success (`200 OK`, `Content-Type: application/json`)
```json
{
  "created": 1796045400,
  "data": [
    {
      "b64_json": "iVBORw0KGgoAAA..."
    }
  ],
  "sonder": {
    "api_version": 1,
    "request_id": "req-0193...",
    "backend": "sdcpp",
    "model": "flux1-schnell-q4km",
    "synthetic": false,
    "width": 1024,
    "height": 1024,
    "steps": 4,
    "cfg_scale": 1.0,
    "sampler": "euler",
    "scheduler": "discrete",
    "mime_type": "image/png",
    "images": [
      { "index": 0, "seed": 421983741, "byte_length": 1184320 }
    ],
    "timings": {
      "queue_ms": 0.4,
      "load_ms": 0.0,
      "text_encode_ms": 182.3,
      "denoise_ms": 3410.7,
      "vae_decode_ms": 495.2,
      "image_encode_ms": 64.1,
      "total_ms": 4152.7
    }
  }
}
```
*(Illustrative field shape only; timing figures above are schematic placeholders, not measured benchmarks.)*

#### Error Codes (OpenAI `error_body()` shape + `"sonder": {"api_version": 1}`)

| HTTP | `error.code` | Retry elsewhere? (`federation-worker-contract.md`) | When returned |
| --- | --- | --- | --- |
| `400` | `invalid_request` / `invalid_json` / `unsupported_parameter` / `invalid_correlation_header` / `unsupported_model_capability` | No | Validation failure, unknown sampler/size/format, non-image model targeted, bad `X-Sonder-*` header |
| `401` | `unauthorized` | No | Missing or invalid Bearer token |
| `403` | `forbidden_host` / `forbidden_origin` | No | Loopback Host check or CORS check failed |
| `404` | `model_not_found` | No | Model ID not registered on this SI instance |
| `405` | `method_not_allowed` | No | Non-`POST` method on `/v1/images/generations` |
| `408` | `request_timeout` | No | Request headers or body read timeout |
| `411` | `length_required` | No | Missing `Content-Length` or `Transfer-Encoding: chunked` |
| `413` | `payload_too_large` | No | Body > `kImageGenMaxBodyBytes` (64 KiB) |
| `429` | `overloaded` (`Retry-After: 1`) | **Yes** (nothing executed) | `PriorityAdmission` queue full |
| `500` | `internal_error` / `output_too_large` | No | Unexpected backend failure or encoded output > `kMaxSingleImageOutputBytes` |
| `503` | `not_ready` | **Yes** (nothing executed) | Server `starting` or `draining`, or cancelled while queued |
| `503` | `residency_busy` (`Retry-After: 2`) | **Yes** (nothing executed) | Byte budget held by pinned LLM beyond bounded `eviction_wait_timeout_ms` |
| `503` | `backend_unavailable` | No (may have started) | Worker crashed mid-generation or GPU device fault (`backend.device_unhealthy`) |
| `504` | `deadline_exceeded` | **No** (caller budget spent) | `X-Sonder-Deadline-Ms` or `image_request_timeout_ms` expired |

### 3.6 How `Sonder-runtime` Calls `POST /v1/images/generations`

- **Immediate compatibility with existing code:** `sonder_runtime/adapters/image_generation.py:_call_openai_image_api()` (lines 368–391) ALREADY sends:
  ```json
  {"model": backend.model, "prompt": prompt, "n": 1, "response_format": "b64_json"}
  ```
  with `Authorization: Bearer <key>`, `ProxyHandler({})`, `_NoRedirectHandler()`, 180 s timeout, and reads `payload["data"][0]["b64_json"]` up to `24 MiB`. Pointing `SONDER_IMAGE_API_URL=http://127.0.0.1:11437` works with zero wire-format drift on Day 1!
- **First-class `SonderInferenceGateway` path (Section 6):** Add `generate_image()` to `sonder_runtime/adapters/inference/sonder_inference_gateway.py` mirroring `embed()` (`_embed_here()` at line 4112, `embed()` at line 4163) and `rerank()` (`_rerank_here()` at line 4249, `rerank()` at line 4334):
  - Reuses `_dispatch_capability_operation()`, `HealthSnapshot` (`DEFAULT_HEALTH_TTL_SECONDS = 5.0`), pinned CA `trust_scope(settings.ca_bundle)`, Bearer auth, and `X-Sonder-Run-Id` / `X-Sonder-Parent-Request-Id` / `X-Sonder-Priority` / `X-Sonder-Deadline-Ms` / `X-Sonder-No-Capture`.
  - Requests `"output_format": "jpeg"` or `"webp"` (or `"png"` with post-check) when inline Flutter budget (`MAX_INLINE_IMAGE_BYTES = 1_500_000`) is active, and passes optional Sonder extensions (`negative_prompt`, `size`, `steps`, `seed`, `cfg_scale`).
  - Validates `sonder.api_version == 1` and `sonder.model` via `_check_served_model()`, and retries another federated SI worker **only** on the documented "nothing executed" status/code pairs (`429 overloaded`, `503 not_ready`, `503 residency_busy`, or Caddy `503` + `X-Sonder-Proxy-Upstream: unreachable`).

---

## 4. VRAM Residency, Eviction with 27B Models, and Placement Planner

### 4.1 Hardware & Footprint Budget Analysis

Target hardware inventory:
- **Main Workstation:** AMD Ryzen 9 9900X3D (12C/24T), **31 GiB physical RAM** (~36 GiB Windows commit limit), **NVIDIA GeForce RTX 5070 Ti 16 GiB VRAM** (Blackwell `sm_120a`/`120f`, PCI ID `0x2C05` matched by `is_nvidia_blackwell_gpu()` in `src/server/src/placement_planner.cpp:192-199`), plus integrated Radeon iGPU.
  - Usable discrete VRAM after `kDefaultVramReserveMib = 1536 MiB` (`src/server/include/sonder/inference/launch_profile.hpp:141`): **14,848 MiB (~14.5 GiB)**.
  - Sustainable host-RAM budget for SI alongside Windows 11 + IDE/browser (~12–14 GiB baseline): **~16–18 GiB max resident host RAM**.
- **Node1 (Private Worker Host):** **48 GiB physical RAM** + discrete GPU (over OCuLink, guarded by `docs/runbooks/node1-oculink-gpu-hang.md`), fronted by Caddy HTTPS (`docs/sonder-inference-federation.md`).

**CUDA context overhead:** the `sdcpp` footprint estimate MUST include the worker process's own CUDA context (about 0.3-0.6 GiB) on top of the context `sonder-infer` itself already holds; both come out of the 1536 MiB `kDefaultVramReserveMib` reserve, so the estimator must not assume the whole reserve is free.

Analytical memory footprint estimates (component arithmetic, **not** measured runtime claims; must be reconciled post-load via `ModelResidency::reconcile_footprint()`):

| Workload / Model | Weights VRAM | Encoders / Projector / KV | Peak Workspace (1024x1024 or active ctx) | Total Peak VRAM | Host RAM (when CPU-offloaded) | Co-resident with 27B on 16 GiB? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **27B LLM `Q3_K_M` / `IQ3_XS`** (e.g., `astra-cyber-27b`, 8K–32K `q8_0` KV) | ~11.5–13.0 GiB | ~0.8–1.4 GiB KV (+ ~0.85 GiB `mmproj` if vision) | ~0.5–0.7 GiB | **~13.0–15.3 GiB** | ~0.5–1.5 GiB | Baseline resident |
| **27B LLM `Q4_K_M`** (partial CPU spill on 16 GiB) | ~12.5 GiB GPU + ~3.5 GiB CPU | ~1.0 GiB KV (+ `mmproj`) | ~0.6 GiB | **~14.1–14.5 GiB** | ~4.5 GiB | Baseline resident |
| **Bonsai 27B `Q2_0`** (`docs/GPU_SUPPORT.md:20`, 2.25 bpw) | ~7.6 GiB | ~1.0–1.8 GiB KV | ~0.6 GiB | **~9.2–10.0 GiB** | ~0.5 GiB | **No** (leaves ~4.5 GiB; too small for Flux/SDXL/SD3.5) |
| **SDXL FP16** (all GPU) | ~5.1 GiB (UNet) | ~1.6 GiB (CLIP-L/G) + ~0.33 GiB (VAE) | ~1.8–2.5 GiB | **~8.8–9.5 GiB** | ~0.5 GiB | **No** |
| **SDXL FP16** (`clip_on_cpu` + `vae_tiling`) | ~5.1 GiB | ~0.33 GiB (VAE) | ~1.1 GiB | **~6.5 GiB** | ~2.1 GiB | **No** (even with Bonsai 27B: 10.0 + 6.5 > 14.5 GiB) |
| **Flux.1 `Q4_K_M` GGUF** (all GPU) | ~6.9 GiB (DiT) | ~2.9 GiB (`t5xxl Q4_K_M`) + ~0.25 GiB (`clip_l`) + ~0.33 GiB (`ae`) | ~1.6–2.2 GiB | **~12.0–12.6 GiB** | ~0.8 GiB | **No** |
| **Flux.1 `Q4_K_M` GGUF** (`clip_on_cpu` + `vae_tiling`) | ~6.9 GiB (DiT) | ~0.33 GiB (`ae`) | ~1.2–1.5 GiB | **~8.4–8.8 GiB** | ~3.6 GiB | **No** |
| **Flux.1 `Q8_0` GGUF** (`clip_on_cpu` + `vae_tiling` + `offload_params_to_cpu`) | ~12.7 GiB (staged) | ~0.33 GiB (`ae`) | ~1.3 GiB | **~13.8–14.3 GiB** | ~6.0 GiB (+T5 `Q8_0` ~5 GiB) | **No** |
| **SD 3.5 Medium `Q8_0`** (`clip_on_cpu` + `vae_tiling`) | ~2.7 GiB (MMDiT) | ~0.33 GiB (VAE) | ~1.3 GiB | **~4.3–4.8 GiB** | ~4.8 GiB (T5+CLIP-L/G) | Borderline **only** with Bonsai 27B `Q2_0` (9.5 + 4.8 = 14.3 GiB — unsafe without strict headroom); **No** with Q3/Q4 27B |
| **SD 3.5 Large `Q4_K_M`** (`clip_on_cpu` + `vae_tiling`) | ~4.8 GiB (MMDiT) | ~0.33 GiB (VAE) | ~1.5 GiB | **~6.6–7.0 GiB** | ~4.8 GiB | **No** |

**Key takeaway:** On the 16 GiB RTX 5070 Ti workstation, **27B LLMs and diffusion models are strictly mutually exclusive in VRAM**. Even with `clip_on_cpu`, host RAM on the 31 GiB workstation also prohibits holding a CPU-spilled 27B model + T5-XXL + SDXL/Flux weights simultaneously. By contrast, **Node1 (48 GiB RAM)** can either host the dedicated `sdcpp` SI worker (leaving the workstation's RTX 5070 Ti 100% dedicated to the 27B LLM with zero evictions) OR run high-quantization Flux/SD3.5 with ample host RAM for T5-XXL.

### 4.2 `ModelResidency` Coordination, Gaps Found, and Required Extensions

Auditing `src/server/src/residency.hpp` and `src/server/src/residency.cpp` shows that `ModelResidency` already implements the core primitives needed:
- Lazy registration (`add()`) and deduplicated on-demand loading (`acquire()` lines 234–433).
- Reference-counted `ModelResidency::Pin` (`residency.hpp:188-213`): pinned models are never evicted while in flight.
- Pre-load byte reservation (`FootprintEstimator` -> `reserved_footprint`), pre-load admission check against `max_resident_vram_bytes` / `max_resident_ram_bytes` (`residency.cpp:294-334`), unlocked eviction BEFORE loading (`run_evictions(victims)` at line 351), and post-load reconciliation (`FootprintObserver` at lines 370–392 and `reconcile_footprint()` at lines 121–146).
- Cost-per-byte eviction formula (`compute_eviction_cost()` at `residency.cpp:85-91`):
  $$\text{eviction\_cost} = \frac{\text{demand\_score} \times \text{reload\_ms}}{\max(1, \text{bytes\_freed})}$$
- Background idle-TTL sweeper thread (`start_sweeper()` / `sweep()`).

However, **four specific gaps** must be closed to make 27B LLM <-> Diffusion swapping safe and thrash-free:

1. **Gap 1 — Soft `max_resident` cap without byte budget causes OOM (`residency.cpp:343-351, 497-499`):**
   - If an operator configures `--lazy-models --max-resident-models 1` *without* `--max-resident-vram-bytes`, and an LLM chat stream is pinned (`pins > 0`), `collect_over_cap_locked()` returns without evicting the pinned LLM and `acquire()` proceeds straight into `loader_("flux1-schnell")`, crashing into VRAM OOM!
   - **Fix:** Whenever an `sdcpp` backend is registered alongside an LLM backend on the same GPU, `serve` MUST auto-populate `max_resident_vram_bytes` (defaulting to detected discrete GPU total minus `kDefaultVramReserveMib = 1536 MiB`, e.g., `14,848 MiB` on RTX 5070 Ti) and `max_resident_ram_bytes` (defaulting to `host_available_cap`, e.g. `18,432 MiB` on 31 GiB RAM) unless explicitly overridden. This guarantees `acquire()` enters the hard byte-budget admission gate at `residency.cpp:294-334`.

2. **Gap 2 — Immediate `503` refusal when a pinned LLM is 200 ms from finishing (`residency.cpp:316-333`):**
   - With `max_resident_vram_bytes` active, if a user triggers `/image` while a short chat turn holds a pin on the 27B LLM, `acquire()` immediately returns `ErrorCode::unavailable` instead of waiting for the pin to drop.
   - **Fix:** Add `std::chrono::milliseconds eviction_wait_timeout{15000}` to `ResidencyConfig` (`residency.hpp:60-73`) and an overload `acquire(const std::string& id_or_alias, const CancellationToken& cancel, Clock::time_point deadline)`. When `req_vram <= config_.max_resident_vram_bytes` (the incoming model *can* fit once pinned peers drain) AND `pinned_vram + req_vram > max_resident_vram_bytes`, `acquire()` waits on `load_cv_` until either enough pins release, `eviction_wait_timeout` / `deadline` expires, or `cancel` trips — only then returning `503 residency_busy` (`Retry-After: 2`). If `req_vram > max_resident_vram_bytes` (model can *never* fit), fail fast immediately without waiting!
   - **Required change to `release()` (verified against the code):** today `ModelResidency::release()` (`src/server/src/residency.cpp:435-459`) only calls `sweep_cv_.notify_all()` (line 457); `load_cv_` is notified only at `residency.cpp:425` (after a load completes) and `:589` (after evictions finish). A waiter parked on `load_cv_` would therefore not wake when a pin drops and would sit until `eviction_wait_timeout`. `release()` MUST be changed to call `load_cv_.notify_all()` when `pins` reaches 0 (after the decrement is visible under `mu_`), in addition to the existing `sweep_cv_` notification.

3. **Gap 3 — Peak execution workspace vs. idle weight footprint (`ModelResourceFootprint`):**
   - `ResourceFootprint` (`src/server/include/sonder/inference/server.hpp:54-69`) breaks memory into `weights_bytes`, `kv_cache_bytes`, `workspace_bytes`, `projector_bytes`, and `adapter_bytes`.
   - For diffusion models, map:
     - `weights_bytes`: UNet / DiT backbone weights on that tier
     - `projector_bytes`: text encoders (`clip_l`, `clip_g`, `t5xxl`) + VAE weights on that tier (preserving exact struct layout without breaking existing JSON consumers, or adding optional `encoder_bytes`/`vae_bytes` breakdown in metadata)
     - `workspace_bytes`: **worst-case peak activation + latent + VAE-decode scratch** at `profile.max_width x profile.max_height`
     - `adapter_bytes`: active/configured LoRA weights
   - Because `FootprintEstimator` reserves the **peak** footprint up front, no concurrent load can slip in during an inter-step lull. After load and after the first generation completes, `SdCppBackend` reports actual process dedicated/shared bytes (via Windows PDH / NVML / Vulkan heap probe in `src/devices/gpu_memory.cpp`) and calls `ModelResidency::reconcile_footprint()` (`residency.cpp:121-146`) so future evictions and reservations converge to measured reality.

4. **Gap 4 — Asymmetric idle TTL & anti-thrash hysteresis:**
   - Reloading a 27B GGUF from NVMe takes several seconds and serves high-frequency interactive chat; diffusion requests are intermittent bursts.
   - **Fixes:**
     - **Per-model `idle_ttl` override** on `ModelResidency::Entry` (falling back to global `ResidencyConfig::idle_ttl`): set diffusion profiles to a shorter TTL (e.g. `120–300 s`) so VRAM returns cleanly to idle after an image burst, while the primary 27B LLM keeps a longer TTL (or `0` = stay warm until displaced).
     - **Minimum residency cooldown (`min_resident_ms`, default `10,000 ms`, configurable):** Prevent an unpinned model that *just* finished loading from being immediately ping-pong evicted by a lower-priority class (`subagent`/`background`) within `min_resident_ms` (interactive requests wait up to `min_resident_ms` or `eviction_wait_timeout`; background requests yield cleanly).
     - **Burst coalescing via `PriorityAdmission`:** When the diffusion model is already resident and multiple image requests are queued, prefer draining queued same-model requests (bounded by a fairness cap, e.g. `max_consecutive_same_model = 2`) before swapping back to the 27B LLM.
     - **Deterministic VRAM release in `on_model_evicted()` (`server.cpp:243-270`):** When evicting an `sdcpp` model, `SdCppBackend` unloads the context and terminates the `sonder-infer-sd-worker` child (waiting up to `shutdown_timeout_ms` for process exit so the OS reclaims 100% of VRAM **before** `on_model_evicted()` returns and `ModelResidency::acquire()` invokes `llamacpp`'s loader!).

### 4.3 Placement Planner Integration (`placement_planner.cpp` & `coresidency_planner.cpp`)

Today `plan_model_placement()` (`src/server/include/sonder/inference/placement_planner.hpp:121`) operates on `GgufModelInfo` (LLM layer count, attention heads, KV cache) and produces an LLM `LaunchProfile` + `VramEstimate`.

Add a pure, deterministic companion planner with zero I/O or GPU probes:

1. **Header-only component inspection (`src/server/src/diffusion_header.cpp`):**
   - For `.gguf` diffusion backbones / T5 encoders: reuse `read_gguf_model_info()` (`src/server/src/gguf_header.cpp`) to read exact tensor byte sizes and quantization types without loading payloads.
   - For `.safetensors` backbones / VAEs / CLIP: add a tiny safe header-only parser (read 8-byte little-endian `uint64_t header_len`, cap at `64 MiB`, parse JSON tensor metadata `shape` + `dtype` to sum exact weight bytes; never read tensor data).
   - Produce `DiffusionBundleInfo` (`family`, `backbone_bytes`, `clip_l_bytes`, `clip_g_bytes`, `t5xxl_bytes`, `vae_bytes`, `lora_bytes`).

2. **Pure planner function (`plan_diffusion_placement()` in `src/server/src/placement_planner.cpp`):**
   - Reuses the existing GPU selection, `vendor_priority()`, `is_nvidia_blackwell_gpu()`, `is_amd_rdna4_gpu()`, and `GpuBudget` reserve logic (`kDefaultVramReserveMib = 1536 MiB`).
   - Workspace model (analytical conservative formula for `W x H`):
     $$\text{workspace\_bytes} = \text{base\_graph\_mib}(family) + \text{latent\_activation\_factor}(family) \times \frac{W \times H}{1024^2} + \text{vae\_decode\_mib}(W, H, \text{vae\_tiling})$$
   - **Automatic fit ladder** on `usable_mib` (e.g. 14,848 MiB on RTX 5070 Ti):
     1. Try all components on GPU with `diffusion_flash_attn = true`, `vae_tiling = false`.
     2. If over `usable_mib`, enable `vae_tiling = true` (slashes VAE peak scratch by ~60–75%).
     3. If still over `usable_mib`, enable `clip_on_cpu = true` (moves T5-XXL / CLIP-L / CLIP-G to host RAM if `host.available_bytes` fits with `2048 MiB` host reserve).
     4. If still over `usable_mib`, enable `offload_params_to_cpu = true` (streams UNet/DiT layers on demand; emits performance warning).
     5. If still over `usable_mib` (or no GPU), fall back to CPU-only if host RAM fits (with warning), else set `fits_in_vram = false`, `fits_in_host_ram = false`.
   - Exposes `footprint_from_diffusion_plan()` in `src/server/src/residency_config.hpp` (mirroring `footprint_from_placement_plan()` at line 55) so `ModelResidency` pre-load reservations and `plan_coresident_models()` (`src/server/include/sonder/inference/coresidency_planner.hpp`) handle mixed `[LLM, Diffusion]` sets seamlessly.
   - Extend `POST /v1/sonder/plan` (`src/server/src/server_endpoints.cpp`) with an optional `"kind": "diffusion"` (default `"llm"`) so `Sonder-runtime` and operators can inspect fit and co-residency warnings before starting `sonder-infer serve`.

---

## 5. Telemetry & Observability

### 5.1 `TelemetryBus` Events (`sonder.observatory.event/1`)

All events follow `docs/TELEMETRY.md` stability rules: additive within schema `/1`, emitted asynchronously through `TelemetryBus`'s bounded queue (never blocking diffusion execution, drop-and-count via `telemetry.dropped`, sink-isolated).

#### Shared Request Lifecycle Events (`metrics` level)
Add `kind: "image_generate"` to the existing five request lifecycle events (`request.queued`, `request.started`, `request.completed`, `request.cancelled`, `request.failed` documented at `docs/TELEMETRY.md:279-291`). Pre-execution refusals (queue full, residency budget rejected, invalid params, server draining) emit `request.failed` with `backend_started: false` and `kind: "image_generate"` without emitting `request.started`, preserving Observatory's Stage Pipeline model-lane resolution.

#### Dedicated Image Events (Additive in `sonder.observatory.event/1`)

| Event (`event_type`) | Stream | Level | Attributes |
| --- | --- | --- | --- |
| `image.request.accepted` | main | `metrics` | `model` str, `requested_model` str, `backend` str, `width` int, `height` int, `n` int, `steps` int, `sampler` str, `scheduler` str, `response_format` str, `output_format` str, `lora_count` int, `seed_explicit` bool, `prompt_bytes` int, `negative_prompt_bytes` int; optional `prompt` str + `prompt_truncated` bool (**ONLY** when `text_capture == full` and no `X-Sonder-No-Capture`); optional `text_capture_opt_out` bool |
| `image.stage.completed` | main | `metrics` | `model` str, `backend` str, `image_index` int, `stage` str (`text_encode` \| `denoise` \| `vae_decode` \| `image_encode`), `duration_ms` num |
| `image.step.completed` | main | `standard` | Strided (`image_step_telemetry_stride`, default `1`, capped at 100 events/request): `image_index` int, `step` int, `total_steps` int, `step_ms` num, `steps_per_sec` num |
| `image.request.completed` | main | `metrics` | `model` str, `backend` str, `images_generated` int, `width` int, `height` int, `steps` int, `queue_ms` num, `load_ms` num, `text_encode_ms` num, `denoise_ms` num, `vae_decode_ms` num, `image_encode_ms` num, `total_ms` num, `steps_per_sec` num, `total_output_bytes` int, `peak_vram_bytes` int or null (never fabricated) |
| `model.evicted` *(existing)* | main | `metrics` | Already emitted by `on_model_evicted()` (`server.cpp:259-267`) with `backend`, `model`, `reason` (`idle_ttl` \| `max_resident` \| `vram_budget` \| `ram_budget`), `idle_ms`, `freed_vram_bytes`, `freed_ram_bytes`, `eviction_cost` |
| `backend.gpu_memory.sample` *(existing)* | `"samples"` | `metrics` | Periodic per-process VRAM sample of `sonder-infer-sd-worker` (PDH on Windows / NVML / Vulkan heap) when resident |

### 5.2 Privacy & Redaction Contract

Aligned strictly with `docs/TELEMETRY.md` ("Text capture policy", lines 560–609):
- **Default (`text_capture = off`) and `text_capture = on`:** **NEVER** emit `prompt`, `negative_prompt`, or file-system paths of LoRAs/models on `TelemetryBus`, access logs, or error messages. Emit only byte counts (`prompt_bytes`, `negative_prompt_bytes`) and counts (`lora_count`).
- **`text_capture = full` (requires `--token-file`, logs startup warning):** May attach UTF-8-truncated `prompt` (`<= 64 KiB`) on `image.request.accepted` ONLY when `X-Sonder-No-Capture` is absent. `negative_prompt` follows the same rule.
- **Hard invariant — pixel data NEVER logged:** Encoded image bytes, raw pixel tensors, and `b64_json` strings are **NEVER** emitted into `TelemetryBus`, `LiveTelemetryHub`, JSONL telemetry files, access logs (`format_access_log()`), or exception messages (`FormatBoundedExceptionMessage()`, `<= 256` B ASCII) at **any** telemetry or text-capture level.

### 5.3 Image and Residency Metrics on the `GET /metrics` Endpoint

**Baseline:** a separate branch is adding an always-on `GET /metrics` endpoint to `sonder-infer serve` in Prometheus text exposition format 0.0.4 (`Content-Type: text/plain; version=0.0.4; charset=utf-8`) with the `sonder_inference_` metric prefix, behind the same loopback `Host` + Bearer guards as the other routes. This design does **not** add a second or opt-in endpoint and does not use OpenMetrics; it registers the following families in that existing endpoint, so Phase 3 depends on that branch having landed. (`docs/TELEMETRY.md:277` still says there is no Prometheus endpoint; that line is updated by the endpoint's own change.)

| Metric Name | Type | Labels | Description |
| --- | --- | --- | --- |
| `sonder_inference_image_requests_total` | Counter | `model`, `backend`, `outcome` (`completed`\|`cancelled`\|`failed`\|`rejected`) | Total `/v1/images/generations` requests |
| `sonder_inference_image_generated_total` | Counter | `model`, `output_format` | Total individual images produced |
| `sonder_inference_image_steps_total` | Counter | `model` | Cumulative diffusion denoising steps executed |
| `sonder_inference_image_generation_duration_seconds` | Histogram | `model` | End-to-end request duration (buckets: `0.5, 1, 2, 5, 10, 20, 40, 80, 180`) |
| `sonder_inference_image_stage_duration_seconds` | Histogram | `model`, `stage` | Per-stage duration (`text_encode`, `denoise`, `vae_decode`, `image_encode`) |
| `sonder_inference_image_steps_per_second` | Gauge | `model` | Last completed request's `steps / denoise_seconds` |
| `sonder_inference_image_output_bytes_total` | Counter | `model`, `output_format` | Cumulative encoded image payload bytes returned |
| `sonder_inference_image_queue_depth` | Gauge | `priority_class` | Current requests waiting in `PriorityAdmission` for image execution |
| `sonder_inference_model_vram_bytes` | Gauge | `model`, `backend`, `state` | Observed or reserved VRAM bytes per model from `ModelResidency::snapshot()` |
| `sonder_inference_model_ram_bytes` | Gauge | `model`, `backend`, `state` | Observed or reserved host-RAM bytes per model |
| `sonder_inference_model_evictions_total` | Counter | `model`, `reason` | Total residency evictions (`idle_ttl`, `max_resident`, `vram_budget`, `ram_budget`) |

The three `sonder_inference_model_*` families sit beside the aggregate `sonder_inference_residency_*` families already emitted by the `/metrics` work (`ag/s1130c-w12`: `sonder_inference_residency_vram_bytes{kind="resident|reserved"}`, `sonder_inference_residency_ram_bytes{kind=...}` and the unlabelled `sonder_inference_residency_evictions_total`) and do not replace them. The names are deliberately distinct, so a `sum()` over either set never double-counts. The `Histogram` rows above also need new writer support: W12's `PromWriter` only writes counter and gauge headers and samples, so `_bucket` / `_sum` / `_count` samples and `# TYPE ... histogram` headers must be added to it.

All counters/gauges are maintained lock-free or under a tiny fixed-cardinality metrics registry (bounded to registered `ServerOptions::models`, so untrusted request `model` strings can **never** create unbounded Prometheus label cardinality!). In addition, `GET /v1/sonder/health` exposes an additive `"image"` summary object (active requests, totals, last steps/sec) so Observatory and `Sonder-runtime` have full visibility without scraping `/metrics`.

---

## 6. `Sonder-runtime` First-Class `"image"` Tier

*(All references below are grounded against read-only inspection of `D:/sonder-runtime` at `origin/main`. No files in `D:/sonder-runtime` are modified by this design doc.)*

### 6.1 `runtime_policy.json` & Tier Registry

Today, `sonder_runtime/domain/runtime_policy/rules.py:31-36` defines 8 local tiers:
- `BASE_LOCAL_TIERS = ("fast", "code", "general")`
- `OPTIONAL_LOCAL_TIERS = ("reasoning", "vision", "security", "creative", "draft")`
- `LOCAL_TIERS = BASE_LOCAL_TIERS + OPTIONAL_LOCAL_TIERS`

Proposed additive change (keeping `VERSION = 1` backward-compatible because optional tiers default to `""` when absent in older `runtime_policy.json` files per `validate_model(..., allow_unset=True)` at `rules.py:106-125`):
1. Add `"image"` to `OPTIONAL_LOCAL_TIERS` (9 local tiers total).
2. Seed `"image"` in `seed_model()` (`rules.py:128-145`) from `SONDER_IMAGE`, falling back to legacy `SONDER_IMAGE_MODEL` when `SONDER_IMAGE` is unset, and honoring `UNSET_TOKENS = {"none", "off", "disabled", "-"}`.
3. Add `SONDER_IMAGE_PROVIDER` (`sonder_inference` | `openai_api` | `none`; local `ollama` stays retired and rejected).
4. **Hard isolation from text-LLM routing:** Explicitly exclude `"image"` from text-generation fallback chains (`capability_router._FALLBACK`, `production_tier_router.py`, `ROUTING_LANES`) so text prompts never degrade to a diffusion model, and `"image"` tier calls never degrade to a text LLM.
5. Advertise `"image"` in `GET /v1/models` (when bound and healthy) with capability tag `image_generation`, and update `sonder_runtime/application/observability/ecosystem_status.py` (`image_generation_status_from_env()` / `_normalize_image_generation()`) to report live SI-discovered image status alongside `SONDER_IMAGE_API_URL`.

### 6.2 Backend Discovery & Precedence

Today, `discover_image_backend()` (`sonder_runtime/adapters/image_generation.py:227-270`) checks only `SONDER_IMAGE_API_URL` (`kind="openai_api"`), then retired Ollama `_probe_ollama_tags()`, then silently falls back to `ImageBackend(kind="assetgen", model="sonder-assetgen")`.

New discovery order (pure contract updated in `sonder_runtime/application/image_generation.py`: `ImageBackend.kind` becomes `"sonder_inference" | "openai_api" | "none" | "assetgen"`):

1. **Explicit `SONDER_IMAGE_API_URL`** (when `SONDER_IMAGE_PROVIDER` is unset or `openai_api`): keeps existing loopback/HTTPS validation (`_validate_image_api_url()`) and `_NoRedirectHandler()`.
2. **Sonder Inference native discovery (`kind="sonder_inference"`):** Query the already-cached `HealthSnapshot` (`DEFAULT_HEALTH_TTL_SECONDS = 5.0` in `sonder_runtime/adapters/inference/sonder_inference_gateway.py`) across local and federated SI worker endpoints:
   - Select endpoints where `status == "ready"` AND `"image_generation"` appears in `sonder.features` (or `capabilities.image_generation == true`).
   - Prefer an endpoint where the target model is already `state == "resident"` (avoiding an LLM eviction on Main Workstation if Node1 already holds the image model!).
   - Otherwise select the configured `runtime_policy` `"image"` tier model (or best match via `_preference_rank()` in `sonder_runtime/application/image_generation.py:200-205`).
3. **Unconfigured -> `ImageBackend(kind="none", model="")`:** Return an honest, actionable no-backend status (see §6.4), rather than silently substituting procedural art.

### 6.3 `/image` Command and Chat Media Routing

- **Slash command path (`sonder_runtime/interfaces/http/serve.py:1625-1628`):**
  - `/image <prompt>` and `/img <prompt>` continue routing through `run_media_slash()` (`sonder_runtime/interfaces/http/media_routes.py:49-61`), extended to parse safe optional leading flags (`--size 1024x1024`, `--steps 20`, `--seed 42`, `--model <id>`, `--negative "..."`) and pass them into `generate_chat_image()`.
  - `/gif <prompt>` continues calling `generate_chat_gif()`, which animates the diffusion keyframe from SI (`kind="sonder_inference"`) via `_animate_keyframe_pillow()` / `_animate_keyframe_pure_png()`.
- **Natural-language chat media path (`sonder_runtime/interfaces/http/facades/chat_routes.py:1026-1056`):**
  - `run_chat_media_route()` (`media_routes.py:64-110`) checks `explicit_image_model` (including when the user selects `model="image"` or the bound `"image"` tier's model ID!) and `intents.classify_image_generation(prompt)`.
  - Preserves `strip_inline_data_images()` (`sonder_runtime/application/image_generation.py:89-101`, called at `chat_routes.py:610`) so inline base64 data URIs are never fed back into text-LLM context history.
  - Preserves `<state_home>/generated-images/` persistence with rolling 1 GiB quota (`_enforce_generated_images_quota()`) and `MAX_INLINE_IMAGE_BYTES = 1_500_000` downscaling for Flutter Web/Desktop.

### 6.4 Honesty, Turn-Facts Reporting, and No-Backend Behavior

**Grounded gap in current `Sonder-runtime`:**
- When no image backend is configured (or when an image API fails), `generate_chat_image()` (`sonder_runtime/adapters/image_generation.py:484-545` (def at 484, assetgen fallback at ~520-525)) generates a procedural geometric PNG via `sonder-assetgen` and appends a prose `fallback_note`, while `chat_routes.py:1468-1492` emits `receipt["model"] = "sonder-assetgen"`, `receipt["tier"] = "image"` with **no `receipt["degraded"]` entry** and no structured media provenance.

**Required improvements:**
1. **Honest no-backend default:** When `discover_image_backend()` returns `kind="none"`, return an explicit, honest reply (no fabricated raster image):
   > *"Image generation is not configured on this Sonder instance (no `image` tier model or `SONDER_IMAGE_API_URL` is active). Configure an image profile in `sonder-infer serve` or set `SONDER_IMAGE_API_URL` to enable `/image`."*
   - Retain `sonder-assetgen` strictly as an **explicit opt-in** (`SONDER_IMAGE_PROCEDURAL_FALLBACK=1`) for offline demos/tests, and when used, label it explicitly in both prose and structured receipt (`used_fallback: true`, `degraded: ["image_procedural_fallback"]`).
2. **Structured turn-facts receipt (`chat_routes.py:1468-1499`):** Populate a typed `receipt["media"]` object on every image/GIF turn:
   ```json
   {
     "kind": "image",
     "tier": "image",
     "backend": "sonder_inference",
     "model": "flux1-schnell-q4km",
     "width": 1024,
     "height": 1024,
     "steps": 4,
     "seed": 421983741,
     "byte_length": 942110,
     "used_fallback": false,
     "si_request_id": "req-0193..."
   }
   ```
   - Populate `receipt["degraded"]` when backend failover, inline downscaling (`> 1.5 MB`), or opt-in procedural fallback occurred.
   - Omit host filesystem `saved_path` from `receipt["media"]` and Markdown replies for non-developer hosted accounts (preventing host path disclosure).
3. **Hallucination guard integration (`sonder_runtime/application/chat/honesty.py`):** Extend `guard_chat_turn_hallucinations()` so that if a user asked to generate an image when the `"image"` tier is unbound (falling through to a text LLM), the guard flags/rewrites any false text-LLM claim that an image was rendered or saved to disk without a corresponding `media` receipt.

### 6.5 Hosted Account Gating

**Grounded security gap found during audit:**
- In `sonder_runtime/interfaces/http/serve.py:1180`, `/image`, `/img`, `/gif`, `/3d`, `/model3d` are listed in `DANGEROUS_HTTP_SLASH_COMMANDS`, so hosted non-developer accounts are refused at `chat_routes.py:313-318`.
- **HOWEVER**, on `origin/main` natural-language chat media routing (`run_chat_media_route()` is called at `sonder_runtime/interfaces/http/facades/chat_routes.py:1033` and defined at `media_routes.py:64`) does **NOT** check `_developer_authorized(context)` or role policy. A basic hosted account sending *"draw a sunset over mountains"* bypasses `DANGEROUS_HTTP_SLASH_COMMANDS`, consumes GPU compute, writes to `<state_home>/generated-images/`, and on a single-GPU host can evict the shared 27B LLM for every other user (cross-tenant eviction DoS).
- **Gate already in flight (not part of this design):** the `Sonder-runtime` branch `fix/chat-image-route` gates chat-completion media routing with `media_permitted = bool(role_runs_tools and serve_mod._developer_authorized(context))` (`sonder_runtime/interfaces/http/facades/chat_routes.py:1049-1051`, passed as `media_permitted=` to `run_chat_media_route()` at `:1064`); `media_routes.py` then refuses explicit image-model requests with "Image generation requires developer or admin authentication." and returns no media route otherwise. This is the same gate (expression and refusal text) as commit `1ca1cec00` ("Gate natural-language chat media routes on developer authority and role policy"), in runtime PR #1007. Until those land the gap above is live; once they land, natural-language routing is gated for non-developer accounts and the contract below adds the per-account entitlement, metering and storage rules on top. This design does not edit the runtime.

**Required gating contract:**
1. **Unified gate for both `/image` and natural-language `run_chat_media_route()`:** Introduce a single check `media_generation_allowed(context, kind="image")` in `sonder_runtime/adapters/security/permission_policy.py` / `serve.py`:
   - Local operator / authenticated API-key loopback (`context.get("account") is None`): **allowed**.
   - Hosted accounts (`context.get("account")` present): **denied by default** unless the account carries an explicit role (`admin` / `developer`) OR an explicit entitlement flag/tier (e.g. `dev_flags` / tier `pro` with `SONDER_HOSTED_ALLOW_IMAGE_GEN=1`).
2. **Per-account image metering & concurrency cap:** Separate from text chat rate limits (`rate_limit_and_meter()` at `chat_routes.py:332`), enforce a stricter per-account image quota (e.g. max `N` images/hour, max 1 in-flight per account) and disallow hosted accounts from triggering GPU eviction of a busy LLM unless dedicated image capacity (e.g. Node1 worker) is available.
3. **Account-scoped storage & redaction:** Store hosted-account generated images under an account-scoped subdirectory (`_hosted_storage_id()`), enforce per-account quota, and never leak host filesystem paths (`saved_path`) in responses.
4. **Safe default for the gate parameter:** `run_chat_media_route` declares `media_permitted: bool = True`; it should default to `False` so a future caller that omits it is gated.

---

## 7. Phased Implementation Plan

| Phase | Scope & Deliverables | Key Files Touched | Exit Criteria |
| --- | --- | --- | --- |
| **Phase 0: License & Pinning** | Audit `leejet/stable-diffusion.cpp` + subdeps at a pinned commit; record in `docs/LICENSE_REVIEW.md` and `NOTICE`; create `cmake/sdcpp-pin.json`, `cmake/ApplySdcppPatches.cmake`, `scripts/sdcpp_pin.py`, and CI pin check. | `docs/LICENSE_REVIEW.md`, `NOTICE`, `cmake/sdcpp-pin.json`, `scripts/sdcpp_pin.py`, `.github/workflows/ci.yml` | Owner sign-off on license record; `python -I scripts/sdcpp_pin.py check` passes in CI. |
| **Phase 1: Core Interfaces, Mock Backend & HTTP Route** | Add `Capability::image_generation`, `ImageGenerateRequest`/`Result` on `BackendModel`; add deterministic synthetic PNG generator to `MockBackend`; refactor `Server::Impl` to support multi-backend registration; implement `POST /v1/images/generations`, `images_route.hpp/.cpp`, `server_policy`, telemetry events (`image.*`), and `/v1/sonder/health` + `/v1/models` advertisement. | `include/sonder/inference/backend.hpp`, `src/backends/backend.cpp`, `src/backends/mock_backend.cpp`, `src/server/src/server.cpp`, `server_policy.*`, `images_route.*`, `health_features.cpp`, `docs/TELEMETRY.md`, `docs/SERVER.md` | Full doctest/CTest suite green on CPU (`msvc-debug`, `ci-linux`, `ci-windows`) with zero upstream downloads; mock provenance (`synthetic: true`) verified. |
| **Phase 2: `sdcpp` Worker Backend & `ModelResidency` Hardening** | Build `src/backends/sdcpp/` (`sonder-infer-sd-worker` + `SdCppBackend` over ARCH-01 chunked binary IPC); implement `LaunchProfile::image` + safe component/LoRA loading (`safe_file.hpp`); close all 4 `ModelResidency` gaps (auto VRAM/RAM budgets, bounded `eviction_wait_timeout`, per-model `idle_ttl` + `min_resident_ms`, deterministic worker kill on eviction). | `CMakeLists.txt`, `src/backends/sdcpp/*`, `src/worker/*`, `src/server/src/residency.*`, `src/server/include/sonder/inference/launch_profile.hpp`, `src/server/src/backend_setup.*` | Multi-model residency concurrency tests prove zero OOM and deterministic eviction between mock/real LLM and `sdcpp` worker; worker crash leaves `sonder-infer serve` healthy. |
| **Phase 3: Placement Planner & Image/Residency Metrics** | Add header-only `.safetensors` parser, `plan_diffusion_placement()`, `footprint_from_diffusion_plan()`, `POST /v1/sonder/plan` `"kind": "diffusion"`, and the `sonder_inference_image_*` / `sonder_inference_model_*` families on the existing `GET /metrics` endpoint (OD-2). | `src/server/src/diffusion_header.cpp`, `src/server/src/placement_planner.cpp`, `src/server/src/coresidency_planner.cpp`, `src/server/src/residency_config.*`, `src/server/src/server_endpoints.cpp` | Pure unit tests verify RTX 5070 Ti 16 GiB + 31 GiB RAM and Node1 48 GiB placement plans across SDXL, Flux Q4/Q8, and SD 3.5 without GPU hardware. |
| **Phase 4: `Sonder-runtime` `"image"` Tier** *(separate PR in `Sonder-runtime`)* | Add `"image"` to `OPTIONAL_LOCAL_TIERS`; add `SonderInferenceGateway.generate_image()`; upgrade `discover_image_backend()` to discover SI `image_generation` endpoints; default to honest no-backend reply; populate `receipt["media"]` + `receipt["degraded"]`; unify hosted-account gating across `/image` and `run_chat_media_route()`; update `ecosystem_status.py`. | `sonder_runtime/domain/runtime_policy/rules.py`, `sonder_runtime/adapters/image_generation.py`, `sonder_runtime/adapters/inference/sonder_inference_gateway.py`, `sonder_runtime/interfaces/http/facades/chat_routes.py`, `sonder_runtime/interfaces/http/media_routes.py`, `sonder_runtime/application/chat/honesty.py`, `sonder_runtime/application/observability/ecosystem_status.py` | Runtime pytest suite + gates green; hosted non-dev accounts cannot trigger natural-language diffusion or see host paths. |
| **Phase 5: Hardware Qualification & Follow-Ups** | Live qualification on RTX 5070 Ti (`windows-cuda-blackwell`) with 27B GGUF <-> Flux.1/SDXL swap stress test; Node1 remote worker test; optional `response_format: "url"` artifact store, `/v1/images/edits` (img2img/inpaint), and LoRA hot-swap if needed. | Benchmarks & runbooks (`docs/GPU_SUPPORT.md`, `bench/`) | Measured swap latency, VRAM peak reconciliation accuracy, and zero-leak 50-cycle LLM<->Diffusion soak test. |

---

## 8. Test Plan

Per `AGENTS.md`, default CI must never require network access, model weights, or GPU drivers, and mock output must never be cited as quality or performance evidence.

1. **Always-on CPU unit & integration tests (CTest / doctest, default presets):**
   - **Request validation & security (`test_server_images.cpp`):** Valid/invalid `prompt`, `negative_prompt`, `size` (non-multiple of 64, `< 256`, `> 2048`, pixel-budget overflow `W*H*n`), `n` bounds, `steps`, `cfg_scale`, `sampler`/`scheduler` allowlist, `response_format: "url"` refusal, `loras` path traversal (`../`, absolute path, symlink escape via `safe_file`), body `> 64 KiB` (`413`), missing `Content-Length` (`411`), auth (`401`), loopback Host (`403`), CORS (`403`), `X-Sonder-Local-Only`.
   - **Mock end-to-end HTTP test:** `MockBackend` produces a valid, deterministic minimal PNG (`synthetic: true` in `sonder` block and `producer.synthetic: true` in telemetry), verifying `b64_json` decoding, `X-Sonder-Request-Id`, `sonder.timings`, and `PriorityAdmission` queuing (`429 overloaded`, `504 deadline_exceeded`).
   - **Residency & OOM-prevention concurrency tests (`test_server_residency.cpp`):** Simulate a 14 GiB LLM + 9 GiB Diffusion model under a 14.5 GiB VRAM budget: verify (a) concurrent pinned LLM + incoming image request waits up to `eviction_wait_timeout` then either succeeds cleanly after LLM pin drops or returns `503 residency_busy` without ever running both loaders concurrently; (b) `eviction_cost` and `min_resident_ms` prevent thrash; (c) per-model `idle_ttl` evicts diffusion before LLM; (d) `reconcile_footprint()` updates live budgets; (e) a waiter wakes within milliseconds of the pin dropping, not at the 15 s `eviction_wait_timeout` (regression test for the `release()` -> `load_cv_.notify_all()` change in Gap 2; use a short-held pin and assert wake latency far below the timeout).
   - **ARCH-01 worker fault-injection tests (`src/worker/tests/`):** Adversarial worker sending oversized image chunk (> `16 MiB`), mid-generation crash (`SIGKILL`/exit -> `503 backend_unavailable` + clean respawn, `serve` stays `ready`), and hung step cancellation (parent kills child after 5 s grace).
   - **Placement planner tests (`test_placement_planner.cpp`):** Pure deterministic fixtures for RTX 5070 Ti (16 GiB VRAM / 31 GiB RAM) and Node1 (48 GiB RAM) across SDXL, Flux `Q4_K_M`/`Q8_0`, and SD 3.5, asserting exact `clip_on_cpu` / `vae_tiling` choices and `CoResidencyPlan::all_fit_coresident == false` when paired with 27B LLM.
   - **Telemetry & redaction tests (`test_server_telemetry.cpp`):** Assert `prompt`, `negative_prompt`, and `b64_json` NEVER appear in emitted JSONL at `text_capture = off` or `on`, and `b64_json` NEVER appears even at `text_capture = full` or with `X-Sonder-No-Capture: 1`.
   - **Fuzzing (`fuzz/`):** Add libFuzzer target for `parse_image_generate_request()` and the header-only `.safetensors` parser.
2. **Opt-in CPU real-engine smoke test (developer / nightly CI with `SONDER_WITH_STABLE_DIFFUSION_CPP=ON`):**
   - Run a tiny synthetic/minimal diffusion test fixture (`SONDER_TEST_SD_MODEL`, e.g. `64x64` or `256x256`, `steps=1` on CPU) gated on environment variable to verify real `stable-diffusion.cpp` link + ARCH-01 worker round-trip + valid PNG signature.
3. **Opt-in GPU hardware qualification (manual / self-hosted runner on RTX 5070 Ti + Node1):**
   - Measure actual load time, peak dedicated VRAM (PDH/NVML vs planner estimate), steps/sec, and run a 20-cycle alternating `27B chat -> Flux/SDXL image -> 27B chat` soak test verifying zero leaked VRAM (`nvidia-smi` / PDH delta <= 64 MiB after idle eviction) and zero OOMs.

---

## 9. Risks & Security / DoS Mitigations

| Risk / Threat | Severity | Concrete Mitigation |
| --- | --- | --- |
| **VRAM OOM & Windows TDR / GPU hang** during 27B <-> Diffusion overlap | Critical | Mandatory auto-derived `max_resident_vram_bytes` when `sdcpp` + LLM share a GPU; `ModelResidency` hard admission gate; isolated `sonder-infer-sd-worker` process exit guarantees 100% VRAM reclamation before LLM reload; `backend.device_unhealthy` latches terminal GPU faults (no infinite crash loop). |
| **Pixel / resolution / batch DoS** (`4096x4096`, `n=10`, `steps=500`) | High | Strict server-enforced caps before queueing: `size` multiple of 64, `<= 2048x2048` hard ceiling (`1536x1536` default), `W*H*n <= 4.19 Mpx`, `steps <= 100`, `n <= 4` default, single image `<= 16 MiB`, total HTTP response `<= 24 MiB`, `kImageGenMaxBodyBytes = 64 KiB`. |
| **Cross-tenant LLM eviction DoS on hosted deployments** | High | Close the natural-language `run_chat_media_route()` gap in `Sonder-runtime`: default-deny hosted non-developer accounts for both `/image` and natural-language image prompts; enforce per-account image quota and `min_resident_ms` hysteresis. |
| **Model / LoRA path traversal & symlink escape** | High | Reject `/`, `\`, `:`, `..`, control chars in `model` and `loras[].name`; resolve only inside configured `model_dirs` / `lora_roots` via `src/common/safe_file.hpp` handle-anchored no-follow opens; untrusted GGUF/safetensors files must never be loaded from arbitrary user paths. |
| **Worker crash / `GGML_ABORT` taking down LLM server** | High | ARCH-01 worker process isolation (`sonder-infer-sd-worker`) with strict allowlisted env, no network listener, named-pipe DACL / `0600` AF_UNIX, Job Object / `PR_SET_PDEATHSIG`. |
| **Prompt & image privacy leakage in telemetry/logs** | Medium | Never log raw prompts unless `text_capture == full` + `--token-file` + no `X-Sonder-No-Capture`; NEVER emit pixels or `b64_json` in telemetry, logs, or bounded error messages (`<= 256` B). Redact host `saved_path` for hosted Runtime accounts. |
| **Upstream `stable-diffusion.cpp` supply-chain drift / unreviewed licenses** | Medium | Gate Phase 2 on `docs/LICENSE_REVIEW.md` owner approval; SHA-256 pinned manifest (`cmake/sdcpp-pin.json`), refuse local checkout overrides, CI check via `scripts/sdcpp_pin.py check`. |
| **Commit-charge exhaustion on 31 GiB Windows workstation** | Medium | Enforce `max_resident_ram_bytes` (~18 GiB default on 31 GiB box) alongside VRAM budget; avoid co-resident CPU-offloaded 27B + T5-XXL; terminate idle `sdcpp` worker after short `idle_ttl` (120–300 s) so Windows commit charge returns immediately. |

---

## 10. Open Owner Decisions (Required Before Coding)

| ID | Decision | Options | Recommendation | Impact |
| --- | --- | --- | --- | --- |
| **OD-1** | **Upstream `stable-diffusion.cpp` pin & license approval** | (a) Approve a specific `leejet/stable-diffusion.cpp` commit + MIT/subdep record in `docs/LICENSE_REVIEW.md` (and verify whether `z-image-turbo` is supported at that commit); (b) defer `sdcpp` fetch and ship Phase 1 (`BackendModel` + HTTP route + mock + Runtime `"image"` tier) first. | **(a) & (b) in sequence:** Ship Phase 1 immediately (no third-party code), while selecting and recording the pinned `sdcpp` commit for Phase 2. | Gates Phase 2 CMake FetchContent and `z-image-turbo` model family scope. |
| **OD-2** | **Image/residency metric families on the existing `GET /metrics`** | (a) Do not add image/residency metrics (Observatory SSE/NDJSON + `/v1/sonder/health` only); (b) register `sonder_inference_image_*` and `sonder_inference_model_*` in the always-on Prometheus text 0.0.4 endpoint being added by a separate branch; (c) a new separate OpenMetrics endpoint. | **(b)** Extend the existing endpoint; no new flag, no second endpoint. | Depends on the `/metrics` branch landing; updates the `docs/TELEMETRY.md` metric list and `server_endpoints.cpp`. |
| **OD-3** | **OpenAI `quality` / `style` parameter handling on `/v1/images/generations`** | (a) Reject with `400 unsupported_parameter` (strict fail-closed, matching `openai.hpp` `n != 1` / `functions` policy); (b) accept `"standard"`/`"hd"` as step-count presets and ignore `"vivid"`/`"natural"` for drop-in OpenAI SDK compatibility. | **(a) Strict fail-closed (`400 unsupported_parameter`)** for unknown semantics unless explicitly mapped in a profile, or accept `"standard"` as a no-op default. | Affects compatibility with generic third-party OpenAI SDK callers vs. SI's strict no-silent-drop doctrine. |
| **OD-4** | **Default behavior in `Sonder-runtime` when no image backend is configured** | (a) Honest no-backend text reply by default (`SONDER_IMAGE_PROCEDURAL_FALLBACK=0`), with `sonder-assetgen` strictly opt-in; (b) keep `sonder-assetgen` fallback enabled by default with explicit `receipt["degraded"]`. | **(a) Honest no-backend reply by default** — eliminates misleading placeholder landscapes while preserving `sonder-assetgen` behind an explicit opt-in flag. | User-visible behavior of `/image` and natural-language image prompts on fresh installs. |
| **OD-5** | **Primary image execution topology on Workstation + Node1** | (a) Single `sonder-infer serve` on Main Workstation hosting `llamacpp` + `sdcpp` worker with `max_resident_models=1` + `max_resident_vram_bytes=14848 MiB` (swaps 27B LLM out on demand); (b) Run `sdcpp` on Node1 (48 GiB RAM) as a federated SI worker so Main Workstation's 27B LLM never evicts; (c) Support both (local single-node default, federated Node1 preferred when healthy). | **(c) Support both:** Single-server residency works out of the box on a 1-GPU workstation, and `SonderInferenceGateway` prefers a federated SI endpoint that already has the image model resident (Node1) to eliminate 27B eviction churn. | Determines whether multi-backend `Server::Impl` (Phase 1) is mandatory immediately (yes for single-workstation users). |
| **OD-6** | **Standalone `sonder-infer-sd-worker` binary vs. single binary with shared `ggml`** | (a) Separate sibling worker executable `sonder-infer-sd-worker` over ARCH-01 IPC (zero `ggml` conflict, full crash & VRAM reclamation isolation); (b) single `sonder-infer` binary forcing `stable-diffusion.cpp` to share `llama.cpp v1.0.0`'s `ggml`. | **(a) Separate sibling worker executable** (`sonder-infer-sd-worker`), keeping `sonder-infer` decoupled from `sd.cpp`'s `ggml` cadence and guaranteeing 100% VRAM release on eviction. | Packaging layout (`sonder-infer` + `sonder-infer-sd-worker` installed side by side). |
| **OD-7** | **`response_format: "url"` support** | (a) Disabled (`400 unsupported_parameter`) — rely on `b64_json` + `Sonder-runtime`'s existing storage/quota; (b) implement an opt-in RAM-backed TTL artifact store (`GET /v1/images/artifacts/<id>`) in Phase 5. | **(a) `b64_json` only for Phases 1–4**, revisit `(b)` only if an external client strictly requires `url`. | Keeps SI stateless per `ADR-021` and avoids adding an artifact storage attack surface. |
