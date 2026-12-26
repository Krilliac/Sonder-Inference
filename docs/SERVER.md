# `sonder-infer serve`: local HTTP API and live telemetry

Status: implemented in module `src/server` (`SONDER_HAS_SERVER`), ADR-020
(proposed, awaiting owner sign-off). `sonder-infer serve …` runs the server
(see [Running it](#running-it)); a build without the server module answers
`serve` with an error saying so.
This page is the authoritative reference for the Inference HTTP API v1
(`api_version` 1, paths under `/v1`). It implements sections 2, 5 (Inference
side), 6.1 and 7.1 of the Sonder ecosystem integration contract v1
(2026-09-26), with the corrections from that contract's review applied (listed
under [Deviations from the contract text](#deviations-from-the-contract-text)).

The server is written in-house over POSIX sockets and Winsock, in the spirit
of ADR-013: no third-party code, one thread per connection, bounded HTTP/1.1
keep-alive by default (`ServerOptions::keep_alive = true`,
`keep_alive_timeout = 15000` ms, `max_keep_alive_requests = 256`; `Connection:
close` is sent on SSE and NDJSON streams, pre-dispatch and framing/transport
errors, unread input, HTTP/1.0 or client `Connection: close`, shutdown,
`--no-keep-alive`, and when `max_keep_alive_requests` is reached), and no TLS
on the listening side (TLS to an upstream is an optional build feature, see
[TLS to an upstream](#tls-to-an-upstream)).
It never emulates the Ollama API and never presents itself as Ollama.

Setup (installing, running as a service, putting a TLS-terminating reverse
proxy such as Caddy in front): see [SETUP.md](SETUP.md). This page does not
repeat it.

## Running it

```sh
# Synthetic MOCK backend (tests and harness development only)
sonder-infer serve --backend mock --port 0 --ready-file /tmp/infer.ready.json

# Ollama models behind the Inference policy layer
sonder-infer serve --backend ollama --model llama3.2:3b --model qwen2.5:7b

# llama.cpp (build with SONDER_WITH_LLAMA_CPP=ON)
sonder-infer serve --backend llamacpp --model-dir ~/models --model tiny.gguf

# Attach to an already running llama-server (or another OpenAI-compatible
# upstream) at the default http://127.0.0.1:8080; --model is required and must
# match an id in the upstream's /v1/models (llama-server --alias)
sonder-infer serve --backend llamaserver --model local-model

# Let serve start and supervise llama-server (spawn mode): the executable is
# required, and every --llamaserver-arg is one argv entry passed verbatim
sonder-infer serve --backend llamaserver --model local-model \
  --llamaserver-mode spawn --llamaserver-executable /opt/llama.cpp/llama-server \
  --llamaserver-arg --model --llamaserver-arg /models/model.gguf \
  --llamaserver-arg --alias --llamaserver-arg local-model

# Typed launch profile (llamaserver profile shown): the file names the backend,
# the served model id and the model settings. It has no executable key, so the
# llama-server path, timeouts, restart policy and TLS still come from the usual
# options (see integration/launch-profiles.md)
sonder-infer serve --profiles profiles.json --profile my-profile \
  --llamaserver-executable /opt/llama.cpp/llama-server
```

For `llamaserver`, `serve` checks the options before anything binds (see the
Options table below for the spawn rules). An attach URL on a non-loopback host needs `"allow_remote":
true` in the JSON config and an `https://` URL
(`src/backends/llamaserver/llamaserver_backend.cpp:219`). Spawn, restart,
generic OpenAI mode and the config keys are documented in
[integration/llama-server.md](integration/llama-server.md).

The CLI (`tools/sonder-infer`) dispatches the `serve` subcommand to
`sonder::inference::server::serve_main(args, out, err)` from
`<sonder/inference/server.hpp>`, and builds its backends through the same
shared `make_backend()` factory. Embedding hosts can run the same server in process with
`sonder::inference::server::Server` (`ServerOptions`, `start()`, `port()`,
`stop()`); `ServerOptions::backend_instance` accepts a backend the host built
itself.

### Options

| Option | Default | Notes |
| --- | --- | --- |
| `--host HOST` | `127.0.0.1` | A non-loopback host requires `--token-file` (exit 2 otherwise). Loopback means `localhost`, `::1` / `[::1]` or an IPv4 literal in 127.0.0.0/8; a DNS name that merely starts with `127.` is not loopback. |
| `--port N` | `11437` | `0` picks an ephemeral port; the ready file and banner show it. |
| `--backend mock\|ollama\|llamacpp\|llamaserver` | env `SONDER_INFER_BACKEND` | Required, except with `--profile` (the profile names its backend). A backend this build does not include is a usage error (exit 2), checked before anything binds; `sonder-infer backends` lists what the build has. |
| `--model ID` (repeatable) | env `SONDER_INFER_MODEL` | The first model is the default and also answers to `default`. The mock backend serves `mock` when no model is given; other backends require a model (the error points to `sonder-infer models --backend X`). With `--profile`, `--model` may only repeat the profile's name, which is the served model id. |
| `--ollama-url URL` | env `SONDER_OLLAMA_URL`, then `OLLAMA_HOST` | `OLLAMA_HOST` values such as `0.0.0.0` or `host:port` are normalised (wildcards become `127.0.0.1`, the port defaults to 11434). |
| `--ollama-allow-remote` | off | Allows a non-loopback Ollama host. `sonder-infer` refuses plain `http://` to a non-loopback host with this flag (exit 2), so a remote Ollama needs an `https://` URL; see [TLS to an upstream](#tls-to-an-upstream). |
| `--model-dir DIR` (repeatable) | none | llama.cpp model directories. |
| `--device ID` | `cpu` (empty) | Device the models load on. For `llamacpp`, `gpu:0` offloads to the GPU. Every backend reports it as the model's device id in telemetry and health, so it is accepted with any backend and with `--profile`. |
| `--gpu-layers N` | `-1` (all) | `llamacpp` only: layers offloaded on a `gpu:*` device; `-1` or 0 to 100000. |
| `--context-length N` | unset keeps the backend default of 4096; `0` is the model's training context | `llamacpp` only; 0 to 4194304. Applies to every loaded model, but an embedding/rerank model (GGUF declares a pooling type) is clamped to its `n_ctx_train` with a `context_clamp:` warning in the log. |
| `--moe-experts cpu\|gpu` | `gpu` | `llamacpp` only. `cpu` keeps the mixture-of-experts expert tensors in system RAM while attention stays on the GPU; `gpu` leaves placement to `--gpu-layers`. |
| `--tensor-override P=D` (repeatable) | none | `llamacpp` only. Places tensors whose name matches regex `P` on device `D` (`cpu`, or a llama.cpp device such as `Vulkan0`). The split is at the last `=`. |
| `--batch-size N` | `512` | `llamacpp` only; 1 to 4194304. Maximum prompt tokens per decode call. |
| `--ubatch-size N` | llama.cpp's 512, capped at `--batch-size` | `llamacpp` only; 1 to 4194304, and not above `--batch-size`. Also bounds the chunked-prefill slice interleaved with decode tokens when `--slots > 1`. |
| `--prefill-budget-busy N` | `0` (no extra cap) | `llamacpp` only; 0 to 4194304. Busy-time prefill budget: the most prompt tokens the batch worker packs into one step while any slot is decoding (`--slots > 1`), named after the `--prefill-budget-busy` of upstream llama.cpp PR #30992 (not in the pinned llama.cpp). It caps the 256-token fallback chunk, the chunk sized from the 50 ms interactive ITL target, the 32-token minimum mixed chunk and the starvation floor. Steps with no decoding slot and single-request decode are unaffected. Smaller values shorten the decoding stream's longest gap (about decode step + N / prefill rate) and lengthen a concurrent prompt's wait. Launch-profile key `prefill_budget_busy`. See [Mixed-step prefill](#mixed-step-prefill). |
| `--cache-type-k T`, `--cache-type-v T` | `f16` | `llamacpp` only. One of `f16`, `f32`, `bf16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl`, `f8_e4m3`, `q2_0`, `pq2_0`/`pq2_0m` (extended types require backend header support). A quantized V cache needs flash attention `on` or `auto`. Asymmetric `q8_0`/`q4_0` is supported for tight VRAM budgets. |
| `--flash-attn auto\|on\|off` | `auto` | `llamacpp` only. |
| `--threads N` | auto | `llamacpp` only; CPU thread count (`1` to `256`). |
| `--no-mmap` | off | `llamacpp` only. Disable GGUF memory-mapping (direct read). |
| `--no-kv-unified` | off | `llamacpp` only. Disable the unified KV cache buffer across slots. |
| `--no-prefix-cache` | off | `llamacpp` only. Disable multi-slot prompt KV prefix reuse across turns. |
| `--slots N` | `1` | `llamacpp` only; cached KV sequence slots (`1` to `16`). When `N > 1`, enables continuous batching and chunked-prefill interleaving across concurrent requests. |
| `--spec-type TYPE` | `none` | `llamacpp` only. In-process speculative decoding: `none`, `auto`, `ngram`, `ngram-mod`, `draft-mtp`, or `suffix` (Arctic-style bounded suffix-tree matcher over prompt+output and cross-request session ring buffer; zero extra VRAM). With `draft-mtp`, long verbatim suffix matches (`>= 6` tokens) automatically burst-escalate through the suffix matcher. |
| `--spec-draft-max N` | `0` (mode default) | `llamacpp` only; max draft tokens per speculative step (`0` to `64`). |
| `--moe-cache-mib N` | `0` (off) | `llamacpp` only; dynamic ClassLRU MoE expert VRAM cache in MiB (`0` to `262144`) for CPU-offloaded MoE models (also the `moe_cache_mib` field of a `llamacpp` launch profile). Leave unset/`0` when the model already fits 100% in VRAM to avoid graph-splitting overhead. |
| `--moe-cache-cpu-share F` | unset | Rejected on the direct `llamacpp` backend (no execution consumer); configure `moe_cache_cpu_share` in a `llamaserver` launch profile or spawn JSON args. |
| `--cache-ram-mib N` | `0` (off) | `llamacpp` only; bounded L2 host-RAM Radix prefix KV/SSM state cache in MiB (`0` to `65536`) with strict global LRU eviction before allocation. Retains evicted VRAM slot prefixes for fast restore on later cache misses. |
| `--mmproj PATH` | none | `llamacpp` only; multimodal projector GGUF path (`libmtmd`, when built with `SONDER_WITH_MTMD`) for evaluating inline base64 image blocks on the direct `llamacpp` backend. |
| `--mlock` | off | `llamacpp` only. Lock model weights in RAM (`LlamaCppBackendOptions::use_mlock`). |
| `--no-prefix-coalesce` | coalescing on | `llamacpp` only. Do not coalesce simultaneous cold shared-prefix prefills (only matters with `--slots > 1` and the prefix cache on). The coalescing limits (`min_coalesce_prefix_tokens`, `max_followers_per_producer`, `max_coalesce_wait_ms`) stay internal. |
| `--checkpoint-spacing-tokens N`, `--checkpoint-dense-spacing-tokens N` | `2048`, `1024` | `llamacpp` only; 64 to 1048576. Context checkpoint spacing in tokens for attention-only models and for hybrid/recurrent models. |
| `--checkpoint-max-per-slot N` | `8` | `llamacpp` only; 1 to 64. Checkpoints kept per slot. |
| `--spec-route-rule RULE` (repeatable) | none | `llamacpp` only. Per-route / per-task-class speculation rule `<selector>=<policy>`, at most 256 characters. The rule grammar is checked by the backend at startup (`ParseSpecRule`); a bad rule exits 2 in a build that has `llamacpp`. |
| `--spec-batch` | off | `llamacpp` only. Opt-in bounded small-batch concurrent linear speculation across decode slots. |
| `--spec-batch-max-slots N` | `4` | `llamacpp` only; 1 to 16. Decode slots eligible for concurrent speculation. |
| `--spec-batch-max-aggregate-draft-tokens N` | `16` | `llamacpp` only; 0 to 1024 (0 = the default 16). Draft tokens verified across all concurrent slots per step. |
| `--embed-batch-tokens N` | `2048` | `llamacpp` only; 0 to 4194304 (0 = auto). Embedding/rerank batch token budget. |
| `--embed-max-sequences N` | `16` | `llamacpp` only; 0 to 64 (0 = auto). Sequences packed per embedding/rerank forward pass. |
| `--lora-root DIR` (repeatable) | the `--model-dir` directories | `llamacpp` only. Directories a LoRA adapter file must live under; the backend checks the paths when an alias is first loaded. |
| `--lora-alias A=BASE=PATH[@SCALE]` (repeatable) | none | `llamacpp` only. Serve model id `A` as base model `BASE` with the LoRA adapter at `PATH` applied at `SCALE` (0 to 4, default `1.0`). Also pass `--model A`: the alias is served only when it is a registered model id. Text after the last `@` that looks like a scale (empty, digits, sign, `.`, `e`, `nan`, `inf`) must be a finite number in range or the flag is a usage error; any other `@` stays in the path (`D:/x@y/a.gguf`). Repeat the alias to stack adapters in order; the same alias with a different base is an error. Alias syntax, scales and duplicate aliases are validated by the backend at startup. |
| `--graph-telemetry-sample-every N` | `1` | `llamacpp` only; 1 to 1000000. At `--telemetry-level deep`, sample every Nth graph eval for `backend.layer.timing` / `backend.operator.activity`. Ignored below `deep`. |
| `--no-graph-telemetry-timings` | timings on | `llamacpp` only. At `deep`, count layers and operators without timing each node. |
| `--chat-template-engine legacy\|auto\|jinja` | `legacy` | `llamacpp` only. Chat template renderer. `legacy` uses llama.cpp's built-in matcher and falls back to Jinja at load when the template is not matched. An explicit value does not beat `SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE`: that variable still overrides a `legacy` value. |
| `--chat-template-file PATH` | none | `llamacpp` only. Jinja template source file that overrides the GGUF template (read at model load, 256 KiB cap; a missing file shows up only then). |
| `--native-tools` | off | `llamacpp` only. Advertise backend `tool_calling` and render/parse tools natively. Leaving it out does not switch off `SONDER_LLAMACPP_NATIVE_TOOLS`. |
| `--tool-call-format auto\|hermes` | `auto` | `llamacpp` only. Native tool-call format. |
| `--tool-grammar lazy\|forced\|off` | `lazy` | `llamacpp` only. Template tool grammar mode. |
| `--llamaserver-config PATH` | none | `llamaserver`: JSON config (mode, URL or executable, `args`, timeouts, guards including `spill_guard.uma_mode` (`true`\|`false`\|`"auto"`), opt-in `adaptive_speculation`, and a `tls` object); keys are in [integration/llama-server.md](integration/llama-server.md) and [GPU_SUPPORT.md](GPU_SUPPORT.md). An unreadable or invalid file is a usage error. |
| `--llamaserver-mode attach\|spawn` | `attach` (`spawn` under a llamaserver profile) | Overrides the config's `mode`. |
| `--llamaserver-url URL` | `http://127.0.0.1:8080` | Attach upstream URL. Refused with a single spawn `--profile`; permitted for multi-profile `llamaserver` attach mode. |
| `--llamaserver-executable PATH` | none | `llama-server` binary; required in spawn mode. |
| `--llamaserver-arg ARG` (repeatable) | none | One spawn argv entry per occurrence, passed verbatim; replaces the config's `args`. May not set `--host` or `--port`. Refused with `--profile`. |
| `--warmup-file PATH` | none | `llamaserver` only (usage error otherwise): JSON of prefix messages replayed to warm the upstream's prompt cache. |
| `--profiles PATH` | none | JSON file of typed launch profiles; needs `--profile` or `--all-profiles`. See [launch profiles](integration/launch-profiles.md). |
| `--profile NAME` (repeatable) | none | Serve one or more profiles from `--profiles`: the first is the default model id and sets the backend (`llamaserver` or `llamacpp`). Duplicate names and mixed incompatible backends are usage errors (exit 2). `--backend`, if given, must equal the profile backend. Multi-profile `llamacpp` shares backend context/KV/GPU-layer options (refusing conflicting values), binds each profile's GGUF path, and validates aggregate co-residency VRAM across active offloading profiles (respecting `--lazy-models` and `--max-resident-models`). Multi-profile `llamaserver` works in attach mode (or spawn mode only when profiles share the same GGUF and launch args, differing only in name/sampling); spawning multiple distinct GGUFs requires `--llamaserver-mode attach` or separate `serve` instances. Under any profile `--gpu-layers`, `--context-length`, `--llamaserver-arg`, and the llama.cpp context flags (`--batch-size`, `--ubatch-size`, `--cache-type-k`, `--cache-type-v`, `--flash-attn`) are refused: set the profile's typed fields instead. A llamaserver profile also refuses `--moe-experts`, `--tensor-override`, and a config file setting `args`. |
| `--all-profiles` | off | Serve every profile in `--profiles` sharing the primary profile's backend (or explicit `--backend`). Mutually exclusive with `--profile`; requires `--profiles`. |
| `--vram-budget-mib N` | the profile's `vram_budget_mib`, else detected device VRAM minus 1536 MiB | Budget for the profile's (or multi-profile aggregate) VRAM fit check; 1 to 16777216; wins over the profile's value. `--profile` / `--all-profiles` only. |
| `--allow-overcommit` | off | Start even when the single-profile or aggregate co-residency VRAM estimate exceeds the budget or cannot be made. `--profile` / `--all-profiles` only. |
| `--token-file PATH` | none | Bearer token (one line). Read once, kept in memory, never logged. A warning is printed when the file is readable by group or others. |
| `--cors-origin ORIGIN` (repeatable) | none | Exact-match browser origin, allowed on every route. Must be a serialized origin as browsers send it: lowercase `scheme://host[:port]`, no path, trailing slash, query or wildcard (exit 2 otherwise). |
| `--no-default-cors` | off | Drops the default origin list. |
| `--telemetry-level off\|metrics\|standard\|deep` | `standard` | `deep` is the only level that installs the ggml graph callback of the direct `llamacpp` backend and emits `backend.layer.timing` / `backend.operator.activity` (no request text); below `deep` nothing is installed and the cost is unchanged. Tune it with `--graph-telemetry-sample-every` and `--no-graph-telemetry-timings`; events are listed in [TELEMETRY.md](TELEMETRY.md#layer-and-operator-telemetry-deep). |
| `--stage-profiling` | off | Per-request stage timing events (`TelemetryOptions::enable_stage_profiling`); unprofiled runs read no extra clocks. Refused with `--backend remote-mock` (the worker protocol rejects per-request profiling). |
| `--token-probability-top-k N` | `5` | 0 to 10. Alternatives recorded per sampled token in `inference.sampling.candidates`; 0 disables candidate events and the backend probability probe. See [TELEMETRY.md](TELEMETRY.md). |
| `--native-token-probabilities` | off | Opt in to the native `llamacpp` post-sampling probability probe at `standard` level (reads full-vocabulary logits on the CPU, so it gives up GPU sampling). `deep` enables it regardless. |
| `--token-candidates-stride N` | `1` | 0 to 1000000 (0 is read as 1). Emit candidates for every Nth probability-bearing token. |
| `--token-candidates-max-events N` | `256` | 0 to 1000000 (0 = no cap). Candidate events per request. |
| `--telemetry-buffer N` | `8192` | Retained events for resume, per sequence stream (1 to 1048576): the main stream and the periodic `*.sample` stream each keep this many, so samples never evict lifecycle events and the reverse. Each retained window is contiguous. The default per-subscriber queue holds a whole replay (`2 x N`). |
| `--telemetry PATH` | none | Also write JSONL to `PATH` (`-` for stderr). |
| `--capture-text` | off | Include generated text in token events (same as `--text-capture on`). Requires `--token-file`. |
| `--text-capture off\|on\|full` | `off` | Telemetry [text capture policy](TELEMETRY.md#text-capture-policy): `on` adds generated text to token events, `full` also the prompt to `request.started`. Environment default `SONDER_INFER_TEXT_CAPTURE`; the flag wins; an invalid value is a usage error. `on` and `full` require `--token-file`, and the startup log warns plainly. `--capture-text` with `--text-capture off` is a usage error. |
| `--max-connections N` | `64` | A warning is printed when it plus 32 exceeds the open-file limit (`ulimit -n`). |
| `--max-body-bytes N` | `4194304` | |
| `--shutdown-grace-ms N` | `5000` | |
| `--stream-keepalive-ms N` | `15000` | 0 to 600000 (0 = off). SSE `: keep-alive` comment interval during long prefill or idle waits. |
| `--no-keep-alive` | keep-alive on | Close every HTTP connection after one response. Conflicts with `--keep-alive-timeout-ms` and `--max-keep-alive-requests`. |
| `--keep-alive-timeout-ms N` | `15000` | 1 to 3600000. Idle time before a kept-alive connection closes. |
| `--max-keep-alive-requests N` | `256` | 1 to 1000000. Requests served on one persistent connection. |
| `--heartbeat-ms N` | `15000` | 1 to 600000. Heartbeat interval on idle telemetry streams. |
| `--max-subscribers N` | `8` | 1 to 4096. Concurrent telemetry streams (SSE and NDJSON). |
| `--subscriber-queue N` | `0` | 0 to 1048576. Events queued per telemetry subscriber before it is dropped as slow; 0 = twice `--telemetry-buffer`. |
| `--ready-file PATH` | none | Written atomically once the socket **listens** (models may still be loading: poll health for 200): `{"url","pid","instance_id","api_version":1}`. Removed when `serve` returns, after a failed start as well as after a clean shutdown. A process killed outright (second signal, SIGKILL) leaves it behind: check that `pid` is alive. On Windows the rename can leave a handle with delete access on the file for a few milliseconds after it appears (longer under CPU load), so a reader that opens it without `FILE_SHARE_DELETE` (the C runtime and `std::ifstream` default) may get a sharing violation on its first attempt: retry the open. |
| `--mock-delay-ms N` | `0` | Mock per-token delay. |
| `--lazy-models` | off | Register the models at startup and load each on its first request (see [Model residency](#model-residency)). |
| `--model-idle-ttl S` | `0` (never) | Unload a model no request has used for `S` seconds (0 to 2592000); the next request loads it again. |
| `--max-resident-models N` | `0` (no cap) | Keep at most `N` models loaded (0 to 4096), evicting the least recently used idle one. |
| `--log-format text\|json` | `text` | Banner, access log and diagnostics on stderr. |
| `--scheduler automatic\|gate\|account\|off` | `automatic` | Engine scheduling, see [Scheduling](#scheduling). `automatic` gates in-process backends per token and only admits and accounts remote-process backends (llamaserver, ollama); `off` disables the scheduler and the logical KV pool. |
| `--kv-pool-tokens N` | `65536` | Logical KV pool size in tokens (16 to 16777216, rounded up to 16-token blocks). |
| `--kv-eviction-policy priority\|lru` | `priority` | KV block eviction policy (`SchedulingOptions::kv_eviction_policy`). `priority` keeps higher-priority blocks; `lru` evicts the least recently used. |
| `--spill-preemption` | off | Enable cost-aware spill preemption (`SchedulingOptions::enable_spill_preemption`): a preempted request spills to a checkpoint instead of recomputing when spill plus restore is cheaper. `llamacpp` only (other backends cannot suspend and restore KV state). Conflicts with `--scheduler off`. Over HTTP a spilled request ends in 503 `preempted`: the server does not resume the checkpoint. |
| `--spill-min-tokens N` | `1024` | 1 to 16777216. Smallest request considered for spilling. Needs `--spill-preemption`. |
| `--kv-bytes-per-token N` | `4096` | 1 to 16777216. KV size per token used by the spill cost model. Needs `--spill-preemption`. |
| `--prefill-tokens-per-sec F` | `2000` | Greater than 0, at most 1e9. Recompute speed used by the cost model. Needs `--spill-preemption`. |
| `--spill-bandwidth-mib-per-sec F`, `--restore-bandwidth-mib-per-sec F` | `4096` each (4 GiB/s) | Greater than 0, at most 1e7. Spill and restore bandwidth used by the cost model. Need `--spill-preemption`. |
| `--pin-enable-thinking on\|off` | none | Sent as `chat_template_kwargs.enable_thinking` (llama-server) / `think` (ollama) on every chat request. See [Thinking control](#thinking-control). |
| `--pin-reasoning-effort E` | none | Same for `chat_template_kwargs.reasoning_effort` (1 to 64 of `[A-Za-z0-9._-]`). |
| `--pin-mode override\|default` | `override` | `override` preserves today's behavior and replaces conflicting request thinking fields with a warning; `default` fills only unset `enable_thinking` and `reasoning_effort` fields, so explicit request values win. |
| `--pin-reasoning-budget N` | none | Fills an unset `reasoning_budget_tokens` value. `N` is an integer greater than or equal to `-1`; it never overrides a request or header value. |
| `--pin-reasoning-budget-message TEXT` | none | Fills an unset `reasoning_budget_message` value. The UTF-8 value is at most 512 bytes and never overrides a request value. |
| `--max-concurrent-subagent N` | unlimited (`0`) | Maximum running `subagent` requests; `0` preserves today's unlimited behavior. |
| `--max-concurrent-background N` | unlimited (`0`) | Maximum running `background` requests; `0` preserves today's unlimited behavior. |
| `--max-queue-per-class N` | unlimited (`0`) | Maximum queued requests for each priority class; over-capacity requests receive 429 with `Retry-After: 1`. |
| `--priority-admission auto\|on\|off` | `auto` | Enable class-ordered admission. `auto` enables it only when a nonzero class concurrency or queue cap is configured; `on` always enables it; `off` bypasses it, including configured caps. |
| `--backend-capacity N` | `0` | Explicit concurrent backend-request limit when priority admission is enabled. `0` uses the backend's advertised capacity; an unknown capacity stays ungated. This flag alone does not enable admission. |

The `llamacpp`-only options (`--gpu-layers`, `--context-length`,
`--moe-experts`, `--tensor-override`, `--batch-size`, `--ubatch-size`,
`--prefill-budget-busy`, `--cache-type-k`, `--cache-type-v`, `--flash-attn`,
`--threads`, `--no-mmap`,
`--no-kv-unified`, `--no-prefix-cache`, `--slots`, `--spec-type`,
`--spec-draft-max`, `--moe-cache-mib`, `--moe-cache-cpu-share`,
`--cache-ram-mib`, `--mmproj`, `--mlock`, `--no-prefix-coalesce`,
`--checkpoint-*`, `--spec-route-rule`, `--spec-batch*`, `--embed-*`,
`--lora-root`, `--lora-alias`, `--graph-telemetry-*`) are a usage error with any
other backend, so a setting is never silently ignored. For `llamaserver` put
the equivalent llama-server flags in the config's `args`, or use a profile.

`--key=value` is accepted as well as `--key value`. Exit status: 0 after a
clean shutdown, 1 on a runtime error (for example the port is in use; the
message suggests `--port 0`), 2 on a usage error.

As soon as the socket listens, stderr shows `listening on <url>` (for a
wildcard bind: `listening on 0.0.0.0:PORT (all interfaces; local URL
http://127.0.0.1:PORT)`) and `loading models on <backend>: …`. Once the models
are loaded, the banner (`ready on <url>`) lists the auth mode, the CORS
origins, the backend and models, and the discovery, SSE and NDJSON URLs. With
the mock backend it adds `MOCK BACKEND - synthetic output, not a quality or
performance signal`. The access log writes one line per request: time,
method, path without the query, status, milliseconds and the request id
(`X-Sonder-Request-Id`; for chat this is the engine request id). It never
logs bodies or header values. A request whose client disconnected is logged
with status 499.

Access-log and diagnostic lines never wait for stderr. The thread that
produces a line (a request thread or the accept thread) puts it in a bounded
queue and carries on; one logger thread writes the queue, in order. A stderr
that stalls (a console that stopped scrolling, a pipe nobody reads, a
saturated disk) therefore delays log lines, not requests or new
connections. The queue holds 4096 lines (`ServerOptions::log_queue_capacity`;
there is no command-line flag). While it is full, new lines are dropped and
counted: health reports the count as `log.dropped`, and once the sink takes
lines again the log shows `sonder-infer serve: warning: log queue full; N
lines dropped` (with `--log-format json`, the same text as the `message` of a
`warning` line), on the first drop and then at most every 10 s, with a last
one at shutdown (ending in `(total at shutdown)`) for drops not reported
yet. The lines are in order among
themselves, but not relative to the lines `serve` writes directly (the
`listening`, `ready` and shutdown lines). When the server stops it writes
what is queued, waiting at most `--shutdown-grace-ms` (at least 100 ms) for a
blocked sink before it gives up on it and counts the remaining lines as
dropped. The lines `serve` writes directly are not queued: a stderr that is
still blocked at that point holds `serve` at the line it is writing.

Queued lines exist only in memory until the logger thread writes them, so
they are lost when the process ends without a clean shutdown: a crash,
`std::terminate`, `TerminateProcess` or SIGKILL, and the second SIGINT/SIGTERM
that exits immediately (see below). Up to `log_queue_capacity` lines can be
lost that way, and they are the newest ones: the access lines of the last
requests before a crash are the ones most likely missing from the log. With a
stderr that keeps up the queue is nearly always empty, so the loss is then at
most the few lines in flight.

### Mixed-step prefill

With `--slots > 1` the `llamacpp` batch worker packs one decode token per
decoding slot and a chunk of any waiting prompt into the same step
(`PlanLatencyAwareBatchStep` in `src/backends/llamacpp/batch_scheduler.hpp`).
The chunk size per step is chosen as follows:

- No decoding slot: the full `min(--batch-size, --ubatch-size)`.
- A decoding slot with an ITL target (an `interactive` request gets an
  implicit 50 ms target) and a calibrated step-cost estimate: the chunk that
  fits 90 % of the target, but at least 32 tokens while decode alone stays
  under the target. The step-cost model has no fixed mixed-step overhead,
  so without that minimum one interactive decode held a 4.1k-token prompt
  to about 3 tokens per step (about 100 tok/s, 37-55 s to first token;
  NAT-11). If decode alone already exceeds the target, the step stays
  decode-only and the prompt advances only through the starvation floor
  (32 tokens once it has waited 150 ms, or 500 ms for non-interactive).
- Otherwise (no ITL target, or not yet calibrated): 256 tokens.

`--prefill-budget-busy N` caps every one of these chunks while a slot is
decoding. Measured on an RTX 5070 Ti (Bonsai 27B, about 14 ms per decode
step and 1.2-1.45k prompt tok/s), a 256-token chunk gives the decoding
stream about 190 ms gaps and a 128-token chunk about 122 ms.

### Startup and shutdown

`start()` binds the socket, builds the engine (so `engine.started` carries
`server {host, port, api_version}`), starts accepting (health reports
`starting`, other routes answer 503 `not_ready`), writes the ready file,
registers the backend and loads the models, then reports `ready`. A model
that fails to load stops the server with exit 1. No lock is held across
backend I/O, so health keeps answering 503 `starting` while a model loads
(an Ollama `/api/show` that hangs, for example).

### Model residency

By default every `--model` loads during `start()`, before `ready`, and stays
loaded until shutdown, exactly as before these options existed. Three
options change that; none is on unless the operator sets it:

- `--lazy-models` registers the models at startup (id, backend, default flag;
  no backend I/O) and reports `ready` at once. Each model loads on its first
  chat request; concurrent first requests wait for the same load instead of
  starting their own. A model that cannot load fails the requests that
  needed it (404 `model_not_found` when the backend does not know it, 503
  `not_ready` otherwise; nothing was executed) instead of failing the
  start. `/v1/models` and `/v1/sonder/identity` never load a model: identity
  for a model that has never loaded is `null` with a `reason`.
- `--model-idle-ttl S` unloads a model once no request has used it for `S`
  seconds (`model.evicted` with `reason: "idle_ttl"`, then `model.unload`).
  The next request loads it again.
- `--max-resident-models N` keeps at most `N` models loaded: loading another
  evicts the least recently used idle one first (`reason: "max_resident"`).
  Without `--lazy-models`, only the first `N` models load during start.

A request in flight pins its model from before the load until the response
is finished: an idle TTL or the cap never unloads a pinned model. The cap is
therefore soft: pinned models alone can exceed it until they are released.
Health reports the state of each model and the totals (see below); the
residency options add a `residency:` line to the text banner and a
`residency` field to the JSON `ready` log line (both omitted with the
defaults).

A shutdown request while models load abandons the start after the backend
call in progress returns (the backend's own timeout bounds it; for Ollama
metadata calls that is at most 60 s), then drains as below and exits 0.
Health reports `draining` meanwhile. The first SIGINT/SIGTERM restores the
default signal action, so a second one exits immediately at any point.
`Server::stop()` is safe from any thread, also while `start()` runs; `start()`
then returns `cancelled`.

On SIGINT or SIGTERM (or `request_shutdown()`):

1. Health reports 503 `draining`; new chat requests get 503 `not_ready`.
   A multi-endpoint router reads this as "nothing executed"; see
   [integration/federation-worker-contract.md](integration/federation-worker-contract.md).
2. The listener closes; idle connections that have not sent a request close.
3. In-flight requests get `--shutdown-grace-ms`, then are cancelled (a
   streaming client then sees `finish_reason: "cancelled"`).
4. The engine stops: `engine.stopped`, plus a final `telemetry.dropped` if the
   bus dropped anything.
5. Telemetry streams deliver what they hold and close.
6. The access log drains: the queued log lines are written, waiting at most
   `--shutdown-grace-ms` (at least 100 ms) for a blocked stderr; lines still
   unwritten then are dropped. The process exits 0.

### TLS to an upstream

Status 2026-11-20. The listener is plain HTTP. `https://` upstreams need a
build configured with `-DSONDER_WITH_TLS=ON`, which is OFF by default. The
trust model, the build option and the `llamaserver` `tls` config keys are in
[integration/tls.md](integration/tls.md); the build steps and a remote-Ollama
setup are in [SETUP.md](SETUP.md). To put TLS in front of `serve` itself, use a
reverse proxy (also [SETUP.md](SETUP.md)).

## Security

- Loopback by default. A non-loopback bind needs `--token-file`; the server
  warns that the token then travels in cleartext, because there is no TLS
  server in v1. Put a TLS-terminating proxy in front for remote use.
- With a token, every route except the CORS preflight (`OPTIONS`) requires
  `Authorization: Bearer <token>`, compared in constant time. Otherwise 401
  with `WWW-Authenticate: Bearer`.
- DNS-rebinding defence: on a loopback bind the `Host` header must name
  `127.0.0.1`, `localhost` or `[::1]` (any port); anything else, including a
  missing `Host` or `0.0.0.0`, is 403 `forbidden_host`.
- CORS is an exact-match allowlist. The default origins are Observatory's dev
  server, preview and Tauri shells: `http://127.0.0.1:5173`,
  `http://localhost:5173`, `http://127.0.0.1:4173`, `http://localhost:4173`,
  `tauri://localhost`, `http://tauri.localhost`. Because every Vite project
  and every Tauri app shares these origins, **the defaults only reach the
  read-only GET routes**. `POST /v1/chat/completions` from a browser needs an
  explicit `--cors-origin` or a configured token. An `Origin` that is present
  and not allowed gets 403 `forbidden_origin` (without CORS headers).
  Requests without `Origin` are unaffected.
- Telemetry is content-free unless `--text-capture on|full` (or the legacy
  `--capture-text`) is set, which requires a token and is announced as
  `text_capture: "on"` or `"full"` in discovery. A request opts out with
  `X-Sonder-No-Capture: 1`.
- Nothing secret is logged: the access log omits bodies and header values.

## Common behaviour

Every response carries `X-Sonder-Inference-Api: 1`, `Cache-Control: no-store`,
`X-Sonder-Request-Id`, and either `Connection: keep-alive` (plus `Keep-Alive:
timeout=…, max=…` on eligible HTTP/1.1 exchanges) or `Connection: close` (on
streams, pre-dispatch and framing/transport errors, HTTP/1.0, client
`Connection: close`, shutdown, `--no-keep-alive`, or at
`max_keep_alive_requests`). For an allowed `Origin`:
`Access-Control-Allow-Origin: <origin>`, `Vary: Origin` and
`Access-Control-Expose-Headers: X-Sonder-Inference-Api, X-Sonder-Request-Id,
Retry-After`. Normal JSON response bodies carry `"sonder": {"api_version":
1, ...}` so clients that cannot read response headers can still check the API
version. Anthropic error envelopes and SSE protocol event payloads follow the
Anthropic wire shape and are exempt from that additive metadata.

The preflight (`OPTIONS`) answers 204 with
`Access-Control-Allow-Methods: GET, POST, OPTIONS`,
`Access-Control-Allow-Headers: Accept, Authorization, Cache-Control,
Content-Type, Last-Event-ID, X-Sonder-Run-Id, X-Sonder-Parent-Request-Id,
X-Sonder-Agent-Id, X-Sonder-Task-Id, X-Sonder-Workload, X-Sonder-Priority,
X-Sonder-Deadline-Ms, X-Sonder-Reasoning-Budget, X-Sonder-No-Capture,
X-Sonder-Local-Only`
and `Access-Control-Max-Age: 600` (plus
`Access-Control-Allow-Private-Network: true` when the browser asks for it).

### Limits

| Condition | Response |
| --- | --- |
| Request line plus headers over 16 KiB, or more than 64 headers | 431 |
| Malformed request line or header, obsolete line folding, conflicting `Content-Length`, `Content-Length` with `Transfer-Encoding`, more than one `Host` header (RFC 9112 section 3.2) | 400 `malformed_request` |
| HTTP version other than 1.x | 505 |
| `POST` without `Content-Length`, or with a chunked body | 411 `length_required` |
| Body over `--max-body-bytes` (or over `min(--max-body-bytes, 65536)` on `POST /v1/sonder/plan`; checked before reading it) | 413 `payload_too_large` |
| Headers or body not received within 10 s | 408 `request_timeout` |
| At `--max-connections`, a new connection arrives while another has spent 500 ms or more without completing its request head | The oldest such connection gets 408 `request_timeout` and the new one is served (slow clients cannot hold every slot). Connections past their head are never evicted. |
| More than `--max-connections` open connections | 503 `overloaded`, `Retry-After: 1` |
| Priority-class queue is full (`--max-queue-per-class`) | 429 `overloaded`, `Retry-After: 1` |
| A queued request reaches its `deadline_ms` before upstream admission | 504 `deadline_exceeded`; no backend request was made |
| The OS refuses to start a chat request's disconnect-watcher thread (thread or memory limits) | 503 `overloaded`, `Retry-After: 1`; nothing was executed and only that request fails |
| The process is out of file descriptors (`EMFILE`) | 503 `overloaded` ("out of file descriptors") through a reserved descriptor; logged once per episode; the accept loop backs off instead of spinning |
| `Expect` other than `100-continue` | 417 `expectation_failed` (`param` `Expect`) |

`Expect: 100-continue` (curl sends it for bodies of 1 MiB and more) is
answered with `HTTP/1.1 100 Continue` once the request has passed every check
that does not need the body (Host, CORS, auth, route, 411, 413); a request
that fails one of them gets its error instead. HTTP/1.0 requests have
`Expect` ignored.

When the server answers before reading the whole request (401, 403, 404,
405, 411, 413, 417, 400/431 parse errors, 408), it half-closes and keeps
reading and discarding the rest of the request for up to 2 s and 16 MiB
(lingering close) before closing. Clients that write the whole body before
reading the reply (Python `urllib`) therefore receive the error instead of a
connection reset. The connection-cap 503 is sent from the accept thread,
usually before the request arrives, and lingers for up to 200 ms (ending
early after 100 ms without input, or as soon as the client closes). That
covers a client whose connect completes a Windows scheduler tick late, but a
client that sends a large body into a full server may still see a reset
there.

### Errors

Shape: `{"error": {"message", "type", "code", "param"}, "sonder": {"api_version": 1}}`.
`param` names the offending field or header when there is one, else `null`.
Invalid reasoning budget body values use 400 `invalid_json` and identify
`reasoning_budget_tokens`, `thinking_budget_tokens`, or
`reasoning_budget_message` in `param`. An invalid or duplicate budget header
uses 400 `invalid_correlation_header`, with `X-Sonder-Reasoning-Budget` in `param`.

How session failures map (`map_session_failure`): messages are validated
before the session runs (400 `invalid_messages`, `param` `messages`); a prompt
that can never fit the engine's KV pool is also 400 `invalid_messages`; a
sampler with no viable token is 400 `invalid_sampling`; a backend that refuses
a field ("… does not support logit_bias", as the Ollama backend does) is 400
`unsupported_parameter` with that field as `param`; any other refusal is 400
`invalid_request`. The 429 scheduler path is kept for forward compatibility
but is unreachable today: the request runtime clamps `max_new_tokens` to the
KV capacity and sets no sequence fingerprint, so the scheduler can only
reject with `never_fits` or `invalid_request`, both caller errors (400).

| Status | `type` | `code` |
| --- | --- | --- |
| 400 | `invalid_request_error` | `invalid_json`, `invalid_messages`, `unsupported_parameter`, `invalid_sampling`, `invalid_correlation_header`, `malformed_request`, `invalid_request` (bad `format` query, or the engine or backend refused a request parameter without naming it) |
| 401 | `authentication_error` | `unauthorized` |
| 403 | `permission_error` | `forbidden_origin`, `forbidden_host` |
| 404 | `not_found_error` | `model_not_found`, `not_found` |
| 405 | `invalid_request_error` | `method_not_allowed` (with `Allow`) |
| 408 / 411 / 413 / 417 / 431 / 505 | `invalid_request_error` | `request_timeout` / `length_required` / `payload_too_large` / `expectation_failed` / `request_header_fields_too_large` / `http_version_not_supported` |
| 429 | `rate_limit_error` | `overloaded` (the telemetry subscriber cap; also reserved for an engine scheduler rejection before execution, which the current request runtime cannot produce, see below), `Retry-After: 1` |
| 500 | `server_error` | `internal_error` |
| 501 | `not_implemented_error` | `not_implemented` |
| 503 | `service_unavailable` | `not_ready`: returned only before admission, nothing executed, safe to send elsewhere. `backend_unavailable`: the backend failed while executing, not safe to replay. `overloaded`: connection cap. `preempted`, `Retry-After: 1`: the request was suspended before it finished, either by the scheduler (priority admission or KV pressure; generate paths only) or physically under KV pressure (chat as well); the server has no resume path, so chat, completions and Responses return this error instead of a truncated reply, safe to retry. When the stream has already started it arrives as the usual mid-stream error event (`data: {"error":...}`, `event: error` on the Anthropic and Responses streams) and the stream never ends with `finish_reason` `"stop"` |

## Routes

### `GET /v1/sonder/health`

200 when ready, 503 while starting or draining.

```json
{"status":"ready","api_version":1,"version":"0.1.0","commit":"912503a…","abi_version":1,
 "instance_id":"tel-…","node_id":"host","process":{"pid":4242},"uptime_s":12.5,"synthetic":true,"auth_required":false,
 "backends":[{"name":"mock","available":true,"capabilities":["tokenization","streaming","deterministic"],"version":"mock-1"}],
 "models":[{"id":"mock:tiny","backend":"mock","default":true,"state":"resident","resident":true,"in_flight":0,
            "loads":1,"load_failures":0,"evictions":0,"idle_s":3.2,"model_instance_id":"…","file":null}],
 "queued_by_class":{"interactive":0,"subagent":0,"background":0},
 "residency":{"mode":"eager","idle_ttl_s":null,"max_resident":null,"registered":1,"resident":1,"loading":0,
              "unloading":0,"loads":1,"load_failures":0,"evictions":0},
 "telemetry":{"level":"standard","subscribers":0,"retained":42,"capacity":8192,"emitted":42,"dropped":0,
              "subscriber_dropped_events":0},
 "log":{"queued":0,"capacity":4096,"written":57,"dropped":0},
 "gpus":[{"id":"gpu:0","name":"NVIDIA GeForce RTX 5070 Ti","vendor":"nvidia","vendor_id":4318,
          "device_id":11269,"dedicated_total_mib":15995,"dedicated_free_mib":14200,"shared_total_mib":15826,
          "effective_vram_mib":15995,"effective_free_vram_mib":14200,"is_integrated_uma":false,
          "backend_hint":"cuda","source":"dxgi"}],
 "scheduler":{"mode":"automatic","active":true,
              "kv":{"scope":"logical","block_size_tokens":16,"total_blocks":4096,"free_blocks":4096,
                    "cached_blocks":0,"pinned_blocks":0,"shared_blocks":0,"sequences":0,
                    "prefix_hit_blocks":0,"avoided_prefill_tokens":0,"evictions":0},
              "counters":{"steps":0,"empty_steps":0,"prefill_tokens":0,"decode_tokens":0,
                          "active_sequences":0,"queued_sequences":0,"oldest_queue_age_ms":0,
                          "max_starvation_age_ms":0,"admission_kv_blocked":0,"lookahead_admissions":0,
                          "starvation_promotions":0,
                          "preemptions":{"kv_pressure":0,"priority":0,"recompute":0,"swap":0},
                          "batch_token_occupancy":0.0}},
 "sonder":{"api_version":1,"features":[],"pins":{"mode":"override"}}}
```

`backends[].available` and `version` come from the backend's `probe()`, run
once before `ready` and then every 2 s by a background refresher: health and
identity only read that cache and never wait on the backend (a hung Ollama
cannot stall them).
Top-level `gpus` (additive) reports the live host GPU inventory from
`enumerate_gpu_devices()` (DXGI on Windows, `amdgpu` sysfs and/or dynamic NVML
on Linux, enriched with dynamic Vulkan `VK_EXT_memory_budget`/ReBAR/driver
metadata, PCIe link gen/width and ASPM state when available), cached under a
2 s TTL so health polls never contend on GPU drivers. Additive GPU telemetry
fields (`pci_bus_id`, `driver_name`, `driver_build`, `rebar`,
`shared_memory_bytes`, `warp_size`, `matrix_cores`, `pcie`, `vulkan_heaps`,
`ggml_device`) are included whenever observed and omitted otherwise.
A backend that reports runtime observations (a spawned `llamaserver` child, or
a native `llamaserver` with `adaptive_speculation` enabled) adds
`backends[].runtime` with `gpu_memory` (Windows PDH, Linux `amdgpu-fdinfo`, or
NVML, honoring `uma_mode`), `context`, `warnings`, and (when live adaptive
speculation is active) `diagnostics.adaptive_speculation`
([vram-spill](integration/vram-spill.md), [GPU_SUPPORT.md](GPU_SUPPORT.md));
other backends' entries are unchanged.
`scheduler` (additive; numbers plus the `mode`/`scope` strings and the
`active` flag; no request ids, prompts or paths) reports the logical KV pool and the scheduler's live counters, which
were previously visible only to in-process tests. `mode` is the `--scheduler`
policy (`automatic`, `gate`, `account` or `off`); `active` is whether the
engine runs a scheduler. `kv` (a logical block pool, not device memory) and
`counters` are `null` when `active` is false: with `--scheduler off`, while
the server is starting or draining (no engine yet or any more), and when the
scheduling modules are not built; `mode` still names the configured policy
in those cases. The
object is present on the 503 responses too. A request that has just returned can still count in
`counters.active_sequences` for about one scheduler step, until the step
thread retires it. The block is cached for 1 s, so
polling never scans the KV block table more than once a second.
`counters.queued_sequences` is the scheduler's waiting list (requests that
passed admission and wait for KV or a batch slot, including preempted ones);
it is not `queued_by_class`, which counts admission tickets still waiting
for a slot before they reach the scheduler, so the two differ. Ages are
reported in milliseconds.
`telemetry.emitted` and `telemetry.dropped` are the bus counters;
`subscriber_dropped_events` counts events lost by slow live subscribers.
`log` (additive) describes the access-log queue: `queued` lines are waiting
for the logger thread (never more than `capacity`), `written` lines reached
the log sink and `dropped` lines were lost because the queue was full, the
sink failed, or shutdown gave up on a blocked sink. The "lines dropped"
report lines are counted in neither. A `dropped` that grows, or a `queued`
that stays at `capacity`, means stderr is not being read fast enough. Health
reads these counters without taking a lock, so it answers even while the log
sink is blocked. Without a log sink the three counters stay 0.
`sonder.features` is the backend capability list. For a llamaserver backend it
is exactly `["thinking","chat_template_kwargs","enable_thinking",
"reasoning_effort","reasoning_budget","prompt_cache_key","priority_classes"]`;
for the mock backend it is `[]`. `sonder.pins.mode` is `override` or `default`.
`fim` appears in `sonder.features`, in `backends[].capabilities` and as `capabilities.fim: true` while the
backend can serve fill-in-the-middle and a loaded model's vocabulary has FIM tokens (direct `llamacpp`
only; see [`POST /infill`](#post-infill-and-suffix-fill-in-the-middle)). Each `models[]` entry also carries
`capabilities`, an array, only when it is non-empty (currently only `["fim"]`, when that model's
vocabulary has the FIM prefix, suffix and middle tokens). The key is absent otherwise, including for a
model that has never loaded.

`process.pid` (additive) is the server's process id, and `models[].file`
(additive) is the basename of the GGUF file behind a model, or null: it is set
when the backend's descriptor for the loaded model has format `gguf` and a name
ending in `.gguf` (the direct `llamacpp` backend names a model after its file,
except a model loaded through a LoRA alias), and null for other backends, for an
alias and for a model that has never loaded. Health never carries a directory.
Both let an out-of-process observer on the same host, such as
[Sonder X-ray](https://github.com/Krilliac/Sonder-Xray), find this process and
match the model file views it sees in it to model ids. The same pid is in the
`--ready-file` document.

Model residency fields (additive; see [Model residency](#model-residency)):
`models[].state` is `unloaded`, `loading`, `resident` or `unloading` (evicted,
its handle still being released: `model.evicted` and `model.unload` have been
emitted once it reads `unloaded`, and a request for it waits for the release
before loading it again); `in_flight` counts the requests pinning the model
(including those waiting for its load);
`loads`, `load_failures` and `evictions` are cumulative; `idle_s` is the time
since the last request finished (null while pinned or not resident);
`model_instance_id` is null unless resident. A resident model's entry also carries `offload` (additive,
only when its backend reports it; the direct `llamacpp` backend does): `total_layers`, `gpu_layers`,
`first_gpu_layer`, `output_on_gpu`, `gpu_layers_requested`, `tensor_overrides` and `offload_source`, plus
`nextn_layers` (only when > 0: the last `nextn_layers` of `total_layers` are NextN/MTP blocks), and
`split_mode`, `main_gpu` and `devices` when known. The fields are those of `model.load.completed` in
[TELEMETRY](TELEMETRY.md), so a viewer that attaches after the event has left the ring still sees them.
`gpu_layers` counts transformer blocks on a GPU (not the output layer); `first_gpu_layer` equals
`total_layers` when none is offloaded; `gpu_layers_requested` is the count as passed to llama.cpp;
`tensor_overrides: true` means the layer split is approximate: a per-tensor override or the MoE host
cache is configured, or the device list holds the CPU beside a GPU. `gpu_layers` reports placement, not
memory, so a NextN block in the offloaded range counts even when its tensors are not loaded. `residency.mode` is `eager` or
`lazy`, `idle_ttl_s` and `max_resident` are null when off, and the counters
are totals over all models.

### `GET /metrics`

Prometheus text exposition format 0.0.4 endpoint (`Content-Type: text/plain;
version=0.0.4; charset=utf-8`). OpenMetrics (`application/openmetrics-text`)
is not served. Returns HTTP 200 in every server lifecycle
state (`starting`, `ready`, `draining`) so scrapers continue receiving
readiness and drain counters without dropping the scrape; subject to the exact
same loopback `Host`, read-only CORS, `OPTIONS` preflight, and `--token-file`
bearer-auth rules as `GET /v1/sonder/health` (non-`GET` methods return 405
with `Allow: GET, OPTIONS`).

Rendered from the same bounded `HealthSnapshot` used by `/v1/sonder/health`
(no backend I/O on the scrape path; scheduler/KV blocks reuse the 1 s cache).
Every metric family emits `# HELP` and `# TYPE` lines (`counter` or `gauge`):

- **Server & HTTP**: `sonder_inference_info`, `sonder_inference_ready`,
  `sonder_inference_uptime_seconds`, `sonder_inference_backend_available`,
  `sonder_inference_http_active_connections`,
  `sonder_inference_inflight_requests`,
  `sonder_inference_http_requests_total{status_class="2xx|4xx|5xx|other"}` (`other` is its own counter: 1xx/3xx and
  anything not in the three classes).
- **Admission & residency**:
  `sonder_inference_admission_queued_requests{priority_class="interactive|subagent|background"}`,
  `sonder_inference_residency_models{state="registered|resident|loading|unloading"}`,
  `sonder_inference_residency_loads_total`,
  `sonder_inference_residency_load_failures_total`,
  `sonder_inference_residency_evictions_total`,
  `sonder_inference_residency_admission_rejections_total`,
  `sonder_inference_residency_vram_bytes{kind="resident|reserved"}`,
  `sonder_inference_residency_ram_bytes{kind="resident|reserved"}`,
  `sonder_inference_model_resident{model,backend}`,
  `sonder_inference_model_in_flight{model,backend}`.
- **Scheduler & logical KV pool**: `sonder_inference_scheduler_active`; when
  the scheduler is active, also `sonder_inference_scheduler_steps_total`,
  `sonder_inference_scheduler_empty_steps_total`,
  `sonder_inference_tokens_total{stage="prefill|decode"}`,
  `sonder_inference_scheduler_active_sequences`,
  `sonder_inference_scheduler_queued_sequences`,
  `sonder_inference_scheduler_oldest_queue_age_seconds`,
  `sonder_inference_scheduler_max_starvation_age_seconds`,
  `sonder_inference_scheduler_admission_kv_blocked_total`,
  `sonder_inference_scheduler_lookahead_admissions_total`,
  `sonder_inference_scheduler_starvation_promotions_total`,
  `sonder_inference_scheduler_preemptions_total{reason="kv_pressure|priority|recompute|swap"}`,
  `sonder_inference_scheduler_batch_token_occupancy`,
  `sonder_inference_kv_block_size_tokens`,
  `sonder_inference_kv_blocks{state="total|free|cached|pinned|shared"}`,
  `sonder_inference_kv_usage_ratio`, `sonder_inference_kv_sequences`,
  `sonder_inference_kv_prefix_hit_blocks_total`,
  `sonder_inference_kv_avoided_prefill_tokens_total`,
  `sonder_inference_kv_evictions_total`.
- **Telemetry, log & grammar cache**:
  `sonder_inference_telemetry_subscribers`,
  `sonder_inference_telemetry_retained_events`,
  `sonder_inference_telemetry_capacity_events`,
  `sonder_inference_telemetry_events_emitted_total`,
  `sonder_inference_telemetry_events_dropped_total`,
  `sonder_inference_telemetry_subscriber_dropped_events_total`,
  `sonder_inference_log_queued`, `sonder_inference_log_capacity`,
  `sonder_inference_log_written_total`, `sonder_inference_log_dropped_total`,
  `sonder_inference_grammar_cache_entries`,
  `sonder_inference_grammar_cache_used_bytes`,
  `sonder_inference_grammar_cache_hits_total`,
  `sonder_inference_grammar_cache_misses_total`,
  `sonder_inference_grammar_cache_evictions_total`,
  `sonder_inference_grammar_cache_compile_failures_total`.

Advertised in `/.well-known/sonder-telemetry` under `links.metrics`.

### `GET /v1/models`

```json
{"object":"list","data":[{"id":"mock:tiny","object":"model","owned_by":"sonder-inference",
  "sonder":{"backend":"mock","default":true,"synthetic":true}}],
 "sonder":{"api_version":1,"features":[],"pins":{"mode":"override"}}}
```

`sonder.runtime` is added to a model only when its backend reports runtime
status (same object as `backends[].runtime` in health). It describes the
backend process, not the model handle, so it is reported whatever the
model's residency state (lazy, loading or evicted). Top-level `sonder.features` uses the
same exact backend list as health: the seven llama-server features above, or
`[]` for mock. Each model's `sonder.capabilities` (additive) is an array present only when
non-empty (currently only `["fim"]`, when the model's vocabulary has FIM tokens) and absent otherwise,
including for a model that has never loaded, as in health `models[].capabilities`.

With `--profile` or `--all-profiles`, every served model's `sonder` object
carries `profile` (context length, cache types, backend, capabilities,
estimated VRAM, plus `per_gpu_max_mib`, `prism_hadamard`, and
`requires_prism_runtime` when applicable), and the top-level `sonder` object
lists every profile of the file as `profiles` (marking every active served
profile `"served": true`). Both are additive and absent without a profile.
`context_length` follows a context the backend reduced at run time
(`configured_context_length` then keeps the profile's), and `capabilities`
lists only what this endpoint accepts (`upstream_capabilities` has the
upstream's `vision`/`tools`); see [launch profiles](integration/launch-profiles.md).

### `GET /v1/sonder/identity[?model=ID]`

```json
{"schema":"sonder.inference.identity/1","model":"mock:tiny","synthetic":true,
 "backend_identity":{"backend":"mock","model":"mock:tiny","model_digest":"<64 hex>","quantization":"none",
   "backend_version":"mock-1","tokenizer_digest":"<64 hex>","template_digest":"<64 hex>",
   "context_tokens":4096,"hardware":"mock backend on cpu:0 …; no inference is performed"},
 "reason":null,"sonder":{"api_version":1}}
```

`backend_identity` has exactly the nine keys of Sonder Runtime's
`BackendIdentity`. Digests are lowercase 64-hex SHA-256 and `context_tokens`
is greater than 0. When any value cannot be measured, `backend_identity` is
`null` and `reason` says why; nothing is fabricated.

- `mock`: digests of fixed descriptor strings (model name and format, the
  mock tokenizer, the generic chat template); `synthetic` is true. Synthetic
  identities must never satisfy identity-bound routing evidence.
- `ollama`: always `null` in v1. The Ollama API does not expose a measurable
  tokenizer digest, and a partial identity would fail `BackendIdentity`
  validation.
- `llamacpp`: returns a real, genuinely measured 9-key `backend_identity` once
  the model has loaded (`descriptor != nullptr`) and its GGUF supplies all
  required fields: streaming 64 KiB full-file SHA-256 (`model_digest`),
  single-pass canonical 12-key `tokenizer.ggml.*` SHA-256 (`tokenizer_digest`),
  raw `tokenizer.chat_template` SHA-256 (`template_digest`),
  `general.file_type` or dominant-tensor `quantization`, GPU+CPU `hardware`,
  and `context_tokens > 0`, cached in a bounded 16-entry `(path, file_size,
  mtime)` LRU cache with post-hash verification. Returns `null` with a clear
  `reason` (never fabricates a digest) when the model is unloaded/lazy, the
  file cannot be read, or required metadata (`backend_version`, tokenizer
  metadata, or `tokenizer.chat_template`) is missing.

`capabilities` (additive) is the same object as in health, with `fim` true only when this
model's vocabulary has the FIM prefix, suffix and middle tokens (false when the model has never
loaded).

Unknown model: 404 `model_not_found`.

### `GET /v1/sonder/node`

Phase 4 local node capability inventory (schema `sonder.inference.node/1`).
200 when ready, 503 while starting or draining; subject to the same loopback
`Host`, read-only CORS, and `--token-file` bearer-auth rules as
`/v1/sonder/health`.

```json
{"schema":"sonder.inference.node/1","node_id":"host","instance_id":"tel-…",
 "platform":"windows-x86_64","version":"0.1.0","commit":"0915a2f3…","abi_version":1,
 "api_version":1,"synthetic":false,
 "host_memory":{"total_physical_bytes":33285996544,"available_physical_bytes":24159191040,
                "available_commit_bytes":28454158336,"source":"GlobalMemoryStatusEx"},
 "devices":[{"id":"cpu:0","kind":"cpu","name":"...","logical_cores":24,
             "total_memory_bytes":33285996544,"available_memory_bytes":24159191040}],
 "gpus":[...],
 "backends":[{"name":"llamaserver","available":true,"capabilities":["streaming","remote_process"]}],
 "models":[{"id":"my-model","backend":"llamaserver","state":"resident","resident":true,"default":true}],
 "profiles":[],
 "capabilities":{"ternary_gguf":true,"placement_planner":true,"coresidency_planner":true,
                 "multi_gpu":true,"uma_telemetry":true,"adaptive_speculation":true},
 "sonder":{"api_version":1}}
```

- `host_memory.*` fields are `null` when unknown on the host OS (e.g.
  `available_commit_bytes` on Linux/macOS).
- `gpus` reuses the 2 s TTL-cached `enumerate_gpu_devices()` snapshot.
- `capabilities.adaptive_speculation` reflects whether the `llamaserver`
  backend is compiled into the binary.
- Never leaks internal host filesystem paths or secrets. Advertised in
  `/.well-known/sonder-telemetry` under `links.node`.

### `POST /v1/sonder/plan`

Header-only hardware placement planning endpoint (schema
`sonder.inference.plan/1`). Subject to the same `Host`, POST CORS, and
`--token-file` auth rules as `/v1/chat/completions`, with request bodies
capped to `min(--max-body-bytes, 65536)` bytes (413 `payload_too_large` above
that).

Strict containment: the endpoint never accepts arbitrary filesystem paths over
HTTP. The request JSON object must specify **exactly one** of:

- `"profile"` (string, `[A-Za-z0-9._:-]`, max 128 bytes, no `..`): resolved
  only against profiles already bound on this server instance.
- `"model"` (string, clean `.gguf` basename without `/`, `\`, `..`, `:`, NUL,
  or control chars): resolved strictly inside configured `--model-dir`
  directories after `std::filesystem::canonical()` verification so escaping
  symlinks and non-GGUF files are refused with 404 `not_found`.

Optional tuning overrides (strictly typed and range-checked; unknown keys or
type/range violations return 400 `invalid_request`):

| Field | Type / range | Effect |
| --- | --- | --- |
| `ctx_size` | integer `128..1048576` | Target context window (clamped to model training context). |
| `min_ctx_size` | integer `128..1048576` | Floor for automatic context step-down. |
| `parallel` | integer `1..256` | Parallel slot count. |
| `vram_headroom_mib` | integer `0..65536` | Per-GPU OS/desktop VRAM reserve in MiB. |
| `device_hint` | string, max 128 bytes | Device selector (`CUDA0`, `ROCm0`, `Vulkan0`, `gpu:0`, `uma`, `multi`, `cpu`, or comma-separated list). |
| `prefer_free_vram` | boolean | Size against live free VRAM (`true`) vs total VRAM (`false`). |
| `allow_quantized_kv` | boolean | Allow `q8_0`/`q4_0` KV quantization. |
| `allow_speculative` | boolean | Allow automatic `draft-mtp` / `ngram-mod` selection. |
| `allow_moe_cpu_offload` | boolean | Allow automatic `--n-cpu-moe` expert offload search. |

Returns HTTP 200 with `"schema": "sonder.inference.plan/1"`, all fields from
`placement_plan_to_json()` (`profile`, `estimate`, `budget_mib`,
`fits_in_vram`, `fits_in_host_ram`, `uma_mode`, `requires_prism_runtime`,
`selected_vendor`, `recommended_backend_hint`, `recommended_env`, `reasons`,
`warnings`), and `"sonder": {"api_version": 1}`. `profile.model`,
`profile.mmproj`, and `profile.speculative.draft_model` are redacted to
basenames only so local host paths are never disclosed. Advertised in
`/.well-known/sonder-telemetry` under `links.plan`.

### `POST /v1/chat/completions`

OpenAI-compatible subset. Every request runs through `Session::chat`, one
session per HTTP request, so it goes through the scheduler and KV accounting
and emits the full request, scheduler and inference telemetry with
`request.queued.kind = "chat"`. Backends with a native chat API or template
(Ollama, llama.cpp GGUF templates) receive the messages; the mock gets the
generic formatted prompt.

Accepted fields: `model` (an id or `default`; absent means `default`),
`messages` (`[{role: system|user|assistant|tool, content: string | content_part[]}]`,
including assistant `tool_calls`, tool-role `tool_call_id` / optional `name`, and
inline base64 `image_url` parts; the last turn is from `user` or `tool`),
`tools`, `tool_choice`, `stream`, `stream_options.include_usage`,
`max_tokens` or `max_completion_tokens` (the latter wins; default 1024),
`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` (a string or at most
4 strings), `presence_penalty`, `frequency_penalty`, `repeat_penalty`,
`logit_bias` (`{"<token id>": bias}`), `logprobs`, `top_logprobs`,
`response_format`, `grammar`, `n` (1 only), and the Sonder extensions
`num_ctx`, `typical_p`, `repeat_last_n`, `reasoning_budget_tokens`,
`thinking_budget_tokens`, and `reasoning_budget_message`. Other sampling defaults are
`SamplingConfig`'s (temperature 0.8, top_p 0.95, top_k 40, repeat_penalty
1.1).

Scheduling fields are additive: `priority` is `interactive` (default),
`subagent`, or `background`; `deadline_ms` is a positive integer no greater
than `INT32_MAX`, measured from connection arrival. The corresponding headers
are `X-Sonder-Priority` and `X-Sonder-Deadline-Ms`; when both a header and body
field are present, both are validated and the header wins. `X-Sonder-Priority`
also accepts the existing integer range -16 to 16: it keeps its scheduler
priority and integer `request.queued.attributes.priority` telemetry, and selects
the `interactive` admission class even when the body names another class. A
class-name header selects that admission class and leaves the numeric scheduler
priority at its default, zero. Invalid integers or unknown class names return
400 `invalid_correlation_header`. Request hints alone do not enable server-wide
priority admission; deadlines are enforced independently of admission mode.
Numeric headers retain the scheduler rank `workload rank - priority`, including
explicit zero, even with priority admission enabled. Class/FIFO admission still
controls entry to the backend; numeric values do not move a request ahead of an
earlier request in the same admission class.

Request-path extensions (all optional; see the sections below):

- `prompt_cache_key` (OpenAI; a 1-256 byte string): conversation key for
  upstream prompt-cache affinity. Without it the key is derived from
  `X-Sonder-Run-Id` and `X-Sonder-Agent-Id` (`run=<id>;agent=<id>`, either
  part may be absent); with neither there is no affinity.
- `chat_template_kwargs` (object): `enable_thinking` (boolean) and
  `reasoning_effort` (string of 1-64 `[A-Za-z0-9._-]`) are forwarded to
  native-chat backends; other keys are ignored. A non-object, or a key of the
  wrong type, is 400 `invalid_json` naming it.
- `think` (boolean, Ollama's name): same as
  `chat_template_kwargs.enable_thinking`; both set and disagreeing is 400.
- `reasoning_budget_tokens` (signed 64-bit integer >= -1) is the canonical per-request
  reasoning budget. `thinking_budget_tokens` is an alias; when both are
  present, both are validated and the canonical field wins. `reasoning_budget_message`
  is a UTF-8 string of at most 512 bytes. `X-Sonder-Reasoning-Budget` accepts
  the integer budget and wins over either body field. Invalid values return
  400 with the offending field or header named in `param`. llamaserver forwards
  the budget to llama-server; the in-process `llamacpp` backend enforces it
  itself: after N reasoning tokens inside the first `<think>` block it stops
  decoding, appends the optional message plus `</think>` and resumes so the
  model writes its answer. Without an explicit budget, `enable_thinking=false`
  means 0 and `reasoning_effort` maps `none`/`minimal`/`low`/`medium`/`high` to
  0/512/1024/4096/16384 (other values: no cap). A model that never emits
  `<think>` (or opens it after visible text) is unaffected. The cap trips on a UTF-8
  character boundary and outside a partially written `</think>`, so thinking may
  overrun the budget by up to 3 tokens; a partial `</think>` cut by the cap is
  dropped rather than streamed before the injected one. The injected
  closer/message tokens are not counted in `completion_tokens` but use part of
  the `max_tokens` headroom; if nothing is left, or prompt + reasoning + closer
  does not fit the context (the smaller of the loaded context and `num_ctx`),
  the request ends with `finish_reason` length and no closer is sent. A message
  containing `</think>` is rejected. Multimodal prompts ignore the budget. Other backends
  drop it with a warning. While a budget is in effect on `llamacpp` and the
  first `<think>` block is still open, a token that ends in a prefix of
  `</think>` (such as `</th`) is held until the next token shows whether it is
  the tag, usually one token. Its text is then sent at the front of the next
  chunk, which carries only the next token's `logprob` and `top_logprobs`; the
  held token's own logprobs are not reported (text released when generation
  ends carries none). A stop sequence that begins like `</think>` can match a
  token or two later than without a budget. A budget is in effect
  whenever one resolves from the rules above: `reasoning_budget_tokens` (body,
  alias, header or `--pin-reasoning-budget`) of 0 or more,
  `enable_thinking=false` (or `think: false`) without an explicit budget, or
  `reasoning_effort` `none`, `minimal`, `low`, `medium` or `high` without
  either. A budget of -1, `reasoning_effort` `xhigh` or an unknown value, and
  multimodal prompts have no budget and no hold.
- `messages` assistant entries may include `reasoning_content` (string). The
  field is forwarded to llamaserver history and dropped by other backends.

Reasoning in the response: when the backend separates the model's reasoning
from its answer (llamaserver started with `--reasoning-format deepseek`, which
the launch profiles use, or Ollama with thinking on), the non-streaming
`choices[0].message` carries `reasoning_content` (string) and each streaming
chunk carries `delta.reasoning_content`, llama-server's convention. This is
additive and always on, with no request switch, and it is not listed in
`sonder.features`. The field appears only when reasoning was produced: with
thinking off, or a backend that produces none, no field is added. A streamed
chunk that carries both kinds of text (Ollama can) has both keys; a
reasoning-only chunk has `reasoning_content` and no `content`, and deltas keep
the order the backend produced them.

`content` holds no reasoning only when the backend separates it. The in-process
llamacpp backend separates `<think>...</think>` text into `reasoning_content`;
the server always asks it to separate reasoning (the C API field is
`separate_reasoning`, set by the server on every request). This includes the
case where a trusted rendered generation prompt itself ends inside an open
`<think>` (for example the bailing-think template). The legacy in-process
renderer does not write `<think>` for Qwen3.5 (ChatML) or R1-Distill
(DeepSeek-3) prompts, so for those models a bare leading `</think>` can still
leak into `content` until Jinja/common_chat rendering lands. Other reasoning
formats (gpt-oss channels, `[THINK]`, `seed:think`) are not handled yet and
stay in `content`. llama-server with
`--reasoning-format none` leaves the thoughts unparsed in `content`, and with
`--reasoning-format deepseek-legacy` it keeps the `<think>` tags in `content`
while also filling `reasoning_content`, so the client receives the reasoning
twice. Use `deepseek` for clients that read `reasoning_content`.

Behaviour changes for thinking models (no other response field changes):

- `timings.ttft_ms` is set by the first chunk of any kind, including reasoning,
  so on a thinking model it is the time to the first reasoning token and is
  not comparable with earlier versions.
- When the upstream sends no usage, `usage.completion_tokens` falls back to the
  number of chunks observed. That count now includes reasoning frames, which
  were previously dropped and uncounted, so the old fallback undercounted.
  Upstream-reported usage is unchanged.

The `/v1/messages` endpoint renders the same text as `thinking` blocks.

Reasoning budget pins (`--pin-reasoning-budget` and
`--pin-reasoning-budget-message`) fill only unset request values. For a backend
that does not support the budget, the request still succeeds and
`sonder.warnings` reports that the budget was ignored; this is not a 400.
On this bundled llama.cpp build, budget `0` does not disable thinking (see PR
#28356). To turn thinking off, send `chat_template_kwargs.enable_thinking:
false` (and use `--pin-mode default` if an operator pin should remain a
fallback).

Ignored: `user` and any unknown top-level field.
Supported structured outputs (on backends advertising `structured_output`, such as `llamacpp`, `llamaserver`, and `ollama` for JSON formats): `response_format` (`{"type":"text"}`, `{"type":"json_object"}`, or `{"type":"json_schema","json_schema":{"name":"...","schema":{...}}}`) and per-request GBNF `grammar` (mutually exclusive with non-text `response_format`; raw GBNF is rejected with 400 `unsupported_parameter` on backends such as `ollama` that only accept JSON schema formats). The built-in JSON-Schema-to-GBNF engine supports provably disjoint `oneOf` branches (disjoint JSON types or disjoint `const`/`enum` literals), bounded regex `pattern` character-class subsets, and small exact integer `minimum`/`maximum` ranges while remaining strictly fail-closed (400 `invalid_request`) on overlapping `oneOf` or unenforceable keywords/bounds.
Rejected with 400 `unsupported_parameter`: legacy `functions`, `function_call`,
and `n` other than 1. Sampling values outside `validate(SamplingConfig)`
ranges are 400 `invalid_sampling` naming the field.

#### Agentic tool calling (`tools` / `tool_choice`)

- Request `tools` accepts an array of OpenAI function definitions:
  `{"type":"function","function":{"name":"...","description":"...","parameters":{...}}}`.
- `tool_choice` accepts `"auto"`, `"none"`, `"required"`, or a specific tool
  `{"type":"function","function":{"name":"..."}}`.
- Multi-turn history accepts assistant messages with `tool_calls` and
  `{"role":"tool","tool_call_id":"...","content":"..."}` result messages.
- Non-streaming responses populate `choices[0].message.tool_calls`
  (`[{"id":"call_...","type":"function","function":{"name":"...","arguments":"{...}"}}]`)
  and set `finish_reason: "tool_calls"`.
- Streaming responses (`"stream": true`) emit incremental `delta.tool_calls`
  entries (`index`, `id`, `type: "function"`, `function: {name, arguments}`)
  and `finish_reason: "tool_calls"`. On local backends without native tool
  passthrough, the incremental parser recognizes `<tool_call>{...}</tool_call>`
  (Qwen/Bonsai/Hermes) and fenced ```` ```tool_call ```` blocks while
  suppressing raw markup from `delta.content`; when `tool_choice` is
  `"required"` or names a specific function, a matching GBNF tool-call grammar
  is generated automatically. On `llamaserver`, `tools`, `tool_choice`,
  `tool_calls`, and `tool_call_id` are forwarded natively.
- On direct `llamacpp`, `tool_choice: "required"` and a named function are
  calls only, as on OpenAI and vLLM: no free text is allowed before, between
  or after the tool calls. The two grammars that enforce it differ only in
  what may come first:
  - The model's own template grammar (SI patch
    `0005-tool-choice-required-calls-only.patch` over the pinned llama.cpp
    chat handlers) allows a reasoning block first (extracted or not). After
    it only whitespace may come before the first call, only whitespace or the
    format's own separator between parallel calls, and after the last call
    only whitespace and the format's end markers.
  - SI's own forced `<tool_call>` grammar is calls only from its first token:
    its root starts with the literal `"<tool_call>"`
    (`src/chat/tool_format_hermes.cpp`), so it allows no reasoning block,
    and only whitespace may follow the `</tool_call>`.

  `"auto"` still lets the model answer in text or call a tool.

#### Token logprobs (`logprobs` / `top_logprobs`)

- `logprobs` (boolean, default `false`) enables per-token log-probabilities on
  `POST /v1/chat/completions` and `POST /v1/completions`.
- `top_logprobs` (integer `0..20`) returns the top-K candidate tokens and
  log-probabilities at each step; setting `top_logprobs > 0` requires
  `logprobs: true` (otherwise 400 `invalid_request`).
- Non-streaming responses populate `choices[0].logprobs.content` with
  `[{"token":"...","logprob":-0.12,"top_logprobs":[{"token":"...","logprob":-0.12}, ...]}]`;
  streaming responses attach per-token entries on each chunk's
  `choices[0].logprobs.content`.
- On direct `llamacpp`, enabling `logprobs` disables GPU backend sampler
  offload for that request so exact log-softmax probabilities are computed from
  raw logits.

#### Multimodal vision inputs (base64 `data:` URIs only)

- `messages[].content` accepts OpenAI content-part arrays mixing
  `{"type":"text","text":"..."}` and inline base64 images
  `{"type":"image_url","image_url":{"url":"data:image/<png|jpeg|webp|gif>;base64,..."}}`.
- **Strict SSRF protection:** remote or local URLs (`http://`, `https://`,
  `file://`, or any non-`data:image/<png|jpeg|webp|gif>;base64,...` URI) are
  strictly rejected with HTTP 400 `invalid_request`. The server never fetches
  caller-supplied URLs.
- **Validation limits:** strict base64 decoding, at most **16 MiB** decoded per
  image, and at most **8 images** per request.
- Forwarded natively on `llamaserver`; on direct `llamacpp`, evaluated through
  `libmtmd` when built with `SONDER_WITH_MTMD` and started with `--mmproj PATH`
  (requests containing media without a loaded multimodal projector are rejected
  cleanly with HTTP 400).

Additional OpenAI-compatible and utility endpoints served alongside `/v1/chat/completions`:
- `POST /v1/responses`: OpenAI Responses API with stateful `previous_response_id` chaining, `tools`, `text.format`, and SSE events (see [below](#post-v1responses)).
- `POST /v1/completions`: raw prompt text completions (`prompt` as a string, `suffix`, `max_tokens`, `echo`, `logprobs`, `stream`, `stream_options.include_usage`, `grammar`, sampling parameters). `prompt` is tokenized with control-token parsing off (`parse_special=false`, and integer token-ID arrays are rejected with HTTP 400); pass `suffix` or call `POST /infill` (`/v1/infill`) for fill-in-the-middle rather than embedding raw `<|fim_*|>` tags in `prompt` (see [below](#post-infill-and-suffix-fill-in-the-middle)).
- `POST /infill` (alias `POST /v1/infill`): llama.cpp-compatible fill-in-the-middle (`input_prefix`, `input_suffix`, `input_extra` repo context) for editor plugins and FIM evaluators (see [below](#post-infill-and-suffix-fill-in-the-middle)).
- `POST /v1/embeddings`: dense vector embeddings (`model`, `input` as a string, string array, token array or array of token arrays, `encoding_format` `float` or `base64`, optional `dimensions`; see [below](#post-v1embeddings)). Returns 501 `not_implemented` on backends without embedding support.
- `POST /v1/rerank` (aliases `POST /rerank`, `POST /v1/reranking`): cross-encoder document reranking (`model`, `query`, `documents` or TEI `texts` as strings or Jina/Cohere `{"text": "..."}` objects, optional `top_n` and `return_documents`; see [below](#post-v1rerank)). Returns 501 `not_implemented` on backends without reranking support.
- `POST /v1/tokenize` and `POST /v1/detokenize`: model vocabulary tokenization (`content` or `text`, tokenized as user text with `parse_special=false`) and detokenization (`tokens` integer array). Returns 501 `not_implemented` on backends without tokenizer support.

Non-streaming response:

```json
{"id":"chatcmpl-req-…","object":"chat.completion","created":1790000000,"model":"mock:tiny",
 "choices":[{"index":0,"message":{"role":"assistant","content":"…"},"finish_reason":"length"}],
 "usage":{"prompt_tokens":9,"completion_tokens":8,"total_tokens":17},
 "timings":{"prompt_n":9,"predicted_n":8,"total_ms":0.4,"ttft_ms":0.1,"predicted_ms":0.3,"predicted_per_second":26000},
 "sonder":{"api_version":1,"request_id":"req-…","session_id":"sess-…","backend":"mock","synthetic":true,
           "token_counts_from_backend":true}}
```

- `model` is always the resolved id, never `default`.
- `finish_reason`: `length` (max tokens), `cancelled`, else `stop`.
- `timings` always has `prompt_n`, `predicted_n` and `total_ms`; `ttft_ms`
  appears when a chunk was produced, and `prompt_ms`, `predicted_ms`,
  `prompt_per_second`, `predicted_per_second` only when the backend measured
  them.
- Upstream cache observations are additive and appear only when the backend
  reported them (llamaserver `cache_n` / `prompt_tokens_details`, Ollama
  `prompt_eval_cached_count`); a reported 0 is a real miss, an absent field
  means "not reported": `usage.prompt_tokens_details.cached_tokens` (part of
  `prompt_tokens`), `timings.cache_n` (same count, llama-server's name),
  `timings.draft_n` and `timings.draft_n_accepted` (speculative decoding).
  `timings.queue_ms` is the scheduler's submit-to-admission time and appears
  for scheduled requests only.
- `sonder.warnings` (array of strings) appears when the server changed or could
  not apply a request option, including an `override`-mode thinking pin,
  `empty_content_at_length`, a reasoning budget ignored by a backend that
  does not support it, or `raw_fim_tags_in_prompt` on `/v1/completions` (paired
  with the `X-Sonder-Warning` response header) when raw `<|fim_*|>` tags are
  passed inside a plain `prompt` string instead of `/v1/infill` or `suffix`.

With `"stream": true` the response is `text/event-stream`: `data:` lines
carrying `chat.completion.chunk` objects (the first with
`delta.role = "assistant"`, then `delta.content`, `delta.reasoning_content`,
and/or incremental `delta.tool_calls` pieces, plus `logprobs.content` when
requested), a final chunk with
`finish_reason` (`"stop"`, `"length"`, `"tool_calls"`, or `"cancelled"`) plus `timings` and `sonder` (and `usage` when
`stream_options.include_usage` is true), then `data: [DONE]`. Headers are sent
with the first chunk, so a request rejected before generation still gets its
proper status and error body. A backend failure after chunks were sent
arrives as one `data: {"error": …}` event and the stream ends without
`[DONE]`.

A client disconnect (detected while generating, streaming or not) cancels the
session and propagates cancellation to the upstream backend. A running
non-streaming request returns the normal cancellation response; a running
stream ends with its normal partial `cancelled` finish. A queued request that
reaches its deadline returns 504 before upstream execution.

#### Scheduling

Every chat request goes through the engine scheduler unless `--scheduler off`.
How it is paced depends on the backend (`SchedulerMode`,
[engine wiring](integration/engine-wiring.md)):

- `gate` (in-process backends under `automatic`: mock, llamacpp): each
  generated chunk waits for a scheduler grant, and KV is accounted for the
  prompt and the output. When priority admission is enabled, hosted requests
  also wait before the backend call and reserve full logical prompt/output
  capacity up front to avoid preempting a running request. With default server
  options the existing incremental KV and scheduling policy is unchanged.
- `account` (remote-process backends under `automatic`: llamaserver,
  ollama): the request is admitted by the engine scheduler and its prompt is
  accounted (prefix reuse, `queue_ms`), then the backend streams with no
  per-chunk grant. The upstream owns the real KV cache and batching, so a
  prompt larger than the logical pool (`--kv-pool-tokens`, 65,536 tokens by
  default) runs unscheduled (`scheduler.bypassed`) instead of being refused;
  the upstream's own context limit still applies.

`--scheduler gate` forces per-chunk gating everywhere (the old behaviour for
remote backends, including the 400 for a prompt over the pool) and
`--scheduler account` forces admission-only accounting everywhere.

Priority admission is opt-in. `--priority-admission auto` (the default) enables
it only when `--max-concurrent-subagent`, `--max-concurrent-background`, or
`--max-queue-per-class` is nonzero. `on` explicitly enables it; `off` bypasses
the priority queue and its caps. Without caps, default `auto` preserves the
existing concurrency and engine scheduling policy for both known and unknown
backend capacities. It creates no admission tickets, and `queued_by_class`
stays zero. Per-request priority or deadline hints do not switch it on.

When enabled, admission applies in every scheduler mode, including `off`.
A single ticket joins backend-slot/class eligibility with logical KV admission.
A request waiting for KV holds no backend slot, and queue caps and the
`queued_by_class` health gauge include that wait. Eligible requests are selected
by class (`interactive` > `subagent` > `background`) and FIFO within a class,
including when prompt preparation finishes out of order. Running requests are
not preempted. A class at its concurrency cap does not block another eligible
class. All class and queue caps default to zero/unlimited.

With admission enabled, `--backend-capacity N` supplies an explicit capacity.
Its default, zero, uses the backend's advertised `max_concurrent_requests`
(llama-server reports cached `/props.total_slots`). If neither source supplies
a capacity, Sonder adds no backend-capacity limit; the upstream keeps its own
parallelism, and separately configured class/queue caps still apply. No capacity
of one or engine running limit is substituted for unknown capacity. Existing
engine scheduler limits remain independent. For an unknown-capacity backend,
use `--priority-admission on --backend-capacity 2` to opt into a two-request
limit. A capacity flag alone does not activate `auto`.

Deadlines are positive integers up to 2,147,483,647 milliseconds measured on a
monotonic clock from connection arrival (including body read time). `null`,
booleans, negative values and fractional values are invalid. The disconnect
watcher polls every 20 ms; once running, deadline expiry uses the same
cooperative cancellation as disconnect. Upstream HTTP reads also poll their
cancellation token, including a silent prefill, then close the connection.

#### Prompt cache affinity

llamaserver reuses a prompt prefix only inside the llama-server slot that
last processed it. The conversation key above pins each conversation to one
slot (`id_slot`), and every native llama-server request sends
`"cache_prompt": true`. See [llama-server](integration/llama-server.md#prompt-cache-and-slot-affinity).

#### Thinking control

`chat_template_kwargs.enable_thinking` / `reasoning_effort` and `think` are
forwarded only when the request (or a pin) sets them: llama-server gets
`chat_template_kwargs`, Ollama gets `think` (it has no portable
`reasoning_effort`, which is not sent). Cache reuse depends on the model's
chat template: an effort change can invalidate the prefix, while a thinking
toggle can affect only the prompt tail. Measure reuse for the served template.
`--pin-enable-thinking` / `--pin-reasoning-effort` supply server-wide defaults.
Their behavior is controlled by `--pin-mode`:

| Mode | Unset request field | Explicit request field | Warning |
| --- | --- | --- | --- |
| `override` (default) | pin is applied | pin replaces a conflicting request value | `sonder.warnings` records each conflict; agreeing values add no warning |
| `default` | pin is applied | request value wins | no pin warning |

The budget pins always fill only unset budget fields, in either mode. A pin is
an operator decision about the served prompt shape (like llama-server's
`--ctx-size`); `default` is the mode for callers such as JSON-only planner or
reviewer steps that must explicitly disable thinking.

The regular top-level `timings` object and existing statistics remain
unchanged. When llama-server supplies its optional final `timings` object, the
same upstream values are also exposed additively under
`usage.sonder.timings`: `prompt_n`, `cache_n`, `prompt_ms`, `predicted_n`,
`predicted_ms`, `draft_n`, and `draft_n_accepted`. The object is omitted when
the upstream supplies no timings. If `cache_n` is present and
`usage.prompt_tokens_details.cached_tokens` was not already set, the latter is
filled from `cache_n` (including a reported zero).

For example, a llama-server response may add this nested usage object while
retaining the existing top-level `timings` object:

```json
{"usage":{"prompt_tokens":13,"completion_tokens":8,"total_tokens":21,
 "prompt_tokens_details":{"cached_tokens":4},
 "sonder":{"timings":{"prompt_n":9,"cache_n":4,"prompt_ms":2.1,
                         "predicted_n":8,"predicted_ms":31.4,"draft_n":10,
                         "draft_n_accepted":7}}}}
```

When `finish_reason` is `length` and the assistant `content` is empty, the
response carries the additive warning `empty_content_at_length` in
`sonder.warnings`.

Correlation request headers (all optional; values must match
`[A-Za-z0-9._:-]{1,128}`, otherwise 400 `invalid_correlation_header`):

| Header | Effect |
| --- | --- |
| `X-Sonder-Run-Id` | Envelope `run_id` (default: the engine id). |
| `X-Sonder-Parent-Request-Id` | `attributes.parent_request_id` on `request.queued`, `started`, `completed`, `cancelled` and `failed`. |
| `X-Sonder-Agent-Id`, `X-Sonder-Task-Id` | Envelope `agent_id`, `task_id`. |
| `X-Sonder-Workload` | One of the 7 workload classes; default `interactive_user`. |
| `X-Sonder-Priority` | Integer from -16 to 16 (existing scheduler priority and integer telemetry; admission class `interactive`), or `interactive`, `subagent`, or `background` (class selection). Header wins over body `priority`; no hint defaults to numeric `0` and class `interactive`. |
| `X-Sonder-Deadline-Ms` | Positive integer up to `INT32_MAX`, measured from connection arrival; a queued request past it returns 504. |
| `X-Sonder-No-Capture` | `1` or `true` forces the telemetry [text capture policy](TELEMETRY.md#text-capture-policy) to `off` for this request (no output text or generated token ids, no prompt text in its events) and, on the native `llamacpp` backend, prevents retaining the request's prompt/output tokens in shared KV prefix caches or global speculative decoding tables; `0` or `false` is a no-op. It can never enable capture. Anything else, or a repeated header, is 400 `invalid_correlation_header`. |
| `X-Sonder-Local-Only` | `1`/`true` or `0`/`false` (case-insensitive). When true and the backend is `ollama_cloud`, the server refuses the request with 400 `invalid_request` ("... is local-only", param `X-Sonder-Local-Only`) before it resolves or loads the model, so no network I/O happens even with `--lazy-models` or after an idle eviction. Only `ollama_cloud` enforces it: every other backend ignores the flag, including `ollama` with `--ollama-allow-remote` and `llamaserver` in external mode pointed at a remote upstream, which still send the prompt off-host. Applies to chat, messages, completions, responses, embeddings, rerank, score, tokenize and detokenize. |

The envelope `request_id` is always Inference's own id (`req-…`), also
returned as `sonder.request_id`, in the completion id and in
`X-Sonder-Request-Id`.

### `POST /v1/responses`

OpenAI Responses API endpoint sharing the same auth, CORS, scheduling, KV
prefix-cache affinity, tool calling, structured output, and telemetry pipeline
as `/v1/chat/completions`.

Accepted request fields:

- `model` (string; defaults to `default`), `input` (string OR array of message
  / `function_call_output` items, supporting the same base64-only `image_url`
  multimodal rules), `instructions` (system prompt string).
- `previous_response_id` (string `resp_...`): stateful multi-turn chaining
  backed by a bounded in-memory LRU chain (up to 256 stored responses) that
  replays prior turn history and maps directly onto the backend `session_key`
  so consecutive turns reuse cached KV prefixes automatically. Unknown or
  evicted response IDs return 404 `not_found`. Response IDs are random
  (`resp_` plus 32 lowercase hex characters, 128 bits from the OS CSPRNG) and
  are not derived from the request id, which is visible in telemetry and logs.
  If the OS random source fails, the request is refused with 500
  `internal_error` and the server keeps running. The request id is reported separately as `sonder.request_id`.
- `tools`, `tool_choice`, `text.format` (`{"type":"text"}`,
  `{"type":"json_object"}`, or `{"type":"json_schema", ...}`),
  `max_output_tokens`, `temperature`, `top_p`, `stream`, and `reasoning`.

Non-streaming response shape:

```json
{"id":"resp_…","object":"response","status":"completed","model":"mock:tiny",
 "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"…"}]}],
 "output_text":"…",
 "usage":{"input_tokens":12,"output_tokens":8,"total_tokens":20},
 "sonder":{"api_version":1,"request_id":"req-…"}}
```

When reasoning or function tool calls are produced, `output` includes the
corresponding `reasoning` and/or `function_call` items (`call_id`, `name`,
`arguments`). With `"stream": true`, the endpoint streams `text/event-stream`
SSE events in OpenAI Responses order: `response.created`,
`response.output_text.delta`, `response.function_call_arguments.delta` (when
tool calls occur), and `response.completed`.

```sh
curl -s http://127.0.0.1:11437/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"default","instructions":"Be concise.","input":"Explain KV prefix caching.","max_output_tokens":64}'
```

### `POST /v1/messages`

The server also accepts the Anthropic Messages API shape. `max_tokens` is required; `model` defaults to the served `default` alias. `messages`
accepts user and assistant turns whose content is either a string or an array
of typed content blocks: `{ "type": "text", "text": "..." }`, inline base64
images `{ "type": "image", "source": { "type": "base64", "media_type": "image/png|image/jpeg|image/webp|image/gif", "data": "..." } }`,
assistant `{ "type": "tool_use", "id": "...", "name": "...", "input": {...} }`
blocks, and user `{ "type": "tool_result", "tool_use_id": "...", "content": "..." }`
blocks. `system` accepts a string or text-block array. `tools`, `tool_choice`
(`auto`, `any`, `none`, `tool`), `temperature`, `top_p`, `top_k`,
`stop_sequences`, `stream`, and `metadata.user_id` are supported. A
`metadata.user_id` becomes the prompt-cache session key; when it is absent, the
same `X-Sonder-Run-Id`/`X-Sonder-Agent-Id` headers used by chat provide
affinity. The current session validator requires the final input turn to be
from the user (including `tool_result` turns), so a request ending in an
assistant turn is rejected with 400.

Multimodal images follow the same strict SSRF boundary as OpenAI chat: only
inline base64 `image/png`, `image/jpeg`, `image/webp`, and `image/gif` blocks
are accepted (URL image sources are strictly rejected with 400; max 16 MiB
decoded per image, max 8 images per request). Unknown fields are ignored.
Authentication is the same as for the other `/v1` routes: a configured token
may be sent as `Authorization: Bearer <token>` or, for Anthropic clients, in
`x-api-key`.

Thinking controls map to the backend's existing chat-template controls:
`thinking: {"type":"enabled","budget_tokens":N}` enables thinking and
`{"type":"disabled"}` disables it. The budget is validated as an Anthropic
compatibility field but is not an independent token budget in this release.
The optional `reasoning_effort` or `output_config.effort` values `off`, `low`,
`medium`, and `high` map to disabled, low, medium, and `xhigh` backend effort
respectively. Low, medium and high also enable thinking. The two effort
aliases must agree when both are present. Thinking and effort may be combined
when their enabled/disabled state agrees; contradictory values (for example
enabled thinking with effort `off`) return 400.
Server-wide `--pin-enable-thinking` and `--pin-reasoning-effort` override a
request value; the response carries the same `sonder.warnings` entries as the
chat endpoint when that happens.

Non-streaming responses use Anthropic's `message` shape with `msg_` ids,
`content` text and/or `tool_use` blocks, `stop_reason` (`end_turn`,
`max_tokens`, `stop_sequence`, or `tool_use`), and `usage.input_tokens`/`output_tokens`. `input_tokens`
starts from the backend's measured `prompt_tokens`; when cached tokens are
reported, the cache count is subtracted and emitted separately as
`cache_read_input_tokens`. No cache count is guessed or subtracted when it is
unknown, and backend prompt-count conventions may differ from Anthropic's
billing counters. `output_tokens` maps the backend's measured completion token
count. The cache field is omitted when the backend does not report one.
Separately returned reasoning is
represented by a `thinking` block before the text or `tool_use` block. `stream: true` emits
Anthropic SSE events in order: `message_start`, content block start/deltas
(`text_delta`, `thinking_delta`, or `input_json_delta` for `tool_use` blocks) and
stop, `message_delta`, and `message_stop`. The existing chat stream has no
keepalive timer. `message_start` uses zero preliminary usage; final measured
counts and pin warnings are carried in `message_delta`. A midstream failure
emits `event: error` and closes without a success `message_stop`.

`stop_sequence` is the exact matching sequence when known, otherwise `null`;
it is always `null` for other stop reasons. The thinking budget must be a
positive integer at most 1,048,576. `metadata.user_id` is a non-empty string
of at most 256 bytes. Unknown top-level fields are ignored; unsupported
content block types are rejected. Locally produced thinking has no Anthropic
signature and signed-thinking replay is not supported.

Errors on this endpoint use `{ "type": "error", "error": { "type": "...",
"message": "..." } }` and preserve the server's HTTP status and retry headers.
For example invalid requests return 400 `invalid_request_error`, invalid
tokens return 401 `authentication_error`, and oversized bodies return 413
`request_too_large`. Transport failures before a request path is known
(including connection-capacity rejection) use the generic server error format.

```sh
curl http://127.0.0.1:11437/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","max_tokens":128,"messages":[{"role":"user","content":"Say hello"}],"output_config":{"effort":"high"}}'
```

### `POST /v1/embeddings`

OpenAI-compatible dense embeddings, served natively by the in-process
llama.cpp backend (`--backend llamacpp`; the `llamaserver` and `ollama`
backends also answer it). Backends without embedding support answer 501
`not_implemented`.

Request:

| Field | Meaning |
| --- | --- |
| `model` | Served model id (default `default`). |
| `input` | A string; an array of strings; an array of integers (one pre-tokenized input); or an array of integer arrays (several pre-tokenized inputs). Token ids are in the loaded model's own vocabulary and must be 0 to 2147483647. Mixing strings and token arrays is a 400. Token-array inputs need the native `llamacpp` backend (others answer 400). |
| `encoding_format` | `float` (default) or `base64`. `base64` returns each vector as its float32 values in little-endian byte order, base64-encoded (the OpenAI wire form; Python: `np.frombuffer(base64.b64decode(s), dtype="<f4")`). Any other value is 400 `unsupported_parameter`. |
| `dimensions` | Optional output size. It must equal the model's native dimension unless the backend declares truncation support (the mock backend can). Anything else is a 400; vectors are never silently cut. |
| `pooling_type` | Sonder extension: `mean`, `cls`, `last`, `none`, or `unspecified` (default). `rank` is refused (use `/v1/rerank`). |
| `normalize` | Sonder extension, default `true`: scale each vector to unit L2 length. |
| `priority`, `deadline_ms` | As on the other routes. |

`user` is accepted and ignored.

Pooling when `pooling_type` is absent comes from the model: the native backend
reads `<arch>.pooling_type` from the GGUF metadata (BERT-style models: `cls` or
`mean`; Qwen3-Embedding: `last`). A model that declares no usable pooling falls
back to `mean` (decoder-only) or to llama.cpp's own choice (encoder models).
The pooling actually used is reported in `sonder.pooling_type`.

Limits, all answered with 400 `invalid_request` and `param: "input"`, before
any tokenization:

| Limit | Value |
| --- | --- |
| Items in `input` | 256 |
| One text input | 256 KiB (bytes) |
| All text inputs together | 2 MiB (bytes) |
| One token array | 65536 ids |
| All token arrays together | 262144 ids |

On top of those the native backend checks the tokenized request (it refuses a
single input longer than the model's context window; the whole request may
total at most `embed_max_total_tokens`, default 262144, and each input at most
`embed_max_input_tokens` when set). Inputs are batched by length through the
embedding batch planner (`embed_batch_tokens`, `embed_max_sequences`) in an
isolated context, so a running chat's KV cache is never disturbed.

Response:

```json
{"object":"list","model":"bge-small","data":[{"object":"embedding","index":0,"embedding":[0.01,-0.02]}],
 "usage":{"prompt_tokens":8,"total_tokens":8},
 "sonder":{"api_version":1,"request_id":"req_...","backend":"llamacpp","model":"bge-small",
           "synthetic":false,"dimensions":384,"pooling_type":"cls","encoding_format":"float"}}
```

With `encoding_format: "base64"` each `embedding` is a string. `usage` counts the
tokens actually evaluated, including special tokens the tokenizer adds
(`prompt_tokens` equals `total_tokens`; there is no completion). Token-array
inputs are evaluated exactly as given, with no special tokens added.

```sh
curl -s http://127.0.0.1:11437/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"default","input":["first text","second text"],"encoding_format":"float"}'
```

### `POST /v1/rerank` (aliases: `POST /rerank`, `POST /v1/reranking`)

Cross-encoder document reranking compatible with OpenAI/Cohere/Jina (`/v1/rerank`, `/v1/reranking`) and Hugging Face TEI (`/rerank`). Backends without reranking support answer 501 `not_implemented`; causal models without `RANK` pooling answer 400.

Request fields:

| Field | Meaning |
| --- | --- |
| `model` | Served model id (default `default`). |
| `query` | Non-empty query string (no NUL bytes). |
| `documents` / `texts` | Non-empty array (1 to 256 items) of candidate documents. Specify either `documents` or TEI `texts`, not both. Each item may be a plain string or a Jina/Cohere object carrying a string `"text"` field (additional object properties are ignored; NUL bytes are rejected). |
| `top_n` | Optional integer from 1 to 256 limiting the number of top-ranked results returned. |
| `return_documents` | Optional boolean (default `false`); when `true`, each result includes `"document": {"text": "..."}`. |
| `priority`, `deadline_ms` | As on the other routes. |

### `POST /infill` and `suffix` (fill-in-the-middle)

Fill-in-the-middle (FIM) asks the model to write the text between a prefix and a suffix. Two request
shapes reach the same code path.

- `POST /v1/completions` with `suffix` (OpenAI style): `prompt` is the prefix. A `null` suffix is
  ignored. An empty `prompt` is accepted only together with a non-empty `suffix`. The answer is the
  usual `text_completion` document (or SSE stream); `echo` returns the prefix plus the completion.
- `POST /infill` (alias `POST /v1/infill`), the llama.cpp `/infill` shape that llama.vscode and other
  editor plugins call:

| Field | Meaning |
| --- | --- |
| `input_prefix`, `input_suffix` | Required strings. |
| `prompt` | Optional string, appended to the prefix (llama.cpp places it after the prefix, before `<fim_suffix>`). |
| `input_extra` | Optional array (at most 256) of `{"text": string, "filename": string?}` repo-level context chunks (`filename` defaults to `tmp`). |
| `n_predict` / `max_tokens` | Token budget: `n_predict` `-1` keeps the default (1024), otherwise 1 to the usual limit; `max_tokens` wins when both are present. |
| `stream`, `model`, sampling fields, `priority`, `deadline_ms` | As on `/v1/completions`. |

Other llama.cpp fields (`cache_prompt`, `samplers`, `n_indent`, `t_max_*`, `response_fields`, ...) are
ignored. A non-streaming answer is `{"index":0,"content":"...","stop":true,"stop_type":"eos"|"limit",
"model":"...","tokens_predicted":N,"tokens_evaluated":N,"timings":{...},"sonder":{...}}`. A streaming
answer is SSE `data:` events `{"index":0,"content":"...","stop":false}` ending with the stop document
above (empty `content`); like llama-server it does not send `[DONE]`.

How the prompt is built (direct `llamacpp` backend): by token id, never by text. The prompt is
`[BOS if the vocabulary adds it] [repo context] <fim_prefix> prefix <fim_suffix> suffix <fim_middle>`
(Qwen2.5-Coder PSM order). The user text (prefix, suffix, extra chunks, file names) is tokenized with
control-token parsing off, so a literal `<|fim_middle|>` in a request is ordinary text and can never
inject the control token. Repo context is added only when `input_extra` is non-empty:
`<fim_rep>` and the project name (`myproject`) with a newline, then per chunk `<fim_sep>`, the file
name, a newline and the chunk text, then `<fim_sep>`, a file name and a newline for the file
being edited (llama.cpp's layout; without a `<fim_sep>` token a plain-text divider is used). Generation
stops on any end-of-generation token; llama.cpp counts `<fim_pad>`, `<fim_rep>` and `<fim_sep>` among
them, besides the EOS and EOT tokens.

**FIM serving contract (`/infill` vs `/v1/completions` `parse_special=false`):**
- `POST /v1/completions` and `POST /v1/tokenize` intentionally tokenize caller strings with
  control-token parsing disabled (`parse_special=false`) for prompt-injection hardening, and
  `POST /v1/completions` accepts string `prompt` only (pre-tokenized integer token-ID arrays are
  rejected with HTTP 400).
- Consequently, concatenating raw FIM control strings such as
  `"<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>"` (or `<|file_sep|>`) into a plain
  `POST /v1/completions` `prompt` (without `suffix`) will **not** emit FIM special token IDs — the
  markers are BPE-split into literal ASCII subwords.
- Callers and evaluation harnesses must always invoke `POST /infill` (alias `POST /v1/infill`, using
  `input_prefix`, `input_suffix`, and optional `input_extra` for `<|file_sep|>` multi-file context)
  or pass `suffix` on `POST /v1/completions`.
- When `POST /v1/completions` receives a plain string `prompt` (without `suffix`) containing literal
  FIM prefix + middle/suffix markers (for example `<|fim_prefix|>` + `<|fim_middle|>`) or
  `<|file_sep|>` repo-context separators, the server preserves 100% OpenAI `text_completion` JSON
  schema compatibility while emitting an `X-Sonder-Warning` HTTP response header and a
  `raw_fim_tags_in_prompt` entry in `sonder.warnings` directing callers to `POST /v1/infill`
  (`input_extra` for multi-file context) or `suffix`.

Availability: the model's vocabulary must expose the FIM prefix, suffix and middle tokens. Otherwise
the request is refused with 400 `unsupported_parameter` ("model has no FIM tokens", param `suffix` or
`input_suffix`). Backends other than the in-process `llamacpp` backend (`llamaserver`, `ollama`,
`ollama_cloud`, `remote-mock`, the mock) do not implement FIM here and answer 400
`unsupported_parameter` ("backend '...' does not support fill-in-the-middle"); point editor plugins at
the llamacpp backend. `/infill` uses the same authentication, `Host` check, body limit and CORS rules as
the other POST routes.

## Live telemetry

### `GET /.well-known/sonder-telemetry`

```json
{"schema":"sonder.telemetry.producer/1",
 "producer":{"name":"sonder-inference","version":"0.1.0","node_id":"host","instance_id":"tel-…",
             "role":"inference","synthetic":true},
 "event_schema":"sonder.observatory.event/1",
 "streams":[{"transport":"sse","url":"/v1/telemetry/sse"},{"transport":"ndjson","url":"/v1/telemetry/ndjson"}],
 "resume":{"header":"Last-Event-ID","query":"last_event_id","retained_events":42,"oldest_sequence":0,"next_sequence":42,
             "streams":{"samples":{"retained_events":7,"oldest_sequence":0,"next_sequence":7}}},
 "auth":{"required":false,"schemes":["bearer"]},"clock":{"mono_ns":"host-monotonic"},
 "sampling_level":"standard","text_capture":"off",
 "links":{"health":"/v1/sonder/health","metrics":"/metrics","identity":"/v1/sonder/identity","models":"/v1/models",
          "node":"/v1/sonder/node","plan":"/v1/sonder/plan"},
 "vocabularies":{"sonder.inference.events":1},
 "stats":{"subscribers":0,"max_subscribers":8,"capacity":8192,"subscriber_dropped_events":0},
 "sonder":{"api_version":1}}
```

Stream and link URLs are relative to the discovery URL. `producer.instance_id`
equals the envelopes' `producer.instance_id` and the `event_id` prefix.

### `GET /v1/telemetry/sse`, `/v1/telemetry/ndjson`, `/v1/telemetry`

- Format: the explicit path, then `?format=sse|ndjson`, then `Accept`
  (`application/x-ndjson` selects NDJSON).
- SSE (`text/event-stream; charset=utf-8`): first `retry: 2000`, then per
  event `id: <event_id>` and `data: <envelope on one line>` and a blank line.
  No `event:` field. `: keepalive` every 15 s when idle.
- NDJSON (`application/x-ndjson`): one envelope per line; a blank line every
  15 s when idle.
- Resume: `Last-Event-ID` wins over `?last_event_id=`. The cursor is one event
  id or several separated by `,` (at most one per sequence stream: the main
  stream `<instance>-<n>` and the samples stream `<instance>-s<n>`). Per
  stream: same instance and retained: replay after it. Same instance but
  older than that stream's window: `: resume-gap <from>-<to>` (main) or
  `: resume-gap s<from>-s<to>` (samples) on SSE, directly before the first
  replayed event of that stream, then that stream's whole window. Unknown
  instance (producer restarted), malformed or no member for a stream: that
  stream's whole window. `?since=now`: live only. The two streams are
  replayed interleaved in emission order.
- At most 8 concurrent streams; the ninth gets 429 `overloaded` with
  `Retry-After: 1`.
- A slow subscriber loses its oldest undelivered events: the loss shows as a
  sequence gap, SSE subscribers also get `: dropped <n>`, and health and
  discovery count it as `subscriber_dropped_events`. It is not sent as
  `telemetry.dropped` (that event keeps meaning bus-queue drops seen by every
  consumer). The telemetry bus writer never waits on a subscriber: the hub
  is a `TelemetrySink` with a bounded ring and bounded per-subscriber queues,
  and each stream thread does its own socket writes.
- Streams end after the engine stops (they deliver `engine.stopped` first).

## Hooking up Observatory

```sh
sonder-infer serve --backend mock --port 11437
# Observatory dev server (http://127.0.0.1:5173) is in the default allowlist:
#   open http://127.0.0.1:5173/?fixture=0&connect=http://127.0.0.1:11437
# A preview on another origin needs:  --cors-origin http://127.0.0.1:4173
```

Observatory fetches `/.well-known/sonder-telemetry`, picks the SSE stream and
resumes with `Last-Event-ID` on reconnect. With `--token-file`, Observatory
must send the token as a bearer header; it never goes in a URL.

## Curl examples

```sh
curl -s http://127.0.0.1:11437/v1/sonder/health
curl -s http://127.0.0.1:11437/metrics
curl -s http://127.0.0.1:11437/v1/sonder/node
curl -s http://127.0.0.1:11437/v1/models
curl -s 'http://127.0.0.1:11437/v1/sonder/identity?model=default'
curl -s http://127.0.0.1:11437/v1/sonder/plan -H 'Content-Type: application/json' \
  -d '{"model":"model.gguf","ctx_size":32768}'
curl -s http://127.0.0.1:11437/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'X-Sonder-Run-Id: turn-1' -H 'X-Sonder-Parent-Request-Id: turn-1' \
  -d '{"model":"default","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
curl -sN http://127.0.0.1:11437/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":true,"stream_options":{"include_usage":true}}'
curl -s http://127.0.0.1:11437/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Check weather in Austin"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required"}'
curl -s http://127.0.0.1:11437/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":8,"logprobs":true,"top_logprobs":3}'
curl -s http://127.0.0.1:11437/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"default","input":"Reply with OK.","max_output_tokens":16}'
curl -sN http://127.0.0.1:11437/v1/telemetry/sse
curl -sN -H 'Last-Event-ID: tel-0123456789abcdef-41' http://127.0.0.1:11437/v1/telemetry/sse
curl -sN 'http://127.0.0.1:11437/v1/telemetry/ndjson?since=now'
```

## Tests

`sonder.server.*` (`src/server/tests`) runs in-process servers on ephemeral
loopback ports with the mock backend and a raw-socket client: response
shapes, every error code, auth, the Host check, CORS, request limits, the
connection and subscriber caps, chat (streaming and not), correlation
headers in envelopes, disconnect cancellation, SSE and NDJSON framing,
heartbeats, resume, backpressure (NDJSON counters and the SSE `: dropped <n>`
comment with its matching sequence gap), 503 `not_ready` during a drain,
lingering close for clients that send the whole body first, `Expect:
100-continue`, duplicate `Host` headers, descriptor exhaustion (503 through
the reserve descriptor, no CPU spin), a backend whose `probe()` and
`load_model()` block (health stays responsive; `stop()` during `start()`),
model residency (defaults load everything before ready and never unload;
lazy loading on first use; one load for concurrent first requests; idle-TTL
eviction and reload; a pinned model outlives the TTL; the max-resident cap),
and `serve_main` (help, usage errors, ready file written and removed, port in
use, wildcard-bind banner, graceful shutdown). No network services or weights
are needed. `fuzz/fuzz_http_request.cpp` fuzzes the request head parser and the
chat request mapper.

## Deviations from the contract text

These follow the contract review, which overrides the contract where they
conflict:

- Default CORS origins apply to read-only GET routes only; POST needs an
  explicit `--cors-origin` or a token. `--capture-text` and `--text-capture on|full` require a token.
- Per-subscriber losses are reported per subscriber (`: dropped <n>`, sequence
  gaps, `subscriber_dropped_events`), not as `telemetry.dropped` on the shared
  stream.
- Every JSON body carries `sonder.api_version` (Runtime's transport cannot
  read response headers).
- `num_ctx`, `typical_p` and `repeat_last_n` are accepted as extensions, and
  unknown top-level fields are ignored.
- Ollama identity is always `null` with a reason in v1.
- `model` in responses is the resolved id, never `default`.
- Discovery adds `vocabularies` and `stats`; health `telemetry` adds
  `subscriber_dropped_events`.
- Codes for conditions the contract table leaves open (400
  `malformed_request`, 405 `method_not_allowed`, 408, 411, 413, 431, 505) are
  listed in the error table above.

## Open questions

Recorded rather than invented (AGENTS.md):

1. **CLI argument parser.** The review asks `serve` to use
   `sonder::cli::parse_args` (`src/cli/cli_args.hpp`). That parser only knows
   two boolean flags and one repeatable option, and `src/cli` belongs to the
   `inf-cli-ux` lane, so `serve_main` has its own table-driven parser (strict
   numeric checks, `--key=value`, repeatable `--model`, `--model-dir` and
   `--cors-origin`). Folding both into one parser is left to `inf-cli-ux`.
2. **Windows. The Winsock paths mirror `src/net/http_client.cpp` but cannot
   be run in the Linux container; the `ci-windows` job must pass before merge.
3. **Producers on different hosts.** `mono_ns` merging is same-host (Linux)
   only; cross-host clock alignment is a non-goal for v1.
