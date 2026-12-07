# Integration notes: `eco/inf-serve` (module `src/server`)

Branch `eco/inf-serve` implements ecosystem contract v1 sections 2, 5
(Inference side), 6.1 and 7.1: `sonder-infer serve` and the live telemetry
transport. The module itself lives in `src/server/`. This branch acts as the
explicit integrator for the changes below outside the module (the contract
review assigns them to this lane); please review them as core changes.

## Root and core changes made on this branch

1. Root `CMakeLists.txt`: `src/server` added to `SONDER_MODULE_DIRS` (one
   line).
2. `include/sonder/inference/session.hpp`, `src/sessions/session.cpp`:
   additive C++ API only.
   - `Session::chat(messages, on_chunk, sampling_override, RequestOptions)`
     runs chat through the request runtime (scheduler, KV accounting, Sonder
     sampler for non-native chat on `token_logits` backends) with
     `request.queued.kind = "chat"`; native chat backends get the messages,
     others the `format_chat_prompt()` prompt.
   - `Session::generate` gains a defaulted `RequestOptions` parameter.
   - `RequestOptions { request_id, parent_request_id }`;
     `parent_request_id` goes on the five request lifecycle events.
   - `Session::last_scheduler_rejected()`.
   - `#define SONDER_HAS_SESSION_CHAT 1`.
3. `include/sonder/inference/telemetry.hpp`, `src/telemetry/telemetry.cpp`:
   `TelemetryOptions::role` (default `inference`) and
   `std::optional<bool> synthetic` (default unset), emitted as
   `producer.role` / `producer.synthetic`; `producer.synthetic` is omitted
   while unset, so hosts that do not set it (CLI, C ABI, bench) never label
   mock output `synthetic: false`;
   `TelemetrySink::write_event(sequence, line)` (default forwards to
   `write`), which the bus writer thread now calls.
4. `include/sonder/inference/engine.hpp`, `src/engine/engine.cpp`:
   `EngineOptions::server` (`EngineServerInfo {host, port, api_version}`),
   reported on `engine.started` as `attributes.server`.
5. `fuzz/fuzz_http_request.cpp`, `fuzz/corpus/http_request/*`,
   `fuzz/CMakeLists.txt` (target list), `fuzz/README.md`: new fuzz target for
   the request head parser and chat request mapper. The hardening workflow's
   loop over `sonder_fuzz_*` picks it up.
6. Tests for the core changes live in existing core files:
   `tests/test_chat.cpp` (Session::chat, native chat, parent ids) and
   `tests/test_telemetry.cpp` (role/synthetic, write_event sequences,
   engine.started server). `tests/CMakeLists.txt` is unchanged.

`include/sonder_inference.h` and `src/engine/c_api.cpp` are unchanged; the C
ABI stays at 1. No new dependency.

## Left for other lanes / the integrator

- CLI dispatch (lane `inf-cli-ux`): `tools/sonder-infer/main.cpp` should
  route `sonder-infer serve ...` to
  `sonder::inference::server::serve_main(args_after_serve, std::cout,
  std::cerr)` behind `#if defined(SONDER_HAS_SERVER)` and list `serve` in the
  usage text. `serve_main` handles `--help`, signals and exit codes itself.
  The CLI's own backend construction can switch to
  `sonder/inference/backend_setup.hpp` (`make_backend`,
  `backend_env_defaults`).
- CI (`.github/**`, integrator), once the CLI dispatch above has landed (it
  cannot run before): add a smoke step to `ci.yml` and the hardening ASan
  job: start `sonder-infer serve --backend mock --port 0 --ready-file
  $RUNNER_TEMP/ready.json`, wait for the file, poll `url` +
  `/v1/sonder/health` until 200 (the file means "listening"; models may
  still be loading), then SIGINT, expect exit 0 and the ready file gone.
- The `ci-windows` job must pass before merge: the Winsock paths could not be
  run in the Linux container.
- `docs/CLI.md` and `README.md` (not touched here) should mention `serve` and
  link docs/SERVER.md once the CLI dispatch lands.

## Open questions (recorded, not decided here)

- ADR-020 is marked proposed: the contract review asks for owner sign-off
  in all three repositories before it is accepted.
- Cancelling a model load: `Backend::load_model()` takes no cancellation
  token, so a shutdown during startup waits for the backend call in progress
  (bounded by the backend's own timeouts; Ollama metadata calls are capped
  at 60 s). A second SIGINT/SIGTERM exits at once. A cancellable load would
  need an additive `Backend`/`Engine::load_model` overload with a
  `CancellationToken`, which is a core API decision.
- Labelling CLI, C ABI and bench recordings synthetic: those hosts now omit
  `producer.synthetic` (unknown). Having the engine derive it (for example
  when only the mock backend is registered) would badge them in Observatory,
  but events emitted before registration would stay unlabelled; left for
  the core owners.
- The engine scheduler's 429 path is unreachable with the current request
  runtime (see docs/SERVER.md, Errors). If the runtime starts setting
  sequence fingerprints or stops clamping `max_new_tokens`, add an HTTP test
  for it.

# Integration notes: `eco/inf-cli-ux` (CLI UX and serve/chat dispatch)

Branch `eco/inf-cli-ux` builds on `eco/inf-serve`. Lane files:
`tools/sonder-infer/main.cpp`, `src/cli/**` (new header-only
`cli_spec.hpp`, `cli_values.hpp`, `cli_env.hpp`,
`sonder_infer_commands.hpp`), `bench/tools/sonder_bench.cpp`,
`tests/test_cli_*.cpp`, `tests/CMakeLists.txt`, the CLI smoke step of
`.github/workflows/ci.yml`, `README.md`, `docs/CLI.md` (new) and
`docs/integration/chat-cli.md`.

## Wiring

- `sonder-infer serve ...` calls
  `sonder::inference::server::serve_main(args_after_serve, std::cout,
  std::cerr)` under `SONDER_HAS_SERVER`; `help serve` calls it with
  `--help`. Without the module, `serve` exits 2 with a clear message.
- `sonder-infer chat` runs every turn through `Session::chat` under
  `SONDER_HAS_SESSION_CHAT` (request telemetry with `kind = "chat"`).
- Backends are built with the shared `make_backend()` and the environment is
  read with `backend_env_defaults()` (`sonder/inference/backend_setup.hpp`)
  when `SONDER_HAS_SERVER` is defined, so `serve` and the other commands
  agree; `src/cli/cli_env.hpp` holds an equivalent fallback for builds
  without the module, and `tests/test_cli_spec.cpp` checks both agree.

## Changes outside the lane's file list

1. `src/server/src/serve_main.cpp` (the one narrow edit of serve's argument
   parser that the contract review allows): an unknown option now uses
   `sonder::cli::unknown_option_message()`, e.g.
   `unknown option --prot (did you mean --port?)`. The table and all other
   behaviour are unchanged.
2. `bench/include/sonder/inference/benchmark.hpp` and
   `bench/src/benchmark.cpp` (module `bench`, additive): `bench::Options`
   gains `run_id`, `agent_id`, `task_id`, `workload` and `priority`, applied
   to every benchmark session, so `sonder-infer bench` can honour the
   correlation flags (lane scope item 6). `run_id` still defaults to
   `label`.
3. `tests/cli_expect.cmake` (new CTest driver for the exact-exit-code CLI
   smoke tests) and `tests/fixtures/chat_repl_input.txt` (REPL input).

## Stale statements in docs owned by `eco/inf-serve` (not edited here)

The lane may not edit these files; the integrator should update them when
merging, because the dispatch now exists:

- `docs/SERVER.md` lines 3-9: drop "The `sonder-infer serve` command line is
  not dispatched yet ... prints `unknown command serve` ...".
- `docs/SERVER.md` "Running it", the paragraph starting "The `serve`
  subcommand is to be dispatched by the CLI": the CLI dispatches it
  (`tools/sonder-infer/main.cpp`).
- `docs/SERVER.md` "Open questions" 1-3: (1) serve keeps its table parser
  but shares the unknown-option wording and suggestions with
  `src/cli/cli_spec.hpp`; (2) the CLI now uses `make_backend()` and
  `backend_env_defaults()`; (3) the `ci.yml` CLI smoke step now starts
  `serve --port 0 --ready-file`, polls health and sends SIGINT (Linux job).
  The hardening workflow's ASan job has no serve smoke yet (`.github/**`
  outside the CLI smoke step is not in this lane).
- `docs/ROADMAP.md` Phase 1: tick "`sonder-infer serve` command-line
  dispatch".
- The "Left for other lanes" list above: the CLI dispatch, the shared
  backend factory, the `ci.yml` smoke and the `docs/CLI.md`/`README.md`
  items are done on this branch.

## Open questions

- `sonder-bench` keeps exit codes 3 (backend unreachable, load failed) and 4
  (`--require-idle` refused) rather than 1; see docs/CLI.md.
- `--ollama-allow-remote` and plain HTTP: the Ollama client
  (`src/backends/ollama/ollama_client.cpp` `make_request()`) checks only the
  host once `allow_remote` is set, so on its own it would send prompts over
  plain `http://` to a remote host. The CLI now refuses that combination with
  exit 2 for every command (`resolve_backend()`, and a pre-check in
  `cmd_serve()` before `serve_main()` runs), using
  `cli::is_plain_http_remote()` (unit-tested against `net::parse_url()` and
  `net::is_loopback_host()`). Direct library users of
  `OllamaBackendOptions::allow_remote` or `BackendSetup` are not covered.
  Owners of the Ollama module and `src/server` should decide whether
  `make_request()` (or `make_backend()`) enforces "https:// only for remote
  hosts" itself; both are outside this lane. `https://` needs
  `SONDER_WITH_TLS=ON`, which root CMake does not include
  (correction 2026-11-20: root CMake does include `cmake/SonderTls.cmake`
  via `include(SonderTls)`, but the option defaults to OFF, so a default build
  still cannot reach a remote host).
- `serve` keeps its own parser (`src/server/src/serve_main.cpp`; this lane
  used its one allowed edit for the shared unknown-option wording). Its other
  errors have no `serve:` prefix and its numeric errors do not echo the bad
  value (`--port must be an integer from 0 to 65535`). `--help` now wins for
  `serve` as for the other commands because `cmd_serve()` checks for it
  first. Aligning the remaining messages is left to the server module's
  owner; docs/CLI.md "Option syntax" records the difference.
- `TelemetryBus::emit_effective_execution` gained a defaulted trailing parameter, so its mangled C++ symbol changed:
  source stays compatible, but a prebuilt C++ consumer must be rebuilt. The C ABI is unaffected.
- `run_chat_repl()` was removed; `run_chat_session()` is the only chat loop.
  Its commands and EOF handling: unknown `/word`
  lines are rejected instead of sent, commands match on the first word
  (`/exit now` exits), and EOF with a pending prompt prints a newline.
- The Windows paths of the CLI (`_isatty`, enabling
  `ENABLE_VIRTUAL_TERMINAL_PROCESSING` for colored REPL labels, CRLF output
  in the CTest driver) are written for MSVC but were not run in the Linux
  container; the `ci-windows` job must pass. The `serve` part of the CI smoke runs on Linux
  only (signal delivery from Git Bash to a native process is not reliable).

# Integration notes: `feat/launch-profiles` (typed launch profiles)

Everything lives in the server module (`src/server`); see
[docs/integration/launch-profiles.md](docs/integration/launch-profiles.md).

- **KV-cache options (#45).** A llamacpp profile's `batch_size`,
  `ubatch_size`, `cache_type_k`, `cache_type_v` and `flash_attn` set #45's
  `BackendSetup` fields (`llamacpp_batch_size`, `llamacpp_ubatch_size`,
  `llamacpp_kv_cache_type_k`, `llamacpp_kv_cache_type_v`,
  `llamacpp_flash_attention`) with the same value names; the compile-time
  switch that waited for those fields is gone now that they exist. With
  `--profile`, `serve` refuses #45's five flags (the profile's typed fields
  own them). Without a profile, the five flags now apply to `--backend
  llamacpp` only: any other backend exits 2 with "option --X applies only to
  --backend llamacpp; for llamaserver set it in the JSON args" instead of
  ignoring them (the GPU lane's finding; default llamacpp behaviour is
  unchanged).
- **Model residency (#43).** The per-model binding (load name, sampling
  defaults, `/v1/models` metadata) is looked up from
  `ServerOptions::profile_bindings` by served id. `load_served_model()` uses
  the load name, so eager, lazy and post-eviction loads all load a llamacpp
  profile's GGUF path; sampling defaults apply after the residency resolves
  `default` to the served id, for `/v1/chat/completions` and `/v1/messages`.
- `threads`/`threads_batch` are rejected for llamacpp profiles although
  `LlamaCppBackendOptions::threads` exists, because `BackendSetup` has no
  field for it. A follow-up can plumb it.
- **Overlap with `sonder-infer tune` (#44/#51).** tune writes a spawn config
  (`tuned.json` with raw `args`) and has its own GGUF header reader
  (`tune_model.cpp`); launch profiles are a typed schema with their own
  reader and a fit check. Key names differ (tune's `no_kv_unified` vs
  `kv_unified`, `cache_ram` vs `cache_ram_mib`), and a tuned config's `args`
  cannot be combined with `--profile` (it refuses config `args`). Unifying
  the two readers or schemas is an owner decision, not done here.
- `ServerOptions` gains `profile_bindings` and `profile_catalog` (additive;
  empty keeps every code path unchanged). `/v1/models` gains
  `data[].sonder.profile` and `sonder.profiles` only when a profile is served.
- Windows VRAM detection uses DXGI (`dxgi.lib` via `#pragma comment`, MSVC
  only); other platforms need `vram_budget_mib` or `--vram-budget-mib`.
- **Runtime status interplay** (#35, VRAM-spill guard). Rebased onto it:
  `data[].sonder` carries `runtime` (from #35, when the backend reports it)
  and `profile` (from this branch) side by side. When the running context
  differs from the profile's (spill guard `auto_fit`), the served profile's
  `context_length` is the running value and `configured_context_length` the
  profile's. `capabilities` lists only what Sonder's endpoint accepts;
  `vision`/`tools` are in `upstream_capabilities` because
  `/v1/chat/completions` rejects tool definitions and image content.

## Closeout follow-up: ignored direct-backend flags

The server module now refuses `--gpu-layers`, `--context-length`,
`--moe-experts` and `--tensor-override` for every backend except `llamacpp`,
alongside the existing batch/KV/flash-attention flag rule. Previously these
four options populated only direct llama.cpp settings and were silently
ignored by mock, Ollama and llamaserver. The refusal is a usage error (exit
2) before model loading or server startup. `--device` remains a valid
telemetry/health label for every backend, and llamacpp profiles retain their
command-line placement options.

Outside the module, `docs/integration/launch-profiles.md` now documents the
complete backend-only flag list. The public `serve_main` regression checks
all nine options against mock, Ollama and llamaserver and confirms the
llamacpp path accepts them.

The qualification pass also found a GCC 14.2 warnings-as-errors build failure
in the existing llamaserver tune report's conditional JSON-value initializer.
`src/backends/llamaserver/tune.cpp` now initializes the optional counters as
null and sets available values explicitly. This preserves JSON field order,
unsigned counts, zero acceptance and unavailable ratios; the existing tune
serialization tests exercise those distinctions. No warning is disabled.

The integrator also adds the stdlib-only POSIX runner `scripts/stress_mock.py`
and its reproduction guide `docs/integration/stability-smoke.md`. It runs
bounded mock-only streaming/nonstreaming fan-out and drains active streams
on SIGINT, with generated receipts kept outside Git.

## SDK request parent integration — 2026-10-05

The parent-only SDK slice crosses module boundaries explicitly: append-only
C header and core ABI wrapper; Python mirrors/loader/API/exports; native C11,
C++ and Python tests; three bounded qualification/fixture scripts; public
documentation and the integration note at
`docs/integration/cabi-request-parent.md`. Native RequestOptions, session/run
ownership, HTTP server, scheduler/KV, telemetry schema and dependencies are
unchanged. Default symbols remain usable, optional metadata symbols require
explicit support, and the broader scheduling/request/callback item remains
open. Root integration owns publication and exact-revision qualification.

## CI follow-up: real mock lifecycle stress

The existing Linux `build-test` context now runs `scripts/stress_mock.py`
against its newly built CLI for three cycles, replacing the redundant idle
health/SIGINT subsection of the CLI smoke. CTest and all CLI/telemetry
assertions remain. The bounded step verifies 204 synthetic requests,
stream usage/termination, twelve active-stream drains, process exit and
ready-marker removal; it publishes JSON receipts and console logs without
masking the harness exit status. No required context is added or renamed.
The same step runs two stdlib CLI-boundary failure controls, including a
real completed cycle followed by a failed restart.

Outside CI, the existing script now preserves completed-cycle evidence in
a failure receipt, requires ready health HTTP 200, and checks health reports
four admitted model requests with all four futures active after first-token
admission, sampled sequentially immediately before sending SIGINT. Those streams use
16 tokens (the mock fixture's maximum); CI explicitly uses a 40 ms mock
delay to give the signal a longer bounded tail inside the existing two-second
grace. This remains mock transport/lifecycle qualification,
not a native model quality or throughput measurement.

## GGUF routed-expert header observations — bounded follow-up

Provisional scope is the `src/server` module under root integration. The
additive C++ header value, parser and synthetic tests stay in:

- `src/server/include/sonder/inference/launch_profile.hpp`
- `src/server/src/vram_estimate.cpp`
- `src/server/tests/test_launch_profile.cpp`

Cross-area documentation changes for the integrator are additive updates to
`docs/PLACEMENT.md`, `docs/ROADMAP.md` and this integration note. No root
CMake, common backend interface, `ModelDescriptor`, C ABI, Python, telemetry,
CLI, dependencies or cache/scheduler/session code changes are needed.

The optional count pair is a header-byte observation of original scalar
integer metadata and exact unique namespace keys. Missing/invalid values
stay unset; model names and array maxima supply no evidence. Existing cache
architecture, cursor/cancellation/rollback behavior, VRAM estimates and
manual expert placement remain unchanged. This does not implement a planner,
backend artifact identity or Runtime task-quality classification. Exact
same-artifact revision binding must precede any later policy consumption or
backend descriptor propagation.

This slice does not replace the separately retained callback-exception
rollback candidate or merged Python close synchronization. Root integration
owns application, exact-revision qualification and publication; no new lane
ownership or live model qualification is claimed here.

## C++ token callback exception lifecycle recovery

Provisional sessions scope: `src/sessions/session.cpp`. Cross-area integrator
changes are the public comment in `include/sonder/inference/session.hpp`,
controls in existing `tests/test_session.cpp`, `tests/test_engine_runtime.cpp`
and `tests/test_c_api.cpp`, and the additive
`docs/integration/request-callback-exceptions.md`. No root CMake, C ABI layout,
backend execution, scheduler/cache policy or Python changes are needed.

This follows the separately retained callback recovery audit after the merged
GGUF header observation slice. It clears internal request latches on ordinary
callback exceptions and attempts acquired-id finalization once, preserving
closed state and the original exception. It does not replay delivered effects,
change Runtime journal/rollback ownership, or claim allocator/backend recovery.
The isolated Linux Debug build and all 945 native tests passed, including the
six new recovery cases. A separate mock driver reproduced two baseline defects
and completed 512 concurrent failure/reuse pairs plus two closed controls, with
once-only terminal/release evidence and zero final logical resources. Normal
cost retains 2,048 raw measurements across both binaries; observed candidate
p95 times increased, so no speedup or production overhead bound is claimed.
See the integration document for exact receipts, timings and supported limits.
Publication still follows required checks on the exact public revision.

## llama-server prefill cancellation observation

Test-only scope: `src/backends/llamaserver/tests/fake_server.hpp` and
`test_backend.cpp`; this integration note is the only cross-module change.
The fake's request-body publication precedes response headers and httplib's
provider admission. Cancelling at that point can bypass its write-based
disconnect observer. A bounded provider-entry barrier now establishes that
headers have been sent, holds token payload until cancelled generation has
returned, and then observes peer closure through the actual sink peer/write
checks. Gate timeout and normal provider completion never count as closure.

Controls cover a live held peer and pre-cancelled generation, plus twenty
serial and sixteen requests across two joined workers with alternating
scheduling yields. Assertions run after joins and check cancelled status,
zero token callbacks and exactly one observed closure per cancelled request.
The existing three-second entry wait and one-second observation window remain
bounded. Production transport/backend code, privacy, batching, cursor,
recovery and rollback contracts are unchanged. This repairs an observer blind
spot; the precise branch taken in the earlier main ASan failure is unknown.
Native and hosted qualification are pending; loopback fake traffic provides
no provider/model quality or throughput evidence.

Subsequent local qualification on 2026-10-06 passed the offline GCC 14 Linux
Debug configure, build, discovery, focused controls, full CTest and diff gates.
All three new controls passed in 3.52 seconds; all 962 native tests passed with
zero failures, errors or native CTest skips in 70.91 seconds. The repetition
case passed 180 assertions in each focused/full invocation, and the retained
case passed five: 73 synthetic cancellation observations total. Supervisor
cleanup reached ECHILD without cleanup signals; deliberate fixture child
statuses remain recorded. Old source/build/raw scopes and cached dependencies
were preserved. Independent source and completed native data reviews passed.

Native qualification SHA-256:
`33c49b611e43e89c0d2316fd9e05faf624ecb0c2a0ec16ed952d6eb24c3c92fc`.
Independent data review SHA-256:
`d78df41e2ac86ed809b74563568a0f8a0d098bd2241dd2d1508bf53068490fcd`.
The tested code is a frozen uncommitted overlay on `d8d02d3ae8d5`; its build
stamp remains that base, with TLS and llama.cpp disabled. This later notes
append does not restamp those executions as a published revision build.
Hosted checks and merging still require the exact final public revision.

# Host-memory admission for very large MoE models (branch `claude/si-mem-admission`)

Not built or run when written (the build step is separate). Files:
`include/sonder/inference/device.hpp`, `src/devices/device.cpp`,
`src/server/src/vram_estimate.cpp` and `src/server/include/sonder/inference/launch_profile.hpp`
(the estimator and its structs live in the server module, not under
`src/backends/llamaserver/`), `src/backends/llamaserver/{host_memory,supervisor_host_memory}.*`,
`supervisor.{hpp,cpp}`, `supervisor_residency.cpp`, and their tests
(`tests/test_device_memory.cpp`, `src/server/tests/test_moe_placement.cpp`,
`src/backends/llamaserver/tests/test_host_memory.cpp`).

Left for the integrator (outside the scoped files):

- Wired (review fix 6): the llamaserver JSON config has `host_memory`
  (`reserve_mib` default 2048, `override_refusal`, and `floor` with `enabled`,
  `policy` warn|stop_admission|restart_smaller_ctx, `floor_mib`, `resume_mib`,
  `consecutive_samples`, `sample_interval_ms`, `restart_cooldown_ms`,
  `max_restarts`) -> `BackendSetup::llamaserver_host_memory` ->
  `LlamaServerBackendOptions::host_memory` (new public struct
  `LlamaServerHostMemoryOptions`) -> `SupervisorOptions::host_memory`. `serve`
  fills the two estimate fields from the active llamaserver profile's
  `VramEstimate::host_resident_bytes` / `host_private_bytes` whenever its GGUF
  header reads, including a CPU-only profile (`n_gpu_layers` 0; no VRAM fit
  check then, and its catalog metadata carries no estimate). An unreadable
  header gives no pre-spawn check and a log note. No CLI flag was added.
  `profile_catalog` is declared in `server.hpp` so tests can drive this wiring.
- A pre-spawn refusal is terminal on every iteration, including a crash
  restart after the OOM killer took the child at a low-memory moment; the
  supervisor then stays failed.
- mmap/mlock: only `-lm/--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`
  (llama.cpp b11195 arg.cpp) is modelled; `LLAMA_ARG_LOAD_MODE` and the other
  `LLAMA_ARG_*` placement env forms the child inherits (`LLAMA_ARG_FIT`,
  `LLAMA_ARG_N_GPU_LAYERS`, `LLAMA_ARG_REPACK`, `LLAMA_ARG_N_CPU_MOE`,
  `LLAMA_ARG_CPU_MOE`, `LLAMA_ARG_N_CPU_FFN`, `LLAMA_ARG_OVERRIDE_TENSOR`) are
  noted at startup ("inherited ... is not modelled"), not modelled.
- Host-placed tensors of type Q4_0, Q8_0, Q4_K or IQ4_NL are counted as private
  memory at 100% (llama.cpp b11195 repacks CPU weights, including MUL_MAT_ID
  experts, into a private repack buffer) unless `-nr`/`--no-repack` is in
  `extra_args`; `LLAMA_ARG_REPACK` (env form) is noted, not read; `--repack` re-enables it. `VramEstimate::host_repacked_bytes`
  reports it. Whether a given CPU actually repacks a given type is UNVERIFIED
  (check a `--cpu-moe` run for CPU_REPACK buffer lines); the estimate assumes it does.
- `--fit` path: with a llamaserver profile that leaves `n_gpu_layers` unset,
  `fit` on (the default) and no tensor override (`-ot`, `--cpu-moe`,
  `--n-cpu-moe N>0`, `--n-cpu-ffn N>0` make upstream fit abort; `--n-cpu-moe 0`
  does not), llama-server sizes the offload itself. The host estimate then also
  counts what does not fit the VRAM budget (detected VRAM minus 1.5 GiB, or
  `vram_budget_mib`) plus llama-server's 1 GiB fit margin, experts first
  (`VramEstimate::host_fit_applies`, `host_fit_overflow_bytes`). The budget is
  not free VRAM: if other processes hold VRAM, more overflows than estimated.
  `--fit-target` is not parsed. With no budget known the estimate is a lower
  bound (`host_estimate_lower_bound`) and the supervisor raises the
  `host_memory_estimate_lower_bound` warning; set `vram_budget_mib` or
  `n_gpu_layers`. VRAM-side numbers are unchanged. A llama-server build with no
  GPU device puts everything on the host, which the estimator cannot see.
- Remaining mmapped experts (types with no repack path) are counted resident at the declared active/total ratio (one
  token's working set); steady decode touches more, so the pre-spawn estimate
  is optimistic for those models. Set `VramEstimateInputs::expert_resident_fraction`
  or a larger `reserve_mib` to cover it.
- Linux: `memory.current` includes page cache charged to the cgroup, so inside
  a tight container serving an mmapped GGUF the headroom can read near zero
  while the memory is reclaimable (the floor guard may trip early). The
  namespace-root cgroup (`0::/`) is now read.
- Unverified: whether b11195 `-ot` accepts `CUDA_Host`/`*_Host` buffer-type
  names (arg.cpp lists only `ggml_backend_dev_buffer_type` names).
- `HostMemory` is not yet in the runtime JSON or health output; the guard
  surfaces through `runtime_status().warnings` (`host_memory_low`,
  `host_memory_unknown`, `host_memory_admission_override`) only.
- Linux/macOS: available commit is reported unknown; macOS available physical
  memory is unknown. cgroup v1 limits are not read (v2 only).
- `--no-kv-offload` is not modelled in the host/VRAM split.
- Build/test evidence: the earlier C1041 (PDB contention on sonder_inference.pdb) failures were environmental. The lane has since been built with msvc-debug via build.ps1 and the llamaserver tests run (see the PR for the ctest results); the full suite was not run locally.
- Correction 2026-11-20 (the two bullets above about the runtime JSON and unknown availability
  describe the lane as written): `HostMemory` readings are still not exposed, but the warnings
  are in `GET /v1/sonder/health` (`backends[].runtime.warnings`) and `/v1/models`
  (`sonder.runtime.warnings`). On Linux available physical memory is known, so only macOS or an
  unreadable cgroup v2 limit gives `host_memory_unknown`; unknown commit skips only the commit
  comparison. Current operator-facing text:
  [docs/integration/llama-server.md](docs/integration/llama-server.md#host-memory-admission-moe-offload).

## `claude/si-weight-manifest` (module `src/artifacts`)

Weight-content digest manifests (ROADMAP "associate inspected content with loaded
bytes", first half). Reference: `docs/integration/weight-manifest.md`.

Changes outside the module, for the integrator:

1. Root `CMakeLists.txt`: `src/artifacts` added to `SONDER_MODULE_DIRS` (one line).
   The module needs `src/server/src/sha256.cpp` and skips itself without it.
2. `src/cli/sonder_infer_commands.hpp`: `weights_command()` spec, listed in
   `all_commands()`. `tools/sonder-infer/main.cpp`: `weights` dispatch to
   `weights::weights_main` behind `SONDER_HAS_WEIGHT_MANIFEST`.
3. `docs/MODULES.md`, `docs/CLI.md`, `docs/integration/weight-manifest.md`.

Supervisor integration point (not wired in this lane): before the llamaserver
supervisor spawns, call `weights::parse_manifest` on the configured manifest, then
`weights::verify_manifest(model_dir, manifest, options)` with `options.sample = N` and a
recorded `options.seed` for a scheduled check, or `options.full = true` at install time,
and refuse the spawn when `report.exit_code() != 0`, logging the `VerifyReport`. Run it
off the request path: hashing 100 GB takes minutes, and it polls a `CancellationToken`
once per buffer. The verified bytes are not bound to what llama-server maps (TOCTOU).

Not done / open:

- Build and test status: the msvc-debug ctest run from an empty build directory passed
  1013/1013.
- Symlink refusal tests skip with a message where the platform denies symlink creation
  (unprivileged Windows); the directory-link case falls back to a junction (`mklink /J`)
  and covers the reparse-point branch there (whether that branch executed, rather than
  skipped, in the msvc-debug run is not confirmed here). The Windows unpaired-surrogate name path (caught in
  `list_directory`) has no test; the POSIX non-UTF-8 name case does.
- No `--json` output for the CLI, no resume or parallel hashing.
- ROADMAP checkbox left unchecked: loaded-byte association is still open.

## `claude/si-colibri-attach`: slow OpenAI-compatible attach (colibri)

Scope: `src/net/http_client.*`, `src/backends/llamaserver/` (header, backend,
protocol, one new test file and its CMake line), `src/server` config loader
(`backend_setup.*`, JSON keys `api_key_env`, `idle_timeout_ms`,
`first_content_timeout_ms`, `keepalive_gap_ms`, `unlimited_request_timeout`,
`upstream_grammar`, `stall_guard.generic_progress`, policy `cancel`),
`docs/integration/`.

Known gaps:

- `prefix_warmup.cpp` does not send the Authorization header, so `api_key_env`
  is refused together with `warmup`.
- Native `attached_monitor_` requests do carry the header (built from
  `prepare()`); its behaviour with a keyed native upstream is untested.
- The api_key_env bearer token is copied into the native-attach monitor's
  request at construction, so rotation is picked up by completion requests
  but not by monitor polling.
- With `unlimited_request_timeout`, a stream that sends only keepalives after
  its first content is bounded only by `stall_guard.generic_progress` with
  policy `cancel`; enable it for unattended use. Total silence is bounded by
  the now-mandatory `idle_timeout` (`unlimited_request_timeout` requires both
  `first_content_timeout` and `idle_timeout`).
- `COLI_VISIBLE_KEEPALIVE=1` on the colibri side must not be set: its keepalive
  (`reasoning_content: "."`) is non-empty reasoning text, so it counts as
  progress and defeats `first_content_timeout` and the stall watchdog. The
  default keepalive (`reasoning_content: ""`) is correctly not progress.
- No live `coli serve` was available; wire behaviour is from the review notes.

Behaviour change: with `native_completion=false`, thinking controls are now
sent as top-level `enable_thinking` / `reasoning_effort` and
`chat_template_kwargs` is no longer sent. A vLLM/TabbyAPI attach that relied on
`chat_template_kwargs` is affected. Whether a compatibility switch is wanted is
an open design decision.

Config validation: `stall_guard.generic_progress` with `stall_guard.enabled:
false` is refused; JSON `idle_timeout_ms` / `first_content_timeout_ms` accept
0..86,400,000 ms to match the backend contract.

## `claude/si-fault-harness`: reliability-run harness

Adds supervisor fault-injection tests, a reliability-run driver and evidence
rules. Files: `tests/fault/*` (new), `scripts/reliability_run.py` (new),
`docs/BENCHMARK_PLAN.md` and `bench/README.md` (appended sections). One edit
outside "new files only": `tests/CMakeLists.txt` gains `add_subdirectory(fault)`
(needed to register the tests).

CTest names: `sonder.fault.*` (doctest cases in `sonder_fault_tests`, built only
when the llamaserver module is present) and `sonder.reliability_run.self_test`
(registered only when a Python 3 interpreter is found).

Origin: colibri `PORT_PLAN.md` item 7. The ideas (fault injection against a
real child, "a fault that never fired fails the run", host sampling) are
reimplemented; no colibri code was copied.

`sonder.fault.*` cases (8): kill child mid-stream; kill child during warm-up;
cancel during a long prefill; a client that stops reading; child that exits at
start; upstream that stops sending mid-stream (pins current behaviour: only the
request total timeout ends it, no restart); fault gate RED proof (a scenario
that injects nothing must fail `REQUIRE_FIRED`, expressed with
`doctest::expected_failures(1)`); control run (every fault gate reads zero).
They run `RUN_SERIAL` because they assert wall-clock bounds and port/pid state.

Results (msvc-debug, Windows, review cycle 5 run; sccache `-Z7` build configuration, not part of this change):

- History: the cycle-4 build was stale (76 of 151 objects had dependency
  records from sibling checkouts) and was not trusted. The cycle-4 re-review
  then showed the self-test failing 2 of 5 runs under a 24-process busy-loop
  load: the fault-window controls shared one fake server whose failure period
  was scheduled by wall clock, so a slow fault subprocess leaked failures into
  the next control or started them after the run ended.
- Fix: `_fault_window_controls` in `scripts/reliability_run.py`. Each control
  has its own fake server. The failure state is switched by events
  (`/__flaky/begin|wait|end|arm`; `wait` blocks until the server has failed a
  request), and each run ends on an observed event (`run(args, stop_event)`;
  `--duration` is only a ceiling) read from `events.jsonl` and
  `requests.jsonl`. The controls run twice: once with prompt fault commands and
  once with the fault subprocess sleeping 2 s before its first request and 2 s
  before exiting, which is the load-independence proof. The negative control
  is fail-closed: if no failure is seen after the window ended it reports
  "control inconclusive". The ctest TIMEOUT is now 300 s.
- RED proof: with `in_fault_window` forced to return False, the self-test
  fails the positive and no-recovery controls in both the fast and lag passes
  and the helper check.
- Trusted build: `ninja-foreign-deps.py --delete` removed 76/76 stale objects,
  rebuild with `SCCACHE_RECACHE=1` (exit 0, 0 errors, 0 warnings, 180 compiles),
  and `ninja-foreign-deps.py build/msvc-debug` afterwards reports
  "objects with dependency records: 151; foreign (sibling-checkout) deps: 0".
- Round 5: sections 2 and 4c of the self-test now end on an observed event
  (`_run_until`: an ok request after the fault finished), with `--duration`
  only a ceiling, and a 2.5 s-slow fault command proves it for both shapes.
  `expected_samples` is computed from the elapsed time of an early-stopped run.
  Controls use `sample_interval == duration` and must pass every criterion
  (the healthy run alone tolerates a starved sampler), and the `/__flaky/wait` give-up is 50 s. The earlier
  "44.5-50.2 s under load" claim was wrong: that load was not effective (idle
  is about 45-52 s). Effective load (24 CPU-bound busy loops; the self-test took
  74, 104, 107 and 285 s, up to about 6x idle): final code 4/4 passed. Earlier
  iterations under that load failed from starvation of the 60 s fault
  subprocess limit, the 30 s wait give-up (since 50 s) and host_samples, which
  is why those were changed. Under 40 busy loops (1000 s) nothing can pass; that is outside the design.
  The ctest TIMEOUT is 900 s for this reason.
- Round 6 (round-5 BLOCKING items): a 0.8 s stall between the fault row and the
  recorded window end made failures precede the recorded end, so run() exempted
  them. Now the window is recorded first and the `fault` event row carries
  `start_rel`/`end_rel` (same values as `faults.windows_s`); the self-test
  watcher acts only on rows in files (no sleeps/margins), every run ends on a
  witness row (`duration` is a fail-closed ceiling), `host_samples` is computed
  by `host_samples_ok` (tested on fixed tuples and with a starved sampler;
  `summary.host.samples_expected_min` added), and a third control pass injects
  0.8 s stalls at 5 points via `run(args, stop_event, seams)`. Idle self-test
  about 57 s.
- `sonder_fault_tests.exe -tc="fault gate*"` (checked in review 4) prints the
  failing `REQUIRE 0 > 0` "fault 'die_midstream' never fired", then "Failed
  exactly 1 times as expected", 1 passed, rc 0.
- The full 1003-test ctest passed on the round-4 trusted build (1003/1003). Not yet run: the manual RED
  proofs (die-after removed; `/v1/v1` stripping removed).

Not done / not verified:

- Linux branches of `fault_sock.hpp` and `process_gone` (`/proc`) are covered
  only by CI. Strict-warning presets (`/WX`, `-Werror`) likewise.
- Untested assumptions: after an abrupt child exit the HTTP client reports
  `protocol_error` or `io_error` (the test accepts either); a non-reading
  client with a 4 KiB receive buffer back-pressures a 4 KiB send buffer on
  loopback on both Windows and Linux (if not, the stall test fails on its
  `write_timeout` gate rather than passing vacuously).
- Request-level cancellation and client-stall behaviour are asserted at the
  child and client boundary; the supervisor does not expose its active-lease
  count, so "lease released" is evidenced by the next acquire and a clean
  `stop()` with every child gone and every port refusing connections.
- The mid-stream stall test pins today's behaviour (no idle or inter-chunk
  timeout). If one is added, its `elapsed >= 900 ms` bound must be revisited.
- `reliability_run.py` has no real-server run recorded: no live endpoint or
  weights were used. The process read rate is Windows all-I/O (sockets included) or Linux
  storage reads, not a disk or paging counter; there is no host-wide disk counter. VRAM needs `nvidia-smi` on PATH, else it is `null`.
- `faults_fired` proves only that a `--fault` command exited 0. Whether the
  fault had an observable effect is checked only with `--pid-file` and
  `--expected-restarts`; making every fault window require an effect is an open
  design decision (some faults are legitimately invisible to the driver).
- `--request-timeout` is exact over the body; a server trickling header bytes
  can overrun it by up to one per-operation wait.

## `claude/ret-02-ollama-cloud`: Ollama Cloud provider (module `src/backends/ollama_cloud`)

Reference: `docs/integration/ollama-cloud.md`. Changes outside the module:

1. Root `CMakeLists.txt`: `src/backends/ollama_cloud` added to
   `SONDER_MODULE_DIRS` (one line).
2. Core, additive only: `GenerateRequest::local_only` and
   `ChatRequest::local_only` (`include/sonder/inference/backend.hpp`),
   `RequestOptions::local_only` (`include/sonder/inference/session.hpp`),
   forwarded in `src/sessions/session.cpp` (generate and native chat paths).
   Default `false`, so every existing caller and backend is unchanged.
3. Server: `X-Sonder-Local-Only` correlation header (`Correlation::local_only`,
   `parse_correlation`), copied into `RequestOptions` for chat, completions and
   responses; added to the CORS allow-headers list. `BackendSetup` gains the
   `ollama_cloud_*` mirrors and `load_ollama_cloud_config()`;
   `make_backend()` / `available_backend_names()` know `ollama_cloud`;
   `sonder-infer serve --ollama-cloud-config PATH`; identity reports an honest
   null for `ollama_cloud`. Security-review follow-up: the server refuses
   `X-Sonder-Local-Only` against `ollama_cloud` before residency
   (`refuse_local_only_remote` in `server.cpp`, `kRemoteProviderBackend` in
   `server_policy.hpp`) for chat, messages, completions, responses,
   embeddings, rerank and score; the config gains `allow_custom_endpoint`
   and `max_response_bytes`.
4. `src/net/http_client.*` (security-review follow-up, additive):
   `HttpRequest::max_response_bytes` (0 = no cap, the default, so other
   callers are unchanged) caps every received byte; the serialized request
   head is reserved once, built without temporaries and wiped after sending
   and on every exit path.
5. Not done here: the C ABI and `sonder-infer` subcommands other than `serve`
   do not expose `ollama_cloud` or `local_only` yet; the default presets keep
   `SONDER_WITH_TLS=OFF`, so a deployment needs a TLS-enabled configure.

## `claude/ret-04-model-store` (module `src/models`)

Read-only reader that serves an existing Ollama model library in place (manifests-v2 and legacy
trees, manifest lists, params/template/system records, unsupported-entry reasons, opt-in digest
verification), the `ModelRegistry` lookup and `sonder-infer models import-ollama`. Reference:
`docs/integration/model-store.md`.

Changes outside the module, for the integrator:

1. Root `CMakeLists.txt`: `src/models` added to `SONDER_MODULE_DIRS` (one line). The module needs
   only core code (`json`, `common/sha256`, `common/safe_file`) and defines `SONDER_HAS_MODEL_STORE`.
   Security review follow-up (PR 135): the root file also adds `src/common/safe_file_win32.cpp` /
   `safe_file_posix.cpp` to the core library (one `if(WIN32)` block), and (round 2) links `ntdll`
   on Windows for `NtCreateFile` (handle-relative opens).
2. `src/cli/sonder_infer_commands.hpp`: the `models` spec gains the `models import-ollama` usage
   line, a note and an example. `tools/sonder-infer/main.cpp`: `models import-ollama` dispatches
   to `models::models_main` behind `SONDER_HAS_MODEL_STORE` (before the generic `models` command,
   so `models --backend ...` is unchanged); without the module it prints an error and exits 2.
3. `tests/CMakeLists.txt`: six `sonder.cli.models_import_ollama_*` tests that run the real
   `sonder-infer` binary against `tests/fixtures/model_store_empty` (an empty `manifests-v2/`), so
   the executable dispatch, `--json`, `--help`, the exit codes and a drive-shaped host name
   (`c:5000/ns/model:tag`) are covered end to end; gated on `SONDER_HAS_MODEL_STORE`.
4. `docs/MODULES.md` (module row) and `docs/CLI.md` (`models` row).
5. `src/common/safe_file.hpp` + `safe_file_{win32,posix}.cpp` (new, core): the handle-anchored
   no-follow opens (`OwnedFileHandle`, `open_anchored_regular`, `open_single_regular`,
   `is_link_like`) moved out of `src/artifacts/src/weight_manifest_io_{win32,posix}.cpp`, plus a
   check that rejects empty/`.`/`..`/NUL (and on Windows `:`/`\`) segments before opening.
   Round 2 of the review made every traversal start from an open directory handle:
   `open_anchor_dir` (follows a link at the root once), `open_anchored_file(anchor, rel, ShareMode,
   ...)` (Windows: `NtCreateFile` relative to the previous handle with `FILE_OPEN_REPARSE_POINT`;
   POSIX: `openat` + `O_NOFOLLOW`; `ShareMode::deny_writers` opens without `FILE_SHARE_WRITE`/
   `FILE_SHARE_DELETE` on Windows), `probe_anchored_dir`, `visit_anchored_dir` (handle-based,
   streamed enumeration with an entry cap; round 3 replaced `list_anchored_dir`, which returned a
   vector of every entry), `read_anchored_leaf_symlink` (POSIX: `readlinkat` + `lstat` only, the
   target is never resolved), `query_identity` (Windows: 128-bit `FILE_ID_INFO` id and 64-bit
   volume serial; the 64-bit fallback only for an unsupported class, marked
   `FileIdentity::weak_id`, which round 4 carries into the store's `FileStamp::weak_id` so such a
   file is hashed on every `first_use` resolve and never looked up in or added to the remembered
   digests), `read_some` and `OwnedFileHandle::release`. Round 3 also opens directories without
   `FILE_DIRECTORY_FILE` (the attributes are checked on the handle). Round 4 adds two test aids:
   `set_weak_identity_for_testing` (one atomic flag that marks every identity weak) and
   `dir_entries_visited_on_this_thread` (a thread-local count of the entries `visit_anchored_dir`
   handed to a callback). Round 5 compiles both only when `SONDER_INFERENCE_TEST_HOOKS` is defined
   (the root `CMakeLists.txt` defines it, publicly, exactly when `SONDER_BUILD_TESTS` is on), so a
   library built with `-DSONDER_BUILD_TESTS=OFF` has neither the flag nor a way to set it; the two
   tests that use them are guarded the same way. `open_anchored_regular(path, ...)` keeps its
   signature (it pins the path, then opens relative to it), so `src/artifacts` is unchanged apart
   from now using the relative opens; the `sonder.artifacts.*` tests cover it. `src/artifacts`
   keeps only `hash_open_handle`; `weight_manifest_io.hpp` re-exports the shared names with
   using-declarations.
6. `include/sonder/inference/json.hpp` / `src/common/json.cpp`: `ParseLimits::reject_duplicate_keys`
   (default `false`, so every existing caller behaves as before); the model store parses manifests
   with it. Test: `tests/test_json.cpp` "ParseLimits reject_duplicate_keys ...".

Integration hook (not wired in this lane): the native llamacpp backend should call
`ModelRegistry::add_ollama_dir(default_ollama_models_dir())` once and, when a model name is not an
existing file path, `resolve_for_load(name)` (never `resolve` for loading). It must load only from
the returned `VerifiedWeights` handles (`weights.files()[i].native_handle`, matched to the record's
model, shard, projector, adapter and draft layers by `find(digest)`; `draft_paths`: first = draft
model, rest = its shards), keep that object alive while the model is mapped, and never reopen
`model_path` or any other record path. By default `resolve_for_load` hashes every weight through
those handles (`weights.verified()`); the loader should refuse to load when `verified()` is false
unless the operator chose `first_use` or `off`. `verified()` means "hashed through this handle in
this call", not that the bytes are immutable from then on: POSIX cannot deny writers, and Windows
cannot revoke a writable mapping made before the open, so the loader security review must treat it
as a past hash. Use `params`, `template_text` and `system_prompt` as request defaults (a record
with `text_omitted` did not keep them; `resolve_for_load` never returns one). `resolve_for_load`
takes no registry lock while it reads the disk, a miss streams only the directories on the name's
path (at most `ScanLimits::max_scan_entries` entries in all), and `StoreOptions::on_weight_hash`
runs while its thread holds no hash slot or single-flight claim: it may wait for other threads
that use the registry, but on its own thread every store and registry entry point fails at once
(`invalid_state`). Hashing is bounded by default (round 5): `max_weight_file_bytes` 1 TiB per file,
`max_resolve_weight_bytes` 2 TiB of declared weights per resolve (refused before any hashing),
and `weight_hash_timeout` 3 hours for all the hashing of one resolve or one `verify_blobs()` call
(`kDefaultWeightHashTimeout`; zero disables it). `StoreOptions::weight_hash_cancel` is store-wide
and never resettable (a shutdown switch); `ResolveOptions::cancel`, an optional last argument of
`resolve()` / `resolve_for_load()` on the store and the registry, cancels one call, including its
wait for a hash slot. A service should still choose its own timeout and rate-limit callers that
retry after `hash_limit`. `text_omitted` now also covers config and params (round 5: every small
layer a scan keeps is charged to `ScanLimits::max_retained_text_bytes`, one allowance shared by
all the stores of a registry, with per-field caps on what a record keeps); `revalidate()` returns
false for such a record. The JSON document is `sonder.inference.model_store/2` (round 4:
`weight_check` and `text_omitted` added, `weights_verified` means hashed in this call).

Round 7 (PR 135, scoped final round): fixed `verify_blobs()` reporting success for a record whose
blob inventory was dropped (it now refuses `text_omitted` / `incomplete` / blob-less records:
`VerifyReport::inventory_complete == false`, `refusal` set, nothing hashed; `VerifyReport::ok()` is
false for an empty report; `models import-ollama --verify` reports such an entry FAILED and exits
1, it does not re-resolve it); stripped config strings are released by swap (libstdc++ kept their
buffers), a record that does not fit the budget even collapsed is not retained at all (null from
`retain`), and the collapsed base detail is clipped to a length whose capacity cannot pass the
256-byte base; `refresh()` identifies its old records by control block (`std::owner_less`), not by
address; the deadline and cancel are re-checked right after `on_weight_hash` returns, before a
remembered digest is accepted.

Public API of the module after rounds 5 to 7 (`sonder/inference/model_store.hpp`):

- `OllamaStore::scan(const ResolveOptions& call = {})`, `resolve(name, call)`,
  `resolve_for_load(name, policy, call)`; `ResolveOptions::cancel` cancels one call.
- `ModelRegistry::add_ollama_dir(path, const ResolveOptions& = {}) -> Status` and
  `refresh(const ResolveOptions& = {})`: one scan at a time (an internal scan mutex), one shared
  retained-content allowance (`StoreOptions::limits.max_retained_text_bytes`) over every store
  and every cached record; both are refused with `invalid_state` / do nothing on an
  `on_weight_hash` thread.
- `ModelRegistry::retained_bytes_now()` / `retained_bytes_peak()`: the registry-owned retained
  bytes (diagnostic counters, see the follow-ups below for what they do not cover).
- `EntryStatus::{ready, unsupported, incomplete}`: `incomplete` is a record whose small layers
  were not all kept (`text_omitted`); `ModelRecord::ready()` is true only for `ready`; JSON
  `status` is `"incomplete"` for it.
- `VerifyReport::{blobs, inventory_complete, refusal, ok()}`.

Known follow-ups (out of scope for round 7, one line each):

- Lifetime-tracked budget leases: records still held by resolvers or `list()` snapshots after a
  refresh erases them are not charged, so the peak is a counter of registry-owned bytes, not a hard
  memory bound.
- Base fields are not charged: name, manifest path, store root, model path; nor is the
  `params.extra` / `json::Object` member-vector or key capacity (`json_cost` counts by size).
- `RetainBudget::reached` is sticky for the whole refresh, so one early overflow omits all later layers.
- Under `always`, a name can be missing from `list()` for as long as its hash takes during a refresh.
- An exception mid-refresh erases the old records of stores not yet rescanned.
- `add_ollama_dir` waits on `scan_mutex_` with no bound or cancel.
- `add_ollama_dir`'s duplicate check ignores `live_`, so a later store can shadow a live-resolved earlier one.
- Incomplete records are hashed during an `always` scan.
- Test hooks are present (and cost a global mutex per hashed file) in every tests-ON build.
- Two tests are weaker than their names: add-during-refresh overlap, and peak measured by its own counter.
- The refresh generation test cannot force address reuse; the control-block identity is argued in a comment only.

Open items:

- No model was loaded and no inference service was started; loadability of `runner: ggml` entries
  by llama.cpp is unverified.
- No persistence for registered stores; digest references and the `@digest` name suffix are not
  resolved (see the doc's open-items list).
- llama.cpp opens model files by path itself, so the hook above needs a handle- or memory-based
  load path in the loader lane before it can be wired. POSIX has no deny-write, so a writer can
  still change a blob after it was hashed there; on Windows a held blob blocks `ollama rm` and
  re-pulls of it (doc "Trust and verification", "Known limits").
- The case-insensitive directory lookup (`locate_ci`) only finds anything on case-sensitive file
  systems. Its entry bound is tested everywhere (a miss walks it on any file system); its
  differently cased matches run only where the test directory is case-sensitive (Linux, or a
  Windows directory with per-directory case sensitivity enabled).
- The real-store totals in the doc were measured before the CLI counted shared blobs once.

## RET-07 PR-2: native benchmark default (2026-11-26)

The standalone benchmark now defaults to `llamacpp`, accepts a GGUF path
through `--model`, and forwards native context/thread/GPU-layer settings.
Ollama and llama-server compatibility options remain. Two weight-free CLI
unit cases cover defaults, options, and validation. An opt-in CTest smoke
case exercises the executable and checks real results; it reports Skipped
without native support or `SONDER_TEST_GGUF`.

Authorized changes outside `bench/`: remove the obsolete Prism comparison
script and update `docs/CLI.md`, `docs/BENCHMARK_PLAN.md`, and
`docs/integration/ollama-bench.md` to match native usage and remove the retired
baseline link. No direct CMake/CI references to the retired files existed.
The Bonsai corpus is unchanged. No commit or push was performed.

Validation: built and tested with `scripts/build.ps1 -Preset msvc-debug
-Test` on the integration host. A run with native support enabled against a
real GGUF (`SONDER_TEST_GGUF`) has not been done; the smoke case reports
Skipped without it.

## `feat/acceptance-library` (module `src/acceptance`)

Quant/config correctness acceptance library, PR-A of the acceptance design: suite schema and
loader, graders, anchor mask and power rule, tolerance rules (tiers 2 and 3, two-pass determinism),
verdict, report JSON (`sonder.inference.acceptance/1`) and the grader self-test. Pure: no HTTP, no
process, no clock, no file access. Nothing calls it yet; `tune`, `sonder-infer accept` and `serve`
are wired in the later PRs of the same design. Public header:
`src/acceptance/include/sonder/inference/acceptance.hpp`.

Changes outside the module, for the integrator:

1. Root `CMakeLists.txt`: `src/acceptance` added to `SONDER_MODULE_DIRS` (one line, before
   `src/server`). The module needs only core code (`json`, `common/sha256`, `error`) and defines
   `SONDER_HAS_ACCEPTANCE`. No new dependency and no C ABI change.
2. `bench/corpus/acceptance.json` (new): the probe suite, schema
   `sonder.inference.acceptance-suite/1`. `src/acceptance/CMakeLists.txt` reads it at configure
   time and compiles it into the library as a byte array (`CMAKE_CONFIGURE_DEPENDS`, so an edit
   re-runs configure); the tests compare the embedded bytes with the file. The module's tests also
   read `bench/corpus/bonsai_head2head.json` (unchanged) for the `quality_probes` shape.
3. `docs/MODULES.md`: the module row.

Recorded, not decided here:

- `decide()` requires tier 1b and the two-pass determinism result, which only finalists have. The
  benchmark-phase gate in tune (tier 0 and 1a only, design 5.5 step 2) needs its own predicate; it
  belongs to the PR that wires tune and is not in this library yet.
- The tool probe accepts a well-formed call to any offered tool, as the design words it, so a
  `delete_file` call with the right path passes a "show me the file" request. Narrowing that to the
  read tool is a suite and design change.
- The related-work suggestion of an optional multi-step reasoning probe (thinking on, larger cap)
  is not in the suite: every probe is defined for thinking off, the loader refuses any other
  `defaults`, and an optional probe needs rules for the mask and the power count first.
- Tolerant-class determinism needs per-position token ids for both passes and top-2
  log-probabilities for the first pass of every 1a probe; without them a text difference on an
  armed probe is `unchecked`. The runner PR has to request them for finalists.

Validation: `scripts/build.ps1 -Preset msvc-debug` plus `ctest -R sonder.acceptance` on the
integration host. The Linux build and the `/WX` and `-Werror` builds are checked by CI on the PR.
