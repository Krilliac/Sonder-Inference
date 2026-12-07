# Benchmark harness

Implements the first slice of docs/BENCHMARK_PLAN.md: interactive chat,
coding, long-context prefill, and agent fan-out. The harness runs through
Engine sessions, so native `llamacpp`, the compatibility backends, and the
mock backend share one code path, and Session telemetry is emitted as usual.

- Library: `sonder/inference/benchmark.hpp` (`bench::run`,
  `render_markdown`, `write_results`), compiled into `sonder_inference`.
- `sonder-infer bench ...`: the CLI subcommand. It writes a JSON results
  document.
- `sonder-bench`: a standalone runner. It writes JSON plus a markdown summary
  and adds a time budget, prompt filtering, `--require-idle`, and a telemetry
  file option.

For benchmarking a server over HTTP (raw `llama-server`, `sonder-infer
serve`, Sonder Runtime `/v1`), with cached-token, inter-token-latency,
concurrency, long-context recall and GPU-spill measurements, see
[`bench/http/`](http/README.md).

Run from the repository root:

```
sonder-bench --model <path.gguf> --ctx-size 4096 --threads 4 --gpu-layers 0 \
             --warmup 1 --runs 3 --hardware "<CPU, RAM>" --label native-baseline-v1
sonder-bench --backend llamacpp --model <path.gguf> --gpu-layers -1
sonder-bench --backend ollama --list-models       # compatibility option
sonder-bench --backend ollama --model <name> --require-idle
sonder-bench --backend mock --model mock:tiny     # harness check only; NOT a perf claim
sonder-bench --help
```

The default backend is `llamacpp`; build with `SONDER_WITH_LLAMA_CPP=ON`
(for example, `pwsh -NoProfile -File scripts/build.ps1 -Preset msvc-debug -Test
-ExtraCMakeArgs '-DSONDER_WITH_LLAMA_CPP=ON'`). A build without native support
reports a configuration hint and exits 2; it does not fall back to Ollama.
`--model` takes a local GGUF path. Native-only options are `--ctx-size N`
(default 4096; 0 uses the model training context), `--threads N` (default 0
uses the backend default), and `--gpu-layers N` (default -1 offloads all
layers when a GPU backend is compiled in; 0 selects CPU). `--list-models`
does not scan arbitrary directories; use an explicit GGUF path for native
runs. `--require-idle` remains Ollama-only and requires `--backend ollama`.

Other defaults are corpus `bench/corpus/baseline.json`, output directory
`bench/results/`, and a budget of 540 s. Output files are named
`<date>-<backend>-<model>-<corpus>.json` and `.md`.

## Metrics

**Per request** (session-measured): TTFT, total latency, prompt and completion
tokens, stop reason, and errors. Decode tok/s comes from the backend's
reported token counts and evaluation duration (including native llama.cpp
timings). Otherwise it falls back
to wall clock after the first chunk. Client decode tok/s is always computed as
(tokens - 1) / (total - TTFT). Prompt tok/s is computed from
`prompt_eval_count / prompt_eval_duration`.

**Per prompt and overall:** n, mean, p50, p95, p99, min, and max.

**Agent fan-out:** all children run concurrently (one session each). Each
batch records its makespan and aggregate tok/s.

**Provenance:** engine version and commit, backend version, model
family/parameters/quantization/format/context length, hardware string, host
platform and devices, corpus name/version/hash, sampling (greedy, fixed seed),
warmup and measured runs, cache state, cold first-request time and backend
load time, wall time, and `truncated_by_budget`.

## Corpora

| File | Contents |
|---|---|
| `corpus/smoke.json` | Tiny interactive set for harness bring-up and CI |
| `corpus/baseline.json` | Baseline workload families (short, coding, medium, ~2.4k-token long context, 4-way fan-out with a shared ~600-token prefix) |
| `corpus/bonsai_head2head.json` | Retained Bonsai regression corpus; select prompts and a context size appropriate for your GGUF |

Schema `sonder.inference.corpus/1`. The baseline corpus adds optional
`fillers`, and prompts can set `context: {filler, repeat}`, `shared_prefix`,
and `children` (for agent fan-out). Bump `version` whenever prompts change.

Caveat: `SamplingConfig` has no `num_ctx`, so Ollama runs use the server's
default context window. The long-context prompt is sized to fit a 4096
default.

The bench unit suite checks CLI defaults, native options, and invalid
combinations without weights. CTest `sonder.bench.tool_llamacpp` runs the
standalone CLI with the default backend when `SONDER_TEST_GGUF` names a local
GGUF and native support is enabled; otherwise it reports **Skipped**. It
forces CPU execution with one thread and a 512-token context, so use a small
compatible test model. This smoke test is not performance evidence.

## MoE expert cache: trace capture and offline simulator

When a MoE model keeps its experts in host memory (`--moe-experts cpu` or
`--tensor-override`) and `--moe-cache-mib N` is set, the pinned llama.cpp
keeps the most used experts in device memory in a ClassLRU cache
(`src/llama-moe-cache.cpp`): one LRU list per use-frequency class. This
section is phase P0 of the adaptive expert promotion work: measure, on real
routing, whether a stricter admission rule would cut PCIe uploads before any
engine change is made.

### Capture a trace

The engine writes the experts selected by every cache lookup to the file named
by the environment variable `LLAMA_MOE_CACHE_TRACE`. It reads the variable
in-process when the model's context is created, so set it on the process that
hosts the native backend:

```
# PowerShell
$env:LLAMA_MOE_CACHE_TRACE = "$env:TEMP\code.mct"
sonder-infer serve --backend llamacpp --model <moe.gguf> --device gpu:0 --gpu-layers -1 `
    --moe-experts cpu --moe-cache-mib 2048

# POSIX shell
LLAMA_MOE_CACHE_TRACE=/tmp/code.mct sonder-infer serve --backend llamacpp --model <moe.gguf> \
    --device gpu:0 --gpu-layers -1 --moe-experts cpu --moe-cache-mib 2048
```

Rules that keep a capture valid:

- One file per server process and per prompt class. The file is truncated
  when the context is created, so a second run with the same path replaces
  the first. Capture code, English prose and mixed-language prompts as three
  separate runs; the verdict below needs at least two classes and the design
  asks for three.
- Stop the server cleanly before reading the file. The engine finishes the
  file when the model is unloaded; a killed process leaves a truncated last
  record, which the simulator refuses.
- The file starts with the four bytes `MCT1`. No file, or an empty one, means
  no cache was built: the model fits in VRAM, no expert tensor is in host
  memory, the build has no GPU backend, or `--moe-cache-mib` is 0.
- Only lookups the cache serves are traced: batches of at most 32 tokens
  (decode, and prompts split into small batches). Large prefill batches bypass
  the cache and leave no record.
- The trace holds expert ids, layer numbers and tensor sizes. It holds no
  prompt text and no token ids.
- A draft-MTP context has no cache of its own (SI zeroes `moe_cache_size`
  on the draft context, `MakeMtpContextParams`), so it adds nothing to the
  trace. On an SI build from before that fix (PR #222) the draft context
  built a second cache and reopened the same file, which clobbers the trace:
  do not capture with draft-MTP on such a build.

CTest `sonder.llamacpp.moe_cache_trace` checks this path end to end on a
build with a GPU backend: the variable is set on the test process, a tiny
random-weight MoE GGUF is loaded through the native backend with its experts
on the host, and the resulting file must start with `MCT1` and replay through
the simulator. Without a discrete GPU device it reports **Skipped**.

### Replay it

```
sonder-moe-cache-sim --cache-mib 2048 code.mct prose.mct mixed.mct
```

| Option | Meaning |
|---|---|
| `--cache-mib N` | required; the cache size to simulate, normally the capture's `--moe-cache-mib` (1 to 262144) |
| `--skip-tokens N` | tokens replayed for cache state but not counted (default 0; use it to exclude the cold fill) |
| `--fixed-share F` | also replay stock with the engine's `--moe-cache-cpu-share F` (0 to 1) |
| `--oracle-lookahead N` | limit the oracle to about N tokens of look-ahead (default 0: the whole trace) |
| `--segment-tokens N` | segment length of the locality figure (default 16) |

Exit codes: 0 the analysis was printed (whatever the verdict), 1 a trace could
not be read or replayed, 2 usage error.

For each trace the tool prints one row per policy:

- **stock**: the engine as shipped natively, every miss uploaded.
- **adaptive margin M min-crf C**: the proposed admission rule, for margin
  {0, 0.25, 0.5, 1.0} x min-crf {1, 1.5, 2}. With the cache full, a miss is
  uploaded only when its decayed use count (CRF) is at least C and at least
  (1 + M) times the CRF of the expert it would evict; otherwise the CPU
  computes it. An empty slot is always filled, and a miss with no CPU slot
  left for its tokens is uploaded. Misses are offered hottest first. The
  design's upload budget and forced-upload rules need run-time state that a
  trace does not carry and are not simulated.
- **oracle (Belady)**: a run that knows the future. On a miss with the cache
  full it evicts the resident expert whose next use is farthest away, and
  leaves the miss out when the miss itself is the farthest. It shows how much
  hit rate is left for any admission policy to win at this cache size. If it
  is close to stock, stop: the engine's cache is already doing the job.
  Belady's rule is optimal for one access at a time; with several experts
  per lookup it is a close reference, not a proven bound.

Columns:

- **hit rate**: hits / (hits + misses), counting distinct experts per layer
  per lookup of at most 8 tokens. This is the basis of the engine's own
  `ubatch <= 8` statistics line. A miss computed on the CPU is a miss.
- **upload MiB/tok**: bytes of experts uploaded into the cache per counted
  token (the PCIe volume).
- **CPU miss/tok**: misses computed on the CPU per counted token.
- **upload vs stock**: change in uploaded bytes against the stock row.
- **gate**: `pass` when the row cuts uploaded bytes per token by at least 20%
  at an equal or higher hit rate than stock.

Adaptive rows reserve CPU slots (one per expert routed per token, at most 64),
as the engine does for any non-zero CPU share, so they have slightly fewer
cache slots than stock at the same size. The slot counts are printed.

Routing locality, per trace (a property of the model and the prompt class,
not of the cache):

- **adjacent-token reuse**: the share of a token's selected experts that the
  previous token selected in the same layer.
- **segment coverage**: per layer and per run of `--segment-tokens` tokens,
  the share of expert selections that fall on the segment's most selected
  experts, taking twice the experts routed per token. It is the hit rate of
  the best fixed set of that size for the segment.

Both are SI's own definitions, motivated by the local routing consistency
measures of arXiv 2505.16056 ("Not All Models Suit Expert Offloading"); they
are not that paper's metrics. Low figures mean routing changes quickly, and
an admission rule that waits for repeated use will have little to work with.
With concurrent slots in one context the tokens of different requests
interleave in the trace, which lowers both figures; capture with one request
at a time.

The last line is the go/no-go verdict of the design (section 7.1):

- `GO`: one setting passes the gate on at least two traces. Two traces that
  both pass are enough: a third prompt class cannot undo two of three.
- `NO-GO`: no setting does, and the classes not given could not change that.
  Ship observability and stop.
- `INSUFFICIENT`: fewer than two traces were given, or two were given and the
  best setting passes on one of them, so the third class decides.

The simulator predicts cache decisions, not speed. Uploaded bytes and CPU
misses are counts; turning them into tokens per second needs the measured
upload rate and CPU expert time of the host, which the A/B runs of the later
phases provide. The replay uses the engine's arithmetic (32-bit float CRF,
the same class and victim rules); a different C library can round `exp2`
differently in the last bit, so a replay on another platform may differ from
the capture by a few decisions.

## Reliability runs

Long, slow-model runs use [`scripts/reliability_run.py`](../scripts/reliability_run.py)
and the evidence and reliability-run rules in
[`docs/BENCHMARK_PLAN.md`](../docs/BENCHMARK_PLAN.md). It writes
`requests.jsonl`, `samples.jsonl`, `events.jsonl` and `summary.json`, and exits
non-zero when no request completed. `python scripts/reliability_run.py
--self-test` needs no server or weights. Supervisor fault-injection tests live
in `tests/fault/` and run under CTest as `sonder.fault.*`.
