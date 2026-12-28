// sonder-infer command table: every command's options, help text and
// examples (docs/CLI.md). Header-only; used by tools/sonder-infer/main.cpp
// and tests/test_cli_spec.cpp.
#pragma once

#include <string_view>
#include <vector>

#include "cli_spec.hpp"

namespace sonder::cli {

inline constexpr std::string_view kProgram = "sonder-infer";

namespace commands_detail {

inline constexpr std::string_view kBackendNote =
    "Backends: mock is the deterministic MOCK backend for tests and harness work only\n"
    "(no inference; never a quality or performance signal). It serves the model names\n"
    "'mock' and 'mock:<anything>' and stops after about 16 tokens by design.\n"
    "ollama talks to a local Ollama server; llamacpp (SONDER_WITH_LLAMA_CPP=ON builds)\n"
    "takes a GGUF path as --model; llamaserver supervises or attaches to an\n"
    "OpenAI-compatible llama-server upstream. Unset sampling options on llamaserver\n"
    "use upstream defaults (the defaults listed in Sampling apply to other backends).";

inline constexpr std::string_view kEnvNote =
    "Environment (flags win): SONDER_INFER_BACKEND (--backend), SONDER_INFER_MODEL\n"
    "(--model), SONDER_OLLAMA_URL, then OLLAMA_HOST (host, host:port or URL) (--ollama-url).";

inline constexpr std::string_view kExitNote =
    "Exit status: 0 ok, 1 runtime or backend failure, 2 usage error, 130 cancelled (Ctrl-C).";

inline OptionGroup output_json() {
    return {"Output", {{"json", OptionKind::flag, "", "print one JSON document instead of text"}}};
}

inline OptionGroup ollama_options() {
    return {"Ollama",
            {{"ollama-url", OptionKind::value, "URL", "Ollama base URL (default http://127.0.0.1:11434)"},
             {"ollama-allow-remote", OptionKind::flag, "",
              "allow a non-loopback Ollama host, https:// only (warns;\n"
              "plain http:// is refused; https:// needs SONDER_WITH_TLS=ON)"}}};
}

inline OptionGroup llamaserver_options() {
    return {"Llama-server",
            {{"llamaserver-config", OptionKind::value, "PATH", "JSON config (attach or spawn)"},
             {"llamaserver-url", OptionKind::value, "URL", "attach URL (default http://127.0.0.1:8080)"},
             {"llamaserver-mode", OptionKind::value, "MODE", "attach or spawn"},
             {"llamaserver-executable", OptionKind::value, "PATH", "llama-server executable for spawn"},
             {"llamaserver-arg", OptionKind::repeat, "ARG", "spawn argument, one argv entry per occurrence"}}};
}

inline OptionGroup backend_options() {
    return {"Backend",
            {{"backend", OptionKind::value, "NAME", "mock | remote-mock | ollama | llamacpp | llamaserver (env SONDER_INFER_BACKEND)"},
             {"model", OptionKind::value, "MODEL",
              "model id (env SONDER_INFER_MODEL; the mock backend defaults to 'mock')"},
             {"ollama-url", OptionKind::value, "URL", "Ollama base URL (env SONDER_OLLAMA_URL, then OLLAMA_HOST)"},
             {"ollama-allow-remote", OptionKind::flag, "",
              "allow a non-loopback Ollama host, https:// only (warns;\n"
              "plain http:// is refused; https:// needs SONDER_WITH_TLS=ON)"},
             {"mock-delay-ms", OptionKind::value, "N", "mock backend per-token delay, 0 to 60000 (default 0)"},
             {"llamaserver-config", OptionKind::value, "PATH", "llamaserver JSON config (attach or spawn)"},
             {"llamaserver-url", OptionKind::value, "URL", "llamaserver attach URL (default http://127.0.0.1:8080)"},
             {"llamaserver-mode", OptionKind::value, "MODE", "llamaserver mode: attach or spawn"},
             {"llamaserver-executable", OptionKind::value, "PATH", "llama-server executable for spawn mode"},
             {"llamaserver-arg", OptionKind::repeat, "ARG", "repeatable spawn argument passed verbatim"}}};
}

inline OptionGroup sampling_options() {
    return {"Sampling",
            {{"max-tokens", OptionKind::value, "N", "completion token limit (default 128)"},
             {"temperature", OptionKind::value, "F", "default 0 = greedy"},
             {"top-p", OptionKind::value, "F", "nucleus sampling (default 1 = off)"},
             {"top-k", OptionKind::value, "N", "default 0 = off"},
             {"min-p", OptionKind::value, "F", "default 0 = off"},
             {"repeat-penalty", OptionKind::value, "F", "default 1 = off"},
             {"seed", OptionKind::value, "N", "default 42"},
             {"typical-p", OptionKind::value, "F", "default 1 = off"},
             {"repeat-last-n", OptionKind::value, "N", "penalty window (default 64; -1 = whole context, 0 = off)"},
             {"presence-penalty", OptionKind::value, "F", "range [-2, 2] (default 0 = off)"},
             {"frequency-penalty", OptionKind::value, "F", "range [-2, 2] (default 0 = off)"},
             {"num-ctx", OptionKind::value, "N", "context window request (default 0 = model default)"},
             {"logit-bias", OptionKind::value, "LIST",
              "TOKEN:BIAS[,TOKEN:BIAS...]; BIAS may be -inf (not supported by ollama)"},
             {"stop", OptionKind::repeat, "TEXT", "stop sequence (repeatable)"}}};
}

inline OptionGroup telemetry_options() {
    return {"Telemetry (Observatory envelope sonder.observatory.event/1, JSONL)",
            {{"telemetry", OptionKind::value, "PATH", "write events to PATH ('-' for stderr)"},
             {"telemetry-level", OptionKind::value, "L", "off | metrics | standard | deep (default standard)"},
             {"capture-text", OptionKind::flag, "", "include generated text in token events"}}};
}

inline OptionGroup correlation_options() {
    return {"Correlation and scheduling (session metadata on every event)",
            {{"run-id", OptionKind::value, "ID", "envelope run_id ([A-Za-z0-9._:-], at most 128)"},
             {"agent-id", OptionKind::value, "ID", "envelope agent_id"},
             {"task-id", OptionKind::value, "ID", "envelope task_id"},
             {"workload", OptionKind::value, "CLASS",
              "interactive_user | owner_orchestrator | critic_verification |\n"
              "implementation_worker | research_worker | background_indexing |\n"
              "maintenance (default implementation_worker)"},
             {"priority", OptionKind::value, "N",
              "-16 to 16 (default 0); effective rank = class rank - N\n"
              "(classes rank 0-6 in the order above; lower runs sooner),\n"
              "so N can move a request past other classes"}}};
}

inline OptionGroup stats_output_options() {
    return {"Output",
            {{"stats", OptionKind::value, "MODE",
              "text | json | none: per-request stats on stderr (default text;\n"
              "json writes one JSON object per request)"},
             {"quiet", OptionKind::flag, "",
              "suppress human status lines on stderr (stats default to none);\n"
              "with --telemetry - stderr carries only JSON lines"}}};
}

}  // namespace commands_detail

inline const CommandSpec& version_command() {
    using namespace commands_detail;
    static const CommandSpec spec{"version",
                                  "print version, commit, C ABI and HTTP API versions",
                                  {"version [--json]"},
                                  {output_json()},
                                  {kExitNote},
                                  {"version", "version --json"}};
    return spec;
}

inline const CommandSpec& devices_command() {
    using namespace commands_detail;
    static const CommandSpec spec{"devices",
                                  "list host devices (CPU, memory and GPU inventory)",
                                  {"devices [--json]"},
                                  {output_json()},
                                  {kExitNote},
                                  {"devices", "devices --json"}};
    return spec;
}

inline const CommandSpec& node_command() {
    using namespace commands_detail;
    static const CommandSpec spec{"node",
                                  "print unified local hardware, GPU, backend and capability snapshot",
                                  {"node [--json]"},
                                  {output_json()},
                                  {"JSON output follows schema sonder.inference.node/1.", kExitNote},
                                  {"node", "node --json"}};
    return spec;
}

inline const CommandSpec& plan_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "plan",
        "plan hardware placement and launch profile(s) for one or more GGUF models (no model load)",
        {"plan --model GGUF [--model GGUF ...] [options]"},
        {{"Placement",
          {{"model", OptionKind::repeat, "GGUF",
            "local GGUF model file (required; repeatable for co-residency planning)"},
           {"mmproj", OptionKind::value, "PATH", "optional multimodal projector GGUF (single-model plan only)"},
           {"name", OptionKind::value, "NAME",
            "profile name in the generated LaunchProfile (default planned; prefix for multi-model plan)"},
           {"ctx", OptionKind::value, "N", "target context size in tokens (default 32768; clamped to model max)"},
           {"min-ctx", OptionKind::value, "N", "minimum context size before partial offload (default 8192)"},
           {"parallel", OptionKind::value, "N", "parallel request slots (default 1)"},
           {"headroom-mib", OptionKind::value, "N", "VRAM reserve in MiB per discrete GPU (default 1536)"},
           {"device", OptionKind::value, "HINT", "device hint: CUDA0, ROCm0, Vulkan0, gpu:0, uma, multi, cpu"},
           {"device-policy", OptionKind::value, "POLICY",
            "device selection policy: auto (default), dgpu-preferred, igpu-only, cpu-only"},
           {"total-vram", OptionKind::flag, "", "size against total VRAM instead of live free VRAM"},
           {"no-quantized-kv", OptionKind::flag, "", "keep f16 KV cache instead of q8_0/q4_0"},
           {"no-speculative", OptionKind::flag, "", "disable automatic MTP / ngram-mod speculative decoding"},
           {"no-moe-offload", OptionKind::flag, "", "disable automatic --n-cpu-moe selective expert offload"}}},
         output_json()},
        {"Reads only GGUF header(s) plus live GPU and host memory inventory; no weights are loaded.\n"
         "Pass --model once for a single-model LaunchProfile, or multiple times for a co-residency plan.",
         kExitNote},
        {"plan --model model.gguf --json", "plan --model model.gguf --ctx 32768 --device CUDA0",
         "plan --model model-a.gguf --model model-b.gguf --json"}};
    return spec;
}

inline const CommandSpec& backends_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "backends",
        "probe the backends in this build",
        {"backends [--json] [--backend remote-mock] [--ollama-url URL]"},
        {output_json(), ollama_options(), llamaserver_options(),
         {"Selection", {{"backend", OptionKind::value, "NAME", "select remote-mock to explicitly probe its worker"}}}},
        {kBackendNote, kEnvNote,
         "Exits 1 when no backend is available (an unreachable Ollama alone does not fail\n"
         "the command while the mock backend is available).",
         kExitNote},
        {"backends", "backends --json --ollama-url http://127.0.0.1:11434"}};
    return spec;
}

inline const CommandSpec& models_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "models",
        "list the models a backend can serve",
        {"models --backend NAME [--json] [--ollama-url URL]",
         "models import-ollama [DIR] [--name NAME] [--verify [--weights-only]] [--json]"},
        {{"Backend",
          {{"backend", OptionKind::value, "NAME", "mock | remote-mock | ollama | llamacpp | llamaserver (env SONDER_INFER_BACKEND)"}}},
         output_json(),
         ollama_options(), llamaserver_options()},
        {kBackendNote, kEnvNote, kExitNote,
         "'models import-ollama' (src/models, docs/integration/model-store.md) is parsed by the model store;\n"
         "'models import-ollama --help' prints its options. It lists what an existing Ollama models\n"
         "directory (default $OLLAMA_MODELS, then ~/.ollama/models) would serve through SI's native engine,\n"
         "read-only and without copying, starting a daemon or hashing (hashing is opt-in with --verify)."},
        {"models --backend mock --json", "models --backend ollama", "models import-ollama D:/ollama/models --json"}};
    return spec;
}

inline const CommandSpec& generate_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "generate",
        "generate a completion for one prompt",
        {"generate --backend NAME --model MODEL --prompt TEXT [options]"},
        {backend_options(),
         {"Input", {{"prompt", OptionKind::value, "TEXT", "prompt text (required)"}}},
         sampling_options(),
         telemetry_options(),
         correlation_options(),
         stats_output_options()},
        {kBackendNote, kEnvNote,
         "The completion streams to stdout; status and stats go to stderr. Ctrl-C cancels\n"
         "the request (request.cancelled is emitted) and exits 130.",
         kExitNote},
        {"generate --backend mock --model mock:tiny --prompt \"hello sonder\" --max-tokens 8",
         "generate --backend ollama --model qwen3:0.6b --prompt \"Say hi\" --telemetry events.jsonl",
         "generate --prompt hi --quiet --stats json --telemetry -   (with SONDER_INFER_BACKEND=mock)"}};
    return spec;
}

inline const CommandSpec& chat_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "chat",
        "chat with a model (one-shot from a file, or interactive)",
        {"chat --backend NAME --model MODEL [--messages FILE] [--system TEXT] [options]"},
        {backend_options(),
         {"Chat",
          {{"messages", OptionKind::value, "FILE",
            "one-shot: answer the conversation in FILE (JSON array of\n"
            "{\"role\",\"content\"} or {\"messages\":[...]}) and exit"},
           {"system", OptionKind::value, "TEXT", "system prompt (ignored when the conversation has one)"}}},
         sampling_options(),
         telemetry_options(),
         correlation_options(),
         stats_output_options()},
        {kBackendNote, kEnvNote,
         "Without --messages, chat reads one user message per line from stdin. REPL commands:\n"
         "/help, /stats (last turn and totals), /reset (clear history, keep the system prompt),\n"
         "/exit or /quit (EOF also ends the chat); start a message with // to send a literal\n"
         "leading /. Ctrl-C cancels the current turn. Every turn runs through the engine\n"
         "session, so --telemetry records request.queued (kind chat) through request.completed.\n"
         "Interactive stats default to none (use /stats or --stats text|json). Labels are\n"
         "colored only on a terminal and never when NO_COLOR is set.",
         kExitNote},
        {"chat --backend mock --model mock:tiny --messages conversation.json",
         "chat --backend ollama --model qwen3:0.6b --system \"Be brief.\" --telemetry chat.jsonl"}};
    return spec;
}

inline const CommandSpec& bench_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "bench",
        "run the benchmark harness over a corpus (JSON results)",
        {"bench --backend NAME --model MODEL --corpus FILE --out FILE [--markdown] [options]",
         "bench --backend NAME --list-models [options]"},
        {backend_options(),
         {"Bench",
          {{"corpus", OptionKind::value, "FILE",
            "corpus JSON (e.g. bench/corpus/smoke.json; required unless --list-models)"},
           {"out", OptionKind::value, "FILE",
            "results JSON, schema sonder.inference.bench/1 (required unless --list-models)"},
           {"list-models", OptionKind::flag, "", "list models on the backend and exit"},
           {"markdown", OptionKind::flag, "",
            "also print the markdown summary and write it next to --out\n"
            "(same name, .md extension)"},
           {"warmup", OptionKind::value, "N", "warmup runs per prompt, 0 to 100 (default 1)"},
           {"runs", OptionKind::value, "N", "measured runs per prompt, 1 to 1000 (default 3)"},
           {"concurrency", OptionKind::value, "N",
            "parallel worker sessions per measured run, 1 to 64 (default 1)"},
           {"no-gpu-snapshot", OptionKind::flag, "",
            "skip before/after GPU VRAM snapshot enumeration"},
           {"hardware", OptionKind::value, "TEXT",
            "hardware description recorded in results (GPU/VRAM/CPU/RAM/driver)"},
           {"label", OptionKind::value, "TEXT", "free-form label stored in results (default run_id)"}}},
         sampling_options(),
         telemetry_options(),
         correlation_options(),
         {"Output", {{"quiet", OptionKind::flag, "", "suppress progress lines on stderr"}}}},
        {kBackendNote, kEnvNote,
         "The llamaserver backend in bench is loopback-only (allow_remote is refused;\n"
         "--llamaserver-url and --llamaserver-config are mutually exclusive).",
         "MOCK results are labelled in the markdown summary and are never a performance claim.",
         "Exits 1 when any request failed.", kExitNote},
        {"bench --backend mock --model mock:tiny --corpus bench/corpus/smoke.json --out r.json --warmup 0 --runs 1",
         "bench --backend llamaserver --llamaserver-url http://127.0.0.1:8080 --list-models",
         "bench --backend llamaserver --llamaserver-url http://127.0.0.1:8080 --model bonsai-2 --corpus bench/corpus/smoke.json --out r.json --markdown"}};
    return spec;
}

// `serve` options are parsed by serve_main() (src/server); its help comes
// from `sonder-infer serve --help`.
inline const CommandSpec& serve_command() {
    static const CommandSpec spec{"serve",
                                  "local HTTP API (OpenAI-compatible subset) and live telemetry (docs/SERVER.md)",
                                  {"serve --backend mock|remote-mock|ollama|llamacpp|llamaserver [--model ID]... [options]"},
                                  {},
                                  {},
                                  {"serve --backend mock --port 11437"}};
    return spec;
}

inline const CommandSpec& tune_command() {
    static const CommandSpec spec{"tune", "calibrate a non-spilling llama-server spawn profile (uses the GPU)",
        {"tune --executable PATH --model GGUF [options]"},
        {{"Calibration", {
            {"executable", OptionKind::value, "PATH", "trusted llama-server executable"},
            {"model", OptionKind::value, "GGUF", "local single-file model"},
            {"draft-model", OptionKind::value, "GGUF", "optional local single-file external draft model"},
            {"target-model-sha256", OptionKind::value, "HEX", "expected 64-hex SHA-256 digest of --model"},
            {"draft-model-sha256", OptionKind::value, "HEX", "expected 64-hex SHA-256 digest of --draft-model"},
            {"trained-block-limit", OptionKind::value, "N", "maximum trained block/draft length of --draft-model (1 to 16)"},
            {"mmproj", OptionKind::value, "PATH", "optional multimodal projector"},
            {"out", OptionKind::value, "PATH", "spawn configuration and results (default tuned.json)"},
            {"budget-minutes", OptionKind::value, "N", "wall-clock work budget, 0.1 to 1440 (default 20)"},
            {"grid", OptionKind::value, "JSON", "inline grid JSON or a JSON file path (also @PATH)"},
            {"env", OptionKind::repeat, "KEY=VALUE", "child-only environment override"},
            {"thorough", OptionKind::flag, "", "also prefill near the candidate context"},
            {"dry-run", OptionKind::flag, "", "print search space; no child, GPU probe or output file"},
            {"auto-gpu", OptionKind::flag, "", "select GPU-aware grid defaults from detected hardware"},
            {"ternary", OptionKind::flag, "", "include ternary/1-bit KV (q2_0) and ngram-mod speculation presets"},
            {"uma-mode", OptionKind::value, "MODE", "UMA shared-memory qualification: auto | on | off (default off)"},
            {"adaptive-speculation", OptionKind::flag, "",
             "emit adaptive_speculation config block when speculative decoding wins"}}}},
        {"Close other GPU applications before calibrating. Windows PDH counters are required for a live run.\n"
         "MTP requires both GGUF nextn tensors and executable --help support. See docs/integration/tune.md.",
         commands_detail::kExitNote},
        {"tune --executable llama-server.exe --model model.gguf --budget-minutes 20 --out tuned.json"}};
    return spec;
}

inline const CommandSpec& weights_command() {
    static const CommandSpec spec{"weights",
        "weight-content digest manifests: 'weights manifest' and 'weights verify' (no network)",
        {"weights manifest DIR -o FILE [--expected HF_TREE_JSON] [--quiet]",
         "weights verify DIR MANIFEST [--sample N [--seed S]] [--full] [--quiet]"},
        {},
        {"Parsed by the weights module (src/artifacts); 'weights --help' prints its options. Exit status:\n"
         "0 ok, 1 I/O failure, 2 hash or size mismatch, 3 missing or extra file, 4 usage error or\n"
         "invalid manifest. See docs/integration/weight-manifest.md."},
        {"weights manifest ./model -o model.manifest.json",
         "weights verify ./model model.manifest.json --sample 3 --seed 7"}};
    return spec;
}

inline const CommandSpec& reblock_pq2_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "reblock-pq2",
        "losslessly re-block a PQ2_0 (group 128) GGUF to stock Q2_0 (group 64) and verify parity",
        {"reblock-pq2 --input GGUF --output GGUF [--json]",
         "reblock-pq2 --input GGUF --inspect [--json]",
         "reblock-pq2 --input PQ2_GGUF --verify Q2_GGUF [--json]"},
        {{"Re-block",
          {{"input", OptionKind::value, "GGUF", "source GGUF path containing PQ2_0 (type 142) tensors (required)"},
           {"output", OptionKind::value, "GGUF", "destination stock Q2_0 (type 42) GGUF path (required unless --inspect or --verify)"},
           {"inspect", OptionKind::flag, "", "inspect GGUF tensor counts and byte sizes only (writes no output)"},
           {"verify", OptionKind::value, "Q2_GGUF", "verify bit-exact parity of an existing stock Q2_0 GGUF against --input"}}},
         output_json()},
        {"Splits each 34-byte PQ2_0 block (group 128) into two 18-byte stock Q2_0 blocks\n"
         "(group 64), preserves prism.hadamard.* metadata and non-PQ2_0 tensors, writes via an\n"
         "exclusive sibling temp file, atomically replaces --output, and runs bit-exact float32\n"
         "dequantized parity verification before exiting 0.",
         kExitNote},
        {"reblock-pq2 --input Bonsai-2-9B-PQ2_0.gguf --output Bonsai-2-9B-Q2_0.gguf",
         "reblock-pq2 --input Bonsai-2-9B-PQ2_0.gguf --inspect --json",
         "reblock-pq2 --input Bonsai-2-9B-PQ2_0.gguf --verify Bonsai-2-9B-Q2_0.gguf --json"}};
    return spec;
}

inline const CommandSpec& worker_command() {
    static const CommandSpec spec{
        "worker", "private engine subprocess managed by serve (no network listener)",
        {"worker --endpoint NAME --engine mock"},
        {{"Worker", {{"endpoint", OptionKind::value, "NAME", "private IPC endpoint created by serve"},
                     {"engine", OptionKind::value, "NAME", "worker engine (first slice: mock)"},
                     {"token-delay-ms", OptionKind::value, "N", "mock per-token delay (0..60000 ms)"}}}},
        {"Normally launched automatically by 'serve --backend remote-mock'.\n"
         "The mock engine produces synthetic test output only. See docs/design/ARCH-01-multiprocess.md."},
        {"serve --backend remote-mock --model mock:tiny"}};
    return spec;
}

inline const CommandSpec& coopmat_canary_command() {
    using namespace commands_detail;
    static const CommandSpec spec{
        "coopmat-canary",
        "run isolated AMD Windows Vulkan cooperative-matrix canary probe (NAT-16)",
        {"coopmat-canary --vendor-id ID --device-id ID [--ubatch N] [--quiet] [--json]"},
        {{"Canary",
          {{"vendor-id", OptionKind::value, "ID", "PCI vendor ID (decimal or 0x hex, e.g. 0x1002)"},
           {"device-id", OptionKind::value, "ID", "PCI device ID (decimal or 0x hex, e.g. 0x7590)"},
           {"ubatch", OptionKind::value, "N", "micro-batch rows to test, 16 to 4096 (default 64)"},
           {"quiet", OptionKind::flag, "", "suppress human status output"}}},
         output_json()},
        {"Exercises VK_KHR_cooperative_matrix property enumeration and a 16x16x16 FP16->FP32\n"
         "compute dispatch in the current process so the caller can isolate driver crashes or hangs.",
         kExitNote},
        {"coopmat-canary --vendor-id 0x1002 --device-id 0x7590 --ubatch 64 --json"}};
    return spec;
}

inline const CommandSpec& help_command() {
    static const CommandSpec spec{"help",
                                  "show help for a command",
                                  {"help [COMMAND]", "COMMAND --help"},
                                  {},
                                  {},
                                  {"help chat", "generate --help"}};
    return spec;
}

// All commands, in display order.
inline const std::vector<const CommandSpec*>& all_commands() {
    static const std::vector<const CommandSpec*> list{
        &generate_command(),    &chat_command(),     &serve_command(),   &bench_command(),
        &models_command(),      &backends_command(), &devices_command(), &node_command(),
        &plan_command(),        &version_command(),  &tune_command(),    &weights_command(),
        &reblock_pq2_command(), &worker_command(),   &coopmat_canary_command(), &help_command()};
    return list;
}

inline const CommandSpec* find_command(std::string_view name) {
    for (const auto* c : all_commands()) {
        if (c->name == name) return c;
    }
    return nullptr;
}

inline std::vector<std::string_view> command_names() {
    std::vector<std::string_view> out;
    for (const auto* c : all_commands()) out.push_back(c->name);
    return out;
}

// Short list printed for a bare `sonder-infer` or an unknown command.
inline std::string short_usage() {
    return "usage: sonder-infer <command> [options]\n\nCommands:\n" + render_command_list(all_commands()) +
           "\nRun 'sonder-infer help <command>' (or '<command> --help') for options and examples.\n";
}

// Full overview for `sonder-infer help` / --help.
inline std::string overview() {
    return std::string("sonder-infer - Sonder Inference CLI (docs/CLI.md)\n\n") + short_usage() + "\n" +
           std::string(commands_detail::kBackendNote) + "\n\n" + std::string(commands_detail::kEnvNote) + "\n\n" +
           std::string(commands_detail::kExitNote) + "\n";
}

}  // namespace sonder::cli
