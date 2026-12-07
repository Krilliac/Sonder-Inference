// Phase P0 trace capture check: the environment variable LLAMA_MOE_CACHE_TRACE, set on the
// process that hosts SI's native backend, reaches the pinned engine's MoE expert cache, and the
// file the engine writes starts with "MCT1" and replays through SI's offline simulator
// (bench/README.md "MoE expert cache: trace capture and offline simulator").
//
// The variable must come from the real process environment (CTest sets it), because that is the
// path a `sonder-infer serve` run uses. No model weights are needed: the test writes a tiny
// random-weight qwen3moe GGUF, loads it through LlamaCppBackend with every expert tensor kept in
// host memory and a 1 MiB expert cache, and generates a few tokens.
//
// The engine builds its expert cache only on a GPU backend. Exit codes: 0 pass, 1 fail, 77 skip
// (no discrete GPU device in this build or on this host, or a pin without the cache); CTest
// reports 77 as Skipped, never as Passed.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#if defined(SONDER_HAS_BENCH)
#include "sonder/inference/moe_cache_sim.hpp"
#endif

using namespace sonder::backends::llamacpp;

namespace {

constexpr int kSkip = 77;  // CTest SKIP_RETURN_CODE

// Whether the pinned llama.cpp has the expert cache (feature probe on llama.h).
#if defined(SONDER_LLAMACPP_HAS_MOE_CACHE_SIZE)
constexpr bool kEngineHasMoeCache = true;
#else
constexpr bool kEngineHasMoeCache = false;
#endif

constexpr std::int64_t kEmbd = 32;
constexpr std::int64_t kHead = 2;
constexpr std::int64_t kHeadDim = 16;
constexpr std::int64_t kFfExpert = 16;
constexpr std::int64_t kVocab = 8;
constexpr std::int64_t kLayers = 2;
constexpr std::int64_t kExperts = 8;
constexpr std::int64_t kExpertsUsed = 2;

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};
struct GgmlDeleter {
    void operator()(ggml_context* g) const noexcept {
        if (g != nullptr) ggml_free(g);
    }
};

class Lcg {
public:
    float next() {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto hi = static_cast<std::uint32_t>(state_ >> 40);  // 24 bits
        return (static_cast<float>(hi) / 16777216.0F) - 0.5F;      // [-0.5, 0.5)
    }

private:
    std::uint64_t state_ = 0x9e3779b97f4a7c15ULL;
};

// A qwen3moe model with kLayers blocks of kExperts experts, kExpertsUsed routed per token.
// Tensor names and shapes follow llama_model_qwen3moe::load_arch_tensors at the pinned tag.
bool WriteTinyMoeGguf(const std::filesystem::path& out) {
    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    if (ctx == nullptr) return false;
    const std::string arch = "qwen3moe";
    gguf_set_val_str(ctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(ctx.get(), "general.name", "moe-cache-trace-tiny");
    auto set_u32 = [&](const char* suffix, std::uint32_t v) {
        gguf_set_val_u32(ctx.get(), (arch + "." + suffix).c_str(), v);
    };
    set_u32("context_length", 128);
    set_u32("embedding_length", static_cast<std::uint32_t>(kEmbd));
    set_u32("block_count", static_cast<std::uint32_t>(kLayers));
    set_u32("feed_forward_length", static_cast<std::uint32_t>(kFfExpert * kExpertsUsed));
    set_u32("expert_feed_forward_length", static_cast<std::uint32_t>(kFfExpert));
    set_u32("expert_count", static_cast<std::uint32_t>(kExperts));
    set_u32("expert_used_count", static_cast<std::uint32_t>(kExpertsUsed));
    set_u32("attention.head_count", static_cast<std::uint32_t>(kHead));
    set_u32("attention.head_count_kv", static_cast<std::uint32_t>(kHead));
    set_u32("attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("attention.value_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("rope.dimension_count", static_cast<std::uint32_t>(kHeadDim));
    gguf_set_val_f32(ctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6F);

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    const char* tokens[kVocab] = {"<|endoftext|>", "a", "b", "ab", "c", "d", "e", "f"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
    const std::int32_t token_types[kVocab] = {3, 1, 1, 1, 1, 1, 1, 1};
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"a b"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0);

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    if (gctx == nullptr) return false;

    Lcg rng;
    bool ok = true;
    auto add = [&](ggml_tensor* t, const std::string& name, bool ones) {
        if (t == nullptr) {
            ok = false;
            return;
        }
        ggml_set_name(t, name.c_str());
        auto* data = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) data[i] = ones ? 1.0F : rng.next();
        gguf_add_tensor(ctx.get(), t);
    };
    auto rand_2d = [&](const std::string& name, std::int64_t n0, std::int64_t n1) {
        add(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1), name, false);
    };
    auto rand_3d = [&](const std::string& name, std::int64_t n0, std::int64_t n1, std::int64_t n2) {
        add(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, n0, n1, n2), name, false);
    };
    auto ones_1d = [&](const std::string& name, std::int64_t n0) {
        add(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0), name, true);
    };

    rand_2d("token_embd.weight", kEmbd, kVocab);
    ones_1d("output_norm.weight", kEmbd);
    for (std::int64_t i = 0; i < kLayers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        ones_1d(b + "attn_norm.weight", kEmbd);
        rand_2d(b + "attn_q.weight", kEmbd, kHeadDim * kHead);
        rand_2d(b + "attn_k.weight", kEmbd, kHeadDim * kHead);
        rand_2d(b + "attn_v.weight", kEmbd, kHeadDim * kHead);
        rand_2d(b + "attn_output.weight", kHeadDim * kHead, kEmbd);
        ones_1d(b + "attn_q_norm.weight", kHeadDim);
        ones_1d(b + "attn_k_norm.weight", kHeadDim);
        ones_1d(b + "ffn_norm.weight", kEmbd);
        rand_2d(b + "ffn_gate_inp.weight", kEmbd, kExperts);
        rand_3d(b + "ffn_gate_exps.weight", kEmbd, kFfExpert, kExperts);
        rand_3d(b + "ffn_down_exps.weight", kFfExpert, kEmbd, kExperts);
        rand_3d(b + "ffn_up_exps.weight", kEmbd, kFfExpert, kExperts);
    }
    if (!ok) return false;
    return gguf_write_to_file(ctx.get(), PathToUtf8(out).c_str(), /*only_meta=*/false);
}

int Fail(const std::string& message) {
    std::fprintf(stderr, "[moe_cache_trace] FAIL: %s\n", message.c_str());
    return 1;
}

}  // namespace

int main() {
    if (!kEngineHasMoeCache) {
        std::printf("[moe_cache_trace] SKIP: the pinned llama.cpp has no MoE expert cache (no moe_cache_size)\n");
        return kSkip;
    }
    const char* trace_env = std::getenv("LLAMA_MOE_CACHE_TRACE");
    if (trace_env == nullptr || *trace_env == '\0') {
        return Fail("LLAMA_MOE_CACHE_TRACE is not set in this process's environment; run through CTest "
                    "(sonder.llamacpp.moe_cache_trace) or set it to a writable file path");
    }
    // The engine opens the variable's bytes with fopen, so the path is read here in the same
    // native narrow encoding (not as UTF-8): both sides then name the same file.
    const std::filesystem::path trace_path{std::string(trace_env)};
    std::error_code ec;
    std::filesystem::remove(trace_path, ec);
    if (std::filesystem::exists(trace_path, ec)) return Fail("cannot remove the stale trace " + std::string(trace_env));

    std::string gpu;
    for (const DeviceInfo& d : LlamaCppBackend::EnumerateDevices()) {
        if (d.kind == DeviceKind::kGpu) {
            gpu = d.name;
            break;
        }
    }
    if (gpu.empty()) {
        std::printf("[moe_cache_trace] SKIP: no discrete GPU device in this build or on this host; the engine "
                    "builds its MoE expert cache (and writes the trace) only on a GPU backend\n");
        return kSkip;
    }

    const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path(ec) / ("sonder-test-moe-trace-" + std::to_string(ticks));
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path model = dir / "tiny-moe.gguf";
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove_all(dir, ignored);
        }
    } cleanup{dir};
    if (!WriteTinyMoeGguf(model)) return Fail("could not write the tiny qwen3moe GGUF");

    long long generated = 0;
    {
        LoadOptions opts;
        opts.model_path = PathToUtf8(model);
        opts.n_ctx = 64;
        opts.n_batch = 8;
        opts.n_gpu_layers = -1;
        opts.n_slots = 1;
        opts.devices = {gpu};
        opts.tensor_overrides = {{kMoeExpertTensorPattern, "cpu"}};  // --moe-experts cpu
        opts.moe_cache_mib = 1;                                      // --moe-cache-mib 1

        LlamaCppBackend be;
        const Status st = be.Load(opts);
        if (!st.ok()) return Fail("load on " + gpu + " failed: " + st.message);

        GenerateRequest req;
        req.prompt = {1, 2, 3};
        req.max_new_tokens = 6;
        req.sampling.temperature = 0.0F;
        const GenerateResult r = be.Generate(req, {});
        if (!r.status.ok()) return Fail("generate failed: " + r.status.message);
        generated = static_cast<long long>(r.generated_tokens);
        // The engine finishes the trace when the context is destroyed, at the end of this scope.
    }

    std::ifstream in(trace_path, std::ios::binary);
    if (!in) {
        return Fail("the engine wrote no trace to " + std::string(trace_env) +
                    " (the variable did not reach the MoE cache, or no cache was built)");
    }
    const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (bytes.size() < 4 || bytes.compare(0, 4, "MCT1") != 0) {
        return Fail("the trace does not start with MCT1 (" + std::to_string(bytes.size()) + " bytes)");
    }

    // Which check ran, for the PASS line: without the bench module only the magic is checked.
#if defined(SONDER_HAS_BENCH)
    const char* const mode = "parsed and replayed through the simulator";
    namespace bench = sonder::inference::bench;
    const auto trace = bench::parse_moe_cache_trace(bytes);
    if (!trace.ok()) return Fail("SI's trace reader refused the engine's trace: " + trace.status().message());
    if (trace->n_layer != static_cast<std::uint32_t>(kLayers) ||
        trace->n_expert_used != static_cast<std::uint32_t>(kExpertsUsed)) {
        return Fail("trace header: " + std::to_string(trace->n_layer) + " layers, " +
                    std::to_string(trace->n_expert_used) + " experts per token");
    }
    std::size_t traced_layers = 0;
    for (const bench::MoeTraceGroup& g : trace->groups) {
        if (g.n_expert != static_cast<std::uint32_t>(kExperts)) return Fail("trace group: wrong expert count");
        if (g.expert_bytes() != static_cast<std::uint64_t>(3 * kEmbd * kFfExpert * 4)) {
            return Fail("trace group: one expert is " + std::to_string(g.expert_bytes()) + " bytes");
        }
        traced_layers += g.layers.size();
    }
    if (traced_layers != static_cast<std::size_t>(kLayers)) return Fail("not every layer's experts were cached");
    const std::size_t records = trace->records.size();
    // The prompt (one lookup per layer) and at least the first generated token.
    if (records < static_cast<std::size_t>(2 * kLayers)) {
        return Fail("only " + std::to_string(records) + " lookups were traced");
    }
    bench::MoeSimConfig sim;
    sim.cache_mib = 1;
    const auto replay = bench::simulate_moe_cache(trace.value(), sim);
    if (!replay.ok()) return Fail("the simulator could not replay the trace: " + replay.status().message());
    if (replay->lookups != records || replay->hits + replay->misses == 0 || replay->uploads == 0) {
        return Fail("the replay served " + std::to_string(replay->lookups) + " of " + std::to_string(records) +
                    " lookups with " + std::to_string(replay->uploads) + " uploads");
    }
    std::printf("[moe_cache_trace] PASS (%s): %s holds %zu bytes starting with MCT1, written on %s (%zu lookups, "
                "%lld tokens generated)\n",
                mode, trace_env, bytes.size(), gpu.c_str(), records, generated);
#else
    const char* const mode = "MCT1 magic only; built without the bench module, so not parsed or replayed";
    std::printf("[moe_cache_trace] PASS (%s): %s holds %zu bytes, written on %s (%lld tokens generated)\n", mode,
                trace_env, bytes.size(), gpu.c_str(), generated);
#endif
    return 0;
}
