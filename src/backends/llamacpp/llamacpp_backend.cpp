// Sonder Inference - llama.cpp backend implementation.
#include "sonder/backends/llamacpp/llamacpp_backend.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <regex>
#include <shared_mutex>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "batch_scheduler.hpp"
#include "cplm_sidecar.hpp"
#include "cplm_model_compat.hpp"
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
#include "cplm_tree_driver.hpp"
#endif
#include "sonder/backends/llamacpp/chat_format.h"
#include "sonder/inference/coopmat_canary.hpp"
#include "device_health.hpp"
#include "grammar_retry.hpp"
#include "sampler_seed.hpp"
#include "embed_batch_planner.hpp"
#include "embeddings.hpp"
#include "gguf_compat.hpp"
#include "graph_telemetry.hpp"
#include "kv_policy.hpp"
#include "kv_telemetry.hpp"
#include "llama_batch_compat.hpp"
#include "llguidance_sampler.hpp"
#include "lora_registry.hpp"
#include "pq2_reblock.hpp"
#include "prefix_checkpoints.hpp"
#include "prefix_coalescer.hpp"
#include "radix_cache.hpp"
#include "request_guards.hpp"
#include "routed_cpu_moe.hpp"
#include "routed_moe_swiglu.hpp"
#include "live_cpu_moe.hpp"
#include "shared_prefix_gqa_decode.hpp"
#include "slot_store.hpp"
#include "spec_controller.hpp"
#include "speculation_transition.hpp"
#include "suffix_matcher.hpp"
#if defined(SONDER_WAVE15K)
#include "pq2_dispatch.hpp"
#include "sonder_w2_repack_avx2.h"
#include "vcache_topology.hpp"
#include "wave15k_head.hpp"
#include "wave15n_lazy_tree2.hpp"
#elif defined(SONDER_WAVE15I)
#include "wave15i_head.hpp"
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
#include "si_kv_prefix_receiver.hpp"
#include "sonder_hybrid_routed_group.h"
#endif

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

// Older trees (b11195) declare the NextN/MTP calls only in the private src/llama-ext.h;
// from v1.0.0 they are public in llama.h and llama-ext.h is not needed (CMake detects which).
#if defined(SONDER_LLAMACPP_HAS_MTP) && defined(SONDER_LLAMACPP_MTP_VIA_EXT)
#include "llama-ext.h"
#endif

#if defined(SONDER_LLAMACPP_HAS_MTMD)
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

#ifndef SONDER_LLAMACPP_TAG_STRING
#define SONDER_LLAMACPP_TAG_STRING "unknown"
#endif

namespace sonder::backends::llamacpp {

static_assert(static_cast<int>(LogLevel::kNone) == GGML_LOG_LEVEL_NONE);
static_assert(static_cast<int>(LogLevel::kDebug) == GGML_LOG_LEVEL_DEBUG);
static_assert(static_cast<int>(LogLevel::kInfo) == GGML_LOG_LEVEL_INFO);
static_assert(static_cast<int>(LogLevel::kWarn) == GGML_LOG_LEVEL_WARN);
static_assert(static_cast<int>(LogLevel::kError) == GGML_LOG_LEVEL_ERROR);
static_assert(static_cast<int>(LogLevel::kCont) == GGML_LOG_LEVEL_CONT);
static_assert(static_cast<int>(GgmlComputeStatus::kAllocFailed) == GGML_STATUS_ALLOC_FAILED);
static_assert(static_cast<int>(GgmlComputeStatus::kFailed) == GGML_STATUS_FAILED);
static_assert(static_cast<int>(GgmlComputeStatus::kSuccess) == GGML_STATUS_SUCCESS);
static_assert(static_cast<int>(GgmlComputeStatus::kAborted) == GGML_STATUS_ABORTED);

namespace {

std::atomic<LogSink> g_log_sink{nullptr};

struct GgmlDeviceLineRegistry {
    static constexpr std::size_t kMaxEntries = 64;
    static constexpr std::size_t kMaxPendingBytes = 2048;

    std::mutex mutex;
    std::atomic<bool> has_pending{false};
    std::string pending;
    std::vector<sonder::inference::GgmlDeviceTelemetry> entries;

    void Feed(LogLevel level, const char* text) {
        if (text == nullptr || text[0] == '\0') return;
        // Lock-free fast path: skip mutex on ordinary log traffic when no
        // partial ggml_ device line is pending.
        if (!has_pending.load(std::memory_order_acquire) && std::strstr(text, "ggml_") == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (level != LogLevel::kCont) {
            pending.clear();
            has_pending.store(false, std::memory_order_release);
            if (std::strstr(text, "ggml_") == nullptr) {
                return;
            }
        }
        const std::string_view chunk(text);
        std::size_t pos = 0;
        while (pos < chunk.size()) {
            const std::size_t nl = chunk.find('\n', pos);
            const std::string_view part =
                nl == std::string_view::npos ? chunk.substr(pos) : chunk.substr(pos, nl - pos);
            if (pending.size() < kMaxPendingBytes) {
                const std::size_t take = std::min(part.size(), kMaxPendingBytes - pending.size());
                pending.append(part.data(), take);
            }
            if (nl == std::string_view::npos) {
                has_pending.store(!pending.empty(), std::memory_order_release);
                break;
            }
            if (auto parsed = sonder::inference::parse_ggml_device_line(pending)) {
                sonder::inference::register_ggml_device_telemetry(*parsed);
                bool updated = false;
                for (auto& existing : entries) {
                    if (existing.backend == parsed->backend && existing.index == parsed->index &&
                        existing.device_name == parsed->device_name) {
                        existing = std::move(*parsed);
                        updated = true;
                        break;
                    }
                }
                if (!updated && entries.size() < kMaxEntries) {
                    entries.push_back(std::move(*parsed));
                }
            }
            pending.clear();
            has_pending.store(false, std::memory_order_release);
            pos = nl + 1;
        }
    }

    std::vector<sonder::inference::GgmlDeviceTelemetry> Snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return entries;
    }

    void Clear() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        pending.clear();
        has_pending.store(false, std::memory_order_release);
        entries.clear();
    }
};

GgmlDeviceLineRegistry& DeviceLineRegistry() {
    static GgmlDeviceLineRegistry registry;
    return registry;
}

}  // namespace

void SetLogSink(LogSink sink) noexcept { g_log_sink.store(sink, std::memory_order_release); }

// llama.cpp logs verbosely to stderr by default. Keep warnings and errors;
// set SONDER_LLAMACPP_VERBOSE=1 to see everything.
void RouteLog(LogLevel level, const char* text) {
    if (text != nullptr) {
        DeviceLineRegistry().Feed(level, text);
    }
    static const bool verbose = [] {
        const char* v = std::getenv("SONDER_LLAMACPP_VERBOSE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (verbose || level == LogLevel::kWarn || level == LogLevel::kError) {
        if (const LogSink sink = g_log_sink.load(std::memory_order_acquire)) {
            sink(text);
        } else {
            std::fputs(text, stderr);
        }
    }
}

namespace {

using Clock = std::chrono::steady_clock;

std::string ReadModelMetadataValue(const llama_model* model, const char* key) {
    std::size_t capacity = 256;
    for (int attempt = 0; attempt != 3; ++attempt) {
        std::string value(capacity, '\0');
        const int32_t n = llama_model_meta_val_str(model, key, value.data(), value.size());
        if (n < 0) return {};
        if (static_cast<std::size_t>(n) < value.size()) {
            value.resize(static_cast<std::size_t>(n));
            return value;
        }
        capacity = static_cast<std::size_t>(n) + 1;
    }
    return {};
}

sonder::inference::ModelArchitecture ReadModelArchitecture(const llama_model* model) {
    sonder::inference::ModelMetadata metadata;
    const std::string architecture = ReadModelMetadataValue(model, "general.architecture");
    if (!architecture.empty()) metadata.emplace_back("general.architecture", architecture);
    const int32_t count = llama_model_meta_count(model);
    if (count <= 0) return DetectCheckpointArchitecture(metadata);
    for (int32_t i = 0; i < count; ++i) {
        std::size_t capacity = 256;
        std::string key;
        for (int attempt = 0; attempt != 3; ++attempt) {
            key.assign(capacity, '\0');
            const int32_t n = llama_model_meta_key_by_index(model, i, key.data(), key.size());
            if (n < 0) {
                key.clear();
                break;
            }
            if (static_cast<std::size_t>(n) < key.size()) {
                key.resize(static_cast<std::size_t>(n));
                break;
            }
            capacity = static_cast<std::size_t>(n) + 1;
        }
        if (key.empty() || key == "general.architecture") continue;
        const std::string lower_key = sonder::inference::detail::lower_copy(key);
        const bool relevant = lower_key.find("deltanet") != std::string::npos ||
                              lower_key.find(".ssm_") != std::string::npos ||
                              lower_key.find(".ssm.") != std::string::npos ||
                              lower_key.find("_ssm") != std::string::npos ||
                              lower_key.find("recurrent") != std::string::npos ||
                              lower_key.find("attention") != std::string::npos ||
                              lower_key.find(".attn") != std::string::npos;
        if (relevant) {
            const std::string value = ReadModelMetadataValue(model, key.c_str());
            metadata.emplace_back(std::move(key), value);
        }
    }
    return DetectCheckpointArchitecture(metadata);
}

double MsSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Forwards llama.cpp log lines to RouteLog (filter and sink).
void LogCallback(ggml_log_level level, const char* text, void* /*user*/) {
    RouteLog(static_cast<LogLevel>(level), text);
}

void EnsureBackendInitialized() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(&LogCallback, nullptr);
#if defined(_WIN32)
        const char* skip_canary = std::getenv("SONDER_SKIP_COOPMAT_CANARY");
        if (skip_canary == nullptr || skip_canary[0] == '\0' || skip_canary[0] == '0') {
            const std::string helper_exe = sonder::inference::find_coopmat_canary_executable();
            const auto gpus = sonder::inference::enumerate_gpu_devices();
            if (!helper_exe.empty()) {
                sonder::inference::CoopmatCanaryOptions opts;
                opts.is_windows = true;
                opts.executable_path = helper_exe;
                opts.apply_env_fallback = true;
                opts.fail_closed_on_runner_error = true;
                const auto decision = sonder::inference::evaluate_amd_coopmat_canary(gpus, opts);
                sonder::inference::record_coopmat_canary_decision(decision);
                if (decision.disable_coopmat &&
                    decision.status != sonder::inference::CoopmatCanaryStatus::skipped_env_disabled) {
                    const std::string msg =
                        "sonder-inference: AMD Windows Vulkan coopmat canary triggered GGML_VK_DISABLE_COOPMAT=1 (" +
                        decision.reason + ")\n";
                    RouteLog(LogLevel::kWarn, msg.c_str());
                }
            } else {
                for (const auto& gpu : gpus) {
                    if (sonder::inference::needs_amd_windows_coopmat_canary(gpu, true)) {
                        RouteLog(LogLevel::kInfo,
                                 "sonder-inference: AMD Windows Vulkan coopmat canary skipped (sonder-infer "
                                 "executable not found alongside binary; set SONDER_INFER_EXE to enable)\n");
                        break;
                    }
                }
            }
        }
#endif
        llama_backend_init();
    });
}

DeviceKind MapDeviceKind(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU: return DeviceKind::kCpu;
        case GGML_BACKEND_DEVICE_TYPE_GPU: return DeviceKind::kGpu;
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return DeviceKind::kIntegratedGpu;
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return DeviceKind::kAccelerator;
        default: return DeviceKind::kOther;
    }
}

Status ResolveGgmlKvType(KvCacheType type, ggml_type& out) {
    int raw = -1;
    if (Status s = KvCacheTypeToGgmlType(type, raw); !s.ok()) {
        return s;
    }
    out = static_cast<ggml_type>(raw);
    return Status::Ok();
}

ggml_type ToGgmlTypeChecked(KvCacheType type) {
    ggml_type out = GGML_TYPE_COUNT;
    if (!ResolveGgmlKvType(type, out).ok()) {
        return GGML_TYPE_COUNT;
    }
    return out;
}

std::string SafeGgmlTypeName(ggml_type t) {
    if (t < 0 || t >= GGML_TYPE_COUNT) return "unknown";
    const char* name = ggml_type_name(t);
    return name != nullptr ? std::string(name) : std::string("unknown");
}

llama_flash_attn_type ToLlamaFlashAttn(FlashAttention mode) {
    switch (mode) {
        case FlashAttention::kAuto: return LLAMA_FLASH_ATTN_TYPE_AUTO;
        case FlashAttention::kDisabled: return LLAMA_FLASH_ATTN_TYPE_DISABLED;
        case FlashAttention::kEnabled: return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}

llama_split_mode ToLlamaSplitMode(SplitMode mode) {
    switch (mode) {
        case SplitMode::kNone: return LLAMA_SPLIT_MODE_NONE;
        case SplitMode::kLayer: return LLAMA_SPLIT_MODE_LAYER;
        case SplitMode::kRow: return LLAMA_SPLIT_MODE_ROW;
    }
    return LLAMA_SPLIT_MODE_LAYER;  // unreachable after ValidatePlacementOptions
}

std::string_view LlamaSplitModeName(llama_split_mode mode) noexcept {
    switch (mode) {
        case LLAMA_SPLIT_MODE_NONE: return "none";
        case LLAMA_SPLIT_MODE_LAYER: return "layer";
        case LLAMA_SPLIT_MODE_ROW: return "row";
        case LLAMA_SPLIT_MODE_TENSOR: return "tensor";
    }
    return "unknown";
}

inline void BatchClear(llama_batch& b) noexcept { b.n_tokens = 0; }

inline void BatchAdd(llama_batch& b, llama_token id, llama_pos pos, llama_seq_id seq_id, bool logits) noexcept {
    const int32_t i = b.n_tokens;
    b.token[i] = id;
    b.pos[i] = pos;
    b.n_seq_id[i] = 1;
    b.seq_id[i][0] = seq_id;
    b.logits[i] = logits ? 1 : 0;
    b.n_tokens = i + 1;
}

// The single place that turns LoadOptions into llama_model_params; Load() and
// ModelParamsFor() both use it. Buffers owned by the caller must outlive the
// llama_model_load_from_file() call (which copies devices and tensor_split).
llama_model_params MakeModelParams(const LoadOptions& options,
                                   const std::vector<void*>& resolved_devices,
                                   std::vector<ggml_backend_dev_t>& device_buf,
                                   std::vector<float>& tensor_split_buf) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = options.n_gpu_layers;
    mp.vocab_only = options.vocab_only;
    mp.main_gpu = options.main_gpu;
    mp.split_mode = ToLlamaSplitMode(options.split_mode);
    // llama.cpp b11195 merges mmap and mlock into llama_model_params::load_mode.
    // Default (use_mmap=true, use_mlock=false) preserves LLAMA_LOAD_MODE_AUTO.
    if (options.use_mlock) {
        mp.load_mode = options.use_mmap ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MLOCK;
    } else if (!options.use_mmap) {
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
    }
#if defined(SONDER_LLAMACPP_HAS_MTP)
    SpeculativeType spec = SpeculativeType::kNone;
    if ((ParseSpeculativeType(options.spec_type, spec) &&
         (spec == SpeculativeType::kDraftMtp || spec == SpeculativeType::kAuto)) ||
        options.spec_may_use_mtp) {
        mp.load_mtp = true;
    }
#endif
    device_buf.clear();
    {
        // Always an explicit null-terminated list (possibly empty = CPU only):
        // device selection is ours (SelectDevices), never llama.cpp's default.
        device_buf.reserve(resolved_devices.size() + 1);
        for (void* dev : resolved_devices) {
            device_buf.push_back(static_cast<ggml_backend_dev_t>(dev));
        }
        device_buf.push_back(nullptr);
        mp.devices = device_buf.data();
    }
    tensor_split_buf.clear();
    if (!options.tensor_split.empty()) {
        // llama_model copies exactly llama_max_devices() floats from tensor_split.
        const std::size_t slot_count = std::max<std::size_t>(llama_max_devices(), options.tensor_split.size());
        tensor_split_buf.assign(slot_count, 0.0F);
        std::copy(options.tensor_split.begin(), options.tensor_split.end(), tensor_split_buf.begin());
        mp.tensor_split = tensor_split_buf.data();
    }
    return mp;
}

ModelParamsSummary SummarizeModelParams(const llama_model_params& mp) {
    ModelParamsSummary s;
    s.n_gpu_layers = mp.n_gpu_layers;
    s.main_gpu = mp.main_gpu;
    s.split_mode = std::string(LlamaSplitModeName(mp.split_mode));
    const char* lm = llama_load_mode_name(mp.load_mode);
    s.load_mode = lm != nullptr ? std::string(lm) : std::string("unknown");
    s.vocab_only = mp.vocab_only;
    s.has_tensor_split = mp.tensor_split != nullptr;
    s.has_devices = mp.devices != nullptr;
#if defined(SONDER_LLAMACPP_HAS_MTP)
    s.load_mtp = mp.load_mtp;
#else
    s.load_mtp = false;
#endif
    return s;
}

// ggml graph eval callback installed ONLY when deep graph telemetry is enabled.
// Zero heap allocations and zero string formatting on the hot path.
bool GraphEvalCallback(struct ggml_tensor* t, bool ask, void* user_data) noexcept {
    if (t == nullptr || user_data == nullptr) return !ask;
    auto* agg = static_cast<GraphTelemetryAggregator*>(user_data);
    if (!agg->ActiveForCurrentEval()) {
        return !ask;
    }
    if (ask) {
        const char* device_name = nullptr;
        if (t->buffer != nullptr) {
            if (ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer)) {
                if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                    device_name = ggml_backend_dev_name(dev);
                }
                if (device_name == nullptr) {
                    device_name = ggml_backend_buft_name(buft);
                }
            }
        }
        return agg->OnNodeAsk(t->name, static_cast<int>(t->op), ggml_op_name(t->op), device_name);
    }
    return agg->OnNodeAfter(t->name, static_cast<int>(t->op));
}

// The single place that turns LoadOptions into llama_context_params; Load()
// and ContextParamsFor() both use it. The abort callback is set by Load().
llama_context_params MakeContextParams(const LoadOptions& options, bool swa_compact_qualified = true) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = options.n_ctx;
    cp.n_batch = options.n_batch;
    // 0 keeps llama.cpp's default micro-batch, capped at n_batch (the
    // behaviour before n_ubatch was configurable).
    cp.n_ubatch = options.n_ubatch == 0 ? std::min(cp.n_ubatch, options.n_batch) : options.n_ubatch;
    cp.n_seq_max = std::clamp<uint32_t>(options.n_slots, 1, kMaxSlots);
    if (options.n_threads > 0) {
        cp.n_threads = options.n_threads;
        cp.n_threads_batch = options.n_threads;
    } else {
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw > 0) {
            const auto batch_threads = static_cast<int32_t>(std::clamp<unsigned>(hw / 2u, 4u, 16u));
            if (batch_threads > cp.n_threads_batch) {
                cp.n_threads_batch = batch_threads;
            }
        }
    }
    cp.type_k = ToGgmlTypeChecked(options.type_k);
    cp.type_v = ToGgmlTypeChecked(options.type_v);
    cp.flash_attn_type = ToLlamaFlashAttn(options.flash_attn);
    cp.offload_kqv = true;
    cp.no_perf = true;
    cp.cb_eval = options.graph_telemetry_enabled ? &GraphEvalCallback : nullptr;
    cp.cb_eval_user_data = nullptr;
#if defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    cp.kv_unified = options.kv_unified;
#endif
#if defined(SONDER_LLAMACPP_HAS_OP_OFFLOAD)
    cp.op_offload = true;
#endif
#if defined(SONDER_LLAMACPP_HAS_SWA_FULL)
    cp.swa_full = !(options.swa_kv_mode == sonder::inference::SwaKvMode::CompactIfQualified && swa_compact_qualified);
#else
    (void)swa_compact_qualified;
#endif
#if defined(SONDER_LLAMACPP_HAS_MOE_CACHE_SIZE)
    if (options.moe_cache_mib > 0) {
        const std::uint64_t bytes64 = static_cast<std::uint64_t>(options.moe_cache_mib) << 20;
        cp.moe_cache_size = static_cast<size_t>(std::min<std::uint64_t>(bytes64, std::numeric_limits<size_t>::max()));
    }
#endif
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ) || defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
    uint32_t planned_draft_max = 0;
    SpeculativeType planned_spec = SpeculativeType::kNone;
    {
        SpeculativeType spec = SpeculativeType::kNone;
        if (ParseSpeculativeType(options.spec_type, spec) && spec != SpeculativeType::kNone) {
            planned_spec = spec;
            if (options.spec_draft_max > 0) {
                planned_draft_max = static_cast<uint32_t>(options.spec_draft_max);
            } else if (spec == SpeculativeType::kDraftMtp) {
                planned_draft_max = static_cast<uint32_t>(kDefaultMtpDraftMax);
            } else if (spec == SpeculativeType::kSuffix) {
                planned_draft_max = static_cast<uint32_t>(kDefaultSuffixDraftMax);
            } else if (spec == SpeculativeType::kNgramMod || spec == SpeculativeType::kAuto) {
                planned_draft_max = static_cast<uint32_t>(kDefaultNgramModDraftMax);
            } else {
                planned_draft_max = static_cast<uint32_t>(kDefaultNgramDraftMax);
            }
        }
        if (options.spec_max_route_draft > 0) {
            planned_draft_max = std::max(planned_draft_max, static_cast<uint32_t>(options.spec_max_route_draft));
        }
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
        // Only allocate per-step GPU recurrent rollback slots (n_rs_seq) for
        // short-horizon draft-model speculation (draft-mtp / auto / route MTP).
        // Long-horizon n-gram / suffix speculation uses zero GPU rollback slots.
        uint32_t rs_need = 0;
        if (planned_spec == SpeculativeType::kDraftMtp) {
            rs_need = options.spec_draft_max > 0 ? static_cast<uint32_t>(options.spec_draft_max)
                                                 : static_cast<uint32_t>(kDefaultMtpDraftMax);
        } else if (planned_spec == SpeculativeType::kAuto) {
            rs_need = options.spec_draft_max > 0
                          ? std::min<uint32_t>(static_cast<uint32_t>(options.spec_draft_max), 8u)
                          : static_cast<uint32_t>(kDefaultMtpDraftMax);
        }
        if (options.spec_may_use_mtp && options.spec_mtp_route_draft > 0) {
            rs_need = std::max<uint32_t>(
                rs_need, std::min<uint32_t>(static_cast<uint32_t>(options.spec_mtp_route_draft), 8u));
        }
        const uint32_t n_batch_eff =
            options.n_ctx > 0 ? std::min(options.n_batch, options.n_ctx) : options.n_batch;
        const uint32_t n_ubatch_eff = cp.n_ubatch == 0 ? n_batch_eff : std::min(n_batch_eff, cp.n_ubatch);
        if (rs_need > 0 && n_ubatch_eff > rs_need + 1u) {
            cp.n_rs_seq = rs_need;
        }
#endif
    }
    (void)planned_spec;
#endif
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
    {
        // Hybrid draft-mtp + suffix escalation can burst up to 16 draft tokens
        // in one verification pass even when MTP's own k=3.
        uint32_t max_burst = planned_draft_max;
        if (planned_spec == SpeculativeType::kDraftMtp || planned_spec == SpeculativeType::kAuto ||
            options.spec_may_use_mtp) {
            max_burst = std::max<uint32_t>(max_burst, static_cast<uint32_t>(SuffixMatcher::kHybridMtpMaxBurstDraft));
        }
        const uint32_t per_seq = std::min<uint32_t>(cp.n_batch, std::max<uint32_t>(1u, max_burst + 1u));
        cp.n_outputs_max_per_seq = per_seq;
        cp.n_outputs_max = std::min<uint32_t>(cp.n_batch, cp.n_seq_max * per_seq);
    }
#endif
    return cp;
}

// Final parameters of the MTP draft context, minus the two pointers InitMtp()
// attaches itself (abort callback data, ctx_other): the main context's
// parameters with every draft-context override applied. `main_n_ctx` is
// llama_n_ctx() of the live main context. Shared by InitMtp() and
// MtpContextParamsFor() so the test seam is exactly what Load() uses.
llama_context_params MakeMtpDraftContextParams(const LoadOptions& options, uint32_t main_n_ctx) {
    llama_context_params cp = MakeContextParams(options);
#if defined(SONDER_LLAMACPP_HAS_MOE_CACHE_SIZE)
    // The MoE cache is only used by the target context. Upstream llama.cpp
    // zeroes it for its draft context (v1.0.0 common/speculative.cpp:2798,
    // "result.moe_cache_size = 0;").
    cp.moe_cache_size = 0;
#endif
#if defined(SONDER_LLAMACPP_HAS_MTP)
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
#endif
    cp.n_ctx = main_n_ctx;
    // n_rs_seq stays as MakeContextParams() set it so recurrent/hybrid draft
    // layers can roll back partial speculative tails without silent drift.
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
    cp.n_outputs_max_per_seq = 1;
    cp.n_outputs_max = std::max<uint32_t>(1u, cp.n_seq_max);
#endif
    return cp;
}

ContextParamsSummary Summarize(const llama_context_params& cp) {
    ContextParamsSummary s;
    s.n_ctx = cp.n_ctx;
    s.n_batch = cp.n_batch;
    s.n_ubatch = cp.n_ubatch;
    s.n_seq_max = cp.n_seq_max;
    s.type_k = SafeGgmlTypeName(cp.type_k);
    s.type_v = SafeGgmlTypeName(cp.type_v);
    s.flash_attn = llama_flash_attn_type_name(cp.flash_attn_type);
    s.offload_kqv = cp.offload_kqv;
    s.no_perf = cp.no_perf;
#if defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    s.kv_unified = cp.kv_unified;
#endif
#if defined(SONDER_LLAMACPP_HAS_OP_OFFLOAD)
    s.op_offload = cp.op_offload;
#endif
#if defined(SONDER_LLAMACPP_HAS_SWA_FULL)
    s.swa_full = cp.swa_full;
#else
    s.swa_full = true;
#endif
#if defined(SONDER_LLAMACPP_HAS_MOE_CACHE_SIZE)
    s.moe_cache_size = static_cast<std::uint64_t>(cp.moe_cache_size);
#endif
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
    s.n_rs_seq = cp.n_rs_seq;
#endif
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
    s.n_outputs_max_per_seq = cp.n_outputs_max_per_seq;
    s.n_outputs_max = cp.n_outputs_max;
#endif
#if defined(SONDER_LLAMACPP_HAS_MTP)
    s.mtp_draft = (cp.ctx_type == LLAMA_CONTEXT_TYPE_MTP);
#endif
    s.has_eval_callback = (cp.cb_eval != nullptr);
    return s;
}

struct SamplerDeleter {
    void operator()(llama_sampler* s) const noexcept { llama_sampler_free(s); }
};
using SamplerPtr = std::unique_ptr<llama_sampler, SamplerDeleter>;

// llama.cpp's grammar code reports failure by throwing: when a lazy grammar's trigger matches, it
// replays the text buffered from the match point into the grammar stack and throws
// std::runtime_error (from llama_grammar_accept_token in llama-grammar.cpp) when that text does not
// fit the grammar, and any allocation can throw std::bad_alloc. The exception unwinds through
// llama_sampler_accept / llama_sampler_apply, which are declared extern "C". Under MSVC /EHsc the
// compiler assumes extern "C" functions never throw and may drop the try/catch around the call, so
// the exception then reaches a noexcept frame and calls std::terminate. This target is therefore
// compiled with /EHs (see CMakeLists.txt), which keeps the catch below alive.
//
// Accepts `tok` into a grammar sampler without letting llama.cpp's exceptions escape. Returns
// false on failure; the grammar state is then undefined and the request must be failed.
bool TryAcceptGrammar(llama_sampler* grammar, llama_token tok) noexcept {
    try {
        llama_sampler_accept(grammar, tok);
        return true;
    } catch (...) {
        return false;
    }
}

// Applies the grammar mask to `cur_p` without letting exceptions escape. Returns false on failure,
// in which case `cur_p` must not be used. Same exception-handling rationale as TryAcceptGrammar.
bool TryApplyGrammar(llama_sampler* grammar, llama_token_data_array* cur_p) noexcept {
    try {
        llama_sampler_apply(grammar, cur_p);
        return true;
    } catch (...) {
        return false;
    }
}

// Accepts one grammar_prefill token. llama_grammar_accept_impl aborts the process (GGML_ABORT, not
// catchable) when handed an end-of-generation token while the grammar stack is non-empty, so the
// token is first applied to a single-candidate array exactly as SampleTokenAt does and accepted
// only if the grammar leaves its logit finite. Out-of-range ids and EOG tokens the grammar masks
// are rejected, which makes the caller rebuild the grammar without prefill.
bool TryAcceptPrefillToken(llama_sampler* grammar, llama_token tok, int32_t n_vocab) noexcept {
    if (tok < 0 || tok >= n_vocab) return false;
    llama_token_data single{tok, 1.0F, 0.0F};
    llama_token_data_array single_arr{&single, 1, -1, false};
    if (!TryApplyGrammar(grammar, &single_arr)) return false;
    if (!std::isfinite(single.logit)) return false;
    return TryAcceptGrammar(grammar, tok);
}

bool TryAcceptSampler(llama_sampler* sampler, llama_token tok) noexcept {
    try {
        llama_sampler_accept(sampler, tok);
        return true;
    } catch (...) {
        return false;
    }
}

bool TryApplySampler(llama_sampler* sampler, llama_token_data_array* cur_p) noexcept {
    try {
        llama_sampler_apply(sampler, cur_p);
        return true;
    } catch (...) {
        return false;
    }
}

// Computes exact FP32 mean row `mean_v W[v, :]` for `CPLM` `use_pmi_prior` centering
// directly from GGUF (`output.weight`, falling back to tied `token_embd.weight`) using
// streaming file reads (zero mmap). Supports F32, BF16, and F16 tensors; fails closed on
// quantized or missing tensors so serving never drops output centering silently.
bool LoadGgufLmHeadMeanFp32(const std::filesystem::path& gguf_path,
                            std::size_t expected_embd,
                            std::size_t expected_vocab,
                            std::vector<float>& out_mean,
                            std::string& err_out) {
    out_mean.clear();
    err_out.clear();
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    gguf_init_params params{/*no_alloc=*/true, nullptr};
    const std::u8string u8 = gguf_path.u8string();
    const std::string path_str(u8.begin(), u8.end());
    std::unique_ptr<gguf_context, GgufDeleter> gctx(gguf_init_from_file(path_str.c_str(), params));
    if (!gctx) {
        err_out = "failed to parse GGUF header for CPLM PMI output centering";
        return false;
    }
    int64_t tid = gguf_find_tensor(gctx.get(), "output.weight");
    const char* tname = "output.weight";
    if (tid < 0) {
        tid = gguf_find_tensor(gctx.get(), "token_embd.weight");
        tname = "token_embd.weight";
    }
    if (tid < 0) {
        err_out = "GGUF missing output.weight and token_embd.weight for CPLM PMI output centering";
        return false;
    }
    const ggml_type ttype = gguf_get_tensor_type(gctx.get(), tid);
    if (ttype != GGML_TYPE_F32 && ttype != GGML_TYPE_F16 && ttype != GGML_TYPE_BF16) {
        err_out = std::string("CPLM PMI output centering requires F32/F16/BF16 '") + tname +
                  "', got unsupported quantized type '" + SafeGgmlTypeName(ttype) + "'";
        return false;
    }
    const std::size_t n_bytes = gguf_get_tensor_size(gctx.get(), tid);
    const std::size_t elem_sz = (ttype == GGML_TYPE_F32) ? 4u : 2u;
    if (expected_embd == 0u || expected_vocab == 0u ||
        expected_embd > (std::numeric_limits<std::size_t>::max() / expected_vocab) ||
        (expected_embd * expected_vocab) > (std::numeric_limits<std::size_t>::max() / elem_sz) ||
        n_bytes != expected_embd * expected_vocab * elem_sz) {
        err_out = std::string("CPLM PMI tensor '") + tname + "' size mismatch";
        return false;
    }
    const std::size_t data_off = gguf_get_data_offset(gctx.get());
    const std::size_t tens_off = gguf_get_tensor_offset(gctx.get(), tid);
    if (tens_off > std::numeric_limits<std::size_t>::max() - data_off) {
        err_out = "GGUF tensor offset overflow for CPLM PMI output centering";
        return false;
    }
    const std::size_t start_off = data_off + tens_off;
    if (start_off > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max()) ||
        n_bytes > std::numeric_limits<std::size_t>::max() - start_off) {
        err_out = "GGUF tensor offset exceeds signed streamoff/size bounds for CPLM PMI centering";
        return false;
    }
    std::error_code fsz_ec;
    const std::uint64_t file_size = std::filesystem::file_size(gguf_path, fsz_ec);
    if (fsz_ec || static_cast<std::uint64_t>(start_off) + static_cast<std::uint64_t>(n_bytes) > file_size) {
        err_out = "GGUF lm_head tensor extends beyond file size for CPLM PMI centering";
        return false;
    }
    std::ifstream ifs(gguf_path, std::ios::binary);
    if (!ifs.is_open()) {
        err_out = "failed to open GGUF for CPLM PMI output centering";
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(start_off), std::ios::beg);
    if (!ifs.good()) {
        err_out = "failed to seek to GGUF lm_head tensor for CPLM PMI output centering";
        return false;
    }
    std::vector<double> acc(expected_embd, 0.0);
    std::vector<std::uint8_t> row_buf(expected_embd * elem_sz);
    for (std::size_t v = 0; v < expected_vocab; ++v) {
        if (!ifs.read(reinterpret_cast<char*>(row_buf.data()), static_cast<std::streamsize>(row_buf.size()))) {
            err_out = "truncated GGUF lm_head read for CPLM PMI output centering";
            return false;
        }
        if (ttype == GGML_TYPE_F32) {
            for (std::size_t d = 0; d < expected_embd; ++d) {
                float f = 0.0F;
                std::memcpy(&f, row_buf.data() + d * 4u, 4u);
                if (!std::isfinite(f)) {
                    err_out = "non-finite value in GGUF lm_head tensor for CPLM PMI centering";
                    return false;
                }
                acc[d] += static_cast<double>(f);
            }
        } else if (ttype == GGML_TYPE_BF16) {
            for (std::size_t d = 0; d < expected_embd; ++d) {
                std::uint16_t b = 0;
                std::memcpy(&b, row_buf.data() + d * 2u, 2u);
                const float f = Bf16ToFp32(b);
                if (!std::isfinite(f)) {
                    err_out = "non-finite BF16 value in GGUF lm_head tensor for CPLM PMI centering";
                    return false;
                }
                acc[d] += static_cast<double>(f);
            }
        } else {
            for (std::size_t d = 0; d < expected_embd; ++d) {
                ggml_fp16_t h = 0;
                std::memcpy(&h, row_buf.data() + d * 2u, 2u);
                const float f = ggml_fp16_to_fp32(h);
                if (!std::isfinite(f)) {
                    err_out = "non-finite F16 value in GGUF lm_head tensor for CPLM PMI centering";
                    return false;
                }
                acc[d] += static_cast<double>(f);
            }
        }
    }
    const double inv_v = 1.0 / static_cast<double>(expected_vocab);
    out_mean.resize(expected_embd);
    for (std::size_t d = 0; d < expected_embd; ++d) {
        out_mean[d] = static_cast<float>(acc[d] * inv_v);
    }
    return true;
}

bool IsCplmSupportedArch(const llama_model* model, std::string& arch_out) {
    arch_out.clear();
    if (model == nullptr) return false;
    char buf[128]{};
    const int32_t rc = llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf));
    if (rc < 0 || static_cast<std::size_t>(rc) >= sizeof(buf)) return false;
    arch_out = buf;
    // qwen3.cpp and glm4-moe.cpp both expose the final RMSNorm result as res->t_embd.
    return CplmSupportsNormalizedEmbeddings(arch_out);
}

llama_token TrySampleToken(llama_sampler* sampler, llama_context* ctx, int32_t idx) noexcept {
    try {
        return llama_sampler_sample(sampler, ctx, idx);
    } catch (...) {
        return LLAMA_TOKEN_NULL;
    }
}

#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
bool TrySetSampler(llama_context* ctx, llama_seq_id seq_id, llama_sampler* sampler) noexcept {
    try {
        return llama_set_sampler(ctx, seq_id, sampler);
    } catch (...) {
        return false;
    }
}

bool TryResetSampler(llama_sampler* sampler) noexcept {
    if (sampler == nullptr) return false;
    try {
        llama_sampler_reset(sampler);
        return true;
    } catch (...) {
        return false;
    }
}

struct CachedSlotSamplerKey {
    bool greedy = true;
    float temperature = 0.0F;
    std::int32_t top_k = 0;
    float typical_p = 1.0F;
    float top_p = 1.0F;
    float min_p = 0.0F;
    std::uint32_t seed = 0;
    bool penalties_active = false;
    std::int32_t repeat_last_n = 0;
    float repeat_penalty = 1.0F;
    float presence_penalty = 0.0F;
    float frequency_penalty = 0.0F;
    std::vector<std::pair<Token, float>> logit_bias;

    static CachedSlotSamplerKey From(const SamplingParams& p, int32_t n_vocab, int32_t n_ctx) {
        CachedSlotSamplerKey k;
        k.logit_bias = p.logit_bias;
        const int32_t last_n = p.repeat_last_n < 0 ? n_ctx : p.repeat_last_n;
        k.penalties_active =
            (p.repeat_penalty != 1.0F || p.presence_penalty != 0.0F || p.frequency_penalty != 0.0F) && last_n > 0;
        if (k.penalties_active) {
            k.repeat_last_n = last_n;
            k.repeat_penalty = p.repeat_penalty;
            k.presence_penalty = p.presence_penalty;
            k.frequency_penalty = p.frequency_penalty;
        }
        k.greedy = (p.temperature <= 0.0F);
        if (!k.greedy) {
            k.temperature = p.temperature;
            k.top_k = p.top_k > 0 ? ClampTopK(p.top_k, n_vocab) : 0;
            k.typical_p = p.typical_p < 1.0F ? p.typical_p : 1.0F;
            k.top_p = p.top_p < 1.0F ? p.top_p : 1.0F;
            k.min_p = p.min_p > 0.0F ? p.min_p : 0.0F;
            k.seed = p.seed;
        }
        return k;
    }

    bool operator==(const CachedSlotSamplerKey& o) const noexcept {
        return greedy == o.greedy && temperature == o.temperature && top_k == o.top_k && typical_p == o.typical_p &&
               top_p == o.top_p && min_p == o.min_p && seed == o.seed && penalties_active == o.penalties_active &&
               repeat_last_n == o.repeat_last_n && repeat_penalty == o.repeat_penalty &&
               presence_penalty == o.presence_penalty && frequency_penalty == o.frequency_penalty &&
               logit_bias == o.logit_bias;
    }
};

struct SlotBackendSamplerEntry {
    CachedSlotSamplerKey key;
    SamplerPtr sampler;
    bool attached = false;
};
#endif

int32_t TryDecode(llama_context* ctx, llama_batch batch, Status* err_out = nullptr) noexcept {
    try {
        return llama_compat::Decode(ctx, batch);
    } catch (const std::exception& ex) {
        if (err_out != nullptr) *err_out = ExceptionToStatus(ErrorCode::kDecodeFailed, "llama_decode", &ex);
        return -99;
    } catch (...) {
        if (err_out != nullptr) *err_out = ExceptionToStatus(ErrorCode::kDecodeFailed, "llama_decode", nullptr);
        return -99;
    }
}

int32_t TryEncode(llama_context* ctx, llama_batch batch, Status* err_out = nullptr) noexcept {
    try {
        return llama_compat::Encode(ctx, batch);
    } catch (const std::exception& ex) {
        if (err_out != nullptr) *err_out = ExceptionToStatus(ErrorCode::kDecodeFailed, "llama_encode", &ex);
        return -99;
    } catch (...) {
        if (err_out != nullptr) *err_out = ExceptionToStatus(ErrorCode::kDecodeFailed, "llama_encode", nullptr);
        return -99;
    }
}

std::size_t TryStateSeqGetData(llama_context* ctx, std::uint8_t* dst, std::size_t size,
                               llama_seq_id seq_id) noexcept {
    try {
        return llama_state_seq_get_data(ctx, dst, size, seq_id);
    } catch (...) {
        return 0;
    }
}

// Measure only state transfer, excluding queue wait, allocation and callbacks.
void CaptureSpill(llama_context* ctx, llama_seq_id id, std::size_t budget, GenerateResult& result) {
    const auto size = llama_state_seq_get_size(ctx, id);
    if (!size || size > std::min(budget, kMaxSequenceStateBytes)) return;
    auto& blob = result.suspended_state_blob;
    blob.resize(size);
    const auto start = Clock::now();
    const auto wrote = TryStateSeqGetData(ctx, blob.data(), size, id);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    if (!wrote || wrote > size) {
        blob.clear();
        return;
    }
    blob.resize(wrote);
    if (ns > 0) result.spill_ns = static_cast<std::uint64_t>(ns);
}

std::size_t TryStateSeqSetData(llama_context* ctx, const std::uint8_t* src, std::size_t size,
                               llama_seq_id seq_id) noexcept {
    try {
        return llama_state_seq_set_data(ctx, src, size, seq_id);
    } catch (...) {
        return 0;
    }
}

#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
std::size_t TryStateSeqGetDataExt(llama_context* ctx, std::uint8_t* dst, std::size_t size, llama_seq_id seq_id,
                                  llama_state_seq_flags flags) noexcept {
    try {
        return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, flags);
    } catch (...) {
        return 0;
    }
}

std::size_t TryStateSeqSetDataExt(llama_context* ctx, const std::uint8_t* src, std::size_t size, llama_seq_id seq_id,
                                  llama_state_seq_flags flags) noexcept {
    try {
        return llama_state_seq_set_data_ext(ctx, src, size, seq_id, flags);
    } catch (...) {
        return 0;
    }
}
#endif

// Order follows llama.cpp's common sampler: logit bias, penalties, then selector
// (greedy or top-k/typical/top-p/min-p/temp/dist). An optional GBNF grammar is
// returned separately so Generate() can apply fast grammar-based rejection
// sampling (checking only the 1 sampled token first and only masking the full
// vocabulary on the rare rejection case).
Status BuildSampler(const SamplingParams& p, const llama_vocab* vocab, int32_t n_vocab, int32_t n_ctx,
                    SamplerPtr& out, SamplerPtr& grammar_out, bool already_validated = false) {
    out.reset();
    grammar_out.reset();
    if (!already_validated) {
        if (Status s = ValidateSamplingRequestGuards(p, n_vocab); !s.ok()) return s;
    }
    Status status = RunGuarded(
        ErrorCode::kDecodeFailed, "sampler_init",
        [&]() -> Status {
    SamplerPtr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!chain) {
        return Status::Error(ErrorCode::kDecodeFailed, "failed to initialize llama sampler chain");
    }
    if (!p.logit_bias.empty()) {
        std::vector<llama_logit_bias> bias;
        bias.reserve(p.logit_bias.size());
        for (const auto& [token, value] : p.logit_bias) bias.push_back(llama_logit_bias{token, value});
        llama_sampler_chain_add(chain.get(), llama_sampler_init_logit_bias(n_vocab, static_cast<int32_t>(bias.size()),
                                                                           bias.data()));
    }
    const int32_t last_n = p.repeat_last_n < 0 ? n_ctx : p.repeat_last_n;
    const bool penalties = p.repeat_penalty != 1.0F || p.presence_penalty != 0.0F || p.frequency_penalty != 0.0F;
    if (penalties && last_n > 0) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(n_vocab, last_n, p.repeat_penalty,
                                                                          p.frequency_penalty, p.presence_penalty));
    }
    if (!p.grammar_prefill.empty() && (p.grammar.empty() || p.grammar_lazy)) {
        return Status::Error(ErrorCode::kInvalidArgument, "grammar_prefill requires a non-lazy grammar");
    }
    if (p.grammar_lazy && (p.grammar.empty() || (p.trigger_patterns.empty() && p.trigger_tokens.empty()))) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "lazy grammar requires a grammar and at least one trigger pattern or token");
    }
    // Every preserved token must map to exactly one id. This is a deliberate divergence from
    // llama-server, which silently skips preserved texts that do not tokenize to one id.
    for (const std::string& text : p.preserved_tokens) {
        llama_token id = 0;
        const int32_t n = text.size() > static_cast<std::size_t>(INT32_MAX)
                              ? 0
                              : llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), &id, 1,
                                               /*add_special=*/false, /*parse_special=*/true);
        if (n != 1) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "preserved token does not map to exactly one token id");
        }
    }
    if (!p.llguidance_json_schema.empty()) {
        if (p.grammar_lazy) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "llguidance_json_schema cannot be combined with a lazy grammar");
        }
        std::string llg_error;
        llama_sampler* llg = MakeLlguidanceJsonSchemaSampler(vocab, p.llguidance_json_schema, llg_error);
        if (llg == nullptr) {
            return Status::Error(ErrorCode::kInvalidArgument, "llguidance: " + llg_error);
        }
        grammar_out.reset(llg);
    } else if (!p.grammar.empty()) {
        llama_sampler* gram = nullptr;
        if (p.grammar_lazy) {
            std::vector<const char*> patterns;
            patterns.reserve(p.trigger_patterns.size());
            for (const std::string& pat : p.trigger_patterns) patterns.push_back(pat.c_str());
            // llama.cpp compiles trigger regexes with std::regex, which throws on a bad pattern.
            try {
                gram = llama_sampler_init_grammar_lazy_patterns(
                    vocab, p.grammar.c_str(), "root", patterns.data(), patterns.size(), p.trigger_tokens.data(),
                    p.trigger_tokens.size());
            } catch (const std::bad_alloc&) {
                throw;
            } catch (...) {
                gram = nullptr;
            }
        } else {
            try {
                gram = llama_sampler_init_grammar(vocab, p.grammar.c_str(), "root");
            } catch (const std::bad_alloc&) {
                throw;
            } catch (...) {
                gram = nullptr;
            }
        }
        if (gram == nullptr) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 p.grammar_lazy ? "invalid lazy GBNF grammar or trigger pattern"
                                                : "invalid GBNF grammar");
        }
        grammar_out.reset(gram);
        if (!p.grammar_prefill.empty()) {
            // Pre-accept the prefill tokens; on a rejected token rebuild the grammar once without
            // prefill (a failed accept leaves the grammar with no stacks, so it cannot be reused).
            const auto outcome = sonder::backends::llamacpp::PrefillGrammarWithRetry(
                std::span<const std::int32_t>(p.grammar_prefill.data(), p.grammar_prefill.size()),
                [&](std::int32_t t) { return TryAcceptPrefillToken(grammar_out.get(), t, n_vocab); },
                [&]() {
                    try {
                        grammar_out.reset(llama_sampler_init_grammar(vocab, p.grammar.c_str(), "root"));
                    } catch (const std::bad_alloc&) {
                        grammar_out.reset();
                        throw;
                    } catch (...) {
                        grammar_out.reset();
                    }
                    return grammar_out != nullptr;
                },
                [](std::string_view m) {
                    const std::string line = "sonder-llamacpp: " + std::string(m) + "\n";
                    RouteLog(LogLevel::kWarn, line.c_str());
                });
            if (outcome == sonder::backends::llamacpp::GrammarRetryOutcome::kFailed) {
                grammar_out.reset();
                return Status::Error(ErrorCode::kInvalidArgument,
                                     "grammar prefill failed and the grammar could not be rebuilt");
            }
        }
    }
    if (p.temperature <= 0.0F) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
        out = std::move(chain);
        return Status::Ok();
    }
    if (p.top_k > 0) llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(ClampTopK(p.top_k, n_vocab)));
    if (p.typical_p < 1.0F) llama_sampler_chain_add(chain.get(), llama_sampler_init_typical(p.typical_p, 1));
    if (p.top_p < 1.0F) llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(p.top_p, 1));
    if (p.min_p > 0.0F) llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(p.min_p, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(p.temperature));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(p.seed));
    out = std::move(chain);
    return Status::Ok();
        },
        ErrorCode::kLoadFailed);
    if (!status.ok()) {
        out.reset();
        grammar_out.reset();
    }
    return status;
}

// llama-server accepts every prompt token into the sampler (grammar excluded) before the first
// sample, so the penalties stage already knows the prompt. The chain built by BuildSampler starts
// empty, hence this step after it, once per request, in both the single-slot and batch paths.
Status SeedSamplerFromPrompt(llama_sampler* sampler, const SamplingParams& p,
                             std::span<const llama_token> prompt, int32_t n_ctx) {
    if (sampler == nullptr ||
        !PenaltiesActive(p.repeat_penalty, p.presence_penalty, p.frequency_penalty, p.repeat_last_n, n_ctx)) {
        return Status::Ok();
    }
    if (!SeedPenaltyHistory(prompt, p.repeat_last_n, n_ctx,
                            [&](llama_token t) { return TryAcceptSampler(sampler, t); })) {
        return Status::Error(ErrorCode::kDecodeFailed, "failed to seed sampler penalties with prompt tokens");
    }
    return Status::Ok();
}

}  // namespace

struct LlamaCppBackend::Impl {
    GgufCompatOverlay compat_overlay;
    // ggml devices handed to llama.cpp by the last Load() when n_gpu_layers != 0 (empty = CPU-only).
    std::vector<std::string> effective_device_names;
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    // Parsed chat templates (chat_format.h): swapped under chat_templates_mu, read by PlanChat
    // through a shared_ptr copy. The set reads `vocab` (a raw pointer into `model`), so
    // model_life_mu orders it against the model's lifetime: PlanChat and InitChatTemplates hold it
    // shared for their whole call, Release() holds it exclusively, so the model is never freed
    // while either runs. Lock order: model_life_mu before chat_templates_mu.
    mutable std::shared_mutex model_life_mu;
    mutable std::mutex chat_templates_mu;
    std::shared_ptr<const ChatTemplateSet> chat_templates;
    ChatTemplateInfo chat_template_info;
    LoadOptions options{};
    mutable std::mutex telemetry_mu;
    TelemetrySink telemetry;
    // Physical KV telemetry queue shared with the owner (null = disabled).
    std::shared_ptr<KvTelemetry> kv_tel;
    GraphTelemetryAggregator graph_telemetry;
    GraphEvalSink graph_eval_sink;

    int32_t DecodeMainContext(llama_batch& b, GraphEvalKind kind, Status* err_out = nullptr) {
        if (!graph_telemetry.Enabled()) {
            return RunDecode(ctx, b, err_out);
        }
        const bool sampled = graph_telemetry.BeginEval(kind, b.n_tokens);
        const int32_t rc = RunDecode(ctx, b, err_out);
        if (sampled) {
            if (rc == 0) {
                GraphEvalSummary summary;
                if (graph_telemetry.EndEval(summary) && graph_eval_sink) {
                    graph_eval_sink(summary);
                }
            } else {
                graph_telemetry.CancelEval();
            }
        }
        return rc;
    }
    // Consulted by llama.cpp's abort callback during long llama_decode calls.
    const CancelPredicate* active_cancel = nullptr;
    std::function<bool()> batch_abort_fn;
    std::atomic<bool> abort_requested{false};
    sonder::inference::ModelArchitecture architecture = sonder::inference::ModelArchitecture::attention_only;

    // Reusable decode batch allocated once at Load() time (zero per-step allocs).
    llama_batch batch{};
    int32_t batch_cap = 0;
    int32_t ctx_outputs_max = 0;
    int32_t ctx_outputs_max_per_seq = 0;
    bool batch_allocated = false;
    std::vector<llama_token_data> grammar_candidates;
    std::vector<CandidateLogitProb> telemetry_candidates_scratch;

    // Multi-slot KV prefix cache metadata (1..kMaxSlots).
    struct PartialCheckpoint {
        std::size_t n_tokens = 0;
        std::uint64_t last_used = 0;
        std::string cache_scope;
        std::vector<Token> tokens;
        std::vector<std::uint8_t> tgt_state;
        std::vector<float> pending_h;

        std::size_t ByteSize() const noexcept {
            return tgt_state.size() + tokens.size() * sizeof(Token) + pending_h.size() * sizeof(float);
        }
    };
    static constexpr std::size_t kMaxPartialCheckpointBytes = std::size_t{256} << 20;
    static constexpr std::size_t kMaxTotalCheckpointBytes = std::size_t{512} << 20;
    static constexpr std::size_t kMinL2SnapshotTokens = 256;
    static constexpr std::size_t kMinL2RestoreGainTokens = 128;

    std::vector<PrefixSlotMeta> slots;
    std::vector<std::uint8_t> slot_busy;
    std::vector<bool> slot_mtp_synced;
    // Optional live CPLM copy-pointer sidecar state (null when absent).
    std::unique_ptr<CplmHead> cplm_head;
    std::vector<float> cplm_lm_w_mean;
    float cplm_final_logit_softcap = 0.0F;
    std::vector<CplmSession> cplm_sessions;
    CplmWorkspace cplm_ws;
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    CplmScoreResult cplm_last_score{};
    bool cplm_tree_reserved = false;
    std::vector<tree_spec::PriorRow> tree_prior;
    std::vector<tree_spec::Anchor> tree_anchors;
    std::vector<double> tree_target;
    tree_spec::TreeDriver tree_driver{0};
#endif
    std::vector<float> cplm_lp_scratch;
    static constexpr std::size_t kNoCplmSlot = std::numeric_limits<std::size_t>::max();
    std::string last_cplm_error;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
    // Persistent per-slot GPU backend samplers kept attached across requests so
    // matching sampling configs reuse the live sampler via llama_sampler_reset()
    // instead of firing llama_set_sampler() -> sched_reserve() -> CUDA graph
    // invalidation on every request arrival and completion.
    std::vector<SlotBackendSamplerEntry> slot_backend_samplers;
#endif
    std::vector<sonder::inference::SwaRollbackGuard> slot_swa_guards;
    std::uint64_t swa_window = 0;
    std::uint64_t swa_retained_slack = 0;
    bool swa_compact_active = false;
    mutable std::mutex swa_rollback_diag_mu;
    SwaRollbackDiagnostics swa_rollback_diag{};
    SlotModelIdentity slot_model_identity{};
    bool has_slot_model_identity = false;
    // Target KV position corresponding to the currently captured `mtp_pending_h[slot_idx]`
    // (-1 when not captured or invalidated after drift/reset).
    std::vector<int64_t> slot_mtp_pending_h_pos;
    std::vector<std::vector<PartialCheckpoint>> slot_checkpoints;
    std::size_t total_checkpoint_bytes = 0;
    std::uint64_t checkpoint_clock = 0;
    PrefixCheckpointConfig checkpoint_config{};
    CheckpointMode checkpoint_mode = CheckpointMode::kOff;
    CheckpointHostTier checkpoint_host_tier;
    PrefixCheckpointStats checkpoint_stats{};
    KvRotationProbeResult kv_rotation_probe{};
    std::atomic<std::uint64_t> stat_ckpt_planned{0};
    std::atomic<std::uint64_t> stat_ckpt_captured{0};
    std::atomic<std::uint64_t> stat_ckpt_captured_bytes{0};
    std::atomic<std::uint64_t> stat_ckpt_slot_hits{0};
    std::atomic<std::uint64_t> stat_ckpt_host_hits{0};
    std::atomic<std::uint64_t> stat_ckpt_misses{0};
    std::atomic<std::uint64_t> stat_ckpt_restored_tokens{0};
    std::atomic<std::uint64_t> stat_ckpt_host_puts{0};
    std::atomic<std::uint64_t> stat_ckpt_host_evictions{0};
    std::atomic<std::uint64_t> stat_ckpt_host_rejected{0};
    std::atomic<std::uint64_t> stat_ckpt_host_bytes{0};
    std::atomic<std::uint64_t> stat_ckpt_host_entries{0};

    void SyncCheckpointStats() noexcept {
        checkpoint_host_tier.FillStats(checkpoint_stats);
        stat_ckpt_planned.store(checkpoint_stats.checkpoints_planned, std::memory_order_relaxed);
        stat_ckpt_captured.store(checkpoint_stats.checkpoints_captured, std::memory_order_relaxed);
        stat_ckpt_captured_bytes.store(checkpoint_stats.captured_bytes, std::memory_order_relaxed);
        stat_ckpt_slot_hits.store(checkpoint_stats.slot_hits, std::memory_order_relaxed);
        stat_ckpt_host_hits.store(checkpoint_stats.host_hits, std::memory_order_relaxed);
        stat_ckpt_misses.store(checkpoint_stats.misses, std::memory_order_relaxed);
        stat_ckpt_restored_tokens.store(checkpoint_stats.restored_tokens, std::memory_order_relaxed);
        stat_ckpt_host_puts.store(checkpoint_stats.host_puts, std::memory_order_relaxed);
        stat_ckpt_host_evictions.store(checkpoint_stats.host_evictions, std::memory_order_relaxed);
        stat_ckpt_host_rejected.store(checkpoint_stats.host_rejected, std::memory_order_relaxed);
        stat_ckpt_host_bytes.store(checkpoint_stats.host_bytes, std::memory_order_relaxed);
        stat_ckpt_host_entries.store(checkpoint_stats.host_entries, std::memory_order_relaxed);
    }

    void SpillCheckpointToHost(PartialCheckpoint& ckpt) noexcept {
        if (!checkpoint_host_tier.enabled() || ckpt.tokens.empty() || ckpt.tgt_state.empty()) return;
        (void)checkpoint_host_tier.Put(ckpt.tokens, std::move(ckpt.tgt_state), std::move(ckpt.pending_h),
                                       ckpt.cache_scope);
        SyncCheckpointStats();
    }

    // Invalidates both host-RAM prefix tiers together (`checkpoint_host_tier`
    // and `radix_cache`) and refreshes the atomic checkpoint telemetry gauges.
    // Must be called on every whole-cache invalidation (LoRA adapter change,
    // fatal device/decode fault) so stale recurrent checkpoints cannot survive
    // a weight change or corrupt device state.
    void ClearHostPrefixCaches() {
        checkpoint_host_tier.Clear();
        SyncCheckpointStats();
        {
            std::lock_guard<std::mutex> lk(radix_control_mu);
            kv_hint_l2_epoch.fetch_add(1u, std::memory_order_acq_rel);
            radix_cache.Clear();
        }
        const bool had_pending = suffix_reset_pending.exchange(false, std::memory_order_acq_rel);
        if (suffix_matcher != nullptr) {
            suffix_matcher->ResetAll();
            RecordSuffixCostSnapshot(suffix_matcher.get());
            suffix_reset_completed_epochs.fetch_add(1u, std::memory_order_acq_rel);
        } else if (had_pending) {
            suffix_reset_completed_epochs.fetch_add(1u, std::memory_order_acq_rel);
        }
    }
    std::vector<std::uint8_t> spec_ckpt_buf;
    std::size_t spec_ckpt_size = 0;
    std::uint64_t slot_clock = 0;

    // Strict lock hierarchy (never nest kv_hint_receiver.mu_ and radix_control_mu in either direction):
    //   kv_hint_l2_drain_mu -> (kv_hint_receiver.mu_ OR radix_control_mu).
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    std::mutex kv_hint_l2_drain_mu;
    std::atomic<bool> has_mid_drain_l2_revoke_hook_for_test{false};
    void (*mid_drain_l2_revoke_hook_fn_for_test)(void*) noexcept = nullptr;
    void* mid_drain_l2_revoke_hook_ctx_for_test = nullptr;

    // Caller must hold kv_hint_l2_drain_mu (and neither kv_hint_receiver.mu_ nor radix_control_mu).
    void DrainPendingL2HintRevokesLocked() noexcept {
        kv_hint::LinkedHintTarget rev;
        while (kv_hint_receiver.PopPendingL2Revoke(rev)) {
            if (has_mid_drain_l2_revoke_hook_for_test.load(std::memory_order_relaxed) &&
                mid_drain_l2_revoke_hook_fn_for_test != nullptr) {
                mid_drain_l2_revoke_hook_fn_for_test(mid_drain_l2_revoke_hook_ctx_for_test);
            }
            std::lock_guard<std::mutex> lk(radix_control_mu);
            kv_hint_l2_epoch.fetch_add(1u, std::memory_order_acq_rel);
            (void)radix_cache.RevokeHintSoftLease(rev.tokens, rev.session_key, rev.cache_scope);
        }
    }

    void DrainPendingL2HintRevokes() noexcept {
        std::lock_guard<std::mutex> drain_lk(kv_hint_l2_drain_mu);
        DrainPendingL2HintRevokesLocked();
    }

    [[nodiscard]] bool DrainAndRegisterResidentFromL2(
        std::span<const Token> tokens,
        std::string_view session_key,
        std::string_view cache_scope,
        std::size_t bytes,
        bool require_scope_match) noexcept {
        std::lock_guard<std::mutex> drain_lk(kv_hint_l2_drain_mu);
        DrainPendingL2HintRevokesLocked();
        return kv_hint_receiver.RegisterResidentFromL2(
            tokens, session_key, cache_scope, bytes, require_scope_match);
    }
#endif

    // Bounded L2 host-RAM Radix prefix cache (`cache_ram_mib`).
    RadixPrefixCache radix_cache;
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    kv_hint::KvPrefixHintReceiver kv_hint_receiver{16u * 1024u * 1024u};
    mutable std::mutex hybrid_moe_mu;
    std::vector<HybridExpert> hybrid_bank;
    int hybrid_experts = 0;
    int hybrid_width = 0;
    int hybrid_ffn = 0;
    int hybrid_had32 = 0;
    bool hybrid_bound = false;
#endif
    // Optional owned immutable Q8_0 lm_head summary snapshot (Seam 3 live decode fast-path).
    // Raw GGUF `output` tensor pointers are not exposed by the public llama.cpp C API;
    // hosts explicitly bind validated weights/activations via `BindOwnedQ8LmHead`.
    struct OwnedQ8LmHeadSnapshot {
        std::vector<std::uint8_t> q8_weights;
        std::size_t weight_blocks = 0;
        std::vector<std::uint8_t> hidden_acts;
        std::size_t act_blocks = 0;
        int vocab = 0;
        int blocks = 0;
        int threads = 2;
        mutable std::mutex team_mu;
        mutable std::unique_ptr<RoutedMoeTeam> team;
    };
    mutable std::mutex owned_q8_lm_head_mu;
    std::shared_ptr<const OwnedQ8LmHeadSnapshot> owned_q8_lm_head;

    bool TryFusedQ8LmHeadSummaryImpl(
        const void* q8_weights,
        std::size_t weight_blocks,
        const void* hidden_acts,
        std::size_t act_blocks,
        int n_vocab_in,
        int blocks,
        int batch_size,
        float temperature,
        bool compute_lse,
        int threads,
        std::int32_t* out_greedy_ids,
        double* out_logsumexp) const {
        stat_fused_q8_lm_head_calls.fetch_add(1u, std::memory_order_relaxed);
#if defined(SONDER_WAVE15K)
        if (!q8_weights || !hidden_acts || !out_greedy_ids || batch_size < 1 || batch_size > 4 ||
            n_vocab_in <= 0 || blocks <= 0 || !std::isfinite(temperature) || temperature < 0.0F ||
            (threads != 1 && threads != 2 && threads != 4 && threads != 8)) {
            stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        sonder::inference::sampling::SamplerConfig cfg{};
        cfg.top_k = 0;
        cfg.top_p = 1.0F;
        cfg.min_p = 0.0F;
        cfg.greedy = (temperature == 0.0F);
        cfg.temperature = temperature;
        W15KRow rows[4]{};
        W15KResult results[4]{};
        RoutedMoeTeam team(threads);
        const bool ok = TryWave15kOrWave15iHead(
            std::span<const Q8>(static_cast<const Q8*>(q8_weights), weight_blocks),
            std::span<const Act>(static_cast<const Act*>(hidden_acts), act_blocks),
            n_vocab_in, blocks, batch_size,
            std::span<const W15KRow>(rows, static_cast<std::size_t>(batch_size)),
            cfg, compute_lse, team,
            std::span<W15KResult>(results, static_cast<std::size_t>(batch_size)));
        if (!ok) {
            stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (int b = 0; b < batch_size; ++b) {
            out_greedy_ids[b] = cfg.greedy ? results[b].greedy.id : results[b].sample.id;
            if (out_logsumexp != nullptr && compute_lse) {
                out_logsumexp[b] = results[b].logsumexp;
            }
        }
        stat_fused_q8_lm_head_hits.fetch_add(1u, std::memory_order_relaxed);
        return true;
#else
        (void)q8_weights; (void)weight_blocks; (void)hidden_acts; (void)act_blocks;
        (void)n_vocab_in; (void)blocks; (void)batch_size; (void)temperature; (void)compute_lse;
        (void)threads; (void)out_greedy_ids; (void)out_logsumexp;
        stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return false;
#endif
    }

    bool RunOwnedLogitsSummary(
        bool is_q8_0_head,
        bool wants_full_logits,
        bool wants_logprobs,
        bool has_unsupported_filter,
        const void* q8_weights,
        std::size_t weight_blocks,
        const void* hidden_acts,
        std::size_t act_blocks,
        int n_vocab_in,
        int blocks,
        int batch_size,
        float temperature,
        bool compute_lse,
        int threads,
        std::int32_t* out_greedy_ids,
        double* out_logsumexp,
        const std::function<bool()>& standard_fallback,
        bool* out_used_fused) const {
        if (out_used_fused != nullptr) *out_used_fused = false;
        const bool eligible = is_q8_0_head && !wants_full_logits && !wants_logprobs &&
                              !has_unsupported_filter && batch_size >= 1 && batch_size <= 4 &&
                              n_vocab_in > 0 && blocks > 0 && std::isfinite(temperature) &&
                              temperature >= 0.0F;
        if (eligible &&
            TryFusedQ8LmHeadSummaryImpl(
                q8_weights, weight_blocks, hidden_acts, act_blocks,
                n_vocab_in, blocks, batch_size, temperature, compute_lse,
                threads, out_greedy_ids, out_logsumexp)) {
            if (out_used_fused != nullptr) *out_used_fused = true;
            return true;
        }
        if (!eligible) {
            stat_fused_q8_lm_head_calls.fetch_add(1u, std::memory_order_relaxed);
            stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        }
        return standard_fallback ? standard_fallback() : false;
    }

    // Cold shared-prefix prefill coalescer (attention-only multi-slot admission)
    // and lock-free atomic telemetry mirrors for cross-thread inspection.
    PrefixCoalescer prefix_coalescer;
    std::atomic<std::uint64_t> stat_coalesced_groups{0};
    std::atomic<std::uint64_t> stat_coalesced_followers{0};
    std::atomic<std::uint64_t> stat_coalesced_tokens_saved{0};
    std::atomic<std::uint64_t> stat_coalesce_fallbacks_timeout{0};
    std::atomic<std::uint64_t> stat_coalesce_fallbacks_producer_failed{0};
    std::atomic<std::size_t> stat_coalescer_active_groups{0};
    std::atomic<std::size_t> stat_coalescer_active_slots{0};
    std::atomic<std::size_t> stat_coalescer_producer_slots{0};
    std::atomic<std::size_t> stat_coalescer_held_follower_slots{0};

    void SyncCoalescerStats() noexcept {
        const PrefixCoalescerStats st = prefix_coalescer.stats();
        stat_coalesced_groups.store(st.coalesced_groups, std::memory_order_relaxed);
        stat_coalesced_followers.store(st.coalesced_followers, std::memory_order_relaxed);
        stat_coalesced_tokens_saved.store(st.coalesced_tokens_saved, std::memory_order_relaxed);
        stat_coalesce_fallbacks_timeout.store(st.coalesce_fallbacks_timeout, std::memory_order_relaxed);
        stat_coalesce_fallbacks_producer_failed.store(st.coalesce_fallbacks_producer_failed,
                                                      std::memory_order_relaxed);
        stat_coalescer_active_groups.store(prefix_coalescer.ActiveGroupCount(), std::memory_order_relaxed);
        stat_coalescer_active_slots.store(prefix_coalescer.ActiveSlotCount(), std::memory_order_relaxed);
        stat_coalescer_producer_slots.store(prefix_coalescer.ProducerSlotCount(), std::memory_order_relaxed);
        stat_coalescer_held_follower_slots.store(prefix_coalescer.HeldFollowerCount(), std::memory_order_relaxed);
    }

    SharedPrefixDecodePlanner shared_prefix_decode_planner;
    SlotSharedKvLineageTable shared_kv_lineage;
    std::unique_ptr<GqaDecodeThreadPool> shared_prefix_gqa_pool;
    std::size_t last_single_touched_slot = 0;
    bool last_single_wiped_all_slots = false;
    std::atomic<std::uint64_t> stat_fused_decode_steps{0};
    std::atomic<std::uint64_t> stat_fused_decode_groups{0};
    std::atomic<std::uint64_t> stat_active_coalesced_agents{0};
    std::atomic<std::uint64_t> stat_peak_coalesced_agents{0};
    std::atomic<std::uint64_t> stat_cumulative_coalesced_agent_steps{0};
    std::atomic<std::uint64_t> stat_decode_kv_token_reads_saved{0};
    std::atomic<std::uint64_t> stat_executed_kv_token_reads_saved{0};
    std::atomic<std::uint64_t> stat_planned_saved_kv_bytes{0};
    std::atomic<std::uint64_t> stat_executed_saved_kv_bytes{0};

    // Wave-16 lane07 Rank 2: CPU Q4 MoE SwiGLU fusion eligibility/execution diagnostics.
    mutable std::mutex fused_q4_moe_mu;
    FusedQ4CpuMoeDiagnostics fused_q4_moe_diag{};
    std::atomic<std::uint64_t> stat_fused_q4_moe_executed{0};
    mutable std::mutex adaptive_cpu_moe_mu;
    AdaptiveCpuMoeDiagnostics adaptive_cpu_moe_diag{};
    std::weak_ptr<LiveCpuMoe> adaptive_cpu_moe_weak;
    mutable std::mutex pq2_routed_moe_mu;
    Pq2RoutedCpuMoeDiagnostics pq2_routed_moe_diag{};
    cpu_moe::Pq2Layer pq2_routed_layer{};
    std::shared_ptr<const std::vector<std::uint8_t>> pq2_routed_bank_storage;
    int pq2_routed_bound_layer_id = -1;
    std::atomic<std::uint64_t> stat_pq2_routed_moe_executed{0};

    [[nodiscard]] bool ExecutePq2RoutedMoeImpl(int n_batch, int n_slots,
                                               const int (&ids)[4][3],
                                               const float (&weights)[4][3],
                                               const void* x_jq8, std::size_t nx,
                                               void* hidden_jq8, std::size_t nh,
                                               float* y, std::size_t ny,
                                               int expected_layer_id,
                                               int expected_experts,
                                               int expected_ffn) noexcept {
        cpu_moe::Pq2Layer layer_snap{};
        std::shared_ptr<const std::vector<std::uint8_t>> pin;
        bool effective = false;
        {
            std::lock_guard<std::mutex> lk(pq2_routed_moe_mu);
            effective = pq2_routed_moe_diag.effective && pq2_routed_bank_storage != nullptr;
            if (effective) {
                if ((expected_layer_id >= 0 && expected_layer_id != pq2_routed_bound_layer_id) ||
                    (expected_experts > 0 && expected_experts != pq2_routed_layer.experts) ||
                    (expected_ffn > 0 && expected_ffn != pq2_routed_layer.ffn)) {
                    return false;
                }
                pin = pq2_routed_bank_storage;
                layer_snap = pq2_routed_layer;
                layer_snap.bank = pin->data();
            }
        }
        if (!effective || !pin) {
            return false;
        }
        const bool ok = cpu_moe::EvaluatePq2Routed(
            layer_snap, n_batch, n_slots, ids, weights,
            static_cast<const RoutedMoeQ8*>(x_jq8), nx,
            static_cast<RoutedMoeQ8*>(hidden_jq8), nh,
            y, ny);
        if (ok) {
            stat_pq2_routed_moe_executed.fetch_add(1u, std::memory_order_relaxed);
        }
        return ok;
    }

    [[nodiscard]] bool TryDispatchPq2RoutedMoeImpl(int n_batch, int n_slots,
                                                   const int (&ids)[4][3],
                                                   const float (&weights)[4][3],
                                                   const void* x_jq8, std::size_t nx,
                                                   void* hidden_jq8, std::size_t nh,
                                                   float* y, std::size_t ny,
                                                   int expected_layer_id,
                                                   int expected_experts,
                                                   int expected_ffn) noexcept {
        if (!options.enable_pq2_routed_cpu_moe) {
            return false;
        }
        return ExecutePq2RoutedMoeImpl(n_batch, n_slots, ids, weights,
                                       x_jq8, nx, hidden_jq8, nh, y, ny,
                                       expected_layer_id, expected_experts, expected_ffn);
    }

    mutable std::mutex radix_control_mu;
    std::atomic<std::uint64_t> kv_hint_l2_epoch{0};
    std::uint64_t radix_policy_revision = 0;
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_calls{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_hits{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_fallbacks{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_topk_gumbel_calls{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_topk_gumbel_hits{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_topk_gumbel_fallbacks{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_wave15i_calls{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_wave15i_hits{0};
    mutable std::atomic<std::uint64_t> stat_fused_q8_lm_head_wave15i_fallbacks{0};
    mutable std::atomic<std::uint64_t> stat_tree_draft_verify_calls{0};
    mutable std::atomic<std::uint64_t> stat_tree_draft_verify_invalid_fallbacks{0};
    mutable std::atomic<std::uint64_t> stat_tree_draft_verify_accepted_draws{0};
    mutable std::atomic<std::uint64_t> stat_tree_draft_verify_resampled_draws{0};
    mutable std::atomic<std::uint64_t> stat_tree_draft_verify_total_attempts{0};
    mutable std::atomic<std::uint64_t> stat_hybrid_moe_executed{0};
    mutable std::atomic<std::uint64_t> stat_hybrid_moe_hot_experts{0};
    mutable std::atomic<std::uint64_t> stat_hybrid_moe_cold_experts{0};
    std::shared_ptr<LiveCpuMoe> live_cpu_moe;
    mutable std::mutex moe_route_observer_mu;
    MoeRoutingObserver moe_route_observer;

    // Wave-16 lane07 Rank 6: AdaptiveBudgetDecision physical batch planner diagnostics.
    mutable std::mutex batch_planner_diag_mu;
    BatchPlannerDiagnostics batch_planner_diag{};

    void RecordStepCostEstimatorSnapshotLocked() noexcept {
        batch_planner_diag.estimator_total_samples = step_cost_estimator.total_samples();
        batch_planner_diag.estimator_decode_samples = step_cost_estimator.decode_samples();
        batch_planner_diag.estimator_mixed_samples = step_cost_estimator.mixed_samples();
        batch_planner_diag.estimator_last_observed_ms = step_cost_estimator.last_observed_ms();
        const double base_ms = step_cost_estimator.base_ms();
        const double ms_per_decode = step_cost_estimator.ms_per_decode_token();
        const double ms_per_kv_k = step_cost_estimator.ms_per_kv_ktoken();
        batch_planner_diag.estimator_base_ms =
            (std::isfinite(base_ms) && base_ms >= 0.0) ? base_ms : 0.0;
        batch_planner_diag.estimator_ms_per_decode_token =
            (std::isfinite(ms_per_decode) && ms_per_decode >= 0.0) ? ms_per_decode : 0.0;
        batch_planner_diag.estimator_ms_per_kv_ktoken =
            (std::isfinite(ms_per_kv_k) && ms_per_kv_k >= 0.0) ? ms_per_kv_k : 0.0;
    }

    // Wave-15K Rank #10: single-flight permit for opt-in CPU-only offline STT jobs.
    CpuSttSingleFlightPermit cpu_stt_permit;

    // Wave-15K Rank #13: bounded read-only SuffixMatcher cost diagnostics.
    mutable std::mutex suffix_cost_diag_mu;
    SuffixCostDiagnostics suffix_cost_diag{};

    void RecordSuffixCostSnapshot(const SuffixMatcher* m) noexcept {
        if (m == nullptr) return;
        const SuffixCostStats st = m->cost_stats();
        SuffixCostDiagnostics snap{};
        snap.active = true;
        snap.baseline_ms_per_tok = (std::isfinite(st.baseline_ms_per_committed_token) &&
                                    st.baseline_ms_per_committed_token >= 0.0)
                                       ? st.baseline_ms_per_committed_token
                                       : 0.0;
        snap.suffix_ms_per_tok = (std::isfinite(st.suffix_ms_per_committed_token) &&
                                  st.suffix_ms_per_committed_token >= 0.0)
                                     ? st.suffix_ms_per_committed_token
                                     : 0.0;
        snap.baseline_samples = st.baseline_cost_samples;
        snap.suffix_samples = st.suffix_cost_samples;
        snap.regression_count = st.cost_regressions;
        snap.cost_paused = st.cost_paused;
        snap.latest_matcher_session_ring_compactions = m->session_ring_compactions();
        std::lock_guard<std::mutex> lk(suffix_cost_diag_mu);
        suffix_cost_diag = snap;
    }

    // Wave-15Z: bounded read-only ConcurrentSpecCostGate regression diagnostics.
    mutable std::mutex concurrent_cost_diag_mu;
    ConcurrentSpecCostDiagnostics concurrent_cost_diag{};

    void RecordConcurrentSpecCostSnapshot(const ConcurrentSpecCostSnapshot& st) noexcept {
        ConcurrentSpecCostDiagnostics snap{};
        snap.plain_ms_per_tok_ema =
            (std::isfinite(st.plain_ms_per_tok_ema) && st.plain_ms_per_tok_ema > 0.0)
                ? st.plain_ms_per_tok_ema
                : 0.0;
        snap.spec_ms_per_tok_ema =
            (std::isfinite(st.spec_ms_per_tok_ema) && st.spec_ms_per_tok_ema > 0.0)
                ? st.spec_ms_per_tok_ema
                : 0.0;
        snap.plain_samples = st.plain_samples;
        snap.spec_samples = st.spec_samples;
        snap.cooldown_remaining = st.cooldown_remaining;
        snap.regression_trips = st.regression_trips;
        snap.regressed = st.regressed;
        std::lock_guard<std::mutex> lk(concurrent_cost_diag_mu);
        concurrent_cost_diag = snap;
    }

    // Wave-16 lane07 Rank 11: committed CPLM touched_vocab aggregate counters (zero token IDs).
    std::atomic<std::uint64_t> stat_cplm_scored_tokens{0};
    std::atomic<std::uint64_t> stat_cplm_touched_vocab_total{0};
    std::atomic<std::uint64_t> stat_cplm_touched_vocab_max{0};
    std::atomic<std::uint64_t> stat_cplm_touched_vocab_last{0};
    std::atomic<std::uint64_t> stat_cplm_q8_projection_bytes{0};
    std::atomic<std::uint64_t> stat_cplm_pointer_key_bytes_max{0};
    std::atomic<std::uint64_t> stat_cplm_resident_payload_bytes{0};

    // Wave-15O Group A: opt-in background CCD1-pinned W2 Had32 scale-repack counters.
    std::atomic<std::uint64_t> stat_w2_repack_calls{0};
    std::atomic<std::uint64_t> stat_w2_repack_pq2_groups{0};
    std::atomic<std::uint64_t> stat_w2_repack_q4_groups{0};
    std::atomic<bool> stat_w2_repack_ccd1_pinned{false};
    std::atomic<std::uint64_t> stat_w2_repack_last_elapsed_us{0};

    // Wave-15O Group B: opt-in live wave15n_lazy_tree2 policy & dispatch counters.
    std::atomic<bool> enable_wave15n_lazy_tree2{false};
    std::atomic<bool> has_tree2_lazy_pregate{false};
    std::atomic<std::uint64_t> stat_tree2_lazy_calls{0};
    std::atomic<std::uint64_t> stat_tree2_lazy_ordinary_b1{0};
    std::atomic<std::uint64_t> stat_tree2_lazy_root_b2{0};
    std::atomic<std::uint64_t> stat_tree2_lazy_preview_evals{0};
    std::atomic<std::uint64_t> stat_tree2_lazy_greedy_fixed_b3_plus{0};
    std::atomic<std::uint64_t> stat_tree2_lazy_fallback_uncalibrated{0};
    mutable std::mutex tree2_lazy_meta_mu;
    std::string tree2_lazy_schema;
    std::string tree2_lazy_sha256;

    void RecordCommittedCplmTouchedVocab(std::uint64_t touched) noexcept {
        stat_cplm_scored_tokens.fetch_add(1u, std::memory_order_relaxed);
        stat_cplm_touched_vocab_total.fetch_add(touched, std::memory_order_relaxed);
        stat_cplm_touched_vocab_last.store(touched, std::memory_order_relaxed);
        std::uint64_t prev = stat_cplm_touched_vocab_max.load(std::memory_order_relaxed);
        while (touched > prev &&
               !stat_cplm_touched_vocab_max.compare_exchange_weak(
                   prev, touched, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
    }

    void RecordCplmPointerKeyBytes(std::uint64_t bytes) noexcept {
        std::uint64_t prev = stat_cplm_pointer_key_bytes_max.load(std::memory_order_relaxed);
        while (bytes > prev &&
               !stat_cplm_pointer_key_bytes_max.compare_exchange_weak(
                   prev, bytes, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
    }

    void SyncSharedPrefixDecodeStats() noexcept {
        const SharedPrefixDecodeStats st = shared_prefix_decode_planner.stats();
        stat_fused_decode_steps.store(st.fused_decode_steps, std::memory_order_relaxed);
        stat_fused_decode_groups.store(st.fused_decode_groups, std::memory_order_relaxed);
        stat_active_coalesced_agents.store(st.active_coalesced_agents, std::memory_order_relaxed);
        stat_peak_coalesced_agents.store(st.peak_coalesced_agents, std::memory_order_relaxed);
        stat_cumulative_coalesced_agent_steps.store(st.cumulative_coalesced_agent_steps, std::memory_order_relaxed);
        stat_decode_kv_token_reads_saved.store(st.kv_token_reads_saved, std::memory_order_relaxed);
        stat_executed_kv_token_reads_saved.store(st.executed_kv_token_reads_saved, std::memory_order_relaxed);
        stat_planned_saved_kv_bytes.store(st.planned_saved_kv_bytes, std::memory_order_relaxed);
        stat_executed_saved_kv_bytes.store(st.executed_saved_kv_bytes, std::memory_order_relaxed);
    }

    // Isolated lazy embedding context so Embed() never disturbs live KV prefix
    // caches or MTP/backend-sampler graph reservations on `ctx`.
    llama_context* embed_ctx = nullptr;
    llama_batch embed_batch{};
    int32_t embed_batch_cap = 0;
    uint32_t embed_seq_max = 0;
    enum llama_pooling_type embed_pooling_requested = LLAMA_POOLING_TYPE_UNSPECIFIED;
    bool embed_batch_allocated = false;

    // Isolated lazy RANK-pooling context for cross-encoder reranking/scoring.
    llama_context* rank_ctx = nullptr;
    llama_batch rank_batch{};
    int32_t rank_batch_cap = 0;
    uint32_t rank_seq_max = 0;
    bool rank_batch_allocated = false;

    // Decode-aware auxiliary execution gate and resolved device domain (NAT-12).
    std::shared_ptr<DecodeAwareAuxGate> aux_gate;
    std::string aux_domain = "cpu";
    DecodeAwareAuxGate::DomainHandle aux_domain_handle{};

    // Optional libmtmd multimodal projector context (`mmproj_path`).
#if defined(SONDER_LLAMACPP_HAS_MTMD)
    mtmd_context* mtmd_ctx = nullptr;
#endif

    // Per-model LoRA adapter runtime and lifecycle manager (cleaned up before ctx/model free).
    std::unique_ptr<LoraRuntimeOps> lora_ops;
    std::unique_ptr<LoraAdapterManager> lora_manager;

    static const LlamaCppBackendLoraHooks* LoraHooks() noexcept {
        static const LlamaCppBackendLoraHooks kHooks{
            [](void* p) noexcept -> void* { return static_cast<Impl*>(p)->model; },
            [](void* p) noexcept -> void* { return static_cast<Impl*>(p)->ctx; },
            [](void* p) -> std::string { return static_cast<Impl*>(p)->options.model_path; },
            [](void* p) noexcept {
                auto* self = static_cast<Impl*>(p);
                if (self->ctx != nullptr) {
                    (void)RunGuarded(ErrorCode::kDecodeFailed, "llama_memory_clear", [&]() -> Status {
                        if (llama_memory_t mem = llama_get_memory(self->ctx); mem != nullptr) {
                            llama_memory_clear(mem, true);
                        }
                        return Status::Ok();
                    });
                }
                self->ResetAllSlots();
                self->ClearHostPrefixCaches();
            },
            [](void* p) noexcept -> std::unique_ptr<LoraRuntimeOps>& { return static_cast<Impl*>(p)->lora_ops; },
            [](void* p) noexcept -> std::unique_ptr<LoraAdapterManager>& {
                return static_cast<Impl*>(p)->lora_manager;
            },
        };
        return &kHooks;
    }

    // Resolved in-process speculative decoding state.
    SpeculativeType requested_spec = SpeculativeType::kNone;
    SpeculativeType active_spec = SpeculativeType::kNone;
    std::int32_t active_draft_max = 0;
    SpeculativeVerificationMode requested_spec_verification_mode = SpeculativeVerificationMode::TargetMatch;
    SpeculativeVerificationMode effective_spec_verification_mode = SpeculativeVerificationMode::TargetMatch;
    sonder::inference::SpeculativeVerifier spec_verifier{};
    std::string load_spec_fallback_reason;
    std::string load_draft_identity;
    bool mtp_model_supported = false;
    NgramMatcher ngram_matcher{true};
    std::unique_ptr<NgramModTable> ngram_mod;
    std::atomic<bool> ngram_mod_cap_present{false};
    std::atomic<std::size_t> ngram_mod_last_draft_cap{0};
    std::unique_ptr<SuffixMatcher> suffix_matcher;
    std::atomic<bool> suffix_reset_pending{false};
    std::atomic<std::uint64_t> suffix_reset_completed_epochs{0};

    bool DrainPendingSuffixReset() noexcept {
        if (suffix_reset_pending.exchange(false, std::memory_order_acq_rel)) {
            if (suffix_matcher != nullptr) {
                suffix_matcher->ResetAll();
                RecordSuffixCostSnapshot(suffix_matcher.get());
            }
            suffix_reset_completed_epochs.fetch_add(1u, std::memory_order_release);
            return true;
        }
        return false;
    }

    template <typename Fn>
    bool RunExclusiveSuffixReadForTest(Fn&& fn, bool drain_pending = true) noexcept {
        try {
            std::shared_lock<std::shared_mutex> life(model_life_mu);
            if (model == nullptr || ctx == nullptr) {
                return false;
            }
            bool executed = false;
            auto do_read = [&]() -> Status {
                if (drain_pending) {
                    (void)DrainPendingSuffixReset();
                }
                fn();
                executed = true;
                return Status::Ok();
            };
            GenerateRequest dummy_req{};
            PendingRequest task;
            task.req = &dummy_req;
            task.exclusive = false;
            task.admin_fn = do_read;
            task.queued_bytes = 0;
            task.enqueue_time_us = NowUs();
            if (batch_worker_running.load(std::memory_order_acquire)) {
                task.exclusive = true;
                for (;;) {
                    bool queued = false;
                    {
                        std::lock_guard<std::mutex> qlock(queue_mu);
                        if (worker_stop.load(std::memory_order_acquire)) {
                            return false;
                        }
                        const std::size_t max_reqs =
                            effective_max_pending_requests.load(std::memory_order_relaxed);
                        const std::size_t queue_cap = std::max<std::size_t>(1u, max_reqs);
                        if (pending_queue.size() < queue_cap) {
                            pending_queue.push_back(&task);
                            pending_count.fetch_add(1, std::memory_order_release);
                            pending_exclusive_count.fetch_add(1, std::memory_order_release);
                            queued = true;
                        }
                    }
                    if (queued) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                worker_cv.notify_one();
                std::unique_lock<std::mutex> dlock(task.done_mu);
                task.done_cv.wait(dlock, [&] { return task.done; });
                return executed;
            }
            bool run_immediately = false;
            for (;;) {
                bool queued = false;
                {
                    std::lock_guard<std::mutex> lock(queue_mu);
                    if (worker_stop.load(std::memory_order_acquire)) {
                        return false;
                    }
                    if (!single_slot_active && pending_queue.empty()) {
                        single_slot_active = true;
                        run_immediately = true;
                        break;
                    }
                    const std::size_t max_reqs =
                        effective_max_pending_requests.load(std::memory_order_relaxed);
                    const std::size_t queue_cap = std::max<std::size_t>(1u, max_reqs);
                    if (pending_queue.size() < queue_cap) {
                        pending_queue.push_back(&task);
                        pending_count.fetch_add(1, std::memory_order_release);
                        queued = true;
                    }
                }
                if (queued) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!run_immediately) {
                std::unique_lock<std::mutex> dlock(task.done_mu);
                task.done_cv.wait(dlock, [&] { return task.done || task.granted_single_slot; });
                if (task.done) return executed;
            }
            struct SingleSlotReleaseGuard {
                Impl* impl;
                ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
            } slot_guard{this};
            (void)do_read();
            return executed;
        } catch (...) {
            return false;
        }
    }
    std::vector<Token> draft_scratch;
    std::vector<Token> accepted_scratch;
    std::vector<TokenLogprobInfo> accepted_logprobs_scratch;
    std::vector<Token> ngram_history;

    // Single-owner continuous batching / pending-queue state.
    struct PendingRequest {
        const GenerateRequest* req = nullptr;
        const TokenCallback* on_token = nullptr;
        const CancelPredicate* should_cancel = nullptr;
        std::function<Status()> admin_fn;
        bool exclusive = false;
        std::size_t queued_bytes = 0;
        std::int64_t enqueue_time_us = 0;

        std::mutex done_mu;
        std::condition_variable done_cv;
        bool done = false;
        bool granted_single_slot = false;
        GenerateResult result{};
    };

    Clock::time_point clock_origin = Clock::now();
    StepCostEstimator step_cost_estimator{};
    BatchPlannerConfig batch_planner_config{};

    [[nodiscard]] std::int64_t NowUs() const noexcept {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - clock_origin).count();
        return us >= 0 ? (static_cast<std::int64_t>(us) + 1) : std::int64_t{1};
    }

    std::atomic<LlamaCppBackend*> owner{nullptr};
    std::mutex queue_mu;
    std::condition_variable worker_cv;
    std::condition_variable single_slot_idle_cv;
    std::deque<PendingRequest*> pending_queue;
    std::size_t queued_prompt_bytes_locked = 0;
    bool single_slot_active = false;
    std::atomic<std::size_t> pending_count{0};
    std::atomic<std::size_t> pending_exclusive_count{0};
    std::atomic<std::size_t> pending_prompt_bytes{0};
    std::atomic<std::size_t> effective_max_pending_requests{4};
    std::atomic<std::size_t> effective_max_pending_prompt_bytes{kDefaultMaxPendingPromptBytes};
    std::atomic<std::uint64_t> stat_queue_rejected{0};
    std::atomic<std::uint64_t> stat_queue_cancelled{0};
    std::atomic<bool> worker_stop{false};
    std::atomic<bool> batch_worker_running{false};
    std::thread batch_worker;

    PendingRequest* PopPendingAtLocked(std::size_t idx) noexcept {
        PendingRequest* picked = pending_queue[idx];
        pending_queue.erase(pending_queue.begin() + static_cast<std::ptrdiff_t>(idx));
        queued_prompt_bytes_locked =
            (queued_prompt_bytes_locked >= picked->queued_bytes) ? (queued_prompt_bytes_locked - picked->queued_bytes)
                                                                 : 0u;
        pending_prompt_bytes.store(queued_prompt_bytes_locked, std::memory_order_release);
        pending_count.fetch_sub(1, std::memory_order_release);
        if (picked->exclusive) {
            pending_exclusive_count.fetch_sub(1, std::memory_order_release);
        }
        return picked;
    }

    void PruneCancelledPending() noexcept {
        std::vector<PendingRequest*> cancelled;
        {
            std::lock_guard<std::mutex> qlock(queue_mu);
            for (std::size_t i = 0; i < pending_queue.size();) {
                PendingRequest* p = pending_queue[i];
                bool is_cancelled = false;
                try {
                    is_cancelled =
                        (p != nullptr && p->should_cancel != nullptr && *p->should_cancel && (*p->should_cancel)());
                } catch (...) {
                    is_cancelled = true;
                }
                if (is_cancelled) {
                    cancelled.push_back(PopPendingAtLocked(i));
                    stat_queue_cancelled.fetch_add(1, std::memory_order_relaxed);
                } else {
                    ++i;
                }
            }
        }
        for (PendingRequest* task : cancelled) {
            GenerateResult res;
            res.status = Status::Ok();
            res.stop_reason = StopReason::kCancelled;
            std::lock_guard<std::mutex> dlock(task->done_mu);
            task->result = std::move(res);
            task->done = true;
            task->done_cv.notify_one();
        }
    }

    void HandOffOrReleaseSingleSlot() noexcept {
        PruneCancelledPending();
        PendingRequest* next = nullptr;
        {
            std::lock_guard<std::mutex> qlock(queue_mu);
            if (!worker_stop.load(std::memory_order_acquire) && !pending_queue.empty()) {
                std::vector<PendingQueueSlotView> views;
                views.reserve(pending_queue.size());
                for (const PendingRequest* p : pending_queue) {
                    PendingQueueSlotView pv;
                    pv.priority = p->req->priority;
                    pv.enqueue_time_us = p->enqueue_time_us;
                    pv.target_ttft_ms = p->req->target_ttft_ms;
                    pv.exclusive = false;
                    views.push_back(pv);
                }
                const auto pick = SelectNextPendingRequest(views, /*any_active=*/false, NowUs(), batch_planner_config);
                next = PopPendingAtLocked(pick.value_or(0u));
            } else {
                single_slot_active = false;
                single_slot_idle_cv.notify_all();
            }
        }
        if (next != nullptr) {
            std::lock_guard<std::mutex> dlock(next->done_mu);
            next->granted_single_slot = true;
            next->done_cv.notify_one();
        }
    }

    void StopSingleSlotQueue() noexcept {
        std::deque<PendingRequest*> leftover;
        {
            std::unique_lock<std::mutex> qlock(queue_mu);
            worker_stop.store(true, std::memory_order_release);
            leftover.swap(pending_queue);
            queued_prompt_bytes_locked = 0;
            pending_prompt_bytes.store(0, std::memory_order_release);
            pending_count.store(0, std::memory_order_release);
            pending_exclusive_count.store(0, std::memory_order_release);
            single_slot_idle_cv.wait(qlock, [&] { return !single_slot_active; });
            worker_stop.store(false, std::memory_order_relaxed);
        }
        for (PendingRequest* task : leftover) {
            GenerateResult res;
            res.status = Status::Error(ErrorCode::kNotLoaded, "backend unloaded before request started");
            res.stop_reason = StopReason::kError;
            std::lock_guard<std::mutex> dlock(task->done_mu);
            task->result = std::move(res);
            task->done = true;
            task->done_cv.notify_one();
        }
    }

#if defined(SONDER_LLAMACPP_HAS_MTP)
    // Native PrismML / mainline NextN (MTP) draft context state.
    llama_context* ctx_dft = nullptr;
    llama_batch dft_batch{};
    int32_t dft_batch_cap = 0;
    bool dft_batch_allocated = false;
    int32_t mtp_n_embd = 0;
    int32_t mtp_n_layers = 1;
    bool mtp_mem_shared = false;
    bool mtp_chain_heads = false;
    std::vector<SamplerPtr> mtp_samplers;
    std::vector<llama_sampler*> mtp_backend_chains;
    std::vector<std::uint8_t> mtp_backend_chain_attached;
    std::vector<std::vector<float>> mtp_pending_h;
    std::vector<float> mtp_chain_h;
    struct MtpDeferred {
        std::vector<Token> tokens;
        std::vector<llama_pos> pos;
        std::vector<float> h;
        bool pending = false;

        void Clear() noexcept {
            tokens.clear();
            pos.clear();
            h.clear();
            pending = false;
        }
    };
    std::vector<MtpDeferred> mtp_deferred;
#endif

    ~Impl() { Release(); }

    static uint32_t EffectiveCtxSeq(const llama_context* c) noexcept {
        if (c == nullptr) return 0;
#if defined(SONDER_LLAMACPP_HAS_N_CTX_SEQ)
        const uint32_t per_seq = llama_n_ctx_seq(c);
        if (per_seq > 0) return per_seq;
#endif
        return llama_n_ctx(c);
    }

    void ClearSlotCheckpoints(std::size_t slot_idx, bool spill_to_host = false) noexcept {
        if (slot_idx >= slot_checkpoints.size()) return;
        for (auto& c : slot_checkpoints[slot_idx]) {
            const std::size_t b = c.ByteSize();
            total_checkpoint_bytes = (total_checkpoint_bytes >= b) ? (total_checkpoint_bytes - b) : 0;
            if (spill_to_host) SpillCheckpointToHost(c);
        }
        slot_checkpoints[slot_idx].clear();
    }

    void PruneSlotCheckpointsAfter(std::size_t slot_idx, std::size_t max_tokens) noexcept {
        if (slot_idx >= slot_checkpoints.size()) return;
        auto& vec = slot_checkpoints[slot_idx];
        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [&](const PartialCheckpoint& c) {
                                     if (c.n_tokens > max_tokens) {
                                         const std::size_t b = c.ByteSize();
                                         total_checkpoint_bytes =
                                             (total_checkpoint_bytes >= b) ? (total_checkpoint_bytes - b) : 0;
                                         return true;
                                     }
                                     return false;
                                 }),
                  vec.end());
    }

    bool EvictOldestCheckpoint() noexcept {
        std::size_t best_slot = slot_checkpoints.size();
        std::size_t best_idx = 0;
        std::uint64_t oldest = UINT64_MAX;
        for (std::size_t s = 0; s < slot_checkpoints.size(); ++s) {
            const auto& vec = slot_checkpoints[s];
            for (std::size_t i = 0; i < vec.size(); ++i) {
                if (best_slot == slot_checkpoints.size() || vec[i].last_used < oldest) {
                    best_slot = s;
                    best_idx = i;
                    oldest = vec[i].last_used;
                }
            }
        }
        if (best_slot >= slot_checkpoints.size()) return false;
        auto& vec = slot_checkpoints[best_slot];
        const std::size_t b = vec[best_idx].ByteSize();
        total_checkpoint_bytes = (total_checkpoint_bytes >= b) ? (total_checkpoint_bytes - b) : 0;
        SpillCheckpointToHost(vec[best_idx]);
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(best_idx));
        return true;
    }

    void ResetSwaSlot(std::size_t slot_idx) noexcept {
        if (slot_idx < slot_swa_guards.size()) {
            slot_swa_guards[slot_idx].Reset();
        }
    }

    void AdvanceSwaSlot(std::size_t slot_idx, llama_memory_t mem, llama_seq_id slot_id,
                        std::uint64_t new_seq_len) noexcept {
        if (slot_idx >= slot_swa_guards.size()) return;
        const std::uint64_t prev_oldest = slot_swa_guards[slot_idx].oldest_retained_row();
        slot_swa_guards[slot_idx].OnAdvance(new_seq_len);
        if (mem != nullptr && swa_compact_active) {
            slot_swa_guards[slot_idx].ObserveBackendPosMin(
                static_cast<std::int64_t>(llama_memory_seq_pos_min(mem, slot_id)));
            const std::uint64_t next_oldest = slot_swa_guards[slot_idx].oldest_retained_row();
            if (kv_tel && next_oldest > prev_oldest) {
                const std::uint64_t discarded = next_oldest - prev_oldest;
                try {
                    kv_tel->NoteShifted(static_cast<std::int64_t>(slot_id),
                                        static_cast<std::int64_t>(prev_oldest),
                                        static_cast<std::int64_t>(next_oldest),
                                        -static_cast<std::int64_t>(discarded),
                                        discarded, KvNowMs());
                } catch (...) {
                    kv_tel->NoteObserveFailed();
                }
            }
        }
    }

    bool CheckSwaRollback(std::size_t slot_idx, llama_memory_t mem, llama_seq_id slot_id,
                          std::uint64_t target_pos) noexcept {
        if (slot_idx >= slot_swa_guards.size()) return true;
        if (mem != nullptr && swa_compact_active) {
            slot_swa_guards[slot_idx].ObserveBackendPosMin(
                static_cast<std::int64_t>(llama_memory_seq_pos_min(mem, slot_id)));
        }
        const bool ok = slot_swa_guards[slot_idx].CheckAndApplyRollback(target_pos);
        if (swa_compact_active) {
            std::uint64_t checks = 0;
            std::uint64_t rejections = 0;
            for (const auto& g : slot_swa_guards) {
                checks += g.rollback_checks();
                rejections += g.rollback_rejections();
            }
            std::lock_guard<std::mutex> lk(swa_rollback_diag_mu);
            swa_rollback_diag.compact_active = true;
            swa_rollback_diag.rollback_checks = checks;
            swa_rollback_diag.rollback_rejections = rejections;
        }
        return ok;
    }

    bool CanCloneSwaSource(std::size_t src_idx, llama_memory_t mem, llama_seq_id src_sid,
                           std::uint64_t target_pos) noexcept {
        if (!swa_compact_active || src_idx >= slot_swa_guards.size()) return true;
        if (mem != nullptr) {
            slot_swa_guards[src_idx].ObserveBackendPosMin(
                static_cast<std::int64_t>(llama_memory_seq_pos_min(mem, src_sid)));
        }
        return target_pos >= slot_swa_guards[src_idx].min_retained_pos();
    }

    void SyncClonedSwaSlot(std::size_t dst_idx, std::size_t src_idx, llama_memory_t mem, llama_seq_id dst_sid,
                           std::uint64_t cloned_len) noexcept {
        ResetSwaSlot(dst_idx);
        if (swa_compact_active && dst_idx < slot_swa_guards.size() && src_idx < slot_swa_guards.size()) {
            slot_swa_guards[dst_idx].ObserveBackendPosMin(
                static_cast<std::int64_t>(slot_swa_guards[src_idx].oldest_retained_row()));
        }
        AdvanceSwaSlot(dst_idx, mem, dst_sid, cloned_len);
    }

    void ResetAllSlots() noexcept {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i].tokens.clear();
            slots[i].session_key.clear();
            slots[i].cache_scope.clear();
            if (!slots[i].active) slots[i].owner_tag.clear();
            slots[i].last_used = 0;
            if (i < slot_mtp_synced.size()) slot_mtp_synced[i] = false;
            if (i < slot_swa_guards.size()) slot_swa_guards[i].Reset();
            if (i < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[i] = -1;
            if (i < cplm_sessions.size()) cplm_sessions[i].Reset();
        }
        for (auto& ckpts : slot_checkpoints) {
            ckpts.clear();
        }
        prefix_coalescer.ResetActive();
        shared_kv_lineage.ClearAll();
        shared_prefix_decode_planner.ClearActiveStep();
        SyncSharedPrefixDecodeStats();
        last_single_wiped_all_slots = true;
        total_checkpoint_bytes = 0;
        checkpoint_clock = 0;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr) {
            if (!mtp_mem_shared) {
                llama_memory_clear(llama_get_memory(ctx_dft), true);
            }
            for (auto& h : mtp_pending_h) std::fill(h.begin(), h.end(), 0.0F);
            for (auto& d : mtp_deferred) d.Clear();
        }
#endif
    }

    void StopBatchWorker() noexcept {
        if (!batch_worker_running.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(queue_mu);
            worker_stop.store(true, std::memory_order_release);
        }
        worker_cv.notify_all();
        if (batch_worker.joinable()) {
            batch_worker.join();
        }
        batch_worker_running.store(false, std::memory_order_release);
        worker_stop.store(false, std::memory_order_relaxed);
        pending_count.store(0, std::memory_order_relaxed);
        pending_exclusive_count.store(0, std::memory_order_relaxed);
    }

    void StartBatchWorker();
    void BatchWorkerLoop();
    GenerateResult GenerateSingleLocked(const GenerateRequest& request, const TokenCallback& on_token,
                                        const CancelPredicate& should_cancel);

    void ReleaseMtp() noexcept {
#if defined(SONDER_LLAMACPP_HAS_MTP)
        for (std::size_t i = 0; i < mtp_backend_chains.size(); ++i) {
            if (mtp_backend_chains[i] == nullptr) continue;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
            if (ctx_dft != nullptr) {
                (void)TrySetSampler(ctx_dft, static_cast<llama_seq_id>(i), nullptr);
            }
#endif
            llama_sampler_free(mtp_backend_chains[i]);
            mtp_backend_chains[i] = nullptr;
        }
        mtp_backend_chains.clear();
        mtp_backend_chain_attached.clear();
        mtp_samplers.clear();
        if (dft_batch_allocated) {
            if (dft_batch.token != nullptr) {
                std::free(dft_batch.token);
                dft_batch.token = nullptr;
            }
            llama_compat::BatchFree(dft_batch);
            dft_batch = {};
            dft_batch_cap = 0;
            dft_batch_allocated = false;
        }
        if (ctx_dft != nullptr) {
            llama_free(ctx_dft);
            ctx_dft = nullptr;
        }
        mtp_n_embd = 0;
        mtp_n_layers = 1;
        mtp_mem_shared = false;
        mtp_chain_heads = false;
        mtp_pending_h.clear();
        mtp_chain_h.clear();
        mtp_deferred.clear();
#endif
    }

#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
    void DetachSlotBackendSampler(std::size_t slot_idx, llama_seq_id slot_id) noexcept {
        if (slot_idx >= slot_backend_samplers.size()) return;
        auto& entry = slot_backend_samplers[slot_idx];
        if (entry.attached && ctx != nullptr) {
            (void)TrySetSampler(ctx, slot_id, nullptr);
        }
        entry.attached = false;
        entry.sampler.reset();
    }

    void ReleaseSlotBackendSamplers() noexcept {
        for (std::size_t i = 0; i < slot_backend_samplers.size(); ++i) {
            auto& entry = slot_backend_samplers[i];
            if (entry.attached && ctx != nullptr) {
                const llama_seq_id sid =
                    (i < slots.size()) ? static_cast<llama_seq_id>(slots[i].id) : static_cast<llama_seq_id>(i);
                (void)TrySetSampler(ctx, sid, nullptr);
            }
            entry.attached = false;
            entry.sampler.reset();
        }
        slot_backend_samplers.clear();
    }

    static bool IsRequestEligibleForCachedGpuSampler(const SamplingParams& sp,
                                                     SpeculativeVerificationMode verify_mode) noexcept {
        return sp.grammar.empty() && sp.llguidance_json_schema.empty() && sp.preserved_tokens.empty() &&
               sp.grammar_prefill.empty() && !sp.grammar_lazy && !sp.compute_logprobs && sp.telemetry_top_k <= 0 &&
               verify_mode != SpeculativeVerificationMode::StochasticRejection;
    }

    Status AcquireSlotSampler(std::size_t slot_idx, llama_seq_id slot_id, const SamplingParams& sp, int32_t n_vocab,
                              int32_t n_ctx, SamplerPtr& local_sampler, SamplerPtr& grammar_sampler,
                              llama_sampler*& active_sampler_out, bool& gpu_sampled_out) {
        local_sampler.reset();
        grammar_sampler.reset();
        active_sampler_out = nullptr;
        gpu_sampled_out = false;

        const bool want_gpu = (cplm_head == nullptr) &&
                              IsRequestEligibleForCachedGpuSampler(sp, effective_spec_verification_mode);
        if (want_gpu && slot_idx < slot_backend_samplers.size()) {
            const CachedSlotSamplerKey key = CachedSlotSamplerKey::From(sp, n_vocab, n_ctx);
            auto& entry = slot_backend_samplers[slot_idx];
            if (entry.attached && entry.sampler != nullptr && entry.key == key && TryResetSampler(entry.sampler.get())) {
                active_sampler_out = entry.sampler.get();
                gpu_sampled_out = true;
                return Status::Ok();
            }
            DetachSlotBackendSampler(slot_idx, slot_id);
            SamplerPtr built;
            if (Status st = BuildSampler(sp, vocab, n_vocab, n_ctx, built, grammar_sampler, /*already_validated=*/true);
                !st.ok()) {
                return st;
            }
            if (!grammar_sampler && TrySetSampler(ctx, slot_id, built.get())) {
                entry.key = key;
                entry.sampler = std::move(built);
                entry.attached = true;
                active_sampler_out = entry.sampler.get();
                gpu_sampled_out = true;
                return Status::Ok();
            }
            local_sampler = std::move(built);
            active_sampler_out = local_sampler.get();
            gpu_sampled_out = false;
            return Status::Ok();
        }

        DetachSlotBackendSampler(slot_idx, slot_id);
        if (Status st = BuildSampler(sp, vocab, n_vocab, n_ctx, local_sampler, grammar_sampler,
                                     /*already_validated=*/true);
            !st.ok()) {
            return st;
        }
        active_sampler_out = local_sampler.get();
        if (cplm_head == nullptr && !grammar_sampler && !sp.compute_logprobs && sp.telemetry_top_k <= 0 &&
            effective_spec_verification_mode != SpeculativeVerificationMode::StochasticRejection) {
            gpu_sampled_out = TrySetSampler(ctx, slot_id, local_sampler.get());
        }
        return Status::Ok();
    }
#endif

    Status TokenToPieceFast(Token token, int32_t n_vocab, std::string& out, bool special) const noexcept {
        out.clear();
        if (token < 0 || token >= n_vocab) {
            return Status::Error(ErrorCode::kInvalidArgument, "token id out of vocabulary range");
        }
        char stack_buf[64];
        int32_t n = llama_token_to_piece(vocab, token, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, special);
        if (n >= 0) {
            out.assign(stack_buf, static_cast<std::size_t>(n));
            return Status::Ok();
        }
        try {
            out.resize(static_cast<std::size_t>(-n));
            n = llama_token_to_piece(vocab, token, out.data(), static_cast<int32_t>(out.size()), 0, special);
            if (n < 0) {
                out.clear();
                return Status::Error(ErrorCode::kTokenizeFailed, "llama_token_to_piece failed");
            }
            out.resize(static_cast<std::size_t>(n));
            return Status::Ok();
        } catch (const std::exception& ex) {
            out.clear();
            return ExceptionToStatus(ErrorCode::kTokenizeFailed, "llama_token_to_piece", &ex);
        } catch (...) {
            out.clear();
            return ExceptionToStatus(ErrorCode::kTokenizeFailed, "llama_token_to_piece", nullptr);
        }
    }

    void Release() noexcept {
        // Waits for PlanChat / InitChatTemplates calls in flight (see model_life_mu); a call that
        // starts meanwhile blocks until Release is done and then finds no template set.
        std::unique_lock<std::shared_mutex> life(model_life_mu, std::try_to_lock);
        if (!life.owns_lock()) {
            try {
                NotifyChatSeamTestEvent(ChatSeamTestEvent::kUnloadWaitingForPlans);
            } catch (...) {
                // Test observers must not break unload.
            }
            life.lock();
        }
        StopBatchWorker();
        StopSingleSlotQueue();
        stat_queue_rejected.store(0, std::memory_order_relaxed);
        stat_queue_cancelled.store(0, std::memory_order_relaxed);
        effective_max_pending_requests.store(4, std::memory_order_relaxed);
        effective_max_pending_prompt_bytes.store(kDefaultMaxPendingPromptBytes, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(chat_templates_mu);
            chat_templates.reset();
            chat_template_info = ChatTemplateInfo{};
        }
        if (lora_manager) {
            lora_manager->UnloadAll();
            lora_manager.reset();
        }
        lora_ops.reset();
        graph_telemetry.Disable();
        ReleaseMtp();
#if defined(SONDER_LLAMACPP_HAS_MTMD)
        if (mtmd_ctx != nullptr) {
            mtmd_free(mtmd_ctx);
            mtmd_ctx = nullptr;
        }
#endif
        if (embed_batch_allocated) {
            llama_compat::BatchFree(embed_batch);
            embed_batch = {};
            embed_batch_cap = 0;
            embed_seq_max = 0;
            embed_pooling_requested = LLAMA_POOLING_TYPE_UNSPECIFIED;
            embed_batch_allocated = false;
        }
        if (embed_ctx != nullptr) {
            llama_free(embed_ctx);
            embed_ctx = nullptr;
        }
        if (rank_batch_allocated) {
            llama_compat::BatchFree(rank_batch);
            rank_batch = {};
            rank_batch_cap = 0;
            rank_seq_max = 0;
            rank_batch_allocated = false;
        }
        if (rank_ctx != nullptr) {
            llama_free(rank_ctx);
            rank_ctx = nullptr;
        }
        if (batch_allocated) {
            llama_compat::BatchFree(batch);
            batch = {};
            batch_cap = 0;
            ctx_outputs_max = 0;
            ctx_outputs_max_per_seq = 0;
            batch_allocated = false;
        }
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
        ReleaseSlotBackendSamplers();
#endif
        if (ctx != nullptr) {
            llama_free(ctx);
            ctx = nullptr;
        }
        live_cpu_moe.reset();
        if (model != nullptr) {
            try {
                NotifyChatSeamTestEvent(ChatSeamTestEvent::kModelFreeing);
            } catch (...) {
                // Test observers must not break unload.
            }
            llama_model_free(model);
            model = nullptr;
        }
        compat_overlay.Reset();
        vocab = nullptr;
        slots.clear();
        slot_busy.clear();
        slot_mtp_synced.clear();
        cplm_head.reset();
        cplm_lm_w_mean.clear();
        cplm_final_logit_softcap = 0.0F;
        cplm_sessions.clear();
        cplm_ws = CplmWorkspace{};
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        cplm_last_score = {};
        cplm_tree_reserved = false;
        tree_prior.clear();
        tree_anchors.clear();
        tree_target.clear();
        tree_driver.promotion.clear();
#endif
        cplm_lp_scratch.clear();
        last_cplm_error.clear();
        slot_swa_guards.clear();
        swa_window = 0;
        swa_retained_slack = 0;
        swa_compact_active = false;
        {
            std::lock_guard<std::mutex> lk(swa_rollback_diag_mu);
            swa_rollback_diag = {};
        }
        slot_model_identity = {};
        has_slot_model_identity = false;
        slot_mtp_pending_h_pos.clear();
        slot_checkpoints.clear();
        checkpoint_host_tier.Clear();
        checkpoint_mode = CheckpointMode::kOff;
        checkpoint_stats = PrefixCheckpointStats{};
        SyncCheckpointStats();
        radix_cache.Clear();
        radix_cache.restore_cost_gate().Reset();
        prefix_coalescer.Reset();
        SyncCoalescerStats();
        shared_prefix_decode_planner.Reset();
        shared_kv_lineage.Resize(0);
        shared_prefix_gqa_pool.reset();
        SyncSharedPrefixDecodeStats();
        {
            std::lock_guard<std::mutex> lk(fused_q4_moe_mu);
            fused_q4_moe_diag = {};
        }
        stat_fused_q4_moe_executed.store(0u, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(adaptive_cpu_moe_mu);
            adaptive_cpu_moe_diag = {};
            adaptive_cpu_moe_weak.reset();
        }
        {
            std::lock_guard<std::mutex> lk(pq2_routed_moe_mu);
            pq2_routed_moe_diag = {};
            pq2_routed_layer = {};
            pq2_routed_bank_storage.reset();
            pq2_routed_bound_layer_id = -1;
        }
        stat_pq2_routed_moe_executed.store(0u, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
            batch_planner_diag = {};
        }
        {
            std::lock_guard<std::mutex> lk(suffix_cost_diag_mu);
            suffix_cost_diag = {};
        }
        {
            std::lock_guard<std::mutex> lk(concurrent_cost_diag_mu);
            concurrent_cost_diag = {};
        }
        stat_cplm_scored_tokens.store(0u, std::memory_order_relaxed);
        stat_cplm_touched_vocab_total.store(0u, std::memory_order_relaxed);
        stat_cplm_touched_vocab_max.store(0u, std::memory_order_relaxed);
        stat_cplm_touched_vocab_last.store(0u, std::memory_order_relaxed);
        stat_cplm_q8_projection_bytes.store(0u, std::memory_order_relaxed);
        stat_cplm_pointer_key_bytes_max.store(0u, std::memory_order_relaxed);
        stat_cplm_resident_payload_bytes.store(0u, std::memory_order_relaxed);
        stat_w2_repack_calls.store(0u, std::memory_order_relaxed);
        stat_w2_repack_pq2_groups.store(0u, std::memory_order_relaxed);
        stat_w2_repack_q4_groups.store(0u, std::memory_order_relaxed);
        stat_w2_repack_ccd1_pinned.store(false, std::memory_order_relaxed);
        stat_w2_repack_last_elapsed_us.store(0u, std::memory_order_relaxed);
        enable_wave15n_lazy_tree2.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(tree2_lazy_meta_mu);
            has_tree2_lazy_pregate.store(false, std::memory_order_relaxed);
            stat_tree2_lazy_calls.store(0u, std::memory_order_relaxed);
            stat_tree2_lazy_ordinary_b1.store(0u, std::memory_order_relaxed);
            stat_tree2_lazy_root_b2.store(0u, std::memory_order_relaxed);
            stat_tree2_lazy_preview_evals.store(0u, std::memory_order_relaxed);
            stat_tree2_lazy_greedy_fixed_b3_plus.store(0u, std::memory_order_relaxed);
            stat_tree2_lazy_fallback_uncalibrated.store(0u, std::memory_order_relaxed);
            tree2_lazy_schema.clear();
            tree2_lazy_sha256.clear();
        }
        total_checkpoint_bytes = 0;
        checkpoint_clock = 0;
        spec_ckpt_buf.clear();
        spec_ckpt_size = 0;
        slot_clock = 0;
        requested_spec = SpeculativeType::kNone;
        active_spec = SpeculativeType::kNone;
        active_draft_max = 0;
        requested_spec_verification_mode = SpeculativeVerificationMode::TargetMatch;
        effective_spec_verification_mode = SpeculativeVerificationMode::TargetMatch;
        spec_verifier.set_mode(SpeculativeVerificationMode::TargetMatch);
        spec_verifier.reset_metrics();
        load_spec_fallback_reason.clear();
        load_draft_identity.clear();
        mtp_model_supported = false;
        ngram_mod.reset();
        ngram_mod_cap_present.store(false, std::memory_order_release);
        ngram_mod_last_draft_cap.store(0u, std::memory_order_relaxed);
        suffix_reset_pending.store(false, std::memory_order_release);
        suffix_reset_completed_epochs.store(0u, std::memory_order_release);
        suffix_matcher.reset();
        step_cost_estimator.Reset();
        batch_planner_config = BatchPlannerConfig{};
        aux_gate.reset();
        aux_domain = "cpu";
        aux_domain_handle = {};
    }

#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
    static llama_state_seq_flags PartialCheckpointFlags() noexcept {
#if defined(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        return LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
#elif defined(LLAMA_STATE_SEQ_FLAGS_SWA_ONLY)
        return LLAMA_STATE_SEQ_FLAGS_SWA_ONLY;
#else
        return 0;
#endif
    }

    void CapturePartialCheckpoint(std::size_t slot_idx, llama_seq_id slot_id, std::size_t n_tokens) {
        if (ctx == nullptr || checkpoint_mode == CheckpointMode::kOff || n_tokens == 0) return;
        if (slot_idx >= slot_checkpoints.size()) return;
        const llama_state_seq_flags flags = PartialCheckpointFlags();
        if (flags == 0) return;
        const std::size_t sz = llama_state_seq_get_size_ext(ctx, slot_id, flags);
        if (sz == 0 || sz > kMaxPartialCheckpointBytes) return;
        std::size_t pending_bytes = 0;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr && slot_idx < mtp_pending_h.size()) {
            pending_bytes = mtp_pending_h[slot_idx].size() * sizeof(float);
        }
#endif
        const std::size_t token_bytes =
            (slot_idx < slots.size() && slots[slot_idx].tokens.size() >= n_tokens) ? n_tokens * sizeof(Token) : 0;
        if (sz > kMaxTotalCheckpointBytes || pending_bytes > kMaxTotalCheckpointBytes - sz ||
            token_bytes > kMaxTotalCheckpointBytes - sz - pending_bytes) {
            return;
        }
        const std::size_t projected_bytes = sz + pending_bytes + token_bytes;
        const std::size_t max_per_slot = std::max<std::size_t>(1u, checkpoint_config.max_per_request);

        // Prune superseded checkpoints at >= n_tokens and enforce per-slot and
        // model-wide byte budgets BEFORE allocating the new state buffer.
        auto& vec = slot_checkpoints[slot_idx];
        vec.erase(std::remove_if(vec.begin(), vec.end(),
                                 [&](const PartialCheckpoint& c) {
                                     if (c.n_tokens >= n_tokens) {
                                         const std::size_t b = c.ByteSize();
                                         total_checkpoint_bytes =
                                             (total_checkpoint_bytes >= b) ? (total_checkpoint_bytes - b) : 0;
                                         return true;
                                     }
                                     return false;
                                 }),
                  vec.end());
        while (vec.size() >= max_per_slot) {
            const std::size_t b = vec.front().ByteSize();
            total_checkpoint_bytes = (total_checkpoint_bytes >= b) ? (total_checkpoint_bytes - b) : 0;
            SpillCheckpointToHost(vec.front());
            vec.erase(vec.begin());
        }
        while (total_checkpoint_bytes > kMaxTotalCheckpointBytes - projected_bytes) {
            if (!EvictOldestCheckpoint()) return;
        }

        PartialCheckpoint ckpt;
        ckpt.n_tokens = n_tokens;
        ckpt.last_used = ++checkpoint_clock;
        if (slot_idx < slots.size()) {
            ckpt.cache_scope = slots[slot_idx].cache_scope;
            if (slots[slot_idx].tokens.size() >= n_tokens) {
                ckpt.tokens.assign(slots[slot_idx].tokens.begin(),
                                   slots[slot_idx].tokens.begin() + static_cast<std::ptrdiff_t>(n_tokens));
            }
        }
        ckpt.tgt_state.resize(sz);
        const std::size_t written = TryStateSeqGetDataExt(ctx, ckpt.tgt_state.data(), sz, slot_id, flags);
        if (written == 0 || written > sz) return;
        ckpt.tgt_state.resize(written);
        ckpt.tgt_state.shrink_to_fit();
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr && slot_idx < mtp_pending_h.size()) {
            ckpt.pending_h = mtp_pending_h[slot_idx];
        }
#endif
        const std::size_t actual_bytes = ckpt.ByteSize();
        if (actual_bytes > kMaxTotalCheckpointBytes) return;
        while (total_checkpoint_bytes > kMaxTotalCheckpointBytes - actual_bytes) {
            if (!EvictOldestCheckpoint()) return;
        }
        total_checkpoint_bytes += actual_bytes;
        slot_checkpoints[slot_idx].push_back(std::move(ckpt));
        checkpoint_stats.OnCaptured(actual_bytes);
        SyncCheckpointStats();
        EmitPrefixCheckpoint("captured", n_tokens, 0.0);
    }

    bool RestorePartialCheckpoint(std::size_t slot_idx, llama_seq_id slot_id, std::span<const Token> prompt,
                                  std::size_t max_lcp, std::size_t& restored_tokens, bool& restored_pending_h,
                                  std::string_view cache_scope = {}) {
        restored_tokens = 0;
        restored_pending_h = false;
        if (ctx == nullptr || slot_idx >= slot_checkpoints.size()) return false;
        const llama_state_seq_flags flags = PartialCheckpointFlags();
        if (flags == 0) return false;
        const auto start = Clock::now();
        auto& vec = slot_checkpoints[slot_idx];
        PartialCheckpoint* best = nullptr;
        for (auto& c : vec) {
            if (c.cache_scope != cache_scope) continue;
            if (c.n_tokens > 0 && c.n_tokens <= max_lcp) {
                if (best == nullptr || c.n_tokens > best->n_tokens) {
                    best = &c;
                }
            }
        }
        const std::vector<std::uint8_t>* state_ptr = nullptr;
        const std::vector<float>* pending_ptr = nullptr;
        std::size_t chosen_tokens = 0;
        CheckpointTier tier = CheckpointTier::kSlot;
        if (best != nullptr) {
            state_ptr = &best->tgt_state;
            pending_ptr = &best->pending_h;
            chosen_tokens = best->n_tokens;
        }
        if (checkpoint_host_tier.enabled() && !prompt.empty() && (best == nullptr || best->n_tokens < max_lcp)) {
            if (const auto hit = checkpoint_host_tier.Lookup(prompt, max_lcp, cache_scope);
                hit.has_value() && hit->state != nullptr && hit->n_tokens > chosen_tokens) {
                state_ptr = hit->state;
                pending_ptr = hit->pending_h;
                chosen_tokens = hit->n_tokens;
                tier = CheckpointTier::kHost;
                best = nullptr;
            }
        }
        if (state_ptr == nullptr) {
            checkpoint_stats.OnMiss();
            SyncCheckpointStats();
            EmitPrefixCheckpoint("miss", 0, MsSince(start));
            return false;
        }
        const std::size_t read =
            TryStateSeqSetDataExt(ctx, state_ptr->data(), state_ptr->size(), slot_id, flags);
        if (read == 0) {
            checkpoint_stats.OnMiss();
            SyncCheckpointStats();
            EmitPrefixCheckpoint("miss", 0, MsSince(start));
            return false;
        }
        llama_memory_t mem = llama_get_memory(ctx);
        if (!llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(chosen_tokens), -1)) {
            checkpoint_stats.OnMiss();
            SyncCheckpointStats();
            EmitPrefixCheckpoint("miss", 0, MsSince(start));
            return false;
        }
        if (best != nullptr) {
            best->last_used = ++checkpoint_clock;
        }
        restored_tokens = chosen_tokens;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr && slot_idx < mtp_pending_h.size() && pending_ptr != nullptr &&
            pending_ptr->size() == mtp_pending_h[slot_idx].size()) {
            mtp_pending_h[slot_idx] = *pending_ptr;
            restored_pending_h = true;
            if (slot_idx < slot_mtp_pending_h_pos.size()) {
                slot_mtp_pending_h_pos[slot_idx] = static_cast<int64_t>(restored_tokens);
            }
        }
        if (slot_idx < mtp_deferred.size()) {
            mtp_deferred[slot_idx].Clear();
        }
#endif
        PruneSlotCheckpointsAfter(slot_idx, restored_tokens);
        checkpoint_stats.OnHit(tier, restored_tokens);
        SyncCheckpointStats();
        EmitPrefixCheckpoint(tier == CheckpointTier::kSlot ? "hit_slot" : "hit_host", restored_tokens,
                             MsSince(start));
        return true;
    }
#endif

    static std::uint64_t KvNowMs() {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count());
    }

    [[nodiscard]] std::optional<std::uint64_t> EstimateModelKvBytesPerToken(const llama_context_params& cp) const {
        if (model == nullptr || llama_model_is_recurrent(model)) return std::nullopt;
        const auto read_u64 = [&](const std::string& key) -> std::uint64_t {
            const std::string text = ReadModelMetadataValue(model, key.c_str());
            if (text.empty()) return 0;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(text.c_str(), &end, 10);
            return (end != nullptr && *end == '\0') ? static_cast<std::uint64_t>(v) : 0;
        };
        const std::string arch = ReadModelMetadataValue(model, "general.architecture");
        const std::int32_t n_head = llama_model_n_head(model);
        const std::int32_t n_head_kv = llama_model_n_head_kv(model);
        const std::int32_t n_embd = llama_model_n_embd(model);
        std::int32_t n_layer = llama_model_n_layer(model);
#if defined(SONDER_LLAMACPP_HAS_MTP)
        n_layer -= std::max<std::int32_t>(0, llama_model_n_layer_nextn(model));
#endif
        std::uint64_t key_len = arch.empty() ? 0 : read_u64(arch + ".attention.key_length");
        std::uint64_t val_len = arch.empty() ? 0 : read_u64(arch + ".attention.value_length");
        if (n_head > 0 && n_embd > 0) {
            if (key_len == 0) key_len = static_cast<std::uint64_t>(n_embd) / static_cast<std::uint64_t>(n_head);
            if (val_len == 0) val_len = key_len;
        }
        if (n_layer <= 0 || n_head_kv <= 0 || key_len == 0 || val_len == 0) return std::nullopt;
        KvShape shape;
        shape.n_layer_kv = static_cast<std::uint32_t>(n_layer);
        shape.n_embd_k_gqa = static_cast<std::uint64_t>(n_head_kv) * key_len;
        shape.n_embd_v_gqa = static_cast<std::uint64_t>(n_head_kv) * val_len;
        return KvBytesPerToken(shape, ggml_type_name(cp.type_k), ggml_type_name(cp.type_v));
    }

    // Queues kv.pool.configured for the context just created. bytes_per_token is
    // an ESTIMATE from model metadata (uniform n_head_kv and head sizes; it
    // ignores SWA, MLA latents and per-layer variation), and an upper bound for
    // hybrid models, whose recurrent layers keep no token-indexed cache.
    void ConfigureKvTelemetry(const llama_context_params& cp) const {
        if (!kv_tel || ctx == nullptr || model == nullptr) return;
        KvPoolConfig cfg;
        cfg.n_ctx = llama_n_ctx(ctx);
#if defined(SONDER_LLAMACPP_HAS_N_CTX_SEQ)
        cfg.n_ctx_seq = llama_n_ctx_seq(ctx);
#else
        cfg.n_ctx_seq = cfg.n_ctx;
#endif
        cfg.n_seq = cp.n_seq_max;
#if defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        cfg.kv_unified = cp.kv_unified;
#endif
        cfg.type_k = ggml_type_name(cp.type_k);
        cfg.type_v = ggml_type_name(cp.type_v);
        cfg.prefix_cache = options.prefix_cache;
        cfg.device = options.n_gpu_layers == 0 ? "cpu" : (options.devices.empty() ? "gpu" : options.devices.front());

        if (const auto bpt = EstimateModelKvBytesPerToken(cp)) {
            cfg.bytes_per_token = *bpt;
            cfg.bytes_per_token_source = llama_model_is_hybrid(model) ? "upper_bound_hybrid" : "estimate";
        }
        kv_tel->Configure(cfg, KvNowMs());
    }

    // Reads the cells held by every slot and hands them to the rate limiter.
    // `force` skips the cheap limiter pre-check (prefill/generation boundaries),
    // so the newest state is always available to the next drain. Cells are the
    // sum of per-sequence lengths: an upper bound when sequences share cells.
    void ObserveKvUsage(bool force) const {
        if (!kv_tel || ctx == nullptr) return;
        const std::uint64_t now = KvNowMs();
        const bool growth_due = kv_tel->WantsUsageSample(now);
        if (!force && !growth_due) return;
        llama_memory_t mem = llama_get_memory(ctx);
        if (mem == nullptr) return;
        std::uint64_t used = 0;
        std::vector<KvSequenceInput> seqs;
        seqs.reserve(slots.size());
        for (const auto& slot : slots) {
            const auto sid = static_cast<llama_seq_id>(slot.id);
            const int64_t pos_max = llama_memory_seq_pos_max(mem, sid);
            if (pos_max >= 0) used += static_cast<std::uint64_t>(pos_max) + 1u;
            KvSequenceInput in;
            in.seq_id = slot.id;
            in.pos_max = pos_max;
            in.pos_min = pos_max >= 0 ? static_cast<std::int64_t>(llama_memory_seq_pos_min(mem, sid)) : -1;
            in.active = slot.active;
            in.owner_tag = slot.owner_tag;
            in.last_active_ms = slot.last_active_ms;
            seqs.push_back(std::move(in));
        }
        kv_tel->ObserveUsage(KvUsageSample{used, llama_n_ctx(ctx)}, now);
        kv_tel->ObserveSequences(std::move(seqs), growth_due, now);
    }

    // Slot ownership stamps for kv.sequence.usage. Only the opaque request id is
    // kept (never the session key). A release or a new owner is an ownership
    // change: observed at once so the event is not left for the next token.
    void StampSlotActive(std::size_t idx, std::string_view owner_tag) noexcept {
        if (idx >= slots.size()) return;
        try {
            slots[idx].owner_tag.assign(owner_tag);
        } catch (...) {
            slots[idx].owner_tag.clear();  // allocation failure: the owner stays unknown
            if (kv_tel) kv_tel->NoteObserveFailed();
        }
        slots[idx].active = true;
        slots[idx].last_active_ms = KvNowMs();
    }
    void StampSlotReleased(std::size_t idx) noexcept {
        if (idx >= slots.size() || !slots[idx].active) return;
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        if (idx < tree_prior.size()) tree_prior[idx] = {};
#endif
        slots[idx].active = false;
        slots[idx].owner_tag.clear();  // an idle sequence names no request
        slots[idx].last_active_ms = KvNowMs();
    }
    void ReleaseSlotOwner(std::size_t idx) noexcept {
        StampSlotReleased(idx);
        ObserveAfterOwnerChange();
    }
    void ReleaseAllSlotOwners() noexcept {
        for (std::size_t i = 0; i < slots.size(); ++i) StampSlotReleased(i);
        ObserveAfterOwnerChange();
    }
    // Telemetry must never fail a request or end a worker thread: an allocation failure
    // while observing is dropped and counted (KvTelemetry::ObserveFailed, read via GetKvObserveDropped()).
    void TryObserveKvUsage(bool force) const noexcept {
        try {
            ObserveKvUsage(force);
        } catch (...) {
            if (kv_tel) kv_tel->NoteObserveFailed();
        }
    }
    void ObserveAfterOwnerChange() const noexcept { TryObserveKvUsage(/*force=*/true); }

    void Emit(TelemetryKind kind, std::int32_t tokens, double ms, std::string detail = {},
              std::vector<std::pair<std::string, std::uint64_t>> fields = {}) const {
        if (kv_tel && kind != TelemetryKind::kModelLoaded && kind != TelemetryKind::kModelUnloaded) {
            if (tokens > 0) kv_tel->OnTokens(static_cast<std::uint64_t>(tokens));
            TryObserveKvUsage(/*force=*/kind != TelemetryKind::kTokenDecoded);
        }
        TelemetrySink sink;
        {
            std::lock_guard<std::mutex> lk(telemetry_mu);
            sink = telemetry;
        }
        if (sink) sink(TelemetryEvent{kind, tokens, ms, std::move(detail), std::move(fields)});
    }

    void EmitPrefixCheckpoint(std::string_view event, std::size_t tokens, double ms) const {
        {
            std::lock_guard<std::mutex> lk(telemetry_mu);
            if (!telemetry) return;
        }
        const PrefixCheckpointStats snap = checkpoint_stats;
        Emit(TelemetryKind::kPrefixCheckpoint,
             static_cast<std::int32_t>(std::min<std::size_t>(tokens, static_cast<std::size_t>(INT32_MAX))), ms,
             FormatStatsDetail(event, snap), StatsToFields(snap));
    }

    static bool AbortCallback(void* data) {
        auto* self = static_cast<Impl*>(data);
        if (self->abort_requested.load(std::memory_order_relaxed)) return true;
        if (self->active_cancel != nullptr && *self->active_cancel && (*self->active_cancel)()) {
            self->abort_requested.store(true, std::memory_order_relaxed);
            return true;
        }
        if (self->batch_abort_fn && self->batch_abort_fn()) {
            self->abort_requested.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    int32_t RunDecode(llama_context* c, llama_batch b, Status* err_out = nullptr) const {
        return RunBoundBackendDecode(owner.load(std::memory_order_acquire),
                                     [&] { return TryDecode(c, b, err_out); });
    }
    int32_t RunEncode(llama_context* c, llama_batch b, Status* err_out = nullptr) const {
        return RunBoundBackendDecode(owner.load(std::memory_order_acquire),
                                     [&] { return TryEncode(c, b, err_out); });
    }
    [[nodiscard]] bool HasBoundDeviceFault() const {
        const LlamaCppBackend* self = owner.load(std::memory_order_acquire);
        return HasBoundBackendDeviceTracker(self) && !CheckBoundBackendDeviceHealth(self).ok();
    }

    // Snapshots an evicted VRAM slot's sequence state into the bounded L2
    // host-RAM Radix prefix cache (strictly enforcing LRU eviction BEFORE
    // allocating the state buffer).
    void SnapshotSlotToL2(std::size_t slot_idx, llama_seq_id slot_id) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        (void)kv_hint_receiver.Tick();
        DrainPendingL2HintRevokes();
#endif
        if (!radix_cache.enabled() || ctx == nullptr || slot_idx >= slots.size()) return;
        (void)radix_cache.PurgeExpiredSoftLeases();
        const auto& stoks = slots[slot_idx].tokens;
        if (stoks.size() < kMinL2SnapshotTokens) return;

        llama_memory_t mem = llama_get_memory(ctx);
        if (mem == nullptr) return;
        const int64_t kv_len = llama_memory_seq_pos_max(mem, slot_id) + 1;
        if (kv_len != static_cast<int64_t>(stoks.size())) return;

        const std::size_t sz = llama_state_seq_get_size(ctx, slot_id);
        if (sz == 0) return;

        std::size_t dft_sz = 0;
        std::size_t pending_bytes = 0;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        bool capture_mtp = false;
        if (ctx_dft != nullptr && slot_idx < slot_mtp_synced.size() && slot_mtp_synced[slot_idx]) {
            if (!mtp_mem_shared && slot_idx < mtp_deferred.size() && mtp_deferred[slot_idx].pending) {
                if (!MtpFlushDeferred(slot_id)) {
                    slot_mtp_synced[slot_idx] = false;
                }
            }
            if (slot_mtp_synced[slot_idx]) {
                if (!mtp_mem_shared) {
                    const int64_t dft_len = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot_id) + 1;
                    if (dft_len == kv_len) {
                        dft_sz = llama_state_seq_get_size(ctx_dft, slot_id);
                        capture_mtp = (dft_sz > 0);
                    }
                } else {
                    capture_mtp = true;
                }
                if (capture_mtp && slot_idx < mtp_pending_h.size()) {
                    pending_bytes = mtp_pending_h[slot_idx].size() * sizeof(float);
                }
            }
        }
#endif
        if (sz > radix_cache.max_bytes() || dft_sz > radix_cache.max_bytes() - sz ||
            pending_bytes > radix_cache.max_bytes() - sz - dft_sz) {
            return;
        }
        const std::string& session_key = slots[slot_idx].session_key;
        const std::string& cache_scope = slots[slot_idx].cache_scope;
        const std::size_t total_need = sz + dft_sz + pending_bytes;
        const std::size_t used_before = radix_cache.used_bytes();
        if (!radix_cache.ReserveBeforeAlloc(total_need, stoks, session_key, !session_key.empty(), cache_scope)) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
            kv_hint_receiver.OnMemoryPressure(true);
            DrainPendingL2HintRevokes();
#endif
            return;
        }
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        const bool evicted_for_space = radix_cache.used_bytes() < used_before;
        if (evicted_for_space) {
            kv_hint_receiver.OnMemoryPressure(true);
            DrainPendingL2HintRevokes();
        }
#else
        (void)used_before;
#endif

        RadixCacheEntry entry;
        entry.state_blob.resize(sz);
        const std::size_t written = TryStateSeqGetData(ctx, entry.state_blob.data(), sz, slot_id);
        if (written == 0 || written > sz) return;
        entry.state_blob.resize(written);
        entry.state_blob.shrink_to_fit();

#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (capture_mtp) {
            if (dft_sz > 0 && ctx_dft != nullptr) {
                entry.dft_state_blob.resize(dft_sz);
                const std::size_t dw =
                    TryStateSeqGetData(ctx_dft, entry.dft_state_blob.data(), dft_sz, slot_id);
                if (dw > 0 && dw <= dft_sz) {
                    entry.dft_state_blob.resize(dw);
                    entry.dft_state_blob.shrink_to_fit();
                } else {
                    entry.dft_state_blob.clear();
                    capture_mtp = false;
                }
            }
            if (capture_mtp && slot_idx < mtp_pending_h.size()) {
                entry.mtp_pending_h = mtp_pending_h[slot_idx];
            }
        }
#endif
        entry.session_key = session_key;
        entry.request_soft_lease = !session_key.empty();
        entry.estimated_recompute_ms = radix_cache.restore_cost_gate().PredictRecomputeMs(stoks.size());
        const std::size_t inserted_bytes =
            entry.state_blob.size() + entry.dft_state_blob.size() +
            entry.mtp_pending_h.size() * sizeof(float);
        bool published_verified_fg = false;
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        if (session_key.empty()) {
            kv_hint::Binding matched_binding{};
            if (kv_hint_receiver.TryFindUnconsumedForegroundBinding(cache_scope, stoks, matched_binding)) {
                if (LlamaCppBackend* ow = owner.load(std::memory_order_acquire); ow != nullptr) {
                    KvPrefixHintBinding pub{};
                    pub.owner = {matched_binding.owner.principal, matched_binding.owner.scope,
                                 matched_binding.owner.model, matched_binding.owner.tokenizer,
                                 matched_binding.owner.chat_template};
                    pub.calibration_sha256 = matched_binding.calibration;
                    pub.prefix_sha256 = matched_binding.prefix;
                    pub.shared_bytes = matched_binding.bytes;
                    pub.selection_epoch = matched_binding.selection;
                    pub.policy_epoch = matched_binding.policy;
                    pub.revision = matched_binding.revision;
                    pub.generation = matched_binding.generation;
                    pub.tokens = matched_binding.tokens;
                    published_verified_fg = ow->PublishVerifiedForegroundPrefix(
                        pub, entry.state_blob, entry.estimated_recompute_ms,
                        entry.dft_state_blob, entry.mtp_pending_h);
                } else {
                    bool mtp_finite = true;
                    for (const float v : entry.mtp_pending_h) {
                        if (!std::isfinite(v)) {
                            mtp_finite = false;
                            break;
                        }
                    }
                    if (mtp_finite) {
                        RadixCacheEntry fg_entry = entry;
                        fg_entry.request_soft_lease = false;
                        published_verified_fg = kv_hint_receiver.StoreResident(matched_binding, std::move(fg_entry));
                    }
                }
            }
        }
#endif
        const bool inserted = radix_cache.Insert(stoks, std::move(entry), cache_scope);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        if (inserted) {
            if (!published_verified_fg && !session_key.empty() && !cache_scope.empty()) {
                (void)DrainAndRegisterResidentFromL2(
                    stoks, session_key, cache_scope, inserted_bytes, /*require_scope_match=*/true);
            }
            if (!evicted_for_space) {
                kv_hint_receiver.OnMemoryPressure(false);
            }
        }
#else
        (void)inserted;
        (void)inserted_bytes;
        (void)published_verified_fg;
#endif
    }

    // Attempts to restore a longer matching prefix from the L2 Radix host-RAM
    // cache directly into `slot_id`. Callers must snapshot any evicted VRAM
    // slot BEFORE calling this so the returned Radix entry pointer stays valid.
    // Sets `out_wiped = true` if VRAM KV for `slot_id` was cleared prior to a
    // failed restore so callers reset `lcp = 0` and slot metadata cleanly.
    bool TryRestoreSlotFromL2(std::size_t slot_idx, llama_seq_id slot_id, std::span<const Token> prompt,
                              std::string_view session_key, std::size_t min_beat_lcp, std::size_t& out_lcp,
                              bool& out_mtp_synced, bool& out_wiped, std::string_view cache_scope = {}) {
        out_lcp = 0;
        out_mtp_synced = false;
        out_wiped = false;
        if (!radix_cache.enabled() || ctx == nullptr || prompt.size() <= 1) return false;
        (void)radix_cache.PurgeExpiredSoftLeases();
        const std::size_t max_reuse = prompt.size() - 1;
        const bool direct_trim_allowed =
            (architecture == sonder::inference::ModelArchitecture::attention_only) && !swa_compact_active;
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
        const bool can_host_ckpt_trim =
            !direct_trim_allowed && checkpoint_host_tier.enabled() && (PartialCheckpointFlags() != 0);
#else
        const bool can_host_ckpt_trim = false;
#endif
        PinnedRadixLookup trimmed_hit;
        PinnedRadixLookup exact_hit;
        std::vector<std::uint8_t> host_ckpt_state;
        std::vector<float> host_ckpt_pending_h;
        std::size_t host_ckpt_tokens = 0;

        if (direct_trim_allowed || can_host_ckpt_trim) {
            trimmed_hit = radix_cache.LookupAndPin(prompt, max_reuse, /*allow_trim=*/true, session_key, cache_scope);
            if (!direct_trim_allowed && trimmed_hit.found() &&
                trimmed_hit.state_tokens() > trimmed_hit.matched_tokens()) {
                if (const auto ckpt = checkpoint_host_tier.Lookup(prompt, trimmed_hit.matched_tokens(), cache_scope);
                    ckpt.has_value() && ckpt->state != nullptr && ckpt->n_tokens > 0) {
                    host_ckpt_tokens = ckpt->n_tokens;
                    // Copy before any slot wipe/spill can mutate checkpoint_host_tier.
                    host_ckpt_state = *ckpt->state;
                    if (ckpt->pending_h != nullptr) host_ckpt_pending_h = *ckpt->pending_h;
                }
                exact_hit = radix_cache.LookupAndPin(prompt, max_reuse, /*allow_trim=*/false, session_key, cache_scope);
            }
        } else {
            exact_hit = radix_cache.LookupAndPin(prompt, max_reuse, /*allow_trim=*/false, session_key, cache_scope);
        }

        const L2CheckpointRestorePlan restore_plan = ChooseL2RestorePlan(
            direct_trim_allowed, min_beat_lcp, kMinL2RestoreGainTokens,
            trimmed_hit.found() ? trimmed_hit.matched_tokens() : 0u,
            trimmed_hit.found() ? trimmed_hit.state_tokens() : 0u, host_ckpt_tokens,
            exact_hit.found() ? exact_hit.matched_tokens() : 0u);
        if (restore_plan.target_tokens == 0u) {
            if (!direct_trim_allowed && can_host_ckpt_trim && trimmed_hit.found() &&
                trimmed_hit.state_tokens() > trimmed_hit.matched_tokens() && host_ckpt_tokens == 0u) {
                checkpoint_stats.OnMiss();
                SyncCheckpointStats();
            }
            return false;
        }

        PinnedRadixLookup hit;
        if (restore_plan.use_exact_l2) {
            trimmed_hit.Release();
            hit = std::move(exact_hit);
        } else {
            exact_hit.Release();
            hit = std::move(trimmed_hit);
        }
        const RadixCacheEntry* entry = hit.entry();
        if (!hit.found() || entry == nullptr) return false;
        // Wave-15M Rank #2: renew active session's soft lease on live prefix-cache reuse.
        if (!session_key.empty() && hit.matched_tokens() > 0u && hit.matched_tokens() <= prompt.size()) {
            (void)radix_cache.RefreshSoftLease(prompt.subspan(0u, hit.matched_tokens()),
                                               session_key, /*ttl_ms=*/0u, cache_scope);
        }
        const std::size_t target_tokens = restore_plan.target_tokens;

        // Measured restore-vs-recompute cost gate: skip host L2 restore BEFORE
        // wiping VRAM whenever predicted restore transfer/deserialization cost
        // meets or exceeds estimated prefill recomputation cost for the net gain.
        const std::size_t gain_tokens = target_tokens - min_beat_lcp;
        std::size_t restore_payload_bytes = entry->state_blob.size();
        if (restore_plan.apply_host_ckpt) {
            restore_payload_bytes += host_ckpt_state.size();
        }
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr && !mtp_mem_shared) {
            restore_payload_bytes += entry->dft_state_blob.size();
        }
#endif
        if (!radix_cache.restore_cost_gate().should_restore(gain_tokens, restore_payload_bytes)) {
            return false;
        }

        llama_memory_t mem = llama_get_memory(ctx);
        if (mem == nullptr) return false;
        const auto restore_start = Clock::now();
        out_wiped = true;
        llama_memory_seq_rm(mem, slot_id, -1, -1);
        ResetSwaSlot(slot_idx);
        ClearSlotCheckpoints(slot_idx, /*spill_to_host=*/true);

        const std::size_t read = TryStateSeqSetData(ctx, entry->state_blob.data(),
                                                    entry->state_blob.size(), slot_id);
        if (read == 0) {
            llama_memory_seq_rm(mem, slot_id, -1, -1);
            ResetSwaSlot(slot_idx);
            return false;
        }
        AdvanceSwaSlot(slot_idx, mem, slot_id, static_cast<std::uint64_t>(hit.state_tokens()));
        if (hit.state_tokens() > target_tokens) {
            if (restore_plan.apply_host_ckpt) {
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                const llama_state_seq_flags flags = PartialCheckpointFlags();
                const std::size_t ckpt_read =
                    flags != 0 ? TryStateSeqSetDataExt(ctx, host_ckpt_state.data(), host_ckpt_state.size(),
                                                              slot_id, flags)
                               : 0u;
                if (ckpt_read == 0u ||
                    !llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(target_tokens), -1)) {
                    llama_memory_seq_rm(mem, slot_id, -1, -1);
                    ResetSwaSlot(slot_idx);
                    checkpoint_stats.OnMiss();
                    SyncCheckpointStats();
                    return false;
                }
#else
                llama_memory_seq_rm(mem, slot_id, -1, -1);
                ResetSwaSlot(slot_idx);
                return false;
#endif
            } else {
                const bool swa_ok = CheckSwaRollback(slot_idx, mem, slot_id, static_cast<std::uint64_t>(target_tokens));
                if (!swa_ok || !llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(target_tokens), -1)) {
                    llama_memory_seq_rm(mem, slot_id, -1, -1);
                    ResetSwaSlot(slot_idx);
                    return false;
                }
            }
        }
        const int64_t restored_len = llama_memory_seq_pos_max(mem, slot_id) + 1;
        if (restored_len != static_cast<int64_t>(target_tokens)) {
            llama_memory_seq_rm(mem, slot_id, -1, -1);
            ResetSwaSlot(slot_idx);
            if (restore_plan.apply_host_ckpt) {
                checkpoint_stats.OnMiss();
                SyncCheckpointStats();
            }
            return false;
        }
        // Observe backend pos_min after any trim while preserving the monotonic
        // watermark established from `hit.state_tokens()`.
        AdvanceSwaSlot(slot_idx, mem, slot_id, static_cast<std::uint64_t>(target_tokens));

#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr && slot_idx < mtp_pending_h.size()) {
            mtp_deferred[slot_idx].Clear();
            std::fill(mtp_pending_h[slot_idx].begin(), mtp_pending_h[slot_idx].end(), 0.0F);
            if (slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[slot_idx] = -1;
            const auto restore_pending_h = [&]() {
                if (restore_plan.apply_host_ckpt && host_ckpt_pending_h.size() == mtp_pending_h[slot_idx].size()) {
                    mtp_pending_h[slot_idx] = host_ckpt_pending_h;
                    if (slot_idx < slot_mtp_pending_h_pos.size()) {
                        slot_mtp_pending_h_pos[slot_idx] = static_cast<int64_t>(target_tokens);
                    }
                } else if (hit.state_tokens() == target_tokens &&
                           entry->mtp_pending_h.size() == mtp_pending_h[slot_idx].size()) {
                    mtp_pending_h[slot_idx] = entry->mtp_pending_h;
                    if (slot_idx < slot_mtp_pending_h_pos.size()) {
                        slot_mtp_pending_h_pos[slot_idx] = static_cast<int64_t>(target_tokens);
                    }
                }
            };
            if (mtp_mem_shared) {
                restore_pending_h();
                out_mtp_synced = true;
            } else if (!entry->dft_state_blob.empty()) {
                llama_memory_t mem_dft = llama_get_memory(ctx_dft);
                llama_memory_seq_rm(mem_dft, slot_id, -1, -1);
                const std::size_t dr = TryStateSeqSetData(ctx_dft, entry->dft_state_blob.data(),
                                                          entry->dft_state_blob.size(), slot_id);
                bool dft_ok = (dr > 0);
                if (dft_ok && hit.state_tokens() > target_tokens) {
                    dft_ok = llama_memory_seq_rm(mem_dft, slot_id, static_cast<llama_pos>(target_tokens), -1);
                }
                if (dft_ok && llama_memory_seq_pos_max(mem_dft, slot_id) + 1 == restored_len) {
                    restore_pending_h();
                    out_mtp_synced = true;
                } else {
                    llama_memory_seq_rm(mem_dft, slot_id, -1, -1);
                    out_mtp_synced = false;
                }
            } else {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, -1, -1);
                out_mtp_synced = false;
            }
            if (slot_idx < slot_mtp_synced.size()) {
                slot_mtp_synced[slot_idx] = out_mtp_synced;
            }
        }
#endif
        const double restore_ms = MsSince(restore_start);
        if (restore_plan.apply_host_ckpt) {
            checkpoint_stats.OnHit(CheckpointTier::kHost, target_tokens);
            SyncCheckpointStats();
            EmitPrefixCheckpoint("hit_host_l2", target_tokens, restore_ms);
        }
        radix_cache.ObserveRestore(hit, restore_payload_bytes, restore_ms);
        out_lcp = target_tokens;
        return true;
    }

    [[nodiscard]] static bool ShouldCollectTelemetryCandidates(const SamplingParams& sp, std::uint64_t ordinal,
                                                               std::uint32_t emitted) noexcept {
        if (sp.telemetry_top_k <= 0) return false;
        if (sp.telemetry_candidates_max_events > 0u && emitted >= sp.telemetry_candidates_max_events) {
            return false;
        }
        const std::uint32_t stride = sp.telemetry_candidates_stride == 0u ? 1u : sp.telemetry_candidates_stride;
        return (ordinal % static_cast<std::uint64_t>(stride)) == 0u;
    }

    void PopulateTelemetryFromPreSampling(const float* logits, int32_t n_vocab, Token tok, const SamplingParams& sp,
                                          TokenLogprobInfo& out, bool want_candidates = true) {
        if (logits == nullptr || tok == LLAMA_TOKEN_NULL) return;
        const std::int32_t telemetry_k = want_candidates ? sp.telemetry_top_k : 0;
        const std::int32_t req_k = std::max(sp.top_logprobs, telemetry_k);
        TokenLogprobInfo full =
            ComputeTokenLogprobs(std::span<const float>(logits, static_cast<std::size_t>(n_vocab)), tok, req_k);
        if (sp.telemetry_top_k > 0) {
            full.sampled_prob = BuildPreSamplingProbInfo(full, tok, sp.telemetry_top_k, want_candidates);
        }
        const std::size_t caller_k = sp.top_logprobs > 0 ? static_cast<std::size_t>(sp.top_logprobs) : 0u;
        if (full.top_logprobs.size() > caller_k) {
            full.top_logprobs.resize(caller_k);
        }
        full.has_cplm_copy_gate = out.has_cplm_copy_gate;
        full.cplm_copy_gate = out.cplm_copy_gate;
        full.has_cplm_telemetry = out.has_cplm_telemetry;
        full.cplm_lex_format = out.cplm_lex_format;
        full.cplm_lex_resident_bytes = out.cplm_lex_resident_bytes;
        full.cplm_novel_lex_alpha = out.cplm_novel_lex_alpha;
        full.cplm_support_tilt = out.cplm_support_tilt;
        full.cplm_dirichlet_lam_bi = out.cplm_dirichlet_lam_bi;
        full.cplm_touched_vocab = out.cplm_touched_vocab;
        out = std::move(full);
    }

    void PopulateTelemetryFromCandidates(const llama_token_data_array& cur_p, bool has_probs, Token tok,
                                         std::int32_t telemetry_top_k, TokenLogprobInfo& out,
                                         bool want_candidates = true) {
        if (telemetry_top_k <= 0 || tok == LLAMA_TOKEN_NULL || cur_p.data == nullptr || cur_p.size == 0) {
            return;
        }
        // O(1) fast path when the dist sampler already normalized probabilities
        // and this token is stride-skipped or past token_candidates_max_events.
        if (has_probs && !want_candidates && cur_p.selected >= 0 &&
            static_cast<std::size_t>(cur_p.selected) < cur_p.size && cur_p.data[cur_p.selected].id == tok) {
            const float p = cur_p.data[cur_p.selected].p;
            if (std::isfinite(p) && p >= 0.0F) {
                out.sampled_prob.valid = true;
                out.sampled_prob.probability = std::clamp(p, 0.0F, 1.0F);
                out.sampled_prob.post_sampling = true;
                out.sampled_prob.candidates.clear();
            }
            return;
        }
        telemetry_candidates_scratch.resize(cur_p.size);
        for (std::size_t i = 0; i < cur_p.size; ++i) {
            telemetry_candidates_scratch[i] =
                CandidateLogitProb{cur_p.data[i].id, cur_p.data[i].logit, cur_p.data[i].p};
        }
        out.sampled_prob = ComputePostSamplingProbInfo(telemetry_candidates_scratch, has_probs, tok, telemetry_top_k,
                                                       want_candidates);
    }

    // Samples one token at `batch_idx` using GPU backend sampling when active,
    // fast grammar-based rejection sampling when a GBNF grammar is active, and
    // optionally computes exact log-softmax logprob + top-K from raw logits
    // and/or post-sampling telemetry probabilities.
    bool SyncCplmPrefillChunk(std::size_t slot_idx, int32_t batch_start, int32_t count,
                              std::span<const Token> prompt_slice, std::string* err_out = nullptr) noexcept {
        if (cplm_head == nullptr) return true;
        if (slot_idx >= cplm_sessions.size() || static_cast<std::size_t>(count) != prompt_slice.size()) {
            if (err_out != nullptr) *err_out = "CPLM prefill sync slot/count mismatch";
            return false;
        }
        try {
            for (int32_t j = 0; j < count; ++j) {
                const float* h = llama_get_embeddings_ith(ctx, batch_start + j);
                if (h == nullptr) {
                    if (err_out != nullptr) *err_out = "CPLM prefill hidden state missing (llama_get_embeddings_ith)";
                    return false;
                }
                if (!cplm_sessions[slot_idx].Append(*cplm_head, h, prompt_slice[static_cast<std::size_t>(j)],
                                                    cplm_ws.q_sym.data(), cplm_ws.q_ind.data(), err_out, &cplm_ws)) {
                    return false;
                }
            }
            RecordCplmPointerKeyBytes(static_cast<std::uint64_t>(cplm_sessions[slot_idx].pointer_key_bytes()));
            return true;
        } catch (const std::exception& ex) {
            if (err_out != nullptr) *err_out = ex.what();
            return false;
        } catch (...) {
            if (err_out != nullptr) *err_out = "unexpected exception during CPLM prefill sync";
            return false;
        }
    }

    const float* ResolveLogitsOrCplmAt(int32_t batch_idx, int32_t n_vocab,
                                       std::size_t cplm_slot_idx,
                                       std::optional<Token> cplm_append_tok,
                                       TokenLogprobInfo* out_logprob) noexcept {
        const float* base_logits = llama_get_logits_ith(ctx, batch_idx);
        if (cplm_head == nullptr) {
            return base_logits;
        }
        last_cplm_error.clear();
        if (base_logits == nullptr) {
            last_cplm_error = "CPLM base logits missing";
            return nullptr;
        }
        if (cplm_slot_idx >= cplm_sessions.size()) {
            last_cplm_error = "CPLM invalid slot index";
            return nullptr;
        }
        const float* h = llama_get_embeddings_ith(ctx, batch_idx);
        if (h == nullptr) {
            last_cplm_error = "CPLM hidden state missing (llama_get_embeddings_ith)";
            return nullptr;
        }
        try {
            const std::size_t v = static_cast<std::size_t>(n_vocab);
            if (cplm_lp_scratch.size() != v) {
                cplm_lp_scratch.resize(v);
            }
            const float* lm_mean_ptr = cplm_head->config().use_pmi_prior ? cplm_lm_w_mean.data() : nullptr;
            CplmScoreResult cplm_res{};
            bool ok = false;
            if (cplm_append_tok.has_value()) {
                ok = cplm_head->Score(cplm_sessions[cplm_slot_idx], cplm_ws, h, *cplm_append_tok,
                                      base_logits, lm_mean_ptr, cplm_final_logit_softcap,
                                      cplm_lp_scratch.data(), cplm_res, /*commit_to_session=*/true, &last_cplm_error);
            } else {
                ok = cplm_head->ScoreLast(cplm_sessions[cplm_slot_idx], cplm_ws, h,
                                          base_logits, lm_mean_ptr, cplm_final_logit_softcap,
                                          cplm_lp_scratch.data(), cplm_res, &last_cplm_error);
            }
            if (!ok) {
                return nullptr;
            }
            RecordCplmPointerKeyBytes(static_cast<std::uint64_t>(cplm_sessions[cplm_slot_idx].pointer_key_bytes()));
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
            cplm_last_score = cplm_res;
            if (cplm_slot_idx < tree_prior.size() && tree_prior[cplm_slot_idx].enabled) {
                tree_prior[cplm_slot_idx].Save(cplm_sessions[cplm_slot_idx], cplm_ws, cplm_res, cplm_lp_scratch);
            }
#endif
            if (out_logprob != nullptr) {
                out_logprob->has_cplm_copy_gate = true;
                out_logprob->cplm_copy_gate = cplm_res.copy_gate;
                out_logprob->has_cplm_telemetry = true;
                out_logprob->cplm_lex_format = cplm_head->lex_format();
                out_logprob->cplm_lex_resident_bytes = static_cast<std::uint64_t>(cplm_head->LexicalResidentBytes());
                out_logprob->cplm_novel_lex_alpha = cplm_res.novel_lex_alpha;
                out_logprob->cplm_support_tilt = cplm_res.support_tilt_delta;
                out_logprob->cplm_dirichlet_lam_bi = cplm_res.dirichlet_lam_bi;
                out_logprob->cplm_touched_vocab = static_cast<std::uint64_t>(cplm_res.touched_vocab);
            }
            return cplm_lp_scratch.data();
        } catch (const std::exception& ex) {
            last_cplm_error = ex.what();
            return nullptr;
        } catch (...) {
            last_cplm_error = "unexpected exception during CPLM scoring";
            return nullptr;
        }
    }

    Token SampleTokenAt(int32_t batch_idx, const SamplingParams& sp, llama_sampler* sampler,
                        llama_sampler* grammar_sampler, bool gpu_sampled, int32_t n_vocab,
                        TokenLogprobInfo* out_logprob, bool want_telemetry_candidates = true,
                        std::size_t cplm_slot_idx = kNoCplmSlot,
                        std::optional<Token> cplm_append_tok = std::nullopt) {
        if (out_logprob != nullptr) *out_logprob = {};
        const bool cplm_active = (cplm_head != nullptr);
        const bool want_telemetry = !sp.compute_logprobs && sp.telemetry_top_k > 0 && out_logprob != nullptr;
        Token tok = LLAMA_TOKEN_NULL;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
        if (!cplm_active && gpu_sampled && !sp.compute_logprobs && sp.telemetry_top_k <= 0 &&
            grammar_sampler == nullptr) {
            tok = llama_get_sampled_token_ith(ctx, batch_idx);
            if (tok != LLAMA_TOKEN_NULL) {
                if (!TryAcceptSampler(sampler, tok)) return LLAMA_TOKEN_NULL;
                return tok;
            }
        }
#else
        (void)gpu_sampled;
#endif
        if (cplm_active) {
            const float* logits = ResolveLogitsOrCplmAt(batch_idx, n_vocab, cplm_slot_idx, cplm_append_tok, out_logprob);
            if (logits == nullptr) {
                return LLAMA_TOKEN_NULL;
            }
            auto& cand = grammar_candidates;
            cand.resize(static_cast<std::size_t>(n_vocab));
            for (int32_t v = 0; v < n_vocab; ++v) {
                cand[static_cast<std::size_t>(v)] = llama_token_data{v, logits[v], 0.0F};
            }
            llama_token_data_array cur_p{cand.data(), cand.size(), -1, false};
            if (grammar_sampler == nullptr) {
                if (!TryApplySampler(sampler, &cur_p)) return LLAMA_TOKEN_NULL;
                if (cur_p.selected < 0 || static_cast<std::size_t>(cur_p.selected) >= cur_p.size) {
                    return LLAMA_TOKEN_NULL;
                }
                tok = cur_p.data[cur_p.selected].id;
                if (!TryAcceptSampler(sampler, tok)) return LLAMA_TOKEN_NULL;
                if (sp.compute_logprobs && out_logprob != nullptr) {
                    PopulateTelemetryFromPreSampling(logits, n_vocab, tok, sp, *out_logprob, want_telemetry_candidates);
                } else if (want_telemetry) {
                    PopulateTelemetryFromCandidates(cur_p, /*has_probs=*/sp.temperature > 0.0F, tok,
                                                    sp.telemetry_top_k, *out_logprob, want_telemetry_candidates);
                }
                return tok;
            }
            if (!TryApplyGrammar(grammar_sampler, &cur_p)) return LLAMA_TOKEN_NULL;
            if (!TryApplySampler(sampler, &cur_p)) return LLAMA_TOKEN_NULL;
            if (cur_p.selected < 0 || static_cast<std::size_t>(cur_p.selected) >= cur_p.size ||
                !std::isfinite(cur_p.data[cur_p.selected].logit)) {
                return LLAMA_TOKEN_NULL;
            }
            tok = cur_p.data[cur_p.selected].id;
            if (!TryAcceptGrammar(grammar_sampler, tok)) return LLAMA_TOKEN_NULL;
            if (!TryAcceptSampler(sampler, tok)) return LLAMA_TOKEN_NULL;
            if (sp.compute_logprobs && out_logprob != nullptr) {
                PopulateTelemetryFromPreSampling(logits, n_vocab, tok, sp, *out_logprob, want_telemetry_candidates);
            } else if (want_telemetry) {
                PopulateTelemetryFromCandidates(cur_p, /*has_probs=*/sp.temperature > 0.0F, tok,
                                                sp.telemetry_top_k, *out_logprob, want_telemetry_candidates);
            }
            return tok;
        }
        if (grammar_sampler == nullptr) {
            if (want_telemetry) {
                if (const float* logits = llama_get_logits_ith(ctx, batch_idx); logits != nullptr) {
                    auto& cand = grammar_candidates;
                    cand.resize(static_cast<std::size_t>(n_vocab));
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        cand[static_cast<std::size_t>(v)] = llama_token_data{v, logits[v], 0.0F};
                    }
                    llama_token_data_array cur_p{cand.data(), cand.size(), -1, false};
                    if (!TryApplySampler(sampler, &cur_p)) return LLAMA_TOKEN_NULL;
                    if (cur_p.selected < 0 || static_cast<std::size_t>(cur_p.selected) >= cur_p.size) {
                        return LLAMA_TOKEN_NULL;
                    }
                    tok = cur_p.data[cur_p.selected].id;
                    if (!TryAcceptSampler(sampler, tok)) return LLAMA_TOKEN_NULL;
                    PopulateTelemetryFromCandidates(cur_p, /*has_probs=*/sp.temperature > 0.0F, tok,
                                                    sp.telemetry_top_k, *out_logprob, want_telemetry_candidates);
                    return tok;
                }
            }
            // Wave-15M Seam 3: live owned Q8_0 lm_head summary fast-path (when eligible & bound).
            const bool non_finite_sampler =
                !std::isfinite(sp.temperature) ||
                !std::isfinite(sp.top_p) ||
                !std::isfinite(sp.min_p) ||
                !std::isfinite(sp.typical_p) ||
                !std::isfinite(sp.repeat_penalty) ||
                !std::isfinite(sp.presence_penalty) ||
                !std::isfinite(sp.frequency_penalty);
            const bool unsupported_sampler_filter =
                non_finite_sampler ||
                grammar_sampler != nullptr ||
                !sp.logit_bias.empty() ||
                sp.repeat_penalty != 1.0F ||
                sp.presence_penalty != 0.0F ||
                sp.frequency_penalty != 0.0F ||
                (sp.temperature > 0.0F &&
                 (sp.top_k > 0 || sp.top_p < 1.0F || sp.min_p > 0.0F || sp.typical_p < 1.0F));
            std::shared_ptr<const OwnedQ8LmHeadSnapshot> head_snap;
            {
                std::lock_guard<std::mutex> lk(owned_q8_lm_head_mu);
                head_snap = owned_q8_lm_head;
            }
            if (head_snap && !want_telemetry && !sp.compute_logprobs && !unsupported_sampler_filter) {
                std::int32_t fused_id = -1;
                bool used_fused = false;
                const bool ok_summary = RunOwnedLogitsSummary(
                    /*is_q8_0_head=*/true,
                    /*wants_full_logits=*/false,
                    /*wants_logprobs=*/false,
                    /*has_unsupported_filter=*/false,
                    head_snap->q8_weights.data(), head_snap->weight_blocks,
                    head_snap->hidden_acts.data(), head_snap->act_blocks,
                    head_snap->vocab, head_snap->blocks,
                    /*batch=*/1, sp.temperature, /*compute_lse=*/false,
                    head_snap->threads, &fused_id, nullptr,
                    [&]() -> bool {
                        tok = TrySampleToken(sampler, ctx, batch_idx);
                        return tok != LLAMA_TOKEN_NULL;
                    },
                    &used_fused);
                if (ok_summary && used_fused) {
                    if (fused_id >= 0 && fused_id < n_vocab) {
                        if (sampler != nullptr && !TryAcceptSampler(sampler, fused_id)) {
                            return LLAMA_TOKEN_NULL;
                        }
                        return fused_id;
                    }
                    // Fused path produced an out-of-range token ID: fall back to standard sampling.
                    return TrySampleToken(sampler, ctx, batch_idx);
                }
                if (ok_summary) {
                    return tok;
                }
                return LLAMA_TOKEN_NULL;
            }
            tok = TrySampleToken(sampler, ctx, batch_idx);
            if (tok != LLAMA_TOKEN_NULL && sp.compute_logprobs && out_logprob != nullptr) {
                if (const float* logits = llama_get_logits_ith(ctx, batch_idx); logits != nullptr) {
                    PopulateTelemetryFromPreSampling(logits, n_vocab, tok, sp, *out_logprob, want_telemetry_candidates);
                }
            }
            return tok;
        }

        const float* logits = llama_get_logits_ith(ctx, batch_idx);
        if (logits == nullptr) {
            return LLAMA_TOKEN_NULL;
        }
        const bool pure_greedy =
            sp.temperature <= 0.0F && sp.logit_bias.empty() && sp.repeat_penalty == 1.0F &&
            sp.presence_penalty == 0.0F && sp.frequency_penalty == 0.0F;

        // 1. Sample candidate token without mutating sampler penalty history.
        llama_token_data_array cur_p_step1{nullptr, 0, -1, false};
        if (pure_greedy && !want_telemetry) {
            int32_t best = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float val = logits[v];
                if (std::isfinite(val) && (best < 0 || val > best_val)) {
                    best_val = val;
                    best = v;
                }
            }
            if (best < 0) return LLAMA_TOKEN_NULL;
            tok = best;
        } else {
            auto& cand = grammar_candidates;
            cand.resize(static_cast<std::size_t>(n_vocab));
            for (int32_t v = 0; v < n_vocab; ++v) {
                cand[static_cast<std::size_t>(v)] = llama_token_data{v, logits[v], 0.0F};
            }
            cur_p_step1 = llama_token_data_array{cand.data(), cand.size(), -1, false};
            if (!TryApplySampler(sampler, &cur_p_step1)) return LLAMA_TOKEN_NULL;
            if (cur_p_step1.selected < 0 || static_cast<std::size_t>(cur_p_step1.selected) >= cur_p_step1.size) {
                return LLAMA_TOKEN_NULL;
            }
            tok = cur_p_step1.data[cur_p_step1.selected].id;
        }

        // 2. Test ONLY the 1 candidate token against the GBNF grammar.
        llama_token_data single{tok, 1.0F, 0.0F};
        llama_token_data_array single_arr{&single, 1, -1, false};
        if (!TryApplyGrammar(grammar_sampler, &single_arr)) return LLAMA_TOKEN_NULL;
        if (std::isfinite(single.logit)) {
            if (!TryAcceptGrammar(grammar_sampler, tok)) return LLAMA_TOKEN_NULL;
            if (!TryAcceptSampler(sampler, tok)) return LLAMA_TOKEN_NULL;
            if (sp.compute_logprobs && out_logprob != nullptr) {
                PopulateTelemetryFromPreSampling(logits, n_vocab, tok, sp, *out_logprob, want_telemetry_candidates);
            } else if (want_telemetry) {
                PopulateTelemetryFromCandidates(cur_p_step1, /*has_probs=*/sp.temperature > 0.0F, tok,
                                                sp.telemetry_top_k, *out_logprob, want_telemetry_candidates);
            }
            return tok;
        }

        // 3. Rare rejection fallback: mask full vocabulary with GBNF, then resample.
        auto& cand = grammar_candidates;
        cand.resize(static_cast<std::size_t>(n_vocab));
        for (int32_t v = 0; v < n_vocab; ++v) {
            cand[static_cast<std::size_t>(v)] = llama_token_data{v, logits[v], 0.0F};
        }
        llama_token_data_array cur_p{cand.data(), cand.size(), -1, false};
        if (!TryApplyGrammar(grammar_sampler, &cur_p)) return LLAMA_TOKEN_NULL;
        if (!TryApplySampler(sampler, &cur_p)) return LLAMA_TOKEN_NULL;
        if (cur_p.selected < 0 || static_cast<std::size_t>(cur_p.selected) >= cur_p.size ||
            !std::isfinite(cur_p.data[cur_p.selected].logit)) {
            return LLAMA_TOKEN_NULL;
        }
        tok = cur_p.data[cur_p.selected].id;
        if (!TryAcceptGrammar(grammar_sampler, tok)) return LLAMA_TOKEN_NULL;
        if (!TryAcceptSampler(sampler, tok)) return LLAMA_TOKEN_NULL;
        if (sp.compute_logprobs && out_logprob != nullptr) {
            PopulateTelemetryFromPreSampling(logits, n_vocab, tok, sp, *out_logprob, want_telemetry_candidates);
        } else if (want_telemetry) {
            PopulateTelemetryFromCandidates(cur_p, /*has_probs=*/sp.temperature > 0.0F, tok, sp.telemetry_top_k,
                                            *out_logprob, want_telemetry_candidates);
        }
        return tok;
    }

    // Extracts the post-processor target probability distribution `p` at
    // `batch_idx` (applying grammar mask + all non-terminal sampler stages in
    // `sampler`, without invoking the terminal dist/greedy selector). Used
    // only when opt-in `StochasticRejection` activates with real proposal probs.
    // When `sp.temperature <= 0` and `out_greedy_telemetry` is provided, also
    // populates post-processor softmax telemetry (matching non-speculative greedy
    // semantics instead of the one-hot verification target).
    bool ExtractPostProcessorTargetProbs(int32_t batch_idx, const SamplingParams& sp, llama_sampler* sampler,
                                         llama_sampler* grammar_sampler, int32_t n_vocab,
                                         std::vector<double>& out_probs,
                                         SampledProbInfo* out_greedy_telemetry = nullptr,
                                         bool want_telemetry_candidates = false,
                                         std::size_t cplm_slot_idx = kNoCplmSlot,
                                         std::optional<Token> cplm_append_tok = std::nullopt,
                                         TokenLogprobInfo* out_cplm_lp = nullptr) {
        if (out_greedy_telemetry != nullptr) *out_greedy_telemetry = {};
        if (ctx == nullptr || sampler == nullptr || n_vocab <= 0) {
            return false;
        }
        const float* logits =
            (cplm_head != nullptr)
                ? ResolveLogitsOrCplmAt(batch_idx, n_vocab, cplm_slot_idx, cplm_append_tok, out_cplm_lp)
                : llama_get_logits_ith(ctx, batch_idx);
        if (logits == nullptr) {
            return false;
        }
        auto& cand = grammar_candidates;
        cand.resize(static_cast<std::size_t>(n_vocab));
        for (int32_t v = 0; v < n_vocab; ++v) {
            cand[static_cast<std::size_t>(v)] = llama_token_data{v, logits[v], 0.0F};
        }
        llama_token_data_array cur_p{cand.data(), cand.size(), -1, false};
        if (grammar_sampler != nullptr && !TryApplyGrammar(grammar_sampler, &cur_p)) {
            return false;
        }
        const int32_t n_stages = llama_sampler_chain_n(sampler);
        // Apply all processor stages (logit_bias, penalties, top_k, typical_p,
        // top_p, min_p, temp) while skipping the final greedy/dist selector.
        const int32_t n_processors = n_stages > 0 ? (n_stages - 1) : 0;
        for (int32_t s_idx = 0; s_idx < n_processors; ++s_idx) {
            if (llama_sampler* stage = llama_sampler_chain_get(sampler, s_idx); stage != nullptr) {
                if (!TryApplySampler(stage, &cur_p)) return false;
            }
        }
        if (cur_p.size == 0) {
            return false;
        }
        out_probs.assign(static_cast<std::size_t>(n_vocab), 0.0);
        if (sp.temperature <= 0.0F) {
            int32_t best_id = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (std::size_t i = 0; i < cur_p.size; ++i) {
                const llama_token_data& td = cur_p.data[i];
                if (td.id < 0 || td.id >= n_vocab || !std::isfinite(td.logit)) continue;
                if (best_id < 0 || td.logit > best_val) {
                    best_val = td.logit;
                    best_id = td.id;
                }
            }
            if (best_id < 0) return false;
            out_probs[static_cast<std::size_t>(best_id)] = 1.0;
            if (out_greedy_telemetry != nullptr && sp.telemetry_top_k > 0) {
                telemetry_candidates_scratch.resize(cur_p.size);
                for (std::size_t i = 0; i < cur_p.size; ++i) {
                    telemetry_candidates_scratch[i] =
                        CandidateLogitProb{cur_p.data[i].id, cur_p.data[i].logit, cur_p.data[i].p};
                }
                *out_greedy_telemetry = ComputePostSamplingProbInfo(
                    telemetry_candidates_scratch, /*has_probs=*/false, best_id, sp.telemetry_top_k,
                    want_telemetry_candidates);
            }
            return true;
        }

        double max_logit = -std::numeric_limits<double>::infinity();
        bool any_finite = false;
        for (std::size_t i = 0; i < cur_p.size; ++i) {
            const llama_token_data& td = cur_p.data[i];
            if (td.id < 0 || td.id >= n_vocab || !std::isfinite(td.logit)) continue;
            const double val = static_cast<double>(td.logit);
            if (!any_finite || val > max_logit) {
                max_logit = val;
                any_finite = true;
            }
        }
        if (!any_finite) return false;

        double sum_exp = 0.0;
        for (std::size_t i = 0; i < cur_p.size; ++i) {
            const llama_token_data& td = cur_p.data[i];
            if (td.id < 0 || td.id >= n_vocab || !std::isfinite(td.logit)) continue;
            const double w = std::exp(static_cast<double>(td.logit) - max_logit);
            out_probs[static_cast<std::size_t>(td.id)] = w;
            sum_exp += w;
        }
        if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) return false;
        const double inv_sum = 1.0 / sum_exp;
        for (std::size_t i = 0; i < cur_p.size; ++i) {
            const llama_token_data& td = cur_p.data[i];
            if (td.id >= 0 && td.id < n_vocab) {
                out_probs[static_cast<std::size_t>(td.id)] *= inv_sum;
            }
        }
        return true;
    }

#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    struct TreeJob {
        const GenerateRequest& req;
        GenerateResult& result;
        std::mt19937_64& rng;
        tree_spec::Controller& policy;
        llama_sampler* sampler;
        std::size_t index;
        llama_seq_id id;
        int64_t& pos;
        Token& pending;
        std::vector<Token>* history;
        std::function<bool()> cancelled;
        std::function<void()> invalidate;
        std::function<Status(Token, TokenLogprobInfo&&, bool&)> publish;
        std::optional<StopReason> stop{};
        tree_spec::Plan plan{};
        tree_spec::Result path{};
        std::array<TokenLogprobInfo, tree_spec::K + 1> lp{};
        int limit{};
    };

    // The linear verifier indexes a contiguous chain. Its TREE2 overload
    // instead receives the actual children of each visited parent. Never
    // submit two alternative siblings as two successive positions.
    bool VerifySpeculativeBatch(TreeJob& job, tree_spec::LlamaMemory memory, int32_t n_vocab) {
        const auto& sp = job.req.sampling;
        auto& session = cplm_sessions[job.index];
        const auto start = Clock::now();
        int decisions = 0;
        auto step = [&](const tree_spec::Row& row, std::span<const tree_spec::Proposal> raw,
                        bool need, tree_spec::Draw& draw) {
            if (!need || job.cancelled() || decisions >= static_cast<int>(job.lp.size())) return false;
            auto& info = job.lp[static_cast<std::size_t>(decisions++)];
            if (job.plan.count == 1) {
                // Ordinary co-batched peer. Preserve its own sampler stream.
                draw.token = SampleTokenAt(row.batch_index, sp, job.sampler, nullptr, false,
                                           n_vocab, &info, false, job.index, row.token);
                return draw.token != LLAMA_TOKEN_NULL;
            }
            std::array<tree_spec::Proposal, 2> proposal{};
            if (!tree_spec::FilterSiblings(raw, sp.temperature, sp.top_p, proposal)) return false;
            const std::span<const tree_spec::Proposal> q(proposal.data(), raw.size());
            // Extract applies the actual target processor chain, omits the
            // selector, and commits just this row to the selected session.
            if (!ExtractPostProcessorTargetProbs(row.batch_index, sp, job.sampler, nullptr,
                    n_vocab, tree_target, nullptr, false, job.index, row.token, &info)) return false;
#if defined(SONDER_TREE2_PROBE)
            if (tree_spec::observe_row) {
                tree_spec::observe_row(job.id, row, cplm_lp_scratch, tree_target, raw, q);
            }
#endif
            draw = tree_spec::DrawSibling(tree_target, q, sp.temperature == 0.0F, job.rng);
            if (draw.token < 0 || !TryAcceptSampler(job.sampler, draw.token)) return false;
            if (llama_vocab_is_eog(vocab, draw.token)) draw.accepted = false;
            return true;
        };
        job.path = tree_spec::ResolveVerificationAndRollback(job.plan, memory, session, step);
        if (!job.path.ok || job.path.consumed != decisions || job.path.pending < 0) return false;
        if (job.plan.count > 1) {
            job.result.spec_verify_overhead_us +=
                std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        if (slots.size() == 1u && job.path.switched) {
            // Keep Wave-17 dense physical order for a sole public sequence.
            // Never rewrite a shared prefix in a multi-owner context.
            if (!tree_driver.FinalizeCollapsedWinner(ctx, job.plan, job.path)) {
                return false;
            }
        }
        return true;
    }

    // On early stop the target may already have scored several selected
    // rows. Keep exactly the inputs whose tokens were actually published.
    void PublishTree(TreeJob& job, tree_spec::LlamaMemory memory, int64_t capacity) {
        auto& session = cplm_sessions[job.index];
        auto& out = job.result;
        const auto& path = job.path;
        if (job.plan.count > 1) {
            out.spec_verifier_mode = job.req.sampling.temperature > 0.0F
                ? SpeculativeVerificationMode::StochasticRejection
                : SpeculativeVerificationMode::TargetMatch;
            out.effective_spec_method = "cplm-tree2";
            out.draft_identity = "cplm:pointer";
            out.effective_draft_limit = job.limit;
            out.spec_fallback_reason.clear();
            out.draft_tokens += job.plan.count - 1;
            job.policy.Observe(path.consumed - 1, job.plan.count - 1,
                tree_spec::Cost{}(job.plan.count - 1, job.plan.branched()) / tree_spec::Cost::baseline());
        }
        auto commit = [&](Token tok) {
            slots[job.index].tokens.push_back(tok);
            if (job.history) job.history->push_back(tok);
            ++job.pos;
            AdvanceSwaSlot(job.index, memory.mem, job.id, static_cast<std::uint64_t>(job.pos));
        };
        commit(job.pending);
        for (int i = 0; i < path.consumed; ++i) {
            if (job.cancelled()) { job.stop = StopReason::kCancelled; break; }
            const bool bonus = i + 1 == path.consumed;
            const Token tok = bonus ? path.pending :
                job.plan.rows[static_cast<std::size_t>(path.path[static_cast<std::size_t>(i + 1)])].token;
            if (llama_vocab_is_eog(vocab, tok)) { job.stop = StopReason::kEndOfGeneration; break; }
            bool keep = true;
            if (auto status = job.publish(tok, std::move(job.lp[static_cast<std::size_t>(i)]), keep);
                !status.ok()) {
                out.status = std::move(status);
                job.stop = StopReason::kError;
                break;
            }
            if (bonus) job.pending = tok;
            else { commit(tok); ++out.draft_accepted_tokens; }
            if (!keep || job.cancelled()) { job.stop = StopReason::kCancelled; break; }
            if (out.generated_tokens >= job.req.max_new_tokens) { job.stop = StopReason::kMaxTokens; break; }
            if (job.pos >= capacity) { job.stop = StopReason::kContextFull; break; }
        }
        if (session.size() != static_cast<std::size_t>(job.pos)) {
            if (job.index < tree_prior.size()) tree_prior[job.index].length = 0;
            session.Truncate(static_cast<std::size_t>(job.pos));
            if (!memory.rm(job.id, static_cast<int>(job.pos), -1) ||
                !memory.prefix(job.id, static_cast<int>(job.pos))) {
                job.invalidate();
                job.stop = StopReason::kError;
                out.status = Status::Error(ErrorCode::kDecodeFailed, "CPLM unpublished tail cleanup failed");
            }
        }
    }

    // Owner thread only. Reserve one ordinary row for every peer before
    // assigning any speculative rows. False means the original sampler
    // and ordinary decode can still run with untouched history and RNG.
    bool TryTreeBatch(std::span<TreeJob> jobs, int32_t n_vocab, int64_t capacity) {
        const int count = static_cast<int>(slots.size());
        tree_spec::LlamaMemory memory{llama_get_memory(ctx)};
        if (jobs.empty() || jobs.size() > 4u || !memory.mem || capacity <= 1 || capacity > 65536 ||
            tree_prior.size() != slots.size() || !cplm_head || llama_n_seq_max(ctx) < 2u * slots.size() ||
            architecture != sonder::inference::ModelArchitecture::attention_only || swa_window || swa_compact_active) {
            return false;
        }
        const int width = static_cast<int>(jobs.size());
        int max_rows = std::min({batch_cap, static_cast<int>(llama_n_ubatch(ctx)), ctx_outputs_max});
        if (width > 1) {
            if (!options.spec_batch_enabled || jobs.size() > static_cast<std::size_t>(options.spec_batch_max_slots)) {
                return false;
            }
            const int extra = options.spec_batch_max_aggregate_draft_tokens;
            max_rows = std::min(max_rows, width + std::min(extra > 0 ? extra : 16, 2 * width * tree_spec::K));
        }
        if (max_rows <= width || ctx_outputs_max_per_seq < 2) return false;
        BatchClear(batch);
        const tree_spec::Stops stop{cplm_head->config().bos_token_id, LLAMA_TOKEN_NULL};
        const tree_spec::Capacity cap{max_rows, 2, 2 * count, static_cast<int>(capacity), true};
        const bool budget_ctrl_active = cplm_head->tree2_budget_active();
        int left = width;
        for (auto& job : jobs) {
            const auto& req = job.req;
            const auto& sp = req.sampling;
            const int scratch = tree_spec::ScratchId(count, job.id);
            if (scratch < 0 || job.index != static_cast<std::size_t>(job.id) || !job.sampler ||
                job.pos < 1 || job.pos >= capacity || job.result.generated_tokens >= req.max_new_tokens ||
                !memory.prefix(job.id, static_cast<int>(job.pos)) ||
                slots[job.index].tokens.size() != static_cast<std::size_t>(job.pos) ||
                cplm_sessions[job.index].size() != static_cast<std::size_t>(job.pos) ||
                req.on_safe_point || req.enable_stage_profiling || req.no_cache_retain ||
                !req.media_blobs.empty() || !req.restore_state.empty() || req.capture_at_tokens ||
                sp.compute_logprobs || sp.telemetry_top_k > 0) {
                return false;
            }
            const int room = std::min(ctx_outputs_max_per_seq - 1, (max_rows - batch.n_tokens - left) / left);
            --left;
            tree_spec::Draft draft{};
            bool deliberate_b1 = false;
            job.limit = std::clamp(req.spec_draft_max_override.value_or(active_draft_max), 0, tree_spec::K);
            if (req.spec_override == SpeculativeType::kAuto && job.limit > 0 && room > 0 &&
                memory.prefix(scratch, 0) && sp.repeat_penalty == 1.0F && sp.presence_penalty == 0.0F &&
                sp.frequency_penalty == 0.0F && sp.logit_bias.empty() && sp.typical_p == 1.0F &&
                sp.min_p == 0.0F && sp.top_k != 1 && sp.top_p > 0.0F && sp.top_p <= 1.0F &&
                (sp.temperature == 0.0F || (sp.temperature > 0.0F &&
                 requested_spec_verification_mode == SpeculativeVerificationMode::StochasticRejection))) {
                const int rem_gen = req.max_new_tokens - job.result.generated_tokens;
                const int ctx_room = static_cast<int>(capacity - job.pos);
                const int depth = std::min({job.limit, room, rem_gen - 1, ctx_room - 1});
                const bool allow_tree2_temp =
                    (sp.temperature == 0.0F) || (budget_ctrl_active && sp.temperature > 0.0F);
                bool used_tree2_routed = false;
                if (depth > 0 && cplm_head->tree2_draft_active() && allow_tree2_temp) {
                    const auto& sess = cplm_sessions[job.index];
                    const auto dstart = sess.current_doc_start();
                    const auto toks = sess.tokens();
                    const auto doc = (dstart <= toks.size()) ? toks.subspan(dstart) : std::span<const std::int32_t>{};
                    std::int32_t win[32];
                    const std::size_t htake = std::min<std::size_t>(doc.size(), 31u);
                    const std::size_t hoff = doc.size() - htake;
                    for (std::size_t wi = 0u; wi < htake; ++wi) win[wi] = doc[hoff + wi];
                    win[htake] = job.pending;
                    Tree2DraftProposal preview{};
                    const int max_children = (std::min(room, depth + 1) >= 3 && depth >= 2) ? 1 : 0;
                    const bool have_preview = cplm_head->ProposeTree2RoutedDraft(
                        std::span<const std::int32_t>(win, htake + 1u), max_children, stop.eos, stop.sep, preview);
                    int selected_b = 4;
                    if (budget_ctrl_active) {
                        Tree2BudgetFeatures feats{};
                        if (have_preview && preview.root_id[0] >= 0) {
                            feats.has_primary = true;
                            feats.has_sibling = (preview.root_id[1] >= 0 && preview.root_id[1] != preview.root_id[0]);
                            feats.has_child = (preview.child_id[0] >= 0 && !stop.end(preview.root_id[0]));
                            feats.pointer_match_prob = preview.confidence[0];
                            feats.lexical_match_prob = preview.confidence[1];
                            feats.routed_lexical_primary = preview.routed_lexical_primary;
                            feats.has_split_primary_scores = true;
                            feats.pointer_top_if_primary = preview.routed_lexical_primary ? 0.0 : preview.pointer_top_score;
                            feats.lex_top_if_primary = preview.routed_lexical_primary ? preview.lex_top_score : 0.0;
                            feats.primary_top_score = preview.routed_lexical_primary
                                                          ? preview.lex_top_score
                                                          : preview.pointer_top_score;
                            feats.lex_top2_mass = preview.lex_top2_mass;
                            feats.entropy_top1_top2_rem = preview.entropy_top1_top2_rem;
                            feats.suffix_len_over_sqrt_lag = preview.suffix_len_over_sqrt_lag;
                            const bool ring_decl_hit =
                                sess.declaration_ring().configured() &&
                                sess.declaration_ring().Query(job.pending).decl_cue_hit;
                            const double decl_cue_val = sess.declaration_ring().configured()
                                                            ? (ring_decl_hit ? 1.0 : 0.0)
                                                            : preview.decl_cue;
                            feats.decl_cue = decl_cue_val;
                            feats.secondary_conf = std::min(preview.confidence[0], preview.confidence[1]);
                            const bool both_active =
                                (preview.confidence[0] > 0.0 && preview.confidence[1] > 0.0);
                            feats.other_raw_score =
                                both_active
                                    ? (preview.routed_lexical_primary ? preview.pointer_top_score
                                                                      : preview.lex_top_score)
                                    : (preview.routed_lexical_primary ? preview.lex_second_score
                                                                      : preview.pointer_second_score);
                            if (preview.has_child_features) {
                                feats.has_child_features = true;
                                feats.child_pointer_match_prob = preview.child_pointer_prob;
                                feats.child_lexical_match_prob = preview.child_lexical_prob;
                                feats.child_pointer_top_if_primary =
                                    preview.child_routed_lexical_primary ? 0.0 : preview.child_pointer_top_score;
                                feats.child_lex_top_if_primary =
                                    preview.child_routed_lexical_primary ? preview.child_lex_top_score : 0.0;
                                feats.child_lex_top2_mass = preview.child_lex_top2_mass;
                                feats.child_entropy_top1_top2_rem = preview.child_entropy_top1_top2_rem;
                                feats.child_suffix_len_over_sqrt_lag = preview.child_suffix_len_over_sqrt_lag;
                                feats.child_decl_cue = decl_cue_val;
                            }
                        }
                        selected_b = SelectTree2SpeculativeBudget(
                            cplm_head->tree2_budget_controller(), feats, sp.temperature,
                            rem_gen, ctx_room, room + 1, (scratch >= 0) ? 1 : 0, 0.0);
                    }
                    if (budget_ctrl_active && tree_spec::IsTree2BudgetAbstention(true, selected_b)) {
                        deliberate_b1 = true;
                    } else if (have_preview && cplm_head->tree2_lazy_pregate_active()) {
                        const std::int32_t prev_tok = (htake > 0u) ? win[htake - 1u] : -1;
                        bool repeated = false;
                        for (std::size_t ri = 0u; ri < htake; ++ri) {
                            if (win[ri] == job.pending) { repeated = true; break; }
                        }
#if defined(SONDER_WAVE15K)
                        if (enable_wave15n_lazy_tree2.load(std::memory_order_relaxed)) {
                            const auto& pg = cplm_head->tree2_lazy_pregate();
                            if (sp.temperature == 0.0F && !pg.greedy_dynamic_opt_in) {
                                const int fixed_b = std::clamp(pg.greedy_fixed_budget, 1, 4);
                                {
                                    std::lock_guard<std::mutex> lk(tree2_lazy_meta_mu);
                                    stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
                                    if (fixed_b == 1) {
                                        stat_tree2_lazy_ordinary_b1.fetch_add(1u, std::memory_order_relaxed);
                                    } else if (fixed_b == 2) {
                                        stat_tree2_lazy_root_b2.fetch_add(1u, std::memory_order_relaxed);
                                    } else {
                                        stat_tree2_lazy_greedy_fixed_b3_plus.fetch_add(1u, std::memory_order_relaxed);
                                    }
                                }
                                used_tree2_routed = tree_spec::BuildTree2DraftFromProposal(
                                    preview, job.pending, stop, depth, std::min(room, depth + 1), sp.temperature,
                                    /*budget_controller_active=*/true, fixed_b, draft, &deliberate_b1);
                            } else {
                                const std::size_t mode_idx = (sp.temperature <= 0.0F) ? 0u : 1u;
                                int uni_code = 0;
                                int bi_code = 0;
                                cplm_head->ComputeTree2LazyDeciles(prev_tok, job.pending, uni_code, bi_code);
                                const int slot_w15n = wave15n::bucket(
                                    std::span<const std::int32_t>(win, htake + 1u), uni_code, bi_code);
                                wave15n::Policy pol{};
                                for (std::size_t s = 0u; s < kCplmTree2LazyPreGateSlots; ++s) {
                                    pol.gate.table[s] = {pg.survival[mode_idx][s][0], pg.survival[mode_idx][s][1]};
                                }
                                pol.gate.root_cut = pg.root_cut[mode_idx];
                                pol.gate.child_cut = pg.child_cut[mode_idx];
                                pol.cost = pg.price_profile;
                                pol.preview_cost = pg.preview_us;
                                if (slot_w15n < 0 || !pol.calibrated_stable()) {
                                    {
                                        std::lock_guard<std::mutex> lk(tree2_lazy_meta_mu);
                                        stat_tree2_lazy_fallback_uncalibrated.fetch_add(1u, std::memory_order_relaxed);
                                        stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
                                    }
                                    deliberate_b1 = true;
                                } else {
                                    const wave15n::Action act = pol.gate.choose(slot_w15n);
                                    wave15n::Draft wd{};
                                    const int budget_b = wave15n::dispatch(
                                        act, wd,
                                        [&](wave15n::Draft& d_out) {
                                            d_out.primary = preview.root_id[0];
                                            d_out.sibling = preview.root_id[1];
                                            d_out.first_weight = preview.root_weight[0];
                                            d_out.second_weight = preview.root_weight[1];
                                        },
                                        [&](wave15n::Draft& d_out) {
                                            d_out.child = preview.child_id[0];
                                            const Tree2LazyPreviewProbs probs = ExtractWave15nPreviewProbs(preview);
                                            return pol.preview(probs.primary, probs.sibling, probs.child_given_primary);
                                        });
                                    {
                                        std::lock_guard<std::mutex> lk(tree2_lazy_meta_mu);
                                        if (act == wave15n::Action::ordinary) {
                                            stat_tree2_lazy_ordinary_b1.fetch_add(1u, std::memory_order_relaxed);
                                        } else if (act == wave15n::Action::root) {
                                            stat_tree2_lazy_root_b2.fetch_add(1u, std::memory_order_relaxed);
                                        } else {
                                            stat_tree2_lazy_preview_evals.fetch_add(1u, std::memory_order_relaxed);
                                        }
                                        stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
                                    }
                                    used_tree2_routed = tree_spec::BuildTree2DraftFromProposal(
                                        preview, job.pending, stop, depth, std::min(room, depth + 1), sp.temperature,
                                        /*budget_controller_active=*/true, budget_b, draft, &deliberate_b1);
                                }
                            }
                        } else
#endif
                        {
                            const std::size_t lazy_slot =
                                cplm_head->ComputeTree2LazyBucket(prev_tok, job.pending, repeated);
                            LazyTree2Action lazy_action{};
                            used_tree2_routed = tree_spec::ProposeTree2LazyRouted(
                                cplm_head->tree2_lazy_pregate(), lazy_slot, preview, job.pending, stop,
                                depth, std::min(room, depth + 1), sp.temperature, draft, &lazy_action, &deliberate_b1);
                        }
                    } else if (have_preview) {
                        used_tree2_routed = tree_spec::BuildTree2DraftFromProposal(
                            preview, job.pending, stop, depth, std::min(room, depth + 1), sp.temperature,
                            budget_ctrl_active, selected_b, draft, &deliberate_b1);
                    }
                }
                if (!used_tree2_routed && !deliberate_b1) {
                    draft = tree_prior[job.index].Propose(cplm_sessions[job.index], job.pending,
                                                          stop, depth, room, job.policy, tree_anchors);
                }
            }
            if (!tree_spec::EmitLlamaBatchTreePlan(batch, cap, job.id, scratch, static_cast<int>(job.pos),
                                                  job.pending, draft, stop, job.plan)) {
                return false;
            }
        }
        if (batch.n_tokens == width) return false;
        if (count == 1 && jobs.front().plan.branched()) {
            const auto& one = jobs.front();
            const auto bytes = llama_state_seq_get_size(ctx, one.id);
            constexpr std::size_t limit = 16u * 1024u * 1024u;
            const std::size_t base_pos = one.pos > 0 ? static_cast<std::size_t>(one.pos) : 0u;
            if (!tree_driver.PrepareWithPromotionReserve(bytes, base_pos, limit)) {
                return false;
            }
        }
        for (auto& job : jobs) {
            const auto reserve = static_cast<std::size_t>(job.pos) + tree_spec::K + 1;
            slots[job.index].tokens.reserve(reserve);
            if (job.history) job.history->reserve(reserve);
        }

        auto abort_all = [&]() noexcept {
            bool clean = true;
            for (auto& job : jobs) {
                if (job.plan.phase == tree_spec::Phase::staged) {
                    tree_spec::Abort(job.plan, memory, cplm_sessions[job.index]);
                }
                if (job.plan.is_poisoned()) {
                    // This lease was staged by this transaction. Do not clear
                    // any other ID, or downgrade a failed abort to cancellation.
                    (void)tree_spec::ReleaseScratch(job.plan, memory);
                    clean = false;
                }
            }
            return clean;
        };
        auto all_cancelled = [&] {
            return worker_stop.load(std::memory_order_relaxed) ||
                std::all_of(jobs.begin(), jobs.end(), [](const TreeJob& job) { return job.cancelled(); });
        };
        const auto started = Clock::now();
        int32_t rc = 0;
        Status error;
        try {
            for (auto& job : jobs) {
                if (!tree_spec::Stage(job.plan, memory)) {
                    if (abort_all()) return false;
                    rc = -1;
                    break;
                }
            }
            if (rc == 0) {
                DecodeAwareAuxGate::DecodeStepScope step;
                DecodeAwareAuxGate::AuxSliceScope slice;
                if (aux_gate && options.aux_gate.enabled) {
                    if (options.workload_role == WorkloadRole::kAuxiliary) {
                        slice = aux_gate->AcquireAuxSlice(aux_domain, all_cancelled);
                        if (!slice.acquired()) rc = 2;
                    } else {
                        step = aux_gate->EnterDecodeStep(aux_domain_handle);
                    }
                }
                if (rc == 0) {
                    rc = DecodeMainContext(batch, width == 1 ? GraphEvalKind::kDecode : GraphEvalKind::kBatch, &error);
                    llama_synchronize(ctx);
                    RecordContextAlreadySyncedForAuxGate(&step, &slice);
                }
                step.Release();
                slice.Release();
            }
            if (rc != 0) {
                const bool clean = abort_all();
                if (rc == 1 && clean) return false;  // retry via the ordinary pressure handler
                for (auto& job : jobs) {
                    if (job.plan.is_poisoned()) job.invalidate();
                    job.stop = (rc == 2 && !job.plan.is_poisoned()) ? StopReason::kCancelled : StopReason::kError;
                    if (*job.stop == StopReason::kError) {
                        job.result.status = error.ok()
                            ? Status::Error(ErrorCode::kDecodeFailed, "CPLM tree decode failed")
                            : error;
                    }
                }
                return true;
            }
            for (auto& job : jobs) {
                if (!VerifySpeculativeBatch(job, memory, n_vocab)) {
                    if (job.index < tree_prior.size()) tree_prior[job.index].length = 0;
                    if (job.plan.is_poisoned()) (void)tree_spec::ReleaseScratch(job.plan, memory);
                    if (job.plan.phase != tree_spec::Phase::aborted) job.invalidate();
                    if (job.cancelled() && !job.plan.is_poisoned()) {
                        job.stop = StopReason::kCancelled;
                    } else {
                        job.result.status = Status::Error(ErrorCode::kDecodeFailed, "CPLM tree verification failed");
                        job.stop = StopReason::kError;
                    }
                }
            }
            // No application callback until every private lease is released.
            for (auto& job : jobs) {
                if (job.stop) continue;
                const int before = job.result.generated_tokens;
                PublishTree(job, memory, capacity);
#if defined(SONDER_TREE2_PROBE)
                if (tree_spec::observe_plan) {
                    tree_spec::observe_plan(count, width, job.plan, job.path, cplm_sessions[job.index], memory);
                }
#endif
                Emit(TelemetryKind::kTokenDecoded, job.result.generated_tokens - before, MsSince(started));
            }
        } catch (...) {
            abort_all();
            for (auto& job : jobs) {
                if (job.plan.phase == tree_spec::Phase::committed || job.plan.is_poisoned()) job.invalidate();
            }
            throw;
        }
        return true;
    }
#endif

    // Verifies a speculative draft batch of length `k >= 1` using either the
    // default `TargetMatch` reference path (always used for deterministic
    // suffix/n-gram and greedy MTP proposals) or opt-in `StochasticRejection`
    // (activated only when configured AND `proposal_dists` carries real q_j).
    // Returns false on sampler/grammar deadlock or invalid distribution.
    bool VerifySpeculativeBatch(std::span<const Token> draft_tokens,
                                std::span<const std::vector<double>> proposal_dists, const SamplingParams& sp,
                                llama_sampler* sampler, llama_sampler* grammar_sampler, bool gpu_sampled,
                                int32_t n_vocab, std::mt19937_64& verify_rng, std::vector<Token>& accepted_tokens,
                                std::vector<TokenLogprobInfo>& accepted_lps, std::size_t& n_accepted,
                                GenerateResult& result, std::uint64_t telemetry_token_ordinal = 0,
                                std::uint32_t telemetry_candidates_emitted = 0,
                                std::size_t cplm_slot_idx = kNoCplmSlot,
                                std::optional<Token> cplm_base_tok = std::nullopt) {
        const std::size_t k = draft_tokens.size();
        accepted_tokens.clear();
        accepted_lps.clear();
        n_accepted = 0;
        if (!proposal_dists.empty() && proposal_dists.size() != k) {
            return false;
        }
        const std::size_t saved_cplm_len =
            (cplm_head != nullptr && cplm_slot_idx < cplm_sessions.size()) ? cplm_sessions[cplm_slot_idx].size() : 0u;
        auto cplm_tok_for_pos = [&](std::size_t pos) -> std::optional<Token> {
            if (cplm_head == nullptr) return std::nullopt;
            if (pos == 0u) return cplm_base_tok;
            return (pos - 1u < draft_tokens.size()) ? std::optional<Token>(draft_tokens[pos - 1u]) : std::nullopt;
        };
        auto finish_cplm_truncate = [&]() {
            if (cplm_head != nullptr && cplm_slot_idx < cplm_sessions.size()) {
                cplm_sessions[cplm_slot_idx].Truncate(saved_cplm_len);
            }
        };

        const SpeculativeVerificationMode step_mode = sonder::inference::resolve_speculative_verification_mode(
            requested_spec_verification_mode, !proposal_dists.empty() && k > 0u);
        result.spec_verifier_mode = step_mode;
        std::uint64_t proj_ordinal = telemetry_token_ordinal;
        std::uint32_t proj_emitted = telemetry_candidates_emitted;

        if (step_mode == SpeculativeVerificationMode::StochasticRejection) {
            spec_verifier.set_mode(SpeculativeVerificationMode::StochasticRejection);
            bool grammar_accept_failed = false;
            std::size_t last_target_pos = std::numeric_limits<std::size_t>::max();
            // Non-owning pointer to verify_sequence_lazy's p_scratch_ buffer (kept intact
            // between get_target_dist(pos) and on_commit(pos)), avoiding a full-vocab copy.
            const std::vector<double>* last_target_p = nullptr;
            SampledProbInfo last_greedy_prob{};
            TokenLogprobInfo last_cplm_lp{};
            const sonder::inference::SpeculativeSequenceResult seq = spec_verifier.verify_sequence_lazy(
                draft_tokens, /*has_proposal_dists=*/true,
                [&](std::size_t pos, std::vector<double>& out_p) -> bool {
                    // A failed grammar accept leaves the grammar with no stacks; applying it again would
                    // reach GGML_ASSERT(!stacks.empty()) in llama_grammar_reject_candidates, which aborts
                    // the process and cannot be caught. Stop the sequence instead.
                    if (grammar_accept_failed) {
                        return false;
                    }
                    const bool want_cands = ShouldCollectTelemetryCandidates(sp, proj_ordinal, proj_emitted);
                    const bool capture_greedy_tel = !sp.compute_logprobs && sp.telemetry_top_k > 0 && sp.temperature <= 0.0F;
                    last_cplm_lp = {};
                    const bool ok = ExtractPostProcessorTargetProbs(
                        static_cast<int32_t>(pos), sp, sampler, grammar_sampler, n_vocab, out_p,
                        capture_greedy_tel ? &last_greedy_prob : nullptr, want_cands,
                        cplm_slot_idx, cplm_tok_for_pos(pos), cplm_head != nullptr ? &last_cplm_lp : nullptr);
                    if (ok && !sp.compute_logprobs && sp.telemetry_top_k > 0) {
                        last_target_pos = pos;
                        last_target_p = &out_p;
                    } else {
                        last_target_pos = std::numeric_limits<std::size_t>::max();
                        last_target_p = nullptr;
                        last_greedy_prob = {};
                    }
                    return ok;
                },
                [&](std::size_t pos, std::vector<double>& out_q) -> bool {
                    out_q = proposal_dists[pos];
                    return !out_q.empty();
                },
                [&](std::size_t pos, std::int32_t committed_tok) {
                    if (grammar_sampler != nullptr && !TryAcceptGrammar(grammar_sampler, committed_tok)) {
                        grammar_accept_failed = true;
                    }
                    if (!TryAcceptSampler(sampler, committed_tok)) {
                        grammar_accept_failed = true;
                    }
                    const bool want_cands = ShouldCollectTelemetryCandidates(sp, proj_ordinal, proj_emitted);
                    TokenLogprobInfo lp;
                    if (last_cplm_lp.has_cplm_copy_gate) {
                        lp.has_cplm_copy_gate = true;
                        lp.cplm_copy_gate = last_cplm_lp.cplm_copy_gate;
                    }
                    if (last_cplm_lp.has_cplm_telemetry) {
                        lp.has_cplm_telemetry = true;
                        lp.cplm_lex_format = last_cplm_lp.cplm_lex_format;
                        lp.cplm_lex_resident_bytes = last_cplm_lp.cplm_lex_resident_bytes;
                        lp.cplm_novel_lex_alpha = last_cplm_lp.cplm_novel_lex_alpha;
                        lp.cplm_support_tilt = last_cplm_lp.cplm_support_tilt;
                        lp.cplm_dirichlet_lam_bi = last_cplm_lp.cplm_dirichlet_lam_bi;
                        lp.cplm_touched_vocab = last_cplm_lp.cplm_touched_vocab;
                    }
                    if (sp.compute_logprobs) {
                        const float* logits =
                            (cplm_head != nullptr && cplm_lp_scratch.size() == static_cast<std::size_t>(n_vocab))
                                ? cplm_lp_scratch.data()
                                : llama_get_logits_ith(ctx, static_cast<int32_t>(pos));
                        if (logits != nullptr) {
                            PopulateTelemetryFromPreSampling(logits, n_vocab, committed_tok, sp, lp, want_cands);
                        }
                    } else if (sp.telemetry_top_k > 0 && pos == last_target_pos) {
                        if (sp.temperature <= 0.0F && last_greedy_prob.valid) {
                            lp.sampled_prob = std::move(last_greedy_prob);
                            last_greedy_prob = {};
                        } else if (last_target_p != nullptr && !last_target_p->empty()) {
                            lp.sampled_prob = ComputePostSamplingProbInfoFromDenseProbs(
                                *last_target_p, committed_tok, sp.telemetry_top_k, want_cands);
                        }
                    }
                    if (lp.sampled_prob.valid) {
                        ++proj_ordinal;
                        if (!lp.sampled_prob.candidates.empty()) ++proj_emitted;
                    }
                    accepted_lps.push_back(std::move(lp));
                },
                verify_rng);
            finish_cplm_truncate();
            if (!seq.ok || grammar_accept_failed) {
                return false;
            }
            accepted_tokens = seq.emitted_tokens;
            n_accepted = seq.accepted_draft_tokens;
            if (seq.used_residual_resample) {
                ++result.spec_residual_resamples;
            }
            result.spec_verify_overhead_us += seq.verify_overhead_us;
            return true;
        }

        // Default reference path: exact target-sample matching (preserves GPU
        // backend sampling and fast 1-token grammar rejection with zero extra
        // distribution-extraction overhead).
        const bool collect_lp = (cplm_head != nullptr) || sp.compute_logprobs || sp.telemetry_top_k > 0;
        const auto verify_start = Clock::now();
        for (std::size_t j = 0; j < k; ++j) {
            const bool want_cands = ShouldCollectTelemetryCandidates(sp, proj_ordinal, proj_emitted);
            TokenLogprobInfo lp;
            const Token sampled = SampleTokenAt(static_cast<int32_t>(j), sp, sampler, grammar_sampler, gpu_sampled,
                                                n_vocab, collect_lp ? &lp : nullptr, want_cands,
                                                cplm_slot_idx, cplm_tok_for_pos(j));
            if (sampled == LLAMA_TOKEN_NULL) {
                finish_cplm_truncate();
                return false;
            }
            if (lp.sampled_prob.valid) {
                ++proj_ordinal;
                if (!lp.sampled_prob.candidates.empty()) ++proj_emitted;
            }
            accepted_tokens.push_back(sampled);
            accepted_lps.push_back(std::move(lp));
            if (sampled == draft_tokens[j]) {
                ++n_accepted;
            } else {
                break;
            }
        }
        bool sampled_bonus = false;
        if (n_accepted == k) {
            const bool want_cands = ShouldCollectTelemetryCandidates(sp, proj_ordinal, proj_emitted);
            TokenLogprobInfo bonus_lp;
            const Token bonus = SampleTokenAt(static_cast<int32_t>(k), sp, sampler, grammar_sampler, gpu_sampled,
                                              n_vocab, collect_lp ? &bonus_lp : nullptr, want_cands,
                                              cplm_slot_idx, cplm_tok_for_pos(k));
            if (bonus == LLAMA_TOKEN_NULL) {
                finish_cplm_truncate();
                return false;
            }
            accepted_tokens.push_back(bonus);
            accepted_lps.push_back(std::move(bonus_lp));
            sampled_bonus = true;
        }
        finish_cplm_truncate();
        const double verify_us =
            std::chrono::duration<double, std::micro>(Clock::now() - verify_start).count();
        const double safe_us = (std::isfinite(verify_us) && verify_us > 0.0) ? verify_us : 0.0;
        result.spec_verify_overhead_us += safe_us;
        spec_verifier.record_external_step(SpeculativeVerificationMode::TargetMatch, k, n_accepted,
                                           n_accepted < k, sampled_bonus, safe_us);
        return true;
    }

    void SyncContextForAuxGate(llama_context* primary_ctx,
                               DecodeAwareAuxGate::DecodeStepScope* step_scope,
                               DecodeAwareAuxGate::AuxSliceScope* slice_scope,
                               llama_context* secondary_ctx = nullptr) {
        const bool step_active = (step_scope != nullptr && step_scope->active());
        const bool slice_active = (slice_scope != nullptr && slice_scope->acquired());
        if (!step_active && !slice_active) {
            return;
        }
        if (primary_ctx != nullptr) {
            llama_synchronize(primary_ctx);
        }
        if (secondary_ctx != nullptr && secondary_ctx != primary_ctx) {
            llama_synchronize(secondary_ctx);
        }
        if (step_active) {
            step_scope->MarkSynchronized();
            NotifyAuxContextSynchronized(aux_gate.get(), aux_domain, /*is_aux_slice=*/false);
        }
        if (slice_active) {
            slice_scope->MarkSynchronized();
            NotifyAuxContextSynchronized(aux_gate.get(), aux_domain, /*is_aux_slice=*/true);
        }
    }

    // Marks the active aux-gate scope synchronized when the caller already
    // synchronized `primary_ctx` via `llama_get_sampled_token_ith` /
    // `llama_get_logits_ith` (both call `llama_context::synchronize()`),
    // eliminating a redundant second `cudaStreamSynchronize()` per decode step.
    void RecordContextAlreadySyncedForAuxGate(DecodeAwareAuxGate::DecodeStepScope* step_scope,
                                              DecodeAwareAuxGate::AuxSliceScope* slice_scope,
                                              llama_context* secondary_ctx = nullptr) {
        const bool step_active = (step_scope != nullptr && step_scope->active());
        const bool slice_active = (slice_scope != nullptr && slice_scope->acquired());
        if (!step_active && !slice_active) {
            return;
        }
        if (secondary_ctx != nullptr) {
            llama_synchronize(secondary_ctx);
        }
        if (step_active) {
            step_scope->MarkSynchronized();
            NotifyAuxContextSynchronized(aux_gate.get(), aux_domain, /*is_aux_slice=*/false);
        }
        if (slice_active) {
            slice_scope->MarkSynchronized();
            NotifyAuxContextSynchronized(aux_gate.get(), aux_domain, /*is_aux_slice=*/true);
        }
    }

#if defined(SONDER_LLAMACPP_HAS_MTMD)
    Status EvaluateMultimodalPrompt(const GenerateRequest& request, llama_seq_id slot_id, int32_t n_batch,
                                    int64_t n_ctx, int64_t& out_cur_pos, int32_t& out_prompt_tokens) {
        out_cur_pos = 0;
        out_prompt_tokens = 0;
        if (Status s = ValidateMultimodalRequest(request, mtmd_ctx != nullptr, true); !s.ok()) {
            return s;
        }
        if (Status s = ValidateSeqId(slot_id, std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(slots.size())));
            !s.ok()) {
            return s;
        }
        return RunGuarded(ErrorCode::kDecodeFailed, "mtmd_eval", [&]() -> Status {
        std::vector<mtmd_bitmap*> bitmaps;
        bitmaps.reserve(request.media_blobs.size());
        struct BitmapGuard {
            std::vector<mtmd_bitmap*>& list;
            ~BitmapGuard() {
                for (mtmd_bitmap* b : list) {
                    if (b != nullptr) mtmd_bitmap_free(b);
                }
            }
        } bmp_guard{bitmaps};

        for (std::size_t i = 0; i < request.media_blobs.size(); ++i) {
            const auto& blob = request.media_blobs[i];
#if defined(SONDER_LLAMACPP_MTMD_WRAPPER_API)
            const mtmd_helper_init_opt hopt = mtmd_helper_init_opt_default();
            mtmd_helper_bitmap_wrapper wrapped = mtmd_helper_bitmap_init_from_buf(
                mtmd_ctx, blob.data(), blob.size(), /*placeholder=*/false, hopt);
            if (wrapped.video_ctx != nullptr) {
                mtmd_helper_video_free(wrapped.video_ctx);
            }
            mtmd_bitmap* bmp = wrapped.bitmap;
#else
            mtmd_bitmap* bmp = mtmd_helper_bitmap_init_from_buf(mtmd_ctx, blob.data(), blob.size());
#endif
            if (bmp == nullptr) {
                return Status::Error(ErrorCode::kInvalidArgument,
                                     "failed to decode media blob at index " + std::to_string(i));
            }
            bitmaps.push_back(bmp);
        }

        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        if (chunks == nullptr) {
            return Status::Error(ErrorCode::kDecodeFailed, "mtmd_input_chunks_init failed");
        }
        struct ChunksGuard {
            mtmd_input_chunks* ptr;
            ~ChunksGuard() {
                if (ptr != nullptr) mtmd_input_chunks_free(ptr);
            }
        } chunks_guard{chunks};

        int32_t tok_rc = 0;
#if defined(SONDER_LLAMACPP_HAS_MTMD_PARTS)
        if (!request.media_prompt_parts.empty()) {
            // G0028-safe structured multimodal tokenization: trusted chat-template
            // scaffolding uses parse_special=true, untrusted message content uses
            // parse_special=false, and bitmaps are passed directly without marker
            // string substitution (zero special-token or marker injection).
            std::vector<mtmd_input_text> text_storage;
            std::vector<mtmd_input_part> part_storage;
            text_storage.reserve(request.media_prompt_parts.size());
            part_storage.reserve(request.media_prompt_parts.size());
            for (const auto& seg : request.media_prompt_parts) {
                if (seg.media_index.has_value()) {
                    if (*seg.media_index >= bitmaps.size()) {
                        return Status::Error(ErrorCode::kInvalidArgument,
                                             "multimodal media_index out of range");
                    }
                    mtmd_input_part p{};
                    p.text = nullptr;
                    p.bitmap = bitmaps[*seg.media_index];
                    part_storage.push_back(p);
                } else if (!seg.text.empty()) {
                    mtmd_input_text t{};
                    t.text = seg.text.c_str();
#if defined(SONDER_LLAMACPP_MTMD_TEXT_LEN)
                    t.text_len = seg.text.size();
#endif
                    t.add_special = false;
                    t.parse_special = seg.parse_special;
                    text_storage.push_back(t);
                    mtmd_input_part p{};
                    p.text = &text_storage.back();
                    p.bitmap = nullptr;
                    part_storage.push_back(p);
                }
            }
            std::vector<const mtmd_input_part*> part_ptrs;
            part_ptrs.reserve(part_storage.size());
            for (const auto& p : part_storage) part_ptrs.push_back(&p);
            tok_rc = mtmd_tokenize_from_parts(mtmd_ctx, chunks, part_ptrs.data(), part_ptrs.size(),
                                              /*add_special=*/true);
        } else
#endif
        {
            std::string prompt_text = request.media_prompt_text;
            if (prompt_text.empty()) {
                if (LlamaCppBackend* ow = owner.load(std::memory_order_acquire); ow != nullptr) {
                    if (Status s = ow->Detokenize(request.prompt, prompt_text, /*remove_special=*/false,
                                                  /*unparse_special=*/true);
                        !s.ok()) {
                        return s;
                    }
                }
            }
            const char* raw_marker = mtmd_get_marker(mtmd_ctx);
            const std::string marker =
                (raw_marker != nullptr && raw_marker[0] != '\0') ? std::string(raw_marker) : std::string(mtmd_default_marker());
            std::size_t marker_count = 0;
            if (!marker.empty()) {
                std::size_t search_pos = 0;
                while ((search_pos = prompt_text.find(marker, search_pos)) != std::string::npos) {
                    ++marker_count;
                    search_pos += marker.size();
                }
            }
            if (marker_count > bitmaps.size()) {
                return Status::Error(ErrorCode::kInvalidArgument,
                                     "prompt contains more media markers (" + std::to_string(marker_count) +
                                         ") than media_blobs (" + std::to_string(bitmaps.size()) + ")");
            }
            if (marker_count < bitmaps.size()) {
                std::string prefix_markers;
                for (std::size_t m = marker_count; m < bitmaps.size(); ++m) {
                    prefix_markers += marker;
                    prefix_markers.push_back('\n');
                }
                prompt_text.insert(0, prefix_markers);
            }

            mtmd_input_text text_inp{};
            text_inp.text = prompt_text.c_str();
#if defined(SONDER_LLAMACPP_MTMD_TEXT_LEN)
            text_inp.text_len = prompt_text.size();
#endif
            text_inp.add_special = true;
            text_inp.parse_special = true;

            std::vector<const mtmd_bitmap*> const_bmps(bitmaps.begin(), bitmaps.end());
            tok_rc = mtmd_tokenize(mtmd_ctx, chunks, &text_inp, const_bmps.data(), const_bmps.size());
        }
        if (tok_rc != 0) {
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "mtmd_tokenize failed (rc=" + std::to_string(tok_rc) + ")");
        }

        const std::size_t total_tokens = mtmd_helper_get_n_tokens(chunks);
        const llama_pos total_pos = mtmd_helper_get_n_pos(chunks);
        if (Status s = ValidateMultimodalEvalBounds(static_cast<int64_t>(total_tokens),
                                                    static_cast<int64_t>(total_pos), n_ctx, n_batch);
            !s.ok()) {
            return s;
        }

        llama_memory_t mem = llama_get_memory(ctx);
        if (mem != nullptr) {
            llama_memory_seq_rm(mem, slot_id, -1, -1);
        }
        llama_pos new_n_past = 0;
        const int32_t eval_rc = mtmd_helper_eval_chunks(mtmd_ctx, ctx, chunks, /*n_past=*/0, slot_id, n_batch,
                                                        /*logits_last=*/true, &new_n_past);
        if (eval_rc != 0) {
            if (mem != nullptr) {
                llama_memory_seq_rm(mem, slot_id, -1, -1);
            }
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "mtmd_helper_eval_chunks failed (rc=" + std::to_string(eval_rc) + ")");
        }
        out_cur_pos = static_cast<int64_t>(new_n_past);
        out_prompt_tokens = static_cast<int32_t>(
            std::min<std::size_t>(total_tokens, static_cast<std::size_t>(INT32_MAX)));
        return Status::Ok();
        });
    }
#endif

#if defined(SONDER_LLAMACPP_HAS_MTP)
    bool InitMtp(const LoadOptions& opts, int32_t n_nextn) {
        if (ctx == nullptr || model == nullptr || n_nextn <= 0) return false;
        llama_context_params cp_dft = MakeMtpDraftContextParams(opts, llama_n_ctx(ctx));
        cp_dft.abort_callback = &Impl::AbortCallback;
        cp_dft.abort_callback_data = this;
#if defined(SONDER_LLAMACPP_HAS_CTX_OTHER)
        cp_dft.ctx_other = ctx;
#endif
        try {
            const StreamPriority dft_prio =
                EffectiveMainStreamPriority(opts.workload_role, opts.main_stream_priority, opts.aux_stream_priority);
            ScopedGgmlCudaStreamPriority cuda_prio_guard(dft_prio);
            ctx_dft = llama_init_from_model(model, cp_dft);
        } catch (...) {
            ctx_dft = nullptr;
        }
        if (ctx_dft == nullptr) return false;

        mtp_n_embd = llama_model_n_embd_out(model);
        if (mtp_n_embd <= 0) {
            ReleaseMtp();
            return false;
        }
        mtp_n_layers = std::max<int32_t>(1, n_nextn);

        const auto n_b = static_cast<int32_t>(std::max<uint32_t>(1, llama_n_batch(ctx_dft)));
        dft_batch = llama_compat::BatchInit(n_b, mtp_n_embd, 1);
        // llama_batch_init allocates only embd when embd > 0; MTP needs both token and embd.
        dft_batch.token = static_cast<llama_token*>(std::malloc(sizeof(llama_token) * static_cast<std::size_t>(n_b)));
        if (dft_batch.token == nullptr) {
            llama_compat::BatchFree(dft_batch);
            dft_batch = {};
            ReleaseMtp();
            return false;
        }
        dft_batch_cap = n_b;
        dft_batch_allocated = true;

        llama_set_embeddings_nextn(ctx, true, /*masked=*/false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked=*/true);

#if defined(SONDER_LLAMACPP_HAS_CTX_OTHER)
        mtp_mem_shared = (llama_get_ctx_other(ctx_dft) == ctx);
#else
        mtp_mem_shared = false;
#endif
        mtp_chain_heads = (mtp_n_layers > 1) && !mtp_mem_shared;

        const std::size_t n_slots = slots.size();
        mtp_samplers.resize(n_slots);
        mtp_backend_chains.assign(n_slots, nullptr);
        mtp_backend_chain_attached.assign(n_slots, 0u);
        for (std::size_t i = 0; i < n_slots; ++i) {
            try {
                SamplerPtr s(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(s.get(), llama_sampler_init_greedy());
                mtp_samplers[i] = std::move(s);
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
            if (!opts.spec_may_use_p_min) {
                SamplerPtr bchain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(bchain.get(), llama_sampler_init_greedy());
                if (TrySetSampler(ctx_dft, static_cast<llama_seq_id>(i), bchain.get())) {
                    mtp_backend_chains[i] = bchain.release();
                    mtp_backend_chain_attached[i] = 1u;
                }
            }
#endif
            } catch (...) {
                ReleaseMtp();
                return false;
            }
        }

        mtp_pending_h.assign(n_slots, std::vector<float>(static_cast<std::size_t>(mtp_n_embd), 0.0F));
        mtp_deferred.assign(n_slots, {});
        if (mtp_chain_heads) {
            mtp_chain_h.reserve(static_cast<std::size_t>(mtp_n_layers + 1) * static_cast<std::size_t>(mtp_n_embd));
        }
        return true;
    }

    bool MtpFlushDeferred(llama_seq_id slot_id, int32_t max_rows = -1) {
        const auto sidx = static_cast<std::size_t>(slot_id);
        if (ctx_dft == nullptr || sidx >= mtp_deferred.size()) return true;
        auto& d = mtp_deferred[sidx];
        if (!d.pending || d.tokens.empty() || mtp_mem_shared) {
            d.Clear();
            return true;
        }
        const int32_t total = static_cast<int32_t>(d.tokens.size());
        const int32_t n_flush = (max_rows > 0 && max_rows < total) ? max_rows : total;
        const std::size_t row_bytes = static_cast<std::size_t>(mtp_n_embd) * sizeof(float);
        for (int32_t off = 0; off < n_flush; off += dft_batch_cap) {
            const int32_t step_n = std::min<int32_t>(n_flush - off, dft_batch_cap);
            BatchClear(dft_batch);
            for (int32_t m = 0; m < step_n; ++m) {
                const auto idx = static_cast<std::size_t>(off + m);
                BatchAdd(dft_batch, d.tokens[idx], d.pos[idx], slot_id, /*logits=*/false);
            }
            std::memcpy(dft_batch.embd,
                        d.h.data() + static_cast<std::size_t>(off) * static_cast<std::size_t>(mtp_n_embd),
                        row_bytes * static_cast<std::size_t>(step_n));
            if (RunDecode(ctx_dft, dft_batch) != 0) {
                d.Clear();
                return false;
            }
        }
        d.Clear();
        return true;
    }

    // Eagerly feeds a prefill chunk into `ctx_dft` and captures only the final
    // token's nextn hidden state (avoids copying all 512 rows on every prefill ubatch).
    bool MtpProcessPrefill(const llama_batch& batch_in, llama_seq_id slot_id) {
        if (ctx_dft == nullptr || batch_in.n_tokens <= 0) return true;
        if (batch_in.token == nullptr || batch_in.embd != nullptr) return true;
        const auto sidx = static_cast<std::size_t>(slot_id);
        if (sidx >= slots.size()) return false;

        const int32_t n_tokens = batch_in.n_tokens;
        if (n_tokens > dft_batch_cap) return false;
        const std::size_t row_bytes = static_cast<std::size_t>(mtp_n_embd) * sizeof(float);

        if (!mtp_mem_shared) {
            auto& d = mtp_deferred[sidx];
            if (d.pending) {
                if (!d.pos.empty() && d.pos.back() + 1 == batch_in.pos[0]) {
                    if (!MtpFlushDeferred(slot_id)) return false;
                } else {
                    d.Clear();
                }
            }

            BatchClear(dft_batch);
            for (int32_t k = 0; k < n_tokens; ++k) {
                BatchAdd(dft_batch, batch_in.token[k], batch_in.pos[k], slot_id, /*logits=*/false);
            }
            std::memcpy(dft_batch.embd, mtp_pending_h[sidx].data(), row_bytes);
            if (n_tokens > 1) {
                const float* h_tgt = llama_get_embeddings_nextn(ctx);
                if (h_tgt == nullptr) return false;
                std::memcpy(dft_batch.embd + static_cast<std::size_t>(mtp_n_embd), h_tgt,
                            row_bytes * static_cast<std::size_t>(n_tokens - 1));
            }

            llama_memory_t mem_dft = llama_get_memory(ctx_dft);
            const int32_t n_heads = mtp_chain_heads ? mtp_n_layers : 1;
            bool ok = true;
            for (int32_t head = 0; head < n_heads; ++head) {
                if (mtp_chain_heads) {
                    llama_memory_seq_rm(mem_dft, slot_id, batch_in.pos[0], -1);
#if defined(SONDER_LLAMACPP_HAS_NEXTN_LAYER_OFFSET)
                    llama_set_nextn_layer_offset(ctx_dft, head);
#endif
                }
                if (RunDecode(ctx_dft, dft_batch) != 0) {
                    ok = false;
                    break;
                }
            }
#if defined(SONDER_LLAMACPP_HAS_NEXTN_LAYER_OFFSET)
            if (mtp_chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0);
            }
#endif
            if (!ok) return false;
        }

        const float* h_last = llama_get_embeddings_nextn_ith(ctx, n_tokens - 1);
        if (h_last == nullptr) return false;
        std::memcpy(mtp_pending_h[sidx].data(), h_last, row_bytes);
        if (sidx < slot_mtp_pending_h_pos.size()) {
            slot_mtp_pending_h_pos[sidx] = static_cast<int64_t>(batch_in.pos[n_tokens - 1]) + 1;
        }
        return true;
    }

    // Commits ONLY the `1 + n_accepted_drafts` accepted tokens of a verification
    // batch to `ctx_dft`. On single-head non-shared MTP (e.g. Qwen3.5 / Bonsai-2),
    // stashes the accepted rows so the very next `MtpDraft()` fuses catch-up +
    // first draft into ONE `llama_decode(ctx_dft)` call (saving 1 draft decode
    // and 1 KV rollback per verification step).
    bool MtpCommitVerified(const llama_batch& batch_in, llama_seq_id slot_id, int32_t n_accepted_drafts) {
        if (ctx_dft == nullptr || batch_in.n_tokens <= 0) return true;
        if (batch_in.token == nullptr || batch_in.embd != nullptr) return true;
        const auto sidx = static_cast<std::size_t>(slot_id);
        if (sidx >= slots.size()) return false;

        const int32_t n_valid = std::clamp<int32_t>(1 + n_accepted_drafts, 1, batch_in.n_tokens);
        const std::size_t row_bytes = static_cast<std::size_t>(mtp_n_embd) * sizeof(float);
        const float* h_new_pending = llama_get_embeddings_nextn_ith(ctx, n_valid - 1);
        if (h_new_pending == nullptr) return false;

        if (!mtp_mem_shared && !mtp_chain_heads) {
            auto& d = mtp_deferred[sidx];
            if (d.pending && (d.pos.empty() || d.pos.back() + 1 != batch_in.pos[0])) {
                d.Clear();
            }
            if (d.pending && static_cast<int32_t>(d.tokens.size()) + n_valid >= dft_batch_cap) {
                if (!MtpFlushDeferred(slot_id)) return false;
            }
            const std::size_t old_rows = d.tokens.size();
            d.tokens.resize(old_rows + static_cast<std::size_t>(n_valid));
            d.pos.resize(old_rows + static_cast<std::size_t>(n_valid));
            d.h.resize((old_rows + static_cast<std::size_t>(n_valid)) * static_cast<std::size_t>(mtp_n_embd));
            for (int32_t m = 0; m < n_valid; ++m) {
                const float* h_row =
                    (m == 0) ? mtp_pending_h[sidx].data() : llama_get_embeddings_nextn_ith(ctx, m - 1);
                if (h_row == nullptr) {
                    d.Clear();
                    return false;
                }
                const std::size_t dst_row = old_rows + static_cast<std::size_t>(m);
                d.tokens[dst_row] = batch_in.token[m];
                d.pos[dst_row] = batch_in.pos[m];
                std::memcpy(d.h.data() + dst_row * static_cast<std::size_t>(mtp_n_embd), h_row, row_bytes);
            }
            d.pending = true;
            std::memcpy(mtp_pending_h[sidx].data(), h_new_pending, row_bytes);
            if (sidx < slot_mtp_pending_h_pos.size()) {
                slot_mtp_pending_h_pos[sidx] = static_cast<int64_t>(batch_in.pos[n_valid - 1]) + 1;
            }
            return true;
        }

        if (!mtp_mem_shared) {
            if (n_valid > dft_batch_cap) return false;
            BatchClear(dft_batch);
            for (int32_t m = 0; m < n_valid; ++m) {
                BatchAdd(dft_batch, batch_in.token[m], batch_in.pos[m], slot_id, /*logits=*/false);
            }
            std::memcpy(dft_batch.embd, mtp_pending_h[sidx].data(), row_bytes);
            if (n_valid > 1) {
                const float* h_tgt = llama_get_embeddings_nextn(ctx);
                if (h_tgt == nullptr) return false;
                std::memcpy(dft_batch.embd + static_cast<std::size_t>(mtp_n_embd), h_tgt,
                            row_bytes * static_cast<std::size_t>(n_valid - 1));
            }
            llama_memory_t mem_dft = llama_get_memory(ctx_dft);
            const int32_t n_heads = mtp_chain_heads ? mtp_n_layers : 1;
            bool ok = true;
            for (int32_t head = 0; head < n_heads; ++head) {
                if (mtp_chain_heads) {
                    llama_memory_seq_rm(mem_dft, slot_id, batch_in.pos[0], -1);
#if defined(SONDER_LLAMACPP_HAS_NEXTN_LAYER_OFFSET)
                    llama_set_nextn_layer_offset(ctx_dft, head);
#endif
                }
                if (RunDecode(ctx_dft, dft_batch) != 0) {
                    ok = false;
                    break;
                }
            }
#if defined(SONDER_LLAMACPP_HAS_NEXTN_LAYER_OFFSET)
            if (mtp_chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0);
            }
#endif
            if (!ok) return false;
        }

        std::memcpy(mtp_pending_h[sidx].data(), h_new_pending, row_bytes);
        if (sidx < slot_mtp_pending_h_pos.size()) {
            slot_mtp_pending_h_pos[sidx] = static_cast<int64_t>(batch_in.pos[n_valid - 1]) + 1;
        }
        return true;
    }

    // Drafts up to `max_draft` tokens from `ctx_dft` starting at `(id_last, n_past)`.
    // When deferred catch-up rows lead directly into `n_past`, fuses them into
    // step 0's `llama_decode(ctx_dft)` so catch-up + first draft cost a single pass.
    // Returns false if draft KV synchronization was lost (caller must disable MTP
    // on this slot until the slot is reset).
    bool MtpDraft(llama_seq_id slot_id, Token id_last, int64_t n_past, int32_t max_draft,
                  std::vector<Token>& draft_out, double p_min = 0.0) {
        draft_out.clear();
        if (ctx_dft == nullptr || max_draft <= 0) return true;
        const auto sidx = static_cast<std::size_t>(slot_id);
        if (sidx >= slots.size()) return false;
        const bool check_p_min = std::isfinite(p_min) && p_min > 0.0;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
        if (check_p_min && sidx < mtp_backend_chain_attached.size() && mtp_backend_chain_attached[sidx] != 0u) {
            // One-way detach + free: llama_sampler_chain_backend_init() asserts is_init == false
            // (v1.0.0 src/llama-sampler.cpp:740), so an initialized chain must never be reattached.
            // Detach through the NAT-02 barrier. If it fails, the context may still hold the
            // chain: keep it owned and attached (ReleaseMtp detaches and frees it later), and
            // stop MTP drafting on this slot rather than draft without the p_min gate.
            if (!TrySetSampler(ctx_dft, slot_id, nullptr)) return false;
            if (mtp_backend_chains[sidx] != nullptr) {
                llama_sampler_free(mtp_backend_chains[sidx]);
                mtp_backend_chains[sidx] = nullptr;
            }
            mtp_backend_chain_attached[sidx] = 0u;
        }
#endif

        const int32_t limit = mtp_chain_heads ? std::min(max_draft, mtp_n_layers) : max_draft;
        const std::size_t row_bytes = static_cast<std::size_t>(mtp_n_embd) * sizeof(float);

        bool fused_catchup = false;
        auto& d = mtp_deferred[sidx];
        if (d.pending && !mtp_mem_shared) {
            const bool leads_in = !d.pos.empty() && (d.pos.back() + 1 == static_cast<llama_pos>(n_past)) &&
                                  (static_cast<int32_t>(d.tokens.size()) + 1 <= dft_batch_cap);
            if (!leads_in) {
                if (!MtpFlushDeferred(slot_id)) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, -1, -1);
                    d.Clear();
                    return false;
                }
            }
        }

        BatchClear(dft_batch);
        if (d.pending && !mtp_mem_shared) {
            const auto n_c = static_cast<int32_t>(d.tokens.size());
            for (int32_t m = 0; m < n_c; ++m) {
                const auto idx = static_cast<std::size_t>(m);
                BatchAdd(dft_batch, d.tokens[idx], d.pos[idx], slot_id, /*logits=*/false);
            }
            std::memcpy(dft_batch.embd, d.h.data(), row_bytes * static_cast<std::size_t>(n_c));
            fused_catchup = true;
        }
        const int32_t anchor_idx = dft_batch.n_tokens;
        BatchAdd(dft_batch, id_last, static_cast<llama_pos>(n_past), slot_id, /*logits=*/true);
        std::memcpy(dft_batch.embd + static_cast<std::size_t>(anchor_idx) * static_cast<std::size_t>(mtp_n_embd),
                    mtp_pending_h[sidx].data(), row_bytes);
        int32_t i_last = anchor_idx;

        if (mtp_chain_heads) {
            mtp_chain_h.assign(mtp_pending_h[sidx].begin(), mtp_pending_h[sidx].end());
        }

        llama_memory_t mem_dft = llama_get_memory(ctx_dft);
        llama_pos trim_from = static_cast<llama_pos>(n_past);
        for (int32_t step = 0; step < limit; ++step) {
            if (mtp_chain_heads) {
                llama_memory_seq_rm(mem_dft, slot_id, static_cast<llama_pos>(n_past), -1);
#if defined(SONDER_LLAMACPP_HAS_NEXTN_LAYER_OFFSET)
                llama_set_nextn_layer_offset(ctx_dft, step);
#endif
            }
            if (RunDecode(ctx_dft, dft_batch) != 0) {
                if (step == 0 && fused_catchup && !d.pos.empty()) {
                    trim_from = d.pos.front();
                }
                break;
            }
            if (step == 0 && fused_catchup) {
                d.Clear();
            }

            Token id = LLAMA_TOKEN_NULL;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
            if (!check_p_min && sidx < mtp_backend_chain_attached.size() && mtp_backend_chain_attached[sidx] != 0u) {
                id = llama_get_sampled_token_ith(ctx_dft, i_last);
            }
#endif
            if (id == LLAMA_TOKEN_NULL) {
                id = TrySampleToken(mtp_samplers[sidx].get(), ctx_dft, i_last);
                if (id == LLAMA_TOKEN_NULL) break;
            }
            if (check_p_min) {
                const float* logits = llama_get_logits_ith(ctx_dft, i_last);
                const int32_t n_vocab = llama_vocab_n_tokens(vocab);
                if (logits == nullptr || n_vocab <= 0 ||
                    !DraftTokenPassesPMin(std::span<const float>(logits, static_cast<std::size_t>(n_vocab)), id,
                                          p_min)) {
                    break;
                }
            }
            draft_out.push_back(id);
            if (llama_vocab_is_eog(vocab, id)) break;
            if (static_cast<int32_t>(draft_out.size()) >= limit) break;

            const float* h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last);
            if (h_row == nullptr) break;

            BatchClear(dft_batch);
            if (mtp_chain_heads) {
                mtp_chain_h.insert(mtp_chain_h.end(), h_row, h_row + mtp_n_embd);
                const int32_t n_rows = static_cast<int32_t>(draft_out.size()) + 1;
                if (n_rows > dft_batch_cap) break;
                for (int32_t t = 0; t < n_rows; ++t) {
                    const Token tok = (t == 0) ? id_last : draft_out[static_cast<std::size_t>(t - 1)];
                    BatchAdd(dft_batch, tok, static_cast<llama_pos>(n_past + t), slot_id, t == n_rows - 1);
                    std::memcpy(dft_batch.embd + static_cast<std::size_t>(t) * static_cast<std::size_t>(mtp_n_embd),
                                mtp_chain_h.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(mtp_n_embd),
                                row_bytes);
                }
                i_last = dft_batch.n_tokens - 1;
            } else if (mtp_mem_shared) {
                BatchAdd(dft_batch, id, static_cast<llama_pos>(n_past), slot_id, /*logits=*/true);
                std::memcpy(dft_batch.embd, h_row, row_bytes);
                i_last = 0;
            } else {
                BatchAdd(dft_batch, id, static_cast<llama_pos>(n_past + step + 1), slot_id, /*logits=*/true);
                std::memcpy(dft_batch.embd, h_row, row_bytes);
                i_last = 0;
            }
        }

#if defined(SONDER_LLAMACPP_HAS_NEXTN_LAYER_OFFSET)
        if (mtp_chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0);
        }
#endif
        if (!mtp_mem_shared) {
            if (!llama_memory_seq_rm(mem_dft, slot_id, trim_from, -1)) {
                llama_memory_seq_rm(mem_dft, slot_id, -1, -1);
                d.Clear();
                draft_out.clear();
                return false;
            }
        }
        return true;
    }
#endif
};

std::string_view LlamaCppBackend::UpstreamVersion() noexcept { return SONDER_LLAMACPP_TAG_STRING; }

std::vector<DeviceInfo> LlamaCppBackend::EnumerateDevices() {
    EnsureBackendInitialized();
    const auto captured = DeviceLineRegistry().Snapshot();
    std::vector<DeviceInfo> out;
    const std::size_t count = ggml_backend_dev_count();
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        DeviceInfo info;
        if (const char* n = ggml_backend_dev_name(dev)) info.name = n;
        if (const char* d = ggml_backend_dev_description(dev)) info.description = d;
        info.kind = MapDeviceKind(ggml_backend_dev_type(dev));
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        std::size_t free_b = 0;
        std::size_t total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        info.memory_free_bytes = free_b;
        info.memory_total_bytes = total_b;
        // Attach parsed ggml_vulkan device telemetry when available.
        if (info.name.rfind("Vulkan", 0) == 0 && info.name.size() > 6) {
            const std::string_view suffix(info.name.data() + 6, info.name.size() - 6);
            if (const auto idx = sonder::inference::parse_strict_u64(suffix)) {
                for (const auto& line : captured) {
                    if (line.backend == "vulkan" && line.index.has_value() &&
                        static_cast<std::uint64_t>(*line.index) == *idx) {
                        info.telemetry = line;
                        break;
                    }
                }
            }
        }
        info.device_id = props.device_id != nullptr ? NormalizePciBusId(props.device_id) : std::string();
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<sonder::inference::GgmlDeviceTelemetry> LlamaCppBackend::CapturedGgmlDevices() {
    return DeviceLineRegistry().Snapshot();
}

void LlamaCppBackend::ClearCapturedGgmlDevices() noexcept {
    DeviceLineRegistry().Clear();
    sonder::inference::clear_registered_ggml_device_telemetry();
}

std::string LlamaCppBackend::SystemInfo() {
    EnsureBackendInitialized();
    const char* s = llama_print_system_info();
    return s != nullptr ? std::string(s) : std::string();
}

ModelParamsSummary LlamaCppBackend::ModelParamsFor(const LoadOptions& options) {
    LoadOptions effective = options;
    std::vector<void*> resolved_devices;
    if (options.n_gpu_layers != 0 || !options.devices.empty() || !options.tensor_split.empty() ||
        options.main_gpu != 0) {
        DeviceSelection sel;
        (void)SelectDevices(EnumerateDevices(), options.devices, options.tensor_split, options.main_gpu, &sel);
        effective.tensor_split = sel.tensor_split;
        effective.main_gpu = sel.main_gpu;
        (void)ResolveDevices(sel.names, &resolved_devices);
    }
    std::vector<ggml_backend_dev_t> device_buf;
    std::vector<float> tensor_split_buf;
    return SummarizeModelParams(MakeModelParams(effective, resolved_devices, device_buf, tensor_split_buf));
}

ModelParamsSummary LlamaCppBackend::UpstreamModelDefaults() {
    return SummarizeModelParams(llama_model_default_params());
}

ContextParamsSummary LlamaCppBackend::ContextParamsFor(const LoadOptions& options) {
    return Summarize(MakeContextParams(options));
}

ContextParamsSummary LlamaCppBackend::MtpContextParamsFor(const LoadOptions& options, std::uint32_t main_n_ctx) {
    return Summarize(MakeMtpDraftContextParams(options, main_n_ctx));
}

ContextParamsSummary LlamaCppBackend::UpstreamContextDefaults() {
    return Summarize(llama_context_default_params());
}

LlamaCppBackend::LlamaCppBackend() : impl_(std::make_unique<Impl>()) {
    impl_->owner.store(this, std::memory_order_release);
    RegisterLlamaCppBackendForLora(this, impl_.get(), Impl::LoraHooks());
}
LlamaCppBackend::~LlamaCppBackend() {
    UnbindBackendDeviceHealth(this);
    UnregisterLlamaCppBackendForLora(this);
}
LlamaCppBackend::LlamaCppBackend(LlamaCppBackend&& other) noexcept : impl_(std::move(other.impl_)) {
    MoveBackendDeviceHealth(&other, this);
    if (impl_) {
        impl_->owner.store(this, std::memory_order_release);
        TransferLlamaCppBackendForLora(&other, this);
    } else {
        UnregisterLlamaCppBackendForLora(&other);
    }
}
LlamaCppBackend& LlamaCppBackend::operator=(LlamaCppBackend&& other) noexcept {
    if (this != &other) {
        UnbindBackendDeviceHealth(this);
        MoveBackendDeviceHealth(&other, this);
        UnregisterLlamaCppBackendForLora(this);
        impl_ = std::move(other.impl_);
        if (impl_) {
            impl_->owner.store(this, std::memory_order_release);
            TransferLlamaCppBackendForLora(&other, this);
        } else {
            UnregisterLlamaCppBackendForLora(&other);
        }
    }
    return *this;
}

Status LlamaCppBackend::ResolveModelDevices(const std::vector<std::string>& allowlist, std::vector<void*>* resolved,
                                            DeviceSelection* selection) {
    if (resolved != nullptr) resolved->clear();
    // Validate shape (empty / NUL / count) with the same rules as ResolveDevices.
    if (Status s = ResolveDevices(allowlist, nullptr); !s.ok()) return s;
    DeviceSelection sel;
    if (Status s = SelectDevices(EnumerateDevices(), allowlist, &sel); !s.ok()) return s;
    for (const std::string& note : sel.notes) {
        RouteLog(LogLevel::kInfo, ("device selection: " + note + "\n").c_str());
    }
    Status rs = ResolveDevices(sel.names, resolved);
    if (rs.ok() && selection != nullptr) *selection = std::move(sel);
    return rs;
}

void* LlamaCppBackend::ProjectorDevice(const std::vector<void*>& resolved, SplitMode split_mode,
                                       std::int32_t main_gpu) {
    if (split_mode == SplitMode::kNone && main_gpu >= 0 && static_cast<std::size_t>(main_gpu) < resolved.size()) {
        void* const primary = resolved[static_cast<std::size_t>(main_gpu)];
        if (primary != nullptr &&
            ggml_backend_dev_type(static_cast<ggml_backend_dev_t>(primary)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            return primary;
        }
    }
    for (void* dev : resolved) {
        if (dev != nullptr &&
            ggml_backend_dev_type(static_cast<ggml_backend_dev_t>(dev)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            return dev;
        }
    }
    return nullptr;
}

Status LlamaCppBackend::ResolveDevices(const std::vector<std::string>& device_names, std::vector<void*>* resolved) {
    EnsureBackendInitialized();
    if (resolved != nullptr) resolved->clear();
    if (device_names.size() > llama_max_devices()) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "too many devices (llama.cpp accepts " + std::to_string(llama_max_devices()) + ")");
    }
    std::vector<void*> out;
    out.reserve(device_names.size());
    for (const std::string& name : device_names) {
        if (name.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "device name in devices list is empty");
        }
        if (name.find('\0') != std::string::npos) {
            return Status::Error(ErrorCode::kInvalidArgument, "device name in devices list contains NUL");
        }
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
        if (dev == nullptr) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "device '" + name + "' is not available in this build");
        }
        out.push_back(dev);
    }
    if (resolved != nullptr) *resolved = std::move(out);
    return Status::Ok();
}

Status LlamaCppBackend::ResolveTensorOverrides(const std::vector<TensorOverride>& overrides,
                                               std::vector<void*>* buffer_types) {
    EnsureBackendInitialized();
    if (buffer_types != nullptr) buffer_types->clear();
    if (overrides.size() > llama_max_tensor_buft_overrides()) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "too many tensor overrides (llama.cpp accepts " +
                                 std::to_string(llama_max_tensor_buft_overrides()) + ")");
    }
    for (const TensorOverride& o : overrides) {
        if (o.pattern.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "tensor override pattern is empty");
        }
        try {
            (void)std::regex(o.pattern);
        } catch (const std::regex_error&) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "tensor override pattern is not a valid regex: " + o.pattern);
        }
        ggml_backend_dev_t dev = nullptr;
        std::string lower = o.device;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "cpu") {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        } else if (!o.device.empty()) {
            dev = ggml_backend_dev_by_name(o.device.c_str());
        }
        ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
        if (buft == nullptr) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "tensor override device '" + o.device + "' is not available in this build");
        }
        if (buffer_types != nullptr) buffer_types->push_back(buft);
    }
    return Status::Ok();
}

namespace {

// -1 = use compile-time LinkedLlamaSupportsPrismHadamard(); 0 = force false; 1 = force true.
std::atomic<int> g_prism_hadamard_override_for_test{-1};
std::atomic<std::uint32_t> g_smoke_fault_fail_on_call_for_test{0};
std::atomic<std::int32_t> g_smoke_fault_rc_for_test{-3};
std::atomic<std::uint32_t> g_smoke_fault_calls_observed_for_test{0};

bool EffectivePrismHadamardSupport() noexcept {
    const int ov = g_prism_hadamard_override_for_test.load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    return LinkedLlamaSupportsPrismHadamard();
}

// Greedy decode of a short fixed prompt on a freshly created context; each
// step's logits go through EvaluateSmokeLogits and the continuation goes
// through EvaluateSmokeTokens. Always leaves the KV cache empty.
// `decode` runs one batch. Load passes Impl::RunDecode so the smoke test goes
// through the same device-fault guard (RunBoundBackendDecode) as generation:
// a fault here marks the bound device unhealthy instead of going unrecorded.
using SmokeDecodeFn = std::function<int32_t(llama_batch, Status*)>;
Status RunStartupSmokeTest(llama_context* ctx, const llama_vocab* vocab, std::uint32_t n_batch,
                           const SmokeDecodeFn& decode) {
    if (ctx == nullptr || vocab == nullptr || !decode) {
        return Status::Error(ErrorCode::kLoadFailed, "startup smoke test: context, vocab or decode is null");
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return Status::Error(ErrorCode::kLoadFailed, "startup smoke test: empty vocabulary");
    }
    constexpr std::string_view kPrompt = "The capital of France is";
    constexpr int kSteps = 8;
    std::vector<llama_token> prompt(kPrompt.size() + 2);
    int32_t n = llama_tokenize(vocab, kPrompt.data(), static_cast<int32_t>(kPrompt.size()), prompt.data(),
                               static_cast<int32_t>(prompt.size()), /*add_special=*/true, /*parse_special=*/false);
    if (n < 0 && n != INT32_MIN) {
        prompt.resize(static_cast<std::size_t>(-n));
        n = llama_tokenize(vocab, kPrompt.data(), static_cast<int32_t>(kPrompt.size()), prompt.data(),
                           static_cast<int32_t>(prompt.size()), /*add_special=*/true, /*parse_special=*/false);
    }
    if (n <= 0) {
        return Status::Error(ErrorCode::kLoadFailed, "startup smoke test: tokenization failed");
    }
    prompt.resize(static_cast<std::size_t>(n));
#if defined(SONDER_LLAMACPP_HAS_N_CTX_SEQ)
    const std::uint32_t ctx_limit = llama_n_ctx_seq(ctx);
#else
    const std::uint32_t ctx_limit = llama_n_ctx(ctx);
#endif
    if (static_cast<std::uint64_t>(n) + static_cast<std::uint64_t>(kSteps) > ctx_limit) {
        return Status::Error(ErrorCode::kLoadFailed, "startup smoke test: n_ctx too small");
    }
    const auto clear_mem = [&] {
        if (llama_memory_t mem = llama_get_memory(ctx); mem != nullptr) {
            llama_memory_clear(mem, true);
        }
    };
    const std::uint32_t ctx_batch = std::max<std::uint32_t>(1u, llama_n_batch(ctx));
    const std::size_t chunk = std::max<std::size_t>(1u, std::min<std::uint32_t>(n_batch, ctx_batch));
    std::vector<std::int32_t> out;
    out.reserve(kSteps);
    std::vector<llama_token> pending = prompt;
    for (int step = 0; step < kSteps; ++step) {
        std::size_t off = 0;
        while (off < pending.size()) {
            const std::size_t len = std::min(chunk, pending.size() - off);
            llama_batch b = llama_compat::BatchGetOne(pending.data() + off, static_cast<int32_t>(len));
            Status decode_err;
            if (const int32_t rc = decode(b, &decode_err); rc != 0) {
                clear_mem();
                std::string msg = "startup smoke test: llama_decode failed (rc=" + std::to_string(rc) + ")";
                if (!decode_err.ok()) msg += ": " + decode_err.message;
                return Status::Error(ErrorCode::kLoadFailed, std::move(msg));
            }
            off += len;
        }
        const float* logits = llama_get_logits_ith(ctx, -1);
        if (logits == nullptr) {
            clear_mem();
            return Status::Error(ErrorCode::kLoadFailed, "startup smoke test: no logits");
        }
        std::int32_t best = 0;
        if (Status ls = EvaluateSmokeLogits(std::span<const float>(logits, static_cast<std::size_t>(n_vocab)), best);
            !ls.ok()) {
            clear_mem();
            return ls;
        }
        if (llama_vocab_is_eog(vocab, best)) break;
        out.push_back(best);
        pending.assign(1, best);
    }
    clear_mem();
    return EvaluateSmokeTokens(out, /*logits_finite=*/true);
}

}  // namespace

namespace {
std::optional<PoolingType> QueryModelDefaultPooling(const llama_model* model);
}  // namespace

namespace detail {

ScopedPrismHadamardSupportOverrideForTest::ScopedPrismHadamardSupportOverrideForTest(bool runtime_supported) noexcept
    : previous_(g_prism_hadamard_override_for_test.exchange(runtime_supported ? 1 : 0, std::memory_order_acq_rel)) {}

ScopedPrismHadamardSupportOverrideForTest::~ScopedPrismHadamardSupportOverrideForTest() noexcept {
    g_prism_hadamard_override_for_test.store(previous_, std::memory_order_release);
}

ScopedSmokeDecodeFaultInjectorForTest::ScopedSmokeDecodeFaultInjectorForTest(
    std::uint32_t fail_on_call, std::int32_t fault_rc) noexcept {
    g_smoke_fault_calls_observed_for_test.store(0u, std::memory_order_relaxed);
    g_smoke_fault_rc_for_test.store(fault_rc, std::memory_order_relaxed);
    g_smoke_fault_fail_on_call_for_test.store(fail_on_call, std::memory_order_release);
}

ScopedSmokeDecodeFaultInjectorForTest::~ScopedSmokeDecodeFaultInjectorForTest() noexcept {
    g_smoke_fault_fail_on_call_for_test.store(0u, std::memory_order_release);
}

std::uint32_t ScopedSmokeDecodeFaultInjectorForTest::CallsObserved() noexcept {
    return g_smoke_fault_calls_observed_for_test.load(std::memory_order_acquire);
}

namespace {
std::atomic<std::size_t> g_test_min_pending_before_admit{0u};
std::atomic<std::uint32_t> g_test_min_pending_timeout_ms{0u};
}  // namespace

ScopedWaitForPendingBeforeFirstAdmitForTest::ScopedWaitForPendingBeforeFirstAdmitForTest(
    std::size_t min_pending, std::uint32_t timeout_ms) noexcept {
    g_test_min_pending_timeout_ms.store(timeout_ms, std::memory_order_relaxed);
    g_test_min_pending_before_admit.store(min_pending, std::memory_order_release);
}

ScopedWaitForPendingBeforeFirstAdmitForTest::~ScopedWaitForPendingBeforeFirstAdmitForTest() noexcept {
    g_test_min_pending_before_admit.store(0u, std::memory_order_release);
    g_test_min_pending_timeout_ms.store(0u, std::memory_order_relaxed);
}

}  // namespace detail

Status SelectGreedyWithPromptSeedForTest(const SamplingParams& params, std::span<const std::int32_t> prompt,
                                         std::span<const float> logits, std::int32_t n_ctx,
                                         std::int32_t& selected) {
    selected = -1;
    const auto n_vocab = static_cast<int32_t>(logits.size());
    SamplerPtr sampler;
    SamplerPtr grammar;
    if (Status s = BuildSampler(params, nullptr, n_vocab, n_ctx, sampler, grammar); !s.ok()) return s;
    if (Status s = SeedSamplerFromPrompt(sampler.get(), params, prompt, n_ctx); !s.ok()) return s;
    std::vector<llama_token_data> data(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        data[i] = llama_token_data{static_cast<llama_token>(i), logits[i], 0.0F};
    }
    llama_token_data_array arr{data.data(), data.size(), -1, false};
    if (!TryApplySampler(sampler.get(), &arr) || arr.selected < 0) {
        return Status::Error(ErrorCode::kDecodeFailed, "sampler apply failed");
    }
    selected = data[static_cast<std::size_t>(arr.selected)].id;
    return Status::Ok();
}

Status ReadGgufKeys(const std::string& path, std::vector<std::string>& keys) {
    keys.clear();
    if (path.empty()) {
        return Status::Error(ErrorCode::kLoadFailed, "failed to read GGUF metadata: path is empty");
    }
    gguf_init_params gp{};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(), gp), &gguf_free);
    if (!g) {
        return Status::Error(ErrorCode::kLoadFailed, "failed to read GGUF metadata: " + path);
    }
    const int64_t n = gguf_get_n_kv(g.get());
    if (n > 0) {
        keys.reserve(static_cast<std::size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            if (const char* k = gguf_get_key(g.get(), i); k != nullptr) {
                keys.emplace_back(k);
            }
        }
    }
    return Status::Ok();
}

Status LlamaCppBackend::Load(const LoadOptions& options) {
    if (options.model_path.empty()) {
        return Status::Error(ErrorCode::kInvalidArgument, "model_path is empty");
    }
    // Validate placement and context options before touching the file so a bad
    // flag fails fast.
    if (Status s = ValidatePlacementOptions(options); !s.ok()) {
        return s;
    }
    LoadOptions effective_options = options;
    std::vector<void*> resolved_devices;
    std::vector<std::string> effective_device_names;
    if (options.n_gpu_layers != 0 || !options.devices.empty() || !options.tensor_split.empty() ||
        options.main_gpu != 0) {
        if (Status s = ResolveDevices(options.devices, nullptr); !s.ok()) {
            return s;
        }
        DeviceSelection sel;
        if (Status s = SelectDevices(EnumerateDevices(), options.devices, options.tensor_split, options.main_gpu, &sel);
            !s.ok()) {
            return s;
        }
        for (const std::string& note : sel.notes) {
            RouteLog(LogLevel::kInfo, ("device selection: " + note + "\n").c_str());
        }
        if (Status s = ResolveDevices(sel.names, &resolved_devices); !s.ok()) {
            return s;
        }
        if (options.n_gpu_layers != 0) effective_device_names = sel.names;
        effective_options.devices = std::move(sel.names);
        effective_options.tensor_split = std::move(sel.tensor_split);
        effective_options.main_gpu = sel.main_gpu;
    }
    std::vector<void*> override_buffers;
    if (Status s = ResolveTensorOverrides(options.tensor_overrides, &override_buffers); !s.ok()) {
        return s;
    }
    if (Status s = ValidateContextOptions(options); !s.ok()) {
        return s;
    }
    if (!options.vocab_only) {
        ggml_type checked_k = GGML_TYPE_COUNT;
        ggml_type checked_v = GGML_TYPE_COUNT;
        if (Status s = ResolveGgmlKvType(options.type_k, checked_k); !s.ok()) return s;
        if (Status s = ResolveGgmlKvType(options.type_v, checked_v); !s.ok()) return s;
    }
    if (!effective_options.tensor_split.empty() && effective_options.tensor_split.size() > llama_max_devices()) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "tensor_split exceeds llama_max_devices (" + std::to_string(llama_max_devices()) + ")");
    }
    std::error_code ec;
    const std::filesystem::path fs_path(std::u8string(options.model_path.begin(), options.model_path.end()));
    if (!std::filesystem::is_regular_file(fs_path, ec)) {
        return Status::Error(ErrorCode::kFileNotFound, "model file not found: " + options.model_path);
    }
    if (!options.mmproj_path.empty() && !options.vocab_only) {
#if !defined(SONDER_LLAMACPP_HAS_MTMD)
        return Status::Error(ErrorCode::kInvalidArgument,
                             "mmproj_path requires a build with SONDER_WITH_MTMD=ON (libmtmd unsupported)");
#else
        const std::filesystem::path mm_path(std::u8string(options.mmproj_path.begin(), options.mmproj_path.end()));
        if (!std::filesystem::is_regular_file(mm_path, ec)) {
            return Status::Error(ErrorCode::kFileNotFound, "mmproj file not found: " + options.mmproj_path);
        }
#endif
    }
    if (!options.vocab_only && options.n_batch == 0) {
        return Status::Error(ErrorCode::kInvalidArgument, "n_batch must be > 0");
    }
    if (options.max_pending_requests > kMaxPendingRequests) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "max_pending_requests exceeds kMaxPendingRequests (" +
                                 std::to_string(kMaxPendingRequests) + ")");
    }
    if (options.max_pending_prompt_bytes > kMaxPendingPromptBytes) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "max_pending_prompt_bytes exceeds kMaxPendingPromptBytes (" +
                                 std::to_string(kMaxPendingPromptBytes) + ")");
    }

    // Pure metadata check, run before Unload() so a refused load keeps the
    // model that is already loaded.
    if (!options.vocab_only) {
        // Fail fast with exact remediation when loading an un-reblocked PQ2_0 (type 142) GGUF.
        // Checked before ReadGgufKeys so llama.cpp does not emit invalid-type reader noise.
        // Only a positively identified pq2_tensor_count > 0 blocks Load; read/parse failures
        // fall through so llama.cpp reports its own diagnostic unchanged.
        Pq2GgufInspection pq2_insp;
        if (InspectPq2Gguf(fs_path, pq2_insp).ok() && pq2_insp.pq2_tensor_count > 0u) {
            return Status::Error(
                ErrorCode::kUnsupported,
                "model contains " + std::to_string(pq2_insp.pq2_tensor_count) +
                    " un-reblocked PQ2_0 (type 142) tensor(s) unsupported by pinned llama.cpp v1.1.1; "
                    "re-block losslessly to stock Q2_0 (group 64) with: sonder-infer reblock-pq2 --input \"" +
                    options.model_path + "\" --output <out-q2.gguf>");
        }
        std::vector<std::string> gguf_keys;
        // A metadata read failure is not fatal here: llama.cpp reports its own
        // load error below. Only a positive Hadamard marker blocks the load.
        if (ReadGgufKeys(options.model_path, gguf_keys).ok()) {
            if (Status s = EvaluateHadamardGuard(gguf_keys, EffectivePrismHadamardSupport(), options.model_path);
                !s.ok()) {
                return s;
            }
        }
    }

    EnsureBackendInitialized();
    Unload();

    const auto start = Clock::now();
    std::vector<ggml_backend_dev_t> device_buf;
    std::vector<float> tensor_split_buf;
    llama_model_params mp = MakeModelParams(effective_options, resolved_devices, device_buf, tensor_split_buf);
    const bool moe_cpu = options.n_gpu_layers == 0 &&
        std::all_of(resolved_devices.begin(), resolved_devices.end(), [](void* d) {
            return ggml_backend_dev_type(static_cast<ggml_backend_dev_t>(d)) == GGML_BACKEND_DEVICE_TYPE_CPU;
        }) && std::all_of(override_buffers.begin(), override_buffers.end(), [](void* buft) {
            return buft == ggml_backend_cpu_buffer_type();
        });
    if (options.enable_fused_q4_cpu_moe_swiglu && moe_cpu && !options.moe_cache_mib &&
        !options.vocab_only && HasRoutedMoeAvx2Support()) {
        // Opt-in fused Q4 CPU MoE disables CPU_REPACK pre-load so native contiguous Q4_0
        // buffers remain directly readable by InstallCpuMoe().
        mp.use_extra_bufts = false;
    }
    // Null-terminated list; patterns point into `options`, which outlives the load.
    std::vector<llama_model_tensor_buft_override> overrides;
    if (!options.tensor_overrides.empty()) {
        overrides.reserve(options.tensor_overrides.size() + 1);
        for (std::size_t i = 0; i < options.tensor_overrides.size(); ++i) {
            overrides.push_back({options.tensor_overrides[i].pattern.c_str(),
                                 static_cast<ggml_backend_buffer_type_t>(override_buffers[i])});
        }
        overrides.push_back({nullptr, nullptr});
        mp.tensor_buft_overrides = overrides.data();
    }

    std::string compat_err;
    llama_model* model = nullptr;
    if (Status s = RunGuarded(ErrorCode::kLoadFailed, "llama_model_load_from_file", [&] {
            model = LoadModelWithGgufCompat(options.model_path, mp, impl_->compat_overlay, &compat_err);
            return Status::Ok();
        });
        !s.ok()) {
        return s;
    }
    if (model == nullptr) {
        return Status::Error(
            ErrorCode::kLoadFailed,
            compat_err.empty() ? ("llama.cpp failed to load: " + options.model_path)
                               : ("llama.cpp failed to load: " + options.model_path + " (" + compat_err + ")"));
    }
    if (impl_->compat_overlay.active() && !impl_->compat_overlay.inspection().detail.empty()) {
        const std::string line = "gguf_compat: " + impl_->compat_overlay.inspection().detail + "\n";
        RouteLog(LogLevel::kInfo, line.c_str());
    }
    impl_->model = model;
    impl_->vocab = llama_model_get_vocab(model);
    impl_->options = effective_options;
    impl_->effective_device_names = std::move(effective_device_names);
    impl_->architecture = ReadModelArchitecture(model);
    impl_->aux_domain = ResolveAuxExecutionDomain(options.n_gpu_layers, options.main_gpu, options.devices);
    if (options.shared_aux_gate != nullptr) {
        impl_->aux_gate = options.shared_aux_gate;
    } else {
        impl_->aux_gate = DefaultProcessAuxGate();
    }
    impl_->aux_domain_handle = impl_->aux_gate->ResolveDomain(impl_->aux_domain);

    if (!options.vocab_only) {
        std::uint64_t model_n_swa = 0;
#if defined(SONDER_LLAMACPP_HAS_MODEL_N_SWA)
        if (const int32_t raw_swa = llama_model_n_swa(model); raw_swa > 0) {
            model_n_swa = static_cast<std::uint64_t>(raw_swa);
        }
#endif
#if defined(SONDER_LLAMACPP_HAS_SWA_FULL)
        const bool swa_qualified = (model_n_swa > 0);
#else
        const bool swa_qualified = false;
#endif
        {
            // A server-wide context length must not push an embedding/rerank
            // model past its n_ctx_train (a generative model keeps it).
            const std::optional<PoolingType> declared_pooling = QueryModelDefaultPooling(model);
            const bool embedding_or_rerank = declared_pooling.has_value() && *declared_pooling != PoolingType::kNone;
            const std::int32_t n_ctx_train = llama_model_n_ctx_train(model);
            const ContextClampDecision clamp = ClampContextForModel(
                options.n_ctx, n_ctx_train > 0 ? static_cast<std::uint32_t>(n_ctx_train) : 0u, embedding_or_rerank);
            if (clamp.clamped) {
                impl_->options.n_ctx = clamp.n_ctx;
                const std::string line = "context_clamp: " + clamp.log + "\n";
                RouteLog(LogLevel::kWarn, line.c_str());
            }
        }
        llama_context_params cp = MakeContextParams(impl_->options, swa_qualified);
        // Optional CPLM sidecar discovery, strict fail-closed validation, and live serving setup.
        {
            std::string sidecar_err;
            const auto sidecar_path = CplmHead::DiscoverSidecarPath(fs_path, &sidecar_err);
            if (!sidecar_err.empty()) {
                impl_->Release();
                return Status::Error(ErrorCode::kLoadFailed, "CPLM sidecar error: " + sidecar_err);
            }
            if (sidecar_path.has_value()) {
                std::string model_arch;
                if (!IsCplmSupportedArch(model, model_arch) ||
                    impl_->architecture != sonder::inference::ModelArchitecture::attention_only ||
                    (llama_model_has_encoder(model) && !llama_model_has_decoder(model))) {
                    impl_->Release();
                    return Status::Error(
                        ErrorCode::kLoadFailed,
                        "CPLM sidecar rejected: unsupported model architecture '" + model_arch +
                            "' (live hidden-state capture requires causal qwen3 or glm4moe)");
                }
                const std::optional<PoolingType> declared_pooling = QueryModelDefaultPooling(model);
                if (declared_pooling.has_value() && *declared_pooling != PoolingType::kNone) {
                    impl_->Release();
                    return Status::Error(
                        ErrorCode::kLoadFailed,
                        "CPLM sidecar rejected: pooled/embedding/reranker models are unsupported");
                }
                auto loaded = std::make_unique<CplmHead>();
                const std::int32_t n_embd_i = llama_model_n_embd(model);
                const std::int32_t n_vocab_i = llama_vocab_n_tokens(impl_->vocab);
                if (n_embd_i <= 0 || n_vocab_i <= 0) {
                    impl_->Release();
                    return Status::Error(ErrorCode::kLoadFailed,
                                         "CPLM sidecar load failed: invalid model n_embd/n_vocab");
                }
                if (!CplmHead::LoadFromSafetensors(*sidecar_path,
                                                   static_cast<std::size_t>(n_embd_i),
                                                   static_cast<std::size_t>(n_vocab_i),
                                                   *loaded, sidecar_err)) {
                    impl_->Release();
                    return Status::Error(ErrorCode::kLoadFailed,
                                         "CPLM sidecar rejected: " + sidecar_err);
                }
                const bool is_glm4moe = (model_arch == "glm4moe");
                const std::string gguf_hidden =
                    is_glm4moe ? ReadModelMetadataValue(model, "glm4moe.embedding_length") : std::string{};
                const std::string gguf_vocab =
                    is_glm4moe ? ReadModelMetadataValue(model, "glm4moe.vocab_size") : std::string{};
                const std::string gguf_bos =
                    is_glm4moe ? ReadModelMetadataValue(model, "tokenizer.ggml.bos_token_id") : std::string{};
                const std::string gguf_fim_sep =
                    is_glm4moe ? ReadModelMetadataValue(model, "tokenizer.ggml.fim_sep_token_id") : std::string{};
                const std::string gguf_nextn =
                    is_glm4moe ? ReadModelMetadataValue(model, "glm4moe.nextn_predict_layers") : std::string{};
                const CplmConfig& cplm_cfg = loaded->config();
                const CplmCompanionMetadata companion_meta{
                    model_arch, n_embd_i, n_vocab_i, cplm_cfg.hidden_size, cplm_cfg.vocab_size,
                    cplm_cfg.bos_token_id, gguf_hidden, gguf_vocab, gguf_bos, gguf_fim_sep, gguf_nextn};
                if (!CplmCompanionMatchesModel(companion_meta)) {
                    impl_->Release();
                    return Status::Error(ErrorCode::kLoadFailed,
                                         "CPLM sidecar rejected: model/companion hidden_size, vocab_size, "
                                         "sep_token_id, or GLM NextN metadata mismatch");
                }
                if (loaded->config().use_pmi_prior) {
                    if (!LoadGgufLmHeadMeanFp32(fs_path,
                                                static_cast<std::size_t>(n_embd_i),
                                                static_cast<std::size_t>(n_vocab_i),
                                                impl_->cplm_lm_w_mean, sidecar_err)) {
                        impl_->Release();
                        return Status::Error(ErrorCode::kLoadFailed,
                                             "CPLM sidecar rejected: " + sidecar_err);
                    }
                }
                impl_->cplm_final_logit_softcap = 0.0F;
                char sc_buf[64]{};
                if (llama_model_meta_val_str(model, (model_arch + ".final_logit_softcapping").c_str(),
                                             sc_buf, sizeof(sc_buf)) > 0) {
                    char* sc_end = nullptr;
                    const float sc_val = static_cast<float>(std::strtod(sc_buf, &sc_end));
                    if (sc_end != sc_buf && std::isfinite(sc_val) && sc_val > 0.0F) {
                        impl_->cplm_final_logit_softcap = sc_val;
                    }
                }
                impl_->cplm_head = std::move(loaded);
                cp.embeddings = true;
                cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
                // Only public IDs 0..n_slots-1 are scheduling targets. Each public slot
                // exclusively owns private scratch ID n_slots + slot in the same unified KV.
                // Note: MakeContextParams leaves cp.offload_kqv/op_offload=true as upstream defaults;
                // gate on CPU-only (!llama_supports_gpu_offload && n_gpu_layers == 0) and clear both
                // offload flags when reserving TREE2 scratch sequences.
                impl_->cplm_tree_reserved = !llama_supports_gpu_offload() && options.n_gpu_layers == 0 &&
                    cp.n_seq_max >= 1 && cp.n_seq_max <= 4 &&
                    cp.kv_unified && cp.type_k == GGML_TYPE_Q8_0 && cp.type_v == GGML_TYPE_Q8_0 &&
                    cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED &&
                    impl_->cplm_head->config().use_induction &&
                    impl_->cplm_head->config().bos_token_id >= 0;
                if (impl_->cplm_tree_reserved) {
                    impl_->tree_prior.resize(cp.n_seq_max);
                    cp.n_seq_max *= 2;
                    cp.offload_kqv = false;
#if defined(SONDER_LLAMACPP_HAS_OP_OFFLOAD)
                    cp.op_offload = false;
#endif
                }
#endif
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
                cp.n_outputs_max = cp.n_batch;
                cp.n_outputs_max_per_seq = cp.n_batch;
#endif
                const std::string line =
                    "cplm_sidecar: active ('" + sidecar_path->string() +
                    "' arch=" + model_arch +
                    " dim=" + std::to_string(impl_->cplm_head->config().dim) +
                    " lex=" + (impl_->cplm_head->config().use_novel_lexical_mem ? "1" : "0") +
                    " lex_resident_bytes=" + std::to_string(impl_->cplm_head->LexicalResidentBytes()) +
                    " lex_allocated_bytes=" + std::to_string(impl_->cplm_head->LexicalAllocatedBytes()) +
                    ")\n";
                RouteLog(LogLevel::kInfo, line.c_str());
            }
        }
        cp.abort_callback = &Impl::AbortCallback;
        cp.abort_callback_data = impl_.get();
        const StreamPriority main_ctx_prio = EffectiveMainStreamPriority(
            options.workload_role, options.main_stream_priority, options.aux_stream_priority);
        if (options.graph_telemetry_enabled) {
            GraphTelemetryConfig gcfg;
            gcfg.level = sonder::inference::TelemetryLevel::deep;
            gcfg.sample_every_n = options.graph_telemetry_sample_every;
            gcfg.collect_timings = options.graph_telemetry_timings;
            impl_->graph_telemetry.Configure(gcfg);
            cp.cb_eval = &GraphEvalCallback;
            cp.cb_eval_user_data = &impl_->graph_telemetry;
        } else {
            impl_->graph_telemetry.Disable();
            cp.cb_eval = nullptr;
            cp.cb_eval_user_data = nullptr;
        }
        if (Status s = RunGuarded(ErrorCode::kLoadFailed, "llama_init_from_model", [&] {
                ScopedGgmlCudaStreamPriority cuda_prio_guard(main_ctx_prio);
                impl_->ctx = llama_init_from_model(model, cp);
                return Status::Ok();
            });
            !s.ok()) {
            impl_->Release();
            return s;
        }
        if (impl_->ctx == nullptr) {
            impl_->Release();
            return Status::Error(ErrorCode::kLoadFailed, "llama.cpp failed to create context");
        }

        // Encoder-only models and pooled contexts (embedding MEAN/CLS/LAST or
        // reranker RANK) do not produce generative next-token logits, so the
        // greedy-decode smoke test does not apply to them.
        const bool smoke_applicable =
            !(llama_model_has_encoder(model) && !llama_model_has_decoder(model)) &&
            llama_pooling_type(impl_->ctx) == LLAMA_POOLING_TYPE_NONE;
        if (options.startup_smoke_test && smoke_applicable) {
            if (Status s = RunGuarded(ErrorCode::kLoadFailed, "RunStartupSmokeTest", [&] {
                    return RunStartupSmokeTest(
                        impl_->ctx, impl_->vocab, options.n_batch,
                        [this](llama_batch b, Status* err) -> int32_t {
                            return RunBoundBackendDecode(
                                impl_->owner.load(std::memory_order_acquire), [&]() -> int32_t {
                                    const std::uint32_t target =
                                        g_smoke_fault_fail_on_call_for_test.load(std::memory_order_acquire);
                                    if (target > 0u) {
                                        const std::uint32_t cur =
                                            g_smoke_fault_calls_observed_for_test.fetch_add(
                                                1u, std::memory_order_acq_rel) +
                                            1u;
                                        if (cur == target) {
                                            const std::int32_t rc =
                                                g_smoke_fault_rc_for_test.load(std::memory_order_relaxed);
                                            if (err != nullptr) {
                                                *err = Status::Error(ErrorCode::kDecodeFailed,
                                                                     "injected mid-smoke decode fault");
                                            }
                                            return rc != 0 ? rc : -3;
                                        }
                                    }
                                    return TryDecode(impl_->ctx, b, err);
                                });
                        });
                });
                !s.ok()) {
                impl_->Release();
                return s;
            }
        }

        // Pre-allocate reusable decode batch sized to the context's n_batch.
        const auto cap = static_cast<int32_t>(std::max<uint32_t>(1, llama_n_batch(impl_->ctx)));
        int32_t decode_batch_width = 1;
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        if (impl_->cplm_tree_reserved) decode_batch_width = 2;
#endif
        impl_->batch = llama_compat::BatchInit(cap, /*embd=*/0, decode_batch_width);
        impl_->batch_cap = cap;
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
        impl_->ctx_outputs_max =
            cp.n_outputs_max > 0 ? std::min<int32_t>(cap, static_cast<int32_t>(cp.n_outputs_max)) : cap;
        impl_->ctx_outputs_max_per_seq =
            cp.n_outputs_max_per_seq > 0
                ? std::min<int32_t>(impl_->ctx_outputs_max, static_cast<int32_t>(cp.n_outputs_max_per_seq))
                : impl_->ctx_outputs_max;
#else
        impl_->ctx_outputs_max = cap;
        impl_->ctx_outputs_max_per_seq = cap;
#endif
        impl_->batch_allocated = true;
        impl_->ConfigureKvTelemetry(cp);

        // Initialize per-slot KV prefix cache metadata & L2 host-RAM Radix cache.
        const std::uint32_t n_slots = std::clamp<uint32_t>(options.n_slots, 1, kMaxSlots);
        impl_->slots.resize(n_slots);
        impl_->spec_verifier.configure_slot_windows(n_slots);
        impl_->slot_busy.assign(n_slots, 0u);
        impl_->slot_mtp_synced.assign(n_slots, false);
        impl_->cplm_sessions.resize(n_slots);
        if (impl_->cplm_head != nullptr) {
            if (options.enable_cplm_q8_projections) {
                bool scale_rejected = false;
                if (!impl_->cplm_head->SetUseQ8Projections(true, &scale_rejected) && !scale_rejected) {
                    impl_->Release();
                    return Status(ErrorCode::kInvalidArgument,
                                  "CPLM Q8 packing requires compatible geometry and enough memory");
                }
                if (scale_rejected && impl_->cplm_head->use_q8_projections()) {
                    impl_->Release();
                    return Status(ErrorCode::kLoadFailed,
                                  "CPLM FP32 fallback did not disable packed projections");
                }
            }
            impl_->stat_cplm_q8_projection_bytes.store(
                static_cast<std::uint64_t>(impl_->cplm_head->q8_projection_bytes()),
                std::memory_order_relaxed);
            impl_->stat_cplm_resident_payload_bytes.store(
                static_cast<std::uint64_t>(impl_->cplm_head->LexicalResidentBytes()),
                std::memory_order_relaxed);
            if (options.enable_cplm_q8_pointer_keys &&
                (impl_->cplm_head->config().dim == 0u || (impl_->cplm_head->config().dim % 32u) != 0u)) {
                impl_->Release();
                return Status(ErrorCode::kInvalidArgument,
                              "enable_cplm_q8_pointer_keys requires CPLM dim divisible by 32");
            }
            const std::size_t n_vocab_sz =
                (impl_->vocab != nullptr)
                    ? static_cast<std::size_t>(std::max<int32_t>(0, llama_vocab_n_tokens(impl_->vocab)))
                    : 0u;
            if (impl_->cplm_head->weights().contextual_richgate_12f_decl.enabled && impl_->vocab != nullptr) {
                std::string piece_slab;
                piece_slab.reserve(n_vocab_sz * 6u);
                std::vector<std::pair<std::size_t, std::size_t>> spans;
                spans.reserve(n_vocab_sz);
                char stack_buf[64]{};
                for (std::size_t tid = 0u; tid < n_vocab_sz; ++tid) {
                    const std::size_t off = piece_slab.size();
                    const int32_t n = llama_token_to_piece(
                        impl_->vocab, static_cast<llama_token>(tid),
                        stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, /*special=*/false);
                    if (n > 0) {
                        piece_slab.append(stack_buf, static_cast<std::size_t>(n));
                    } else {
                        const char* txt = llama_vocab_get_text(impl_->vocab, static_cast<llama_token>(tid));
                        if (txt != nullptr) {
                            piece_slab.append(txt);
                        }
                    }
                    spans.emplace_back(off, piece_slab.size() - off);
                }
                std::vector<std::string_view> vocab_pieces;
                vocab_pieces.reserve(spans.size());
                for (const auto& [off, len] : spans) {
                    vocab_pieces.emplace_back(piece_slab.data() + off, len);
                }
                impl_->cplm_head->BindDeclarationKeywordVocab(vocab_pieces);
            }
            impl_->cplm_ws.EnsureVocab(n_vocab_sz);
            impl_->cplm_ws.EnsureDim(impl_->cplm_head->config().dim);
            if (impl_->cplm_head->use_q8_projections()) {
                impl_->cplm_ws.EnsureQ8Proj(impl_->cplm_head->config().hidden_size,
                                            impl_->cplm_head->config().dim,
                                            impl_->cplm_head->config().use_induction);
            }
            if (impl_->cplm_head->weights().morph_indptr.size() > 1u) {
                impl_->cplm_ws.EnsureMorph(impl_->cplm_head->weights().morph_indptr.size() - 1u);
            }
            impl_->cplm_lp_scratch.resize(n_vocab_sz);
            for (std::uint32_t i = 0; i < n_slots; ++i) {
                impl_->cplm_sessions[i].Init(impl_->cplm_head.get());
                if (options.enable_cplm_q8_pointer_keys) {
                    if (!impl_->cplm_sessions[i].SetUseQ8PointerKeys(true)) {
                        impl_->Release();
                        return Status(ErrorCode::kInvalidArgument,
                                      "enable_cplm_q8_pointer_keys requires CPLM dim divisible by 32");
                    }
                }
            }
        }
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
        impl_->slot_backend_samplers.resize(n_slots);
#endif
        {
            const bool requested = options.enable_fused_q4_cpu_moe_swiglu;
            const bool adaptive_requested = (options.moe_adaptive_top_p > 0.0F);
            const int requested_max_k =
                options.moe_adaptive_max_k > 0 ? options.moe_adaptive_max_k : adaptive_moe::kMaxSelected;
            const bool avx2 = HasRoutedMoeAvx2Support();
            std::string reason;
            LiveCpuMoeInstallResult install_info{};
            impl_->stat_fused_q4_moe_executed.store(0u, std::memory_order_relaxed);
            if (requested && moe_cpu && avx2 && options.moe_cache_mib) {
                reason = "moe_cache_active";
            } else if (requested && moe_cpu && avx2) {
                const int resolved_threads = llama_n_threads(impl_->ctx);
                const int moe_threads = resolved_threads > 0 ? resolved_threads : options.n_threads;
                MoeRoutingObserver obs;
                {
                    std::lock_guard<std::mutex> olk(impl_->moe_route_observer_mu);
                    obs = impl_->moe_route_observer;
                }
                LiveCpuMoePq2DispatchFn pq2_cb = nullptr;
                void* pq2_ctx = nullptr;
                if (options.enable_pq2_routed_cpu_moe) {
                    pq2_cb = [](void* ctx, int layer_id, int expected_experts, int expected_ffn,
                                int batch, int slots,
                                const int (&ids)[4][3], const float (&weights)[4][3],
                                const RoutedMoeQ8* x, std::size_t nx,
                                RoutedMoeQ8* hidden, std::size_t nh,
                                float* y, std::size_t ny) noexcept -> bool {
                        auto* impl_ptr = static_cast<Impl*>(ctx);
                        return impl_ptr != nullptr &&
                               impl_ptr->TryDispatchPq2RoutedMoeImpl(batch, slots, ids, weights,
                                                                     x, nx, hidden, nh, y, ny,
                                                                     layer_id, expected_experts, expected_ffn);
                    };
                    pq2_ctx = impl_.get();
                }
                LiveCpuMoeAdaptiveOptions adaptive_opts{};
                if (adaptive_requested) {
                    adaptive_opts.enabled = true;
                    adaptive_opts.policy.p = options.moe_adaptive_top_p;
                    adaptive_opts.policy.min_k = 1;
                    adaptive_opts.policy.max_k = requested_max_k;
                }
                impl_->live_cpu_moe = InstallCpuMoe(impl_->ctx, moe_threads,
                                                    impl_->stat_fused_q4_moe_executed, reason,
                                                    options.cpu_moe_down_encoding, &install_info,
                                                    std::move(obs), pq2_cb, pq2_ctx, adaptive_opts);
            }
            const bool layout_compatible = static_cast<bool>(impl_->live_cpu_moe);
            auto diag = EvaluateFusedQ4CpuMoeEligibility(requested, moe_cpu, avx2, layout_compatible);
            if (!reason.empty()) diag.fallback_reason = std::move(reason);
            diag.down_had32 = install_info.down_had32;
            diag.down_encoding = std::move(install_info.down_encoding);
            diag.resident_bytes = install_info.resident_bytes;
            const int diag_max_k =
                (adaptive_requested && layout_compatible && install_info.adaptive_max_k > 0)
                    ? install_info.adaptive_max_k
                    : (adaptive_requested ? requested_max_k : 0);
            auto adaptive_diag = EvaluateAdaptiveCpuMoeEligibility(
                adaptive_requested, options.moe_adaptive_top_p, diag_max_k,
                requested, diag.effective, diag.fallback_reason);
            {
                std::lock_guard<std::mutex> lk(impl_->fused_q4_moe_mu);
                impl_->fused_q4_moe_diag = std::move(diag);
            }
            {
                std::lock_guard<std::mutex> lk(impl_->adaptive_cpu_moe_mu);
                impl_->adaptive_cpu_moe_diag = std::move(adaptive_diag);
                impl_->adaptive_cpu_moe_weak =
                    (adaptive_requested && layout_compatible) ? impl_->live_cpu_moe : std::weak_ptr<LiveCpuMoe>{};
            }
        }
        impl_->swa_window = model_n_swa;
        impl_->swa_retained_slack = static_cast<std::uint64_t>(llama_n_ubatch(impl_->ctx));
        impl_->swa_compact_active =
            (options.swa_kv_mode == sonder::inference::SwaKvMode::CompactIfQualified) && swa_qualified;
        impl_->slot_swa_guards.resize(n_slots);
        for (auto& guard : impl_->slot_swa_guards) {
            guard.Configure(options.swa_kv_mode, impl_->swa_window, impl_->swa_retained_slack, swa_qualified);
            guard.ResetCounters();
        }
        {
            std::lock_guard<std::mutex> lk(impl_->swa_rollback_diag_mu);
            impl_->swa_rollback_diag = {};
            impl_->swa_rollback_diag.compact_active = impl_->swa_compact_active;
        }
        impl_->slot_mtp_pending_h_pos.assign(n_slots, -1);
        impl_->slot_checkpoints.assign(n_slots, {});
        {
            PrefixCheckpointConfig ckpt_cfg;
            ckpt_cfg.enabled = options.prefix_cache;
            ckpt_cfg.spacing_tokens = options.checkpoint_spacing_tokens;
            ckpt_cfg.dense_spacing_tokens = options.checkpoint_dense_spacing_tokens;
            ckpt_cfg.max_per_request = options.checkpoint_max_per_slot;
            ckpt_cfg.cache_ram_mb = options.cache_ram_mib;
            impl_->checkpoint_config = SanitizeConfig(ckpt_cfg);
            const bool runtime_stateful = llama_model_is_hybrid(model) || llama_model_is_recurrent(model);
#if defined(SONDER_LLAMACPP_HAS_SWA_FULL)
            const bool swa_full_active = cp.swa_full;
#else
            const bool swa_full_active = false;
#endif
            const bool slot_restore_allowed = !impl_->swa_compact_active;
            impl_->checkpoint_mode = ClassifyCheckpointMode(
                {}, model_n_swa > 0 && !swa_full_active,
                runtime_stateful || (impl_->architecture != sonder::inference::ModelArchitecture::attention_only),
                impl_->checkpoint_config, swa_full_active, slot_restore_allowed);
            const HostCacheBudgetSplit host_budget =
                SplitHostCacheBudget(impl_->checkpoint_config.cache_ram_mb, impl_->checkpoint_mode);
            impl_->checkpoint_host_tier.Configure(host_budget.checkpoint_bytes,
                                                  impl_->checkpoint_config.host_max_entries);
            impl_->radix_cache.SetMaxBytes(host_budget.radix_bytes);
            impl_->checkpoint_stats = PrefixCheckpointStats{};
            impl_->SyncCheckpointStats();
        }
        {
            SlotModelIdentity id{};
            const std::filesystem::path model_fs_path(
                std::u8string(options.model_path.begin(), options.model_path.end()));
            if (ComputeGgufModelIdentity(model_fs_path, id).ok()) {
                impl_->slot_model_identity = id;
                impl_->has_slot_model_identity = true;
            } else {
                impl_->slot_model_identity = {};
                impl_->has_slot_model_identity = false;
            }
        }
        for (std::uint32_t i = 0; i < n_slots; ++i) {
            impl_->slots[i].id = static_cast<std::int32_t>(i);
            impl_->slots[i].tokens.clear();
            impl_->slots[i].session_key.clear();
            impl_->slots[i].cache_scope.clear();
            if (!impl_->slots[i].active) impl_->slots[i].owner_tag.clear();
            impl_->slots[i].last_used = 0;
            impl_->slots[i].owner_tag.clear();
            impl_->slots[i].active = false;
            impl_->slots[i].last_active_ms = 0;
        }
        impl_->slot_clock = 0;
        PrefixCoalescerConfig coalesce_cfg;
        coalesce_cfg.enabled = options.prefix_cache && options.prefix_coalesce && (n_slots > 1);
        coalesce_cfg.architecture = impl_->architecture;
        coalesce_cfg.has_valid_checkpoint = false;
        coalesce_cfg.min_coalesce_prefix_tokens = options.min_coalesce_prefix_tokens;
        coalesce_cfg.max_followers_per_producer = options.max_followers_per_producer;
        coalesce_cfg.max_coalesce_wait_ms = options.max_coalesce_wait_ms;
        impl_->prefix_coalescer.Configure(coalesce_cfg);
        impl_->SyncCoalescerStats();

        SharedPrefixDecodePlannerConfig decode_coalesce_cfg;
        decode_coalesce_cfg.enabled = coalesce_cfg.enabled && cp.kv_unified;
        decode_coalesce_cfg.architecture = impl_->architecture;
        decode_coalesce_cfg.has_valid_checkpoint = false;
        decode_coalesce_cfg.min_shared_prefix_tokens = options.min_coalesce_prefix_tokens;
        decode_coalesce_cfg.swa_window_tokens =
            (impl_->swa_window > 0) ? static_cast<std::size_t>(impl_->swa_window) : 0u;
        decode_coalesce_cfg.kv_bytes_per_token = impl_->EstimateModelKvBytesPerToken(cp).value_or(0u);
        impl_->shared_prefix_decode_planner.Configure(decode_coalesce_cfg);
        impl_->shared_kv_lineage.Resize(n_slots);
        if (options.enable_shared_prefix_gqa_cpu_hook && options.n_gpu_layers == 0 && options.n_threads > 1) {
            impl_->shared_prefix_gqa_pool =
                std::make_unique<GqaDecodeThreadPool>(static_cast<std::size_t>(options.n_threads));
        } else {
            impl_->shared_prefix_gqa_pool.reset();
        }
        impl_->SyncSharedPrefixDecodeStats();
        if (options.enable_shared_prefix_gqa_cpu_hook) {
            RouteLog(LogLevel::kInfo,
                     "shared_prefix_gqa_cpu_hook: enabled (Patch 0009 live llama_decode CPU BF16/Q8_0/Q4_0 "
                     "shared-prefix FlashAttention hook active for verified seq_cp unified-KV groups; "
                     "ineligible calls fall back to upstream ggml)\n");
        }

#if defined(SONDER_LLAMACPP_HAS_MTMD)
        if (!options.mmproj_path.empty()) {
            mtmd_context_params mp_mtmd = mtmd_context_params_default();
            // Pin the projector to the allowed accelerator (or main_gpu in
            // SplitMode::kNone); with no allowed accelerator it stays on CPU
            // (a null device with use_gpu=true would let clip pick any GPU,
            // including an unlisted iGPU or a duplicate backend view).
            void* const projector_dev =
                (options.n_gpu_layers != 0)
                    ? ProjectorDevice(resolved_devices, effective_options.split_mode, effective_options.main_gpu)
                    : nullptr;
            mp_mtmd.use_gpu = (options.n_gpu_layers != 0) && (projector_dev != nullptr);
            mp_mtmd.device = static_cast<ggml_backend_dev_t>(projector_dev);
            mp_mtmd.print_timings = false;
            if (options.n_threads > 0) {
                mp_mtmd.n_threads = options.n_threads;
            }
            mp_mtmd.flash_attn_type = ToLlamaFlashAttn(options.flash_attn);
            if (Status s = RunGuarded(ErrorCode::kLoadFailed, "mtmd_init_from_file", [&] {
                    impl_->mtmd_ctx = mtmd_init_from_file(options.mmproj_path.c_str(), model, mp_mtmd);
                    return Status::Ok();
                });
                !s.ok()) {
                impl_->Release();
                return s;
            }
            if (impl_->mtmd_ctx == nullptr) {
                impl_->Release();
                return Status::Error(ErrorCode::kLoadFailed,
                                     "libmtmd failed to load mmproj: " + options.mmproj_path);
            }
        }
#endif

        // Resolve speculative decoding strategy.
        SpeculativeType requested_spec = SpeculativeType::kNone;
        (void)ParseSpeculativeType(options.spec_type, requested_spec);
        impl_->requested_spec = requested_spec;
        impl_->active_spec = SpeculativeType::kNone;
        impl_->load_spec_fallback_reason.clear();
        impl_->load_draft_identity.clear();
        impl_->mtp_model_supported = false;

        const bool want_mtp_probe =
            (requested_spec == SpeculativeType::kDraftMtp || requested_spec == SpeculativeType::kAuto ||
             options.spec_may_use_mtp);
        if (want_mtp_probe) {
#if defined(SONDER_LLAMACPP_HAS_MTP)
            const int32_t n_nextn = llama_model_n_layer_nextn(model);
            if (n_nextn > 0) {
                impl_->mtp_model_supported = true;
                if (impl_->InitMtp(options, n_nextn)) {
                    if (requested_spec == SpeculativeType::kDraftMtp || requested_spec == SpeculativeType::kAuto) {
                        impl_->active_spec = SpeculativeType::kDraftMtp;
                    }
                    if (impl_->suffix_matcher == nullptr) {
                        impl_->suffix_matcher = std::make_unique<SuffixMatcher>();
                    }
                } else if (requested_spec == SpeculativeType::kDraftMtp) {
                    impl_->Release();
                    return Status::Error(ErrorCode::kLoadFailed, "llama.cpp failed to create MTP draft context");
                }
            }
#endif
            if (impl_->active_spec == SpeculativeType::kNone && requested_spec == SpeculativeType::kAuto) {
                impl_->active_spec = SpeculativeType::kNgramMod;
                impl_->load_spec_fallback_reason = "auto_fallback_ngram_mod";
            } else if (impl_->active_spec == SpeculativeType::kNone && requested_spec == SpeculativeType::kDraftMtp) {
                impl_->load_spec_fallback_reason = "not_supported";
            } else if (requested_spec != SpeculativeType::kDraftMtp && requested_spec != SpeculativeType::kAuto) {
                impl_->active_spec = requested_spec;
            }
        } else {
            impl_->active_spec = requested_spec;
        }

        if (impl_->active_spec == SpeculativeType::kDraftMtp) {
            impl_->active_draft_max = options.spec_draft_max > 0 ? options.spec_draft_max : kDefaultMtpDraftMax;
#if defined(SONDER_LLAMACPP_HAS_MTP)
            if (impl_->mtp_chain_heads) {
                impl_->active_draft_max = std::min(impl_->active_draft_max, impl_->mtp_n_layers);
            }
#endif
            // Hybrid draft-mtp + suffix escalation maintains a bounded zero-VRAM
            // SuffixMatcher alongside MTP to burst 6..16 tokens on verbatim matches.
            impl_->suffix_matcher = std::make_unique<SuffixMatcher>();
            impl_->RecordSuffixCostSnapshot(impl_->suffix_matcher.get());
            impl_->load_draft_identity = "mtp:native+suffix";
        } else if (impl_->active_spec == SpeculativeType::kSuffix) {
            impl_->active_draft_max = options.spec_draft_max > 0 ? options.spec_draft_max : kDefaultSuffixDraftMax;
            impl_->suffix_matcher = std::make_unique<SuffixMatcher>();
            impl_->RecordSuffixCostSnapshot(impl_->suffix_matcher.get());
            impl_->load_draft_identity = "suffix";
        } else if (impl_->active_spec == SpeculativeType::kNgramMod) {
            impl_->active_draft_max = options.spec_draft_max > 0 ? options.spec_draft_max : kDefaultNgramModDraftMax;
            const std::size_t min_draft =
                options.spec_draft_max > 0
                    ? std::min<std::size_t>(NgramModTable::kDefaultMinDraft,
                                            static_cast<std::size_t>(impl_->active_draft_max))
                    : NgramModTable::kDefaultMinDraft;
            impl_->ngram_mod = std::make_unique<NgramModTable>(NgramModTable::kDefaultMatchLen,
                                                               NgramModTable::kDefaultTableSize, min_draft,
                                                               static_cast<std::size_t>(impl_->active_draft_max));
            impl_->load_draft_identity = "ngram-mod";
        } else if (impl_->active_spec == SpeculativeType::kNgram) {
            impl_->active_draft_max = options.spec_draft_max > 0 ? options.spec_draft_max : kDefaultNgramDraftMax;
            impl_->ngram_matcher = NgramMatcher(/*exact_scan_fallback=*/true);
            impl_->load_draft_identity = "ngram";
        } else {
            impl_->active_draft_max = 0;
        }

        impl_->clock_origin = Clock::now();
        impl_->step_cost_estimator.Reset();
        {
            std::lock_guard<std::mutex> lk(impl_->batch_planner_diag_mu);
            impl_->batch_planner_diag = {};
            impl_->RecordStepCostEstimatorSnapshotLocked();
        }
        impl_->batch_planner_config = BatchPlannerConfig{};
        impl_->batch_planner_config.default_foreground_itl_ms = options.default_foreground_itl_ms;
        // Busy-time prefill budget (validated <= kMaxPrefillBudgetBusy, so it fits int32).
        impl_->batch_planner_config.max_mixed_prefill_tokens =
            static_cast<std::int32_t>(options.prefill_budget_busy);

        const std::size_t resolved_max_pending =
            options.max_pending_requests > 0
                ? options.max_pending_requests
                : std::min<std::size_t>(kMaxPendingRequests,
                                        std::max<std::size_t>(4u, static_cast<std::size_t>(n_slots) * 4u));
        const std::size_t resolved_max_pending_bytes =
            options.max_pending_prompt_bytes > 0 ? options.max_pending_prompt_bytes : kDefaultMaxPendingPromptBytes;
        impl_->effective_max_pending_requests.store(resolved_max_pending, std::memory_order_release);
        impl_->effective_max_pending_prompt_bytes.store(resolved_max_pending_bytes, std::memory_order_release);
        impl_->stat_queue_rejected.store(0, std::memory_order_relaxed);
        impl_->stat_queue_cancelled.store(0, std::memory_order_relaxed);

        if (n_slots > 1) {
            impl_->StartBatchWorker();
        }
    }

    if (options.vocab_only) {
        {
            std::lock_guard<std::mutex> lk(impl_->fused_q4_moe_mu);
            impl_->fused_q4_moe_diag = {options.enable_fused_q4_cpu_moe_swiglu, false, 0,
                                        options.enable_fused_q4_cpu_moe_swiglu ? "vocab_only" : "disabled",
                                        false, "native", 0};
        }
        {
            const bool adaptive_requested = (options.moe_adaptive_top_p > 0.0F);
            const int requested_max_k =
                options.moe_adaptive_max_k > 0 ? options.moe_adaptive_max_k : adaptive_moe::kMaxSelected;
            std::lock_guard<std::mutex> lk(impl_->adaptive_cpu_moe_mu);
            impl_->adaptive_cpu_moe_diag = EvaluateAdaptiveCpuMoeEligibility(
                adaptive_requested, options.moe_adaptive_top_p, adaptive_requested ? requested_max_k : 0,
                options.enable_fused_q4_cpu_moe_swiglu, /*fused_q4_effective=*/false, "vocab_only");
            impl_->adaptive_cpu_moe_weak.reset();
        }
    }
    impl_->requested_spec_verification_mode = options.spec_verification_mode;
    impl_->effective_spec_verification_mode = ResolveSpeculativeVerificationMode(
        options.spec_verification_mode, impl_->active_spec, /*proposer_has_probabilities=*/false);
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    if (!impl_->tree_prior.empty() && impl_->swa_window == 0 &&
        impl_->architecture == sonder::inference::ModelArchitecture::attention_only) {
        impl_->effective_spec_verification_mode = options.spec_verification_mode;
    }
#endif
    impl_->spec_verifier.set_mode(impl_->requested_spec_verification_mode);
    impl_->spec_verifier.set_observe_distributions(options.spec_observe_distributions);
    impl_->spec_verifier.reset_metrics();
    impl_->suffix_reset_pending.store(false, std::memory_order_release);
    impl_->suffix_reset_completed_epochs.store(0u, std::memory_order_release);
    impl_->enable_wave15n_lazy_tree2.store(options.enable_wave15n_lazy_tree2, std::memory_order_release);
    const bool loaded_lazy_pregate =
        (impl_->cplm_head != nullptr && impl_->cplm_head->tree2_lazy_pregate_active());
    {
        std::lock_guard<std::mutex> lk(impl_->tree2_lazy_meta_mu);
        impl_->stat_tree2_lazy_calls.store(0u, std::memory_order_relaxed);
        impl_->stat_tree2_lazy_ordinary_b1.store(0u, std::memory_order_relaxed);
        impl_->stat_tree2_lazy_root_b2.store(0u, std::memory_order_relaxed);
        impl_->stat_tree2_lazy_preview_evals.store(0u, std::memory_order_relaxed);
        impl_->stat_tree2_lazy_greedy_fixed_b3_plus.store(0u, std::memory_order_relaxed);
        impl_->stat_tree2_lazy_fallback_uncalibrated.store(0u, std::memory_order_relaxed);
        impl_->has_tree2_lazy_pregate.store(loaded_lazy_pregate, std::memory_order_release);
        if (loaded_lazy_pregate) {
            impl_->tree2_lazy_schema = std::string(impl_->cplm_head->tree2_lazy_pregate_schema());
            impl_->tree2_lazy_sha256 = impl_->cplm_head->tree2_lazy_pregate_sha256();
        } else {
            impl_->tree2_lazy_schema.clear();
            impl_->tree2_lazy_sha256.clear();
        }
    }
    {
        std::lock_guard<std::mutex> lk(impl_->pq2_routed_moe_mu);
#if defined(SONDER_WAVE15L)
        constexpr bool kWave15lCompiled = true;
#else
        constexpr bool kWave15lCompiled = false;
#endif
        const bool cpu_only = (options.n_gpu_layers == 0);
        const bool has_avx2 = HasRoutedMoeAvx2Support();
        const bool has_pq2_bank = (impl_->pq2_routed_layer.bank != nullptr &&
                                   impl_->pq2_routed_layer.bank_bytes > 0u);
        // Q4_0 remains the default execution path; PQ2_0 is opt-in V-Cache capacity tier.
        impl_->pq2_routed_moe_diag = EvaluatePq2RoutedCpuMoeEligibility(
            options.enable_pq2_routed_cpu_moe, kWave15lCompiled, cpu_only, has_avx2,
            has_pq2_bank, /*layout_compatible=*/true,
            impl_->pq2_routed_layer.down_had32, impl_->pq2_routed_layer.bank_bytes);
        impl_->stat_pq2_routed_moe_executed.store(0u, std::memory_order_relaxed);
    }

    impl_->kv_rotation_probe = ProbeGgufKvRotationSupportWithReason(options.model_path);
    impl_->Emit(TelemetryKind::kModelLoaded, 0, MsSince(start), options.model_path);
    return Status::Ok();
}

void LlamaCppBackend::Unload() noexcept {
    if (!impl_ || impl_->model == nullptr) return;
    impl_->Release();
    try {
        impl_->Emit(TelemetryKind::kModelUnloaded, 0, 0.0, impl_->options.model_path);
    } catch (...) {
        // Telemetry sinks must not break unload.
    }
}

bool LlamaCppBackend::HasMtpBuildSupport() noexcept {
#if defined(SONDER_LLAMACPP_HAS_MTP)
    return true;
#else
    return false;
#endif
}

bool LlamaCppBackend::HasMtmdBuildSupport() noexcept {
#if defined(SONDER_LLAMACPP_HAS_MTMD)
    return true;
#else
    return false;
#endif
}

bool LlamaCppBackend::IsLoaded() const noexcept { return impl_ && impl_->model != nullptr; }

bool LlamaCppBackend::HasMmproj() const noexcept {
#if defined(SONDER_LLAMACPP_HAS_MTMD)
    return impl_ && impl_->mtmd_ctx != nullptr;
#else
    return false;
#endif
}

std::uint32_t LlamaCppBackend::SlotCount() const noexcept {
    return impl_ ? static_cast<std::uint32_t>(impl_->slots.size()) : 0u;
}

SpeculativeVerificationMode LlamaCppBackend::RequestedSpecVerificationMode() const noexcept {
    return impl_ ? impl_->requested_spec_verification_mode : SpeculativeVerificationMode::TargetMatch;
}

SpeculativeVerificationMode LlamaCppBackend::EffectiveSpecVerificationMode() const noexcept {
    return impl_ ? impl_->effective_spec_verification_mode : SpeculativeVerificationMode::TargetMatch;
}

ModelInfo LlamaCppBackend::GetModelInfo() const {
    ModelInfo info;
    if (!IsLoaded()) return info;
    char buf[256] = {};
    if (llama_model_desc(impl_->model, buf, sizeof(buf)) > 0) info.description = buf;
    info.size_bytes = llama_model_size(impl_->model);
    info.n_params = llama_model_n_params(impl_->model);
    info.n_vocab = llama_vocab_n_tokens(impl_->vocab);
    info.n_ctx = Impl::EffectiveCtxSeq(impl_->ctx);
    if (impl_->cplm_head != nullptr) {
        info.cplm_lexical_resident_bytes = impl_->cplm_head->LexicalResidentBytes();
        info.cplm_lexical_allocated_bytes = impl_->cplm_head->LexicalAllocatedBytes();
        info.cplm_q8_projection_bytes = impl_->cplm_head->q8_projection_bytes();
        info.cplm_lex_receipt_sha256 = impl_->cplm_head->lex_receipt_sha256();
        info.cplm_richgate_active = impl_->cplm_head->richgate_active();
        info.cplm_richgate_schema = std::string(impl_->cplm_head->richgate_schema());
        info.cplm_richgate_sha256 = impl_->cplm_head->richgate_sha256();
        info.cplm_tree2_draft_active = impl_->cplm_head->tree2_draft_active();
        info.cplm_tree2_draft_schema = std::string(impl_->cplm_head->tree2_draft_schema());
        info.cplm_tree2_draft_sha256 = impl_->cplm_head->tree2_draft_sha256();
        info.cplm_tree2_budget_active = impl_->cplm_head->tree2_budget_active();
        info.cplm_tree2_budget_schema = std::string(impl_->cplm_head->tree2_budget_schema());
        info.cplm_tree2_budget_sha256 = impl_->cplm_head->tree2_budget_sha256();
        info.cplm_tree2_lazy_active = impl_->cplm_head->tree2_lazy_pregate_active();
        info.cplm_tree2_lazy_schema = std::string(impl_->cplm_head->tree2_lazy_pregate_schema());
        info.cplm_tree2_lazy_sha256 = impl_->cplm_head->tree2_lazy_pregate_sha256();
    }
    {
        std::lock_guard<std::mutex> lk(impl_->pq2_routed_moe_mu);
        info.pq2_routed_moe_resident_bytes = impl_->pq2_routed_moe_diag.resident_bytes;
    }
    info.kv_rotation_support = std::string(ToString(impl_->kv_rotation_probe.support));
    info.kv_rotation_reason = impl_->kv_rotation_probe.reason;
    info.architecture = impl_->architecture;
    return info;
}

LlamaCppBackend::LayerInfo LlamaCppBackend::GetLayerInfo() const {
    LayerInfo info;
    if (!IsLoaded()) return info;
    std::int32_t nextn = 0;
#if defined(SONDER_LLAMACPP_HAS_MODEL_N_LAYER_NEXTN)
    nextn = std::max<std::int32_t>(0, llama_model_n_layer_nextn(impl_->model));
#endif
    info.nextn_layers = nextn;
    info.block_count = std::max<std::int32_t>(0, llama_model_n_layer(impl_->model)) + nextn;
    return info;
}

std::vector<std::string> LlamaCppBackend::EffectiveDeviceNames() const {
    if (!IsLoaded()) return {};
    return impl_->effective_device_names;
}

SpeculativeLoadInfo LlamaCppBackend::GetSpeculativeInfo() const {
    SpeculativeLoadInfo info;
    info.mtp_build_supported = HasMtpBuildSupport();
    if (!IsLoaded()) return info;
    info.configured_method = std::string(ToString(impl_->requested_spec));
    info.effective_method = std::string(ToString(impl_->active_spec));
    if (impl_->active_spec == SpeculativeType::kDraftMtp && impl_->suffix_matcher != nullptr) {
        info.effective_method = "draft-mtp+suffix";
    }
    info.configured_draft_max =
        impl_->options.spec_draft_max > 0 ? impl_->options.spec_draft_max : impl_->active_draft_max;
    info.effective_draft_max = impl_->active_draft_max;
    info.fallback_reason = impl_->load_spec_fallback_reason;
    info.draft_identity = impl_->load_draft_identity;
    info.mtp_model_supported = impl_->mtp_model_supported;
    info.l2_cache_enabled = impl_->radix_cache.enabled();
    info.ctx_outputs_max_per_seq = impl_->ctx_outputs_max_per_seq;
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
    if (impl_->ctx != nullptr && impl_->architecture == sonder::inference::ModelArchitecture::hybrid) {
        info.hybrid_rs_cap = static_cast<std::int32_t>(llama_n_rs_seq(impl_->ctx));
    }
#endif
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
    info.can_hybrid_spec_ckpt =
        (impl_->architecture == sonder::inference::ModelArchitecture::hybrid) && (Impl::PartialCheckpointFlags() != 0);
#endif
    return info;
}

Status LlamaCppBackend::Tokenize(std::string_view text, bool add_special, std::vector<Token>& out,
                                 bool parse_special) const {
    out.clear();
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (text.size() > static_cast<std::size_t>(INT32_MAX)) {
        return Status::Error(ErrorCode::kInvalidArgument, "text too long");
    }
    const auto len = static_cast<int32_t>(text.size());
    return RunGuarded(ErrorCode::kTokenizeFailed, "llama_tokenize", [&]() -> Status {
        // Upper bound: one token per byte plus BOS/EOS.
        out.resize(static_cast<std::size_t>(len) + 2);
        int32_t n = llama_tokenize(impl_->vocab, text.data(), len, out.data(),
                                   static_cast<int32_t>(out.size()), add_special, parse_special);
        if (n < 0 && n != INT32_MIN) {
            out.resize(static_cast<std::size_t>(-n));
            n = llama_tokenize(impl_->vocab, text.data(), len, out.data(),
                               static_cast<int32_t>(out.size()), add_special, parse_special);
        }
        if (n < 0) {
            out.clear();
            return Status::Error(ErrorCode::kTokenizeFailed, "llama_tokenize failed");
        }
        out.resize(static_cast<std::size_t>(n));
        return Status::Ok();
    });
}

namespace {

// Shared by ProbeGrammarMask and ProbeGrammarAccepts: validates `accepted`, builds the sampler for
// `params` (the same errors Generate() reports) and feeds `accepted` to its grammar sampler with
// the strict per-token step (TryAcceptPrefillToken: no rebuild on rejection, EOG-safe). On success
// `grammar` holds the advanced grammar sampler, or null when `params` has no grammar. The caller
// checks that a model is loaded. No full-vocab allocation.
Status BuildGrammarAndAccept(const SamplingParams& params, const llama_vocab* vocab, int32_t n_vocab,
                             std::span<const Token> accepted, SamplerPtr& grammar) {
    grammar.reset();
    if (Status v = ValidateTokenIds(accepted, n_vocab, "accepted"); !v.ok()) return v;
    SamplerPtr chain;
    if (Status s = BuildSampler(params, vocab, n_vocab, 0, chain, grammar); !s.ok()) return s;
    if (!grammar) return Status::Ok();
    for (const Token t : accepted) {
        if (!TryAcceptPrefillToken(grammar.get(), t, n_vocab)) {
            grammar.reset();
            return Status::Error(ErrorCode::kDecodeFailed, "accepted tokens violate the grammar");
        }
    }
    return Status::Ok();
}

}  // namespace

Status LlamaCppBackend::ProbeGrammarAccepts(const SamplingParams& params, std::span<const Token> accepted) const {
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    SamplerPtr grammar;
    return BuildGrammarAndAccept(params, impl_->vocab, llama_vocab_n_tokens(impl_->vocab), accepted, grammar);
}

Status LlamaCppBackend::ProbeGrammarMask(const SamplingParams& params, std::span<const Token> accepted,
                                         std::vector<std::uint8_t>& allowed) const {
    allowed.clear();
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    const int32_t n_vocab = llama_vocab_n_tokens(impl_->vocab);
    SamplerPtr grammar;
    if (Status s = BuildGrammarAndAccept(params, impl_->vocab, n_vocab, accepted, grammar); !s.ok()) return s;
    allowed.assign(static_cast<std::size_t>(n_vocab), 1);
    if (!grammar) return Status::Ok();
    std::vector<llama_token_data> cand(static_cast<std::size_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) cand[static_cast<std::size_t>(i)] = llama_token_data{i, 0.0F, 0.0F};
    llama_token_data_array arr{cand.data(), cand.size(), -1, false};
    if (!TryApplyGrammar(grammar.get(), &arr)) {
        allowed.clear();
        return Status::Error(ErrorCode::kDecodeFailed, "grammar sampler failed to apply");
    }
    for (std::size_t i = 0; i < arr.size; ++i) {
        const auto id = static_cast<std::size_t>(arr.data[i].id);
        if (id < allowed.size()) allowed[id] = arr.data[i].logit == -std::numeric_limits<float>::infinity() ? 0 : 1;
    }
    // Candidates the grammar removed outright (not just set to -inf) are masked too.
    if (arr.size < cand.size()) {
        std::vector<std::uint8_t> kept(allowed.size(), 0);
        for (std::size_t i = 0; i < arr.size; ++i) {
            const auto id = static_cast<std::size_t>(arr.data[i].id);
            if (id < kept.size()) kept[id] = allowed[id];
        }
        allowed.swap(kept);
    }
    return Status::Ok();
}

Status LlamaCppBackend::TokenToPiece(Token token, std::string& out, bool special) const {
    out.clear();
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    const Token one[1] = {token};
    if (Status s = ValidateTokenIds(one, llama_vocab_n_tokens(impl_->vocab)); !s.ok()) return s;
    return RunGuarded(ErrorCode::kTokenizeFailed, "llama_token_to_piece", [&]() -> Status {
        char stack_buf[64];
        int32_t n = llama_token_to_piece(impl_->vocab, token, stack_buf, sizeof(stack_buf), 0, special);
        if (n >= 0) {
            out.assign(stack_buf, static_cast<std::size_t>(n));
            return Status::Ok();
        }
        out.resize(static_cast<std::size_t>(-n));
        n = llama_token_to_piece(impl_->vocab, token, out.data(), static_cast<int32_t>(out.size()), 0, special);
        if (n < 0) {
            out.clear();
            return Status::Error(ErrorCode::kTokenizeFailed, "llama_token_to_piece failed");
        }
        out.resize(static_cast<std::size_t>(n));
        return Status::Ok();
    });
}

FimTokens LlamaCppBackend::GetFimTokens() const {
    FimTokens out;
    if (!IsLoaded()) return out;
    const llama_vocab* vocab = impl_->vocab;
    out.pre = llama_vocab_fim_pre(vocab);
    out.suf = llama_vocab_fim_suf(vocab);
    out.mid = llama_vocab_fim_mid(vocab);
    out.pad = llama_vocab_fim_pad(vocab);
    out.rep = llama_vocab_fim_rep(vocab);
    out.sep = llama_vocab_fim_sep(vocab);
    out.bos = llama_vocab_bos(vocab);
    out.add_bos = llama_vocab_get_add_bos(vocab);
    return out;
}

Status LlamaCppBackend::Detokenize(std::span<const Token> tokens, std::string& out, bool remove_special,
                                   bool unparse_special) const {
    out.clear();
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (tokens.empty()) return Status::Ok();
    if (tokens.size() > static_cast<std::size_t>(INT32_MAX)) {
        return Status::Error(ErrorCode::kInvalidArgument, "token span too long");
    }
    if (Status s = ValidateTokenIds(tokens, llama_vocab_n_tokens(impl_->vocab)); !s.ok()) return s;
    const auto n_tok = static_cast<int32_t>(tokens.size());
    return RunGuarded(ErrorCode::kTokenizeFailed, "llama_detokenize", [&]() -> Status {
        out.resize(std::max<std::size_t>(64, tokens.size() * 8));
        int32_t n = llama_detokenize(impl_->vocab, tokens.data(), n_tok, out.data(),
                                     static_cast<int32_t>(out.size()), remove_special, unparse_special);
        if (n < 0 && n != INT32_MIN) {
            out.resize(static_cast<std::size_t>(-n));
            n = llama_detokenize(impl_->vocab, tokens.data(), n_tok, out.data(),
                                 static_cast<int32_t>(out.size()), remove_special, unparse_special);
        }
        if (n < 0) {
            out.clear();
            return Status::Error(ErrorCode::kTokenizeFailed, "llama_detokenize failed");
        }
        out.resize(static_cast<std::size_t>(n));
        return Status::Ok();
    });
}

bool LlamaCppBackend::IsEndOfGeneration(Token token) const {
    return IsLoaded() && llama_vocab_is_eog(impl_->vocab, token);
}

std::string LlamaCppBackend::ChatTemplate() const {
    if (!IsLoaded()) return {};
    const char* tmpl = llama_model_chat_template(impl_->model, /*name=*/nullptr);
    return tmpl != nullptr ? std::string(tmpl) : std::string();
}

Status LlamaCppBackend::ApplyChatTemplate(const std::vector<ChatTurn>& messages, bool add_assistant,
                                          std::string& out) const {
    out.clear();
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    const std::string tmpl = ChatTemplate();
    if (tmpl.empty()) return Status::Error(ErrorCode::kInvalidArgument, "model has no chat template");
    return FormatChat(tmpl, messages, add_assistant, out);
}

Status LlamaCppBackend::InitChatTemplates(std::string_view template_override_source) {
    // Create reads the model and keeps its vocabulary: Unload must not free it meanwhile.
    std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    std::shared_ptr<const ChatTemplateSet> set;
    ChatTemplateInfo info;
    Status s = ChatTemplateSet::Create(impl_->model, template_override_source, set, info);
    std::lock_guard<std::mutex> lock(impl_->chat_templates_mu);
    impl_->chat_templates = std::move(set);
    impl_->chat_template_info = std::move(info);
    return s;
}

ChatTemplateInfo LlamaCppBackend::GetChatTemplateInfo() const {
    std::lock_guard<std::mutex> lock(impl_->chat_templates_mu);
    return impl_->chat_template_info;
}

Status LlamaCppBackend::PlanChat(const ChatFmtRequest& request, ChatFmtPlan& plan,
                                 std::unique_ptr<ChatFmtStream>& stream) const {
    // Held for the whole call: Plan reads the model's vocabulary through the set, and Release()
    // takes this lock exclusively before it frees the model.
    std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
    std::shared_ptr<const ChatTemplateSet> set;
    {
        std::lock_guard<std::mutex> lock(impl_->chat_templates_mu);
        set = impl_->chat_templates;
    }
    if (!set) {
        stream.reset();
        plan = ChatFmtPlan{};
        return Status::Error(ErrorCode::kUnsupported, "chat templates not initialised");
    }
    return set->Plan(request, plan, stream);
}

Status LlamaCppBackend::FormatChat(std::string_view chat_template, const std::vector<ChatTurn>& messages,
                                   bool add_assistant, std::string& out) {
    out.clear();
    if (chat_template.empty()) return Status::Error(ErrorCode::kInvalidArgument, "empty chat template");
    if (messages.empty()) return Status::Error(ErrorCode::kInvalidArgument, "no chat messages");
    const std::string tmpl(chat_template);
    std::vector<llama_chat_message> chat;
    chat.reserve(messages.size());
    std::size_t total = 0;
    for (const auto& m : messages) {
        chat.push_back(llama_chat_message{m.role.c_str(), m.content.c_str()});
        total += m.role.size() + m.content.size();
    }
    if (total > static_cast<std::size_t>(INT32_MAX / 4)) {
        return Status::Error(ErrorCode::kInvalidArgument, "chat too long");
    }
    return RunGuarded(
        ErrorCode::kInvalidArgument, "llama_chat_apply_template",
        [&]() -> Status {
            std::vector<char> buf(total * 2 + 256);
            int32_t n = llama_chat_apply_template(tmpl.c_str(), chat.data(), chat.size(), add_assistant, buf.data(),
                                                  static_cast<int32_t>(buf.size()));
            if (n > static_cast<int32_t>(buf.size())) {
                buf.resize(static_cast<std::size_t>(n));
                n = llama_chat_apply_template(tmpl.c_str(), chat.data(), chat.size(), add_assistant, buf.data(),
                                              static_cast<int32_t>(buf.size()));
            }
            if (n < 0) return Status::Error(ErrorCode::kInvalidArgument, "chat template not supported by llama.cpp");
            out.assign(buf.data(), static_cast<std::size_t>(n));
            return Status::Ok();
        },
        ErrorCode::kTokenizeFailed);
}

void LlamaCppBackend::SetTelemetrySink(TelemetrySink sink) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->telemetry_mu);
    impl_->telemetry = std::move(sink);
}
void LlamaCppBackend::EmitPrefixCheckpointForTest(std::string_view event, std::size_t tokens, double ms) const {
    if (!impl_) return;
    impl_->EmitPrefixCheckpoint(event, tokens, ms);
}
void LlamaCppBackend::SetKvTelemetry(std::shared_ptr<KvTelemetry> kv) { impl_->kv_tel = std::move(kv); }
void LlamaCppBackend::SetMoeRoutingObserver(MoeRoutingObserver observer) {
    if (!impl_) return;
    std::shared_ptr<LiveCpuMoe> moe;
    {
        std::lock_guard<std::mutex> lk(impl_->moe_route_observer_mu);
        impl_->moe_route_observer = observer;
    }
    {
        std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
        moe = impl_->live_cpu_moe;
    }
    if (moe) {
        SetLiveCpuMoeRouteObserver(moe.get(), std::move(observer));
    }
}

void LlamaCppBackend::SetGraphEvalSink(GraphEvalSink sink) { impl_->graph_eval_sink = std::move(sink); }

PrefixCoalescerStats LlamaCppBackend::GetPrefixCoalescerStats() const noexcept {
    PrefixCoalescerStats out;
    if (!impl_) return out;
    out.coalesced_groups = impl_->stat_coalesced_groups.load(std::memory_order_relaxed);
    out.coalesced_followers = impl_->stat_coalesced_followers.load(std::memory_order_relaxed);
    out.coalesced_tokens_saved = impl_->stat_coalesced_tokens_saved.load(std::memory_order_relaxed);
    out.coalesce_fallbacks_timeout = impl_->stat_coalesce_fallbacks_timeout.load(std::memory_order_relaxed);
    out.coalesce_fallbacks_producer_failed =
        impl_->stat_coalesce_fallbacks_producer_failed.load(std::memory_order_relaxed);
    out.active_groups = static_cast<std::uint64_t>(
        impl_->stat_coalescer_active_groups.load(std::memory_order_relaxed));
    out.active_slots = static_cast<std::uint64_t>(
        impl_->stat_coalescer_active_slots.load(std::memory_order_relaxed));
    out.producer_slots = static_cast<std::uint64_t>(
        impl_->stat_coalescer_producer_slots.load(std::memory_order_relaxed));
    out.held_follower_slots = static_cast<std::uint64_t>(
        impl_->stat_coalescer_held_follower_slots.load(std::memory_order_relaxed));
    return out;
}

SharedPrefixDecodeStats LlamaCppBackend::GetSharedPrefixDecodeStats() const noexcept {
    SharedPrefixDecodeStats out;
    if (!impl_) return out;
    out.fused_decode_steps = impl_->stat_fused_decode_steps.load(std::memory_order_relaxed);
    out.fused_decode_groups = impl_->stat_fused_decode_groups.load(std::memory_order_relaxed);
    out.active_coalesced_agents = impl_->stat_active_coalesced_agents.load(std::memory_order_relaxed);
    out.peak_coalesced_agents = impl_->stat_peak_coalesced_agents.load(std::memory_order_relaxed);
    out.cumulative_coalesced_agent_steps =
        impl_->stat_cumulative_coalesced_agent_steps.load(std::memory_order_relaxed);
    out.kv_token_reads_saved = impl_->stat_decode_kv_token_reads_saved.load(std::memory_order_relaxed);
    out.executed_kv_token_reads_saved = impl_->stat_executed_kv_token_reads_saved.load(std::memory_order_relaxed);
    out.planned_saved_kv_bytes = impl_->stat_planned_saved_kv_bytes.load(std::memory_order_relaxed);
    out.executed_saved_kv_bytes = impl_->stat_executed_saved_kv_bytes.load(std::memory_order_relaxed);
    return out;
}

FusedQ4CpuMoeDiagnostics LlamaCppBackend::GetFusedQ4CpuMoeDiagnostics() const {
    FusedQ4CpuMoeDiagnostics out{};
    if (!impl_) return out;
    {
        std::lock_guard<std::mutex> lk(impl_->fused_q4_moe_mu);
        out = impl_->fused_q4_moe_diag;
    }
    out.executed = impl_->stat_fused_q4_moe_executed.load(std::memory_order_relaxed);
    return out;
}

AdaptiveCpuMoeDiagnostics LlamaCppBackend::GetAdaptiveCpuMoeDiagnostics() const {
    AdaptiveCpuMoeDiagnostics out{};
    if (!impl_) return out;
    std::shared_ptr<LiveCpuMoe> moe;
    {
        std::lock_guard<std::mutex> lk(impl_->adaptive_cpu_moe_mu);
        out = impl_->adaptive_cpu_moe_diag;
        moe = impl_->adaptive_cpu_moe_weak.lock();
    }
    if (moe) {
        const auto snap = GetLiveCpuMoeAdaptiveSnapshot(moe.get());
        out.tokens = snap.tokens;
        out.active_experts = snap.active_experts;
        out.mean_active_k = snap.MeanActiveExpertsPerToken();
        out.k1_hits = snap.one_expert_fast_path_hits;
        out.k3_4_hits = snap.deep_blend_hits;
        out.shortfall_hits = snap.threshold_shortfall_hits;
    }
    return out;
}

Pq2RoutedCpuMoeDiagnostics LlamaCppBackend::GetPq2RoutedCpuMoeDiagnostics() const {
    Pq2RoutedCpuMoeDiagnostics out{};
    if (impl_) {
        {
            std::lock_guard<std::mutex> lk(impl_->pq2_routed_moe_mu);
            out = impl_->pq2_routed_moe_diag;
        }
        out.executed = impl_->stat_pq2_routed_moe_executed.load(std::memory_order_relaxed);
    }
#if defined(SONDER_WAVE15L)
    out.compiled = true;
#else
    out.compiled = false;
#endif
    return out;
}

bool LlamaCppBackend::BindPq2RoutedBank(const void* bank_ptr, std::size_t bank_bytes,
                                        int experts, int width, int ffn, bool down_had32,
                                        int layer_id) {
    if (!impl_) return false;
#if defined(SONDER_WAVE15L)
    constexpr bool kWave15lCompiled = true;
#else
    constexpr bool kWave15lCompiled = false;
#endif
    bool valid_args = (bank_ptr != nullptr && bank_bytes > 0u && layer_id >= 0 &&
                       experts >= 1 && width > 0 && (width % 128) == 0 &&
                       ffn > 0 && (ffn % 128) == 0);
    if (valid_args) {
        const std::size_t col_blocks = static_cast<std::size_t>(width) / 128u;
        const std::size_t ffn_sz = static_cast<std::size_t>(ffn);
        const std::size_t exp_sz = static_cast<std::size_t>(experts);
        constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
        if (col_blocks == 0u || ffn_sz > kMaxSz / 34u ||
            col_blocks > kMaxSz / (ffn_sz * 34u)) {
            valid_args = false;
        } else {
            const std::size_t matrix_bytes = col_blocks * ffn_sz * 34u;
            if (matrix_bytes > kMaxSz / 3u || exp_sz > kMaxSz / (matrix_bytes * 3u)) {
                valid_args = false;
            } else {
                const std::size_t expected_bytes = exp_sz * 3u * matrix_bytes;
                if (bank_bytes != expected_bytes) {
                    valid_args = false;
                }
            }
        }
    }
    std::shared_ptr<const std::vector<std::uint8_t>> owned;
    if (valid_args) {
        try {
            const auto* src = static_cast<const std::uint8_t*>(bank_ptr);
            owned = std::make_shared<const std::vector<std::uint8_t>>(src, src + bank_bytes);
        } catch (...) {
            valid_args = false;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->pq2_routed_moe_mu);
    if (!valid_args || !owned) {
        impl_->pq2_routed_layer = {};
        impl_->pq2_routed_bank_storage.reset();
        impl_->pq2_routed_bound_layer_id = -1;
        impl_->pq2_routed_moe_diag = EvaluatePq2RoutedCpuMoeEligibility(
            impl_->options.enable_pq2_routed_cpu_moe, kWave15lCompiled,
            impl_->options.n_gpu_layers == 0, HasRoutedMoeAvx2Support(),
            false, false, false, 0u);
        return false;
    }
    impl_->pq2_routed_bank_storage = std::move(owned);
    impl_->pq2_routed_bound_layer_id = layer_id;
    impl_->pq2_routed_layer.bank = impl_->pq2_routed_bank_storage->data();
    impl_->pq2_routed_layer.bank_bytes = bank_bytes;
    impl_->pq2_routed_layer.experts = experts;
    impl_->pq2_routed_layer.width = width;
    impl_->pq2_routed_layer.ffn = ffn;
    impl_->pq2_routed_layer.mode = 0;
    impl_->pq2_routed_layer.down_had32 = down_had32;
    impl_->pq2_routed_moe_diag = EvaluatePq2RoutedCpuMoeEligibility(
        impl_->options.enable_pq2_routed_cpu_moe, kWave15lCompiled,
        impl_->options.n_gpu_layers == 0, HasRoutedMoeAvx2Support(),
        true, true, down_had32, bank_bytes);
    return impl_->pq2_routed_moe_diag.effective;
}

bool LlamaCppBackend::ExecutePq2RoutedMoe(int batch, int slots,
                                          const int (&ids)[4][3],
                                          const float (&weights)[4][3],
                                          const void* x_jq8, std::size_t nx,
                                          void* hidden_jq8, std::size_t nh,
                                          float* y, std::size_t ny,
                                          int expected_layer_id,
                                          int expected_experts,
                                          int expected_ffn) noexcept {
    if (!impl_) return false;
    return impl_->ExecutePq2RoutedMoeImpl(batch, slots, ids, weights,
                                          x_jq8, nx, hidden_jq8, nh, y, ny,
                                          expected_layer_id, expected_experts, expected_ffn);
}

bool LlamaCppBackend::TryDispatchPq2RoutedMoe(int batch, int slots,
                                              const int (&ids)[4][3],
                                              const float (&weights)[4][3],
                                              const void* x_jq8, std::size_t nx,
                                              void* hidden_jq8, std::size_t nh,
                                              float* y, std::size_t ny,
                                              int expected_layer_id,
                                              int expected_experts,
                                              int expected_ffn) noexcept {
    if (!impl_) return false;
    return impl_->TryDispatchPq2RoutedMoeImpl(batch, slots, ids, weights,
                                              x_jq8, nx, hidden_jq8, nh, y, ny,
                                              expected_layer_id, expected_experts, expected_ffn);
}

void LlamaCppBackend::SetPq2RoutedCpuMoeEnabledForTest(bool enabled, int n_gpu_layers) noexcept {
    if (!impl_) return;
    impl_->options.enable_pq2_routed_cpu_moe = enabled;
    impl_->options.n_gpu_layers = n_gpu_layers;
}

NgramModDiagnostics LlamaCppBackend::GetNgramModDiagnostics() const noexcept {
    NgramModDiagnostics out{};
    if (!impl_) return out;
    out.active = impl_->ngram_mod_cap_present.load(std::memory_order_acquire);
    out.current_draft_cap = out.active
                                ? impl_->ngram_mod_last_draft_cap.load(std::memory_order_relaxed)
                                : 0u;
    return out;
}

PrefixEraseResult LlamaCppBackend::EraseCachedPrefix(std::string_view cache_scope,
                                                     std::span<const Token> prefix) {
    PrefixEraseResult out{};
    constexpr std::size_t kMaxControlPrefixTokens = 65536u;
    if (!impl_) return out;
    bool valid_prefix = false;
    {
        std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
        if (prefix.empty() || prefix.size() > kMaxControlPrefixTokens) {
            out.cache_revision = impl_->radix_cache.revision();
            out.retained_bytes = impl_->radix_cache.retained_bytes();
            return out;
        }
        valid_prefix = true;
        out.invalidated_entries = impl_->radix_cache.ErasePrefix(prefix, cache_scope);
        out.cache_revision = impl_->radix_cache.revision();
        out.retained_bytes = impl_->radix_cache.retained_bytes();
    }
    if (valid_prefix) {
        RequestSuffixResetAsync();
    }
    return out;
}

CachedPrefixExplanation LlamaCppBackend::InspectCachedPrefix(std::string_view cache_scope,
                                                             std::span<const Token> prefix) const {
    CachedPrefixExplanation out{};
    constexpr std::size_t kMaxControlPrefixTokens = 65536u;
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
    if (prefix.empty() || prefix.size() > kMaxControlPrefixTokens) {
        out.cache_revision = impl_->radix_cache.revision();
        return out;
    }
    const auto snap = impl_->radix_cache.InspectEntry(prefix, cache_scope);
    out.cache_revision = impl_->radix_cache.revision();
    out.pinned_entries = impl_->radix_cache.pinned_entries();
    if (!snap.has_value()) {
        return out;
    }
    out.present = true;
    out.bytes = snap->payload_bytes;
    out.token_count = snap->token_count;
    out.hit_count = snap->reuse_count;
    out.cost_estimate = (std::isfinite(snap->recompute_ms) && snap->recompute_ms >= 0.0)
                            ? snap->recompute_ms
                            : 0.0;
    out.lease_active = snap->soft_lease_active;
    out.pinned = (snap->pin_count > 0u);
    out.eviction_score = std::isfinite(snap->value_score) ? snap->value_score : 0.0;
    return out;
}

std::string FormatCachedPrefixExplanationJson(const CachedPrefixExplanation& exp) noexcept {
    char buf[448]{};
    const double cost = (std::isfinite(exp.cost_estimate) && exp.cost_estimate >= 0.0)
                            ? exp.cost_estimate
                            : 0.0;
    const double score = std::isfinite(exp.eviction_score) ? exp.eviction_score : 0.0;
    const int n = std::snprintf(
        buf, sizeof(buf),
        "{\"present\":%s,\"cache_revision\":%llu,\"bytes\":%zu,\"token_count\":%zu,"
        "\"hit_count\":%llu,\"cost_estimate\":%.6f,\"lease_active\":%s,"
        "\"pinned\":%s,\"eviction_score\":%.6f,\"pinned_entries\":%zu}",
        exp.present ? "true" : "false",
        static_cast<unsigned long long>(exp.cache_revision),
        exp.bytes, exp.token_count,
        static_cast<unsigned long long>(exp.hit_count),
        cost, exp.lease_active ? "true" : "false",
        exp.pinned ? "true" : "false", score,
        exp.pinned_entries);
    return (n > 0) ? std::string(buf, static_cast<std::size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1u))))
                   : std::string("{}");
}

bool LlamaCppBackend::ObserveProposalDistribution(std::span<const double> target_probs,
                                                  std::span<const double> proposal_probs,
                                                  int accepted_outcome) noexcept {
    if (!impl_) return false;
    return impl_->spec_verifier.observe_proposal_distribution(target_probs, proposal_probs, accepted_outcome);
}

bool LlamaCppBackend::ObserveSlotSpeculativeDistribution(std::int32_t slot_id,
                                                         std::span<const double> target_probs,
                                                         std::span<const double> proposal_probs,
                                                         int accepted_outcome) noexcept {
    if (!impl_ || slot_id < 0) return false;
    return impl_->spec_verifier.observe_slot_proposal_distribution(
        static_cast<std::size_t>(slot_id), target_probs, proposal_probs, accepted_outcome);
}

void LlamaCppBackend::ResetSuffixMatcher() noexcept {
    if (!impl_) return;
    try {
        std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
        if (impl_->model == nullptr || impl_->ctx == nullptr) {
            return;
        }
        auto do_reset = [&]() -> Status {
            const bool had_pending = impl_->suffix_reset_pending.exchange(false, std::memory_order_acq_rel);
            if (impl_->suffix_matcher != nullptr) {
                impl_->suffix_matcher->ResetAll();
                impl_->RecordSuffixCostSnapshot(impl_->suffix_matcher.get());
                impl_->suffix_reset_completed_epochs.fetch_add(1u, std::memory_order_acq_rel);
            } else if (had_pending) {
                impl_->suffix_reset_completed_epochs.fetch_add(1u, std::memory_order_acq_rel);
            }
            return Status::Ok();
        };
        GenerateRequest dummy_req{};
        Impl::PendingRequest task;
        task.req = &dummy_req;
        task.exclusive = false;
        task.admin_fn = do_reset;
        task.queued_bytes = 0;
        task.enqueue_time_us = impl_->NowUs();
        if (impl_->batch_worker_running.load(std::memory_order_acquire)) {
            task.exclusive = true;
            bool should_arm_notify = false;
            {
                std::lock_guard<std::mutex> qlock(impl_->queue_mu);
                if (impl_->worker_stop.load(std::memory_order_acquire)) {
                    impl_->suffix_reset_pending.store(true, std::memory_order_release);
                    should_arm_notify = true;
                } else {
                    const std::size_t max_reqs =
                        impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
                    if (impl_->pending_queue.size() >= max_reqs) {
                        impl_->suffix_reset_pending.store(true, std::memory_order_release);
                        should_arm_notify = true;
                    } else {
                        impl_->pending_queue.push_back(&task);
                        impl_->pending_count.fetch_add(1, std::memory_order_release);
                        impl_->pending_exclusive_count.fetch_add(1, std::memory_order_release);
                    }
                }
            }
            impl_->worker_cv.notify_one();
            if (should_arm_notify) {
                return;
            }
            std::unique_lock<std::mutex> dlock(task.done_mu);
            task.done_cv.wait(dlock, [&] { return task.done; });
            return;
        }
        bool run_immediately = false;
        bool should_arm_notify = false;
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire)) {
                impl_->suffix_reset_pending.store(true, std::memory_order_release);
                should_arm_notify = true;
            } else if (!impl_->single_slot_active && impl_->pending_queue.empty()) {
                impl_->single_slot_active = true;
                run_immediately = true;
            } else {
                const std::size_t max_reqs =
                    impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
                if (impl_->pending_queue.size() >= max_reqs) {
                    impl_->suffix_reset_pending.store(true, std::memory_order_release);
                    should_arm_notify = true;
                } else {
                    impl_->pending_queue.push_back(&task);
                    impl_->pending_count.fetch_add(1, std::memory_order_release);
                }
            }
        }
        if (should_arm_notify) {
            impl_->worker_cv.notify_one();
            return;
        }
        if (!run_immediately) {
            std::unique_lock<std::mutex> dlock(task.done_mu);
            task.done_cv.wait(dlock, [&] { return task.done || task.granted_single_slot; });
            if (task.done) return;
        }
        struct SingleSlotReleaseGuard {
            Impl* impl;
            ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
        } slot_guard{impl_.get()};
        (void)do_reset();
    } catch (...) {
    }
}

void LlamaCppBackend::RequestSuffixResetAsync() noexcept {
    if (!impl_) return;
    try {
        std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
        bool drain_now = false;
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            impl_->suffix_reset_pending.store(true, std::memory_order_release);
            should_notify = true;
            if (impl_->model != nullptr && impl_->ctx != nullptr &&
                !impl_->batch_worker_running.load(std::memory_order_acquire) &&
                !impl_->worker_stop.load(std::memory_order_acquire) &&
                !impl_->single_slot_active && impl_->pending_queue.empty()) {
                impl_->single_slot_active = true;
                drain_now = true;
                should_notify = false;
            }
        }
        if (should_notify) {
            impl_->worker_cv.notify_one();
        }
        if (!drain_now) {
            return;
        }
        struct SingleSlotReleaseGuard {
            Impl* impl;
            ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
        } slot_guard{impl_.get()};
        (void)impl_->DrainPendingSuffixReset();
    } catch (...) {
    }
}

bool LlamaCppBackend::IsSuffixResetPending() const noexcept {
    if (!impl_) return false;
    return impl_->suffix_reset_pending.load(std::memory_order_acquire);
}

std::uint64_t LlamaCppBackend::SuffixResetCompletedEpochsForTest() const noexcept {
    if (!impl_) return 0u;
    return impl_->suffix_reset_completed_epochs.load(std::memory_order_acquire);
}

std::size_t LlamaCppBackend::SuffixSessionRingSizeForTest() const noexcept {
    if (!impl_) return 0u;
    std::size_t out = 0u;
    (void)impl_->RunExclusiveSuffixReadForTest([&]() {
        out = (impl_->suffix_matcher != nullptr) ? impl_->suffix_matcher->session_ring_size() : 0u;
    });
    return out;
}

bool LlamaCppBackend::HasSuffixDraftForTest(std::span<const Token> query) const noexcept {
    if (!impl_ || query.empty()) return false;
    bool found = false;
    try {
        std::vector<Token> query_copy(query.begin(), query.end());
        (void)impl_->RunExclusiveSuffixReadForTest([&]() {
            found = (impl_->suffix_matcher != nullptr) &&
                    !impl_->suffix_matcher->Draft(query_copy, 4u).draft.empty();
        });
        return found;
    } catch (...) {
        return false;
    }
}

void LlamaCppBackend::ClearHostPrefixCachesForTest() noexcept {
    if (!impl_) return;
    // Route through RunExclusiveSuffixReadForTest(drain_pending=false) so queue_mu
    // is never held across radix_control_mu and epoch accounting runs exactly once.
    (void)impl_->RunExclusiveSuffixReadForTest([&]() {
        impl_->ClearHostPrefixCaches();
    }, /*drain_pending=*/false);
}

void LlamaCppBackend::SetMaxPendingRequestsForTest(std::size_t max_pending) noexcept {
    if (!impl_) return;
    impl_->effective_max_pending_requests.store(max_pending, std::memory_order_release);
}

void LlamaCppBackend::WithPinnedRadixEntryForTest(std::string_view cache_scope,
                                                  std::span<const Token> prefix,
                                                  std::size_t blob_bytes,
                                                  const std::function<void()>& fn) {
    if (!impl_ || prefix.empty() || blob_bytes == 0u || !fn) return;
    RadixPrefixCache::PinnedLookup pin;
    {
        std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
        if (!impl_->radix_cache.enabled()) {
            impl_->radix_cache.SetMaxBytes(std::max<std::size_t>(blob_bytes * 4u, 65536u));
        }
        RadixCacheEntry e;
        e.state_blob.assign(blob_bytes, std::uint8_t{0x5Au});
        e.session_key = "test-pin-sess";
        e.request_soft_lease = false;
        e.estimated_recompute_ms = 1.25;
        (void)impl_->radix_cache.Insert(prefix, std::move(e), cache_scope);
        pin = impl_->radix_cache.LookupAndPin(
            prefix, prefix.size(), /*allow_prefix_trim=*/false, "test-pin-sess", cache_scope);
    }
    fn();
    {
        std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
        pin = RadixPrefixCache::PinnedLookup{};
    }
}

void LlamaCppBackend::SetMidDrainL2RevokeHookForTest(void (*fn)(void*) noexcept, void* ctx) noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return;
    std::lock_guard<std::mutex> drain_lk(impl_->kv_hint_l2_drain_mu);
    impl_->mid_drain_l2_revoke_hook_fn_for_test = fn;
    impl_->mid_drain_l2_revoke_hook_ctx_for_test = (fn != nullptr) ? ctx : nullptr;
    impl_->has_mid_drain_l2_revoke_hook_for_test.store(fn != nullptr, std::memory_order_relaxed);
#else
    (void)fn;
    (void)ctx;
#endif
}

void LlamaCppBackend::WithCoalescerGroupForTest(std::string_view cache_scope,
                                                std::span<const Token> prefix,
                                                std::size_t follower_count,
                                                const std::function<void()>& fn) {
    if (!impl_ || prefix.size() < 2u || !fn) return;
    const std::size_t bounded_followers = std::min<std::size_t>(follower_count, 32u);
    const PrefixCoalescerConfig prev_cfg = impl_->prefix_coalescer.config();
    PrefixCoalescerConfig test_cfg{};
    test_cfg.enabled = true;
    test_cfg.architecture = sonder::inference::ModelArchitecture::attention_only;
    test_cfg.min_coalesce_prefix_tokens = std::min<std::size_t>(4u, prefix.size() - 1u);
    test_cfg.max_followers_per_producer = std::max<std::size_t>(4u, bounded_followers);
    test_cfg.max_coalesce_wait_ms = 5000u;
    impl_->prefix_coalescer.Configure(test_cfg);
    struct CleanupGuard {
        Impl* impl = nullptr;
        std::size_t followers = 0u;
        PrefixCoalescerConfig restore_cfg{};
        ~CleanupGuard() noexcept {
            if (impl == nullptr) return;
            for (std::size_t i = followers; i > 0u; --i) {
                (void)impl->prefix_coalescer.OnSlotRemoved(i);
            }
            (void)impl->prefix_coalescer.OnSlotRemoved(0u);
            impl->prefix_coalescer.Configure(restore_cfg);
            impl->SyncCoalescerStats();
        }
    } guard{impl_.get(), bounded_followers, prev_cfg};
    (void)impl_->prefix_coalescer.OnAdmit(0u, prefix, 0u, 0u, cache_scope);
    for (std::size_t i = 0u; i < bounded_followers; ++i) {
        (void)impl_->prefix_coalescer.OnAdmit(i + 1u, prefix, 0u, i + 1u, cache_scope);
    }
    impl_->SyncCoalescerStats();
    fn();
}

std::size_t LlamaCppBackend::GetRadixSessionBytes(std::string_view session_id) const noexcept {
    if (!impl_) return 0u;
    return impl_->radix_cache.session_bytes(session_id);
}

bool LlamaCppBackend::RegisterKvPrefixResidentFromL2(
    std::span<const Token> tokens,
    std::string_view session_key,
    std::string_view cache_scope,
    std::size_t bytes,
    bool require_scope_match) noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return false;
    return impl_->DrainAndRegisterResidentFromL2(
        tokens, session_key, cache_scope, bytes, require_scope_match);
#else
    (void)tokens; (void)session_key; (void)cache_scope; (void)bytes; (void)require_scope_match;
    return false;
#endif
}

bool LlamaCppBackend::ValidateProposalDistributionPair(std::span<const double> target_probs,
                                                       std::span<const double> proposal_probs,
                                                       double& out_expected_accept,
                                                       double& out_tv_distance) const noexcept {
    out_expected_accept = 0.0;
    out_tv_distance = 0.0;
    if (!impl_) return false;
    return impl_->spec_verifier.validate_distribution_pair(
        target_probs, proposal_probs, out_expected_accept, out_tv_distance);
}

sonder::inference::SpeculativeDistributionDiagnostics
LlamaCppBackend::GetSpeculativeDistributionDiagnostics() const noexcept {
    if (!impl_) return {};
    return impl_->spec_verifier.distribution_diagnostics();
}

std::string LlamaCppBackend::FormatSpeculativeDistributionDiagnosticsJson() const {
    if (!impl_) return "{}";
    return impl_->spec_verifier.format_distribution_diagnostics_json();
}

void LlamaCppBackend::ResetSpeculativeDistributionWindow() noexcept {
    if (!impl_) return;
    impl_->spec_verifier.reset_distribution_observations();
}

#if defined(SONDER_WAVE15K)
namespace {

[[nodiscard]] bool HasW2RepackRuntimeSupport() noexcept {
    if (!HasRoutedMoeAvx2Support()) {
        return false;
    }
#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || defined(__x86_64__) || defined(__i386__)
    // Verify calling thread MXCSR has nearest-even rounding (RC=00, bits 14:13) and FTZ/DAZ off (bits 15, 6).
    if ((_mm_getcsr() & 0xE040u) != 0u) {
        return false;
    }
#endif
    return true;
}

[[nodiscard]] Status ValidateW2RepackInput(std::span<const float> input,
                                           std::span<std::uint8_t> output,
                                           std::size_t elems_per_block,
                                           std::size_t bytes_per_block,
                                           std::size_t& out_blocks) {
    out_blocks = 0u;
    if (input.empty() || input.data() == nullptr || output.data() == nullptr) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack requires non-empty valid input and output spans");
    }
    if ((input.size() % elems_per_block) != 0u) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack input size is not block-aligned");
    }
    const std::size_t blocks = input.size() / elems_per_block;
    if (blocks > std::numeric_limits<std::size_t>::max() / bytes_per_block) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack output byte size overflow");
    }
    const std::size_t needed_bytes = blocks * bytes_per_block;
    if (output.size() < needed_bytes) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack output span too small");
    }
    if (input.size() > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack input byte size overflow");
    }
    const std::size_t in_bytes = input.size() * sizeof(float);
    const auto in_begin = reinterpret_cast<std::uintptr_t>(input.data());
    const auto out_begin = reinterpret_cast<std::uintptr_t>(output.data());
    if (in_begin > std::numeric_limits<std::uintptr_t>::max() - in_bytes ||
        out_begin > std::numeric_limits<std::uintptr_t>::max() - needed_bytes) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack span address range overflow");
    }
    const auto in_end = in_begin + in_bytes;
    const auto out_end = out_begin + needed_bytes;
    if (in_begin < out_end && out_begin < in_end) {
        return Status::Error(ErrorCode::kInvalidArgument, "w2_repack input and output spans must not overlap");
    }
    for (const float x : input) {
        if (!std::isfinite(x) || std::fabs(x) > 4096.0F) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "w2_repack input values must be finite with |x| <= 4096");
        }
    }
    out_blocks = blocks;
    return Status::Ok();
}

}  // namespace
#endif

Status LlamaCppBackend::CalibrateW2RepackPq2(std::span<const float> input,
                                            std::span<std::uint8_t> output,
                                            bool pin_background_ccd1) {
#if !defined(SONDER_WAVE15K)
    (void)input; (void)output; (void)pin_background_ccd1;
    return Status::Error(ErrorCode::kUnsupported, "sonder_w2_repack_avx2 not compiled in this build");
#else
    if (!impl_) {
        return Status::Error(ErrorCode::kInvalidArgument, "backend not initialized");
    }
    if (!HasW2RepackRuntimeSupport()) {
        return Status::Error(ErrorCode::kUnsupported,
                             "w2_repack requires AVX2/FMA/F16C, OS-YMM, and nearest-even MXCSR with FTZ/DAZ off");
    }
    std::size_t blocks = 0u;
    if (Status s = ValidateW2RepackInput(input, output, W2_PQ2_ELEMENTS, W2_PQ2_BYTES, blocks); !s.ok()) {
        return s;
    }
    bool want_pin = false;
    std::uint16_t pin_group = 0u;
    std::uint16_t pin_cpu = 0u;
    if (pin_background_ccd1) {
        static const VcacheTopologySummary kVcacheTopo = QueryVcacheTopology();
        const auto bg = SelectBackgroundNonVcacheGroupCpus(kVcacheTopo, VcachePinConfig{true}, 1u);
        if (!bg.empty()) {
            pin_group = bg[0].group;
            pin_cpu = bg[0].logical_cpu;
            want_pin = true;
        }
    }
    ScopedVcacheThreadPin pin(want_pin, pin_group, pin_cpu);
    const auto t0 = Clock::now();
    w2_repack_pq2(input.data(), output.data(), blocks);
    const auto elapsed_us = static_cast<std::uint64_t>(
        std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count()));
    const bool pinned = pin.active();
    impl_->stat_w2_repack_calls.fetch_add(1u, std::memory_order_relaxed);
    // Each 128-element PQ2_0 wire block executes 4 Had32 32-element groups.
    impl_->stat_w2_repack_pq2_groups.fetch_add(static_cast<std::uint64_t>(blocks) * 4u, std::memory_order_relaxed);
    impl_->stat_w2_repack_ccd1_pinned.store(pinned, std::memory_order_relaxed);
    impl_->stat_w2_repack_last_elapsed_us.store(elapsed_us, std::memory_order_relaxed);
    return Status::Ok();
#endif
}

Status LlamaCppBackend::CalibrateW2RepackQ4(std::span<const float> input,
                                           std::span<std::uint8_t> output,
                                           bool pin_background_ccd1) {
#if !defined(SONDER_WAVE15K)
    (void)input; (void)output; (void)pin_background_ccd1;
    return Status::Error(ErrorCode::kUnsupported, "sonder_w2_repack_avx2 not compiled in this build");
#else
    if (!impl_) {
        return Status::Error(ErrorCode::kInvalidArgument, "backend not initialized");
    }
    if (!HasW2RepackRuntimeSupport()) {
        return Status::Error(ErrorCode::kUnsupported,
                             "w2_repack requires AVX2/FMA/F16C, OS-YMM, and nearest-even MXCSR with FTZ/DAZ off");
    }
    std::size_t blocks = 0u;
    if (Status s = ValidateW2RepackInput(input, output, W2_Q4_ELEMENTS, W2_Q4_BYTES, blocks); !s.ok()) {
        return s;
    }
    bool want_pin = false;
    std::uint16_t pin_group = 0u;
    std::uint16_t pin_cpu = 0u;
    if (pin_background_ccd1) {
        static const VcacheTopologySummary kVcacheTopo = QueryVcacheTopology();
        const auto bg = SelectBackgroundNonVcacheGroupCpus(kVcacheTopo, VcachePinConfig{true}, 1u);
        if (!bg.empty()) {
            pin_group = bg[0].group;
            pin_cpu = bg[0].logical_cpu;
            want_pin = true;
        }
    }
    ScopedVcacheThreadPin pin(want_pin, pin_group, pin_cpu);
    const auto t0 = Clock::now();
    w2_repack_q4(input.data(), output.data(), blocks);
    const auto elapsed_us = static_cast<std::uint64_t>(
        std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count()));
    const bool pinned = pin.active();
    impl_->stat_w2_repack_calls.fetch_add(1u, std::memory_order_relaxed);
    // Each 32-element Q4_0 wire block executes 1 Had32 32-element group.
    impl_->stat_w2_repack_q4_groups.fetch_add(static_cast<std::uint64_t>(blocks), std::memory_order_relaxed);
    impl_->stat_w2_repack_ccd1_pinned.store(pinned, std::memory_order_relaxed);
    impl_->stat_w2_repack_last_elapsed_us.store(elapsed_us, std::memory_order_relaxed);
    return Status::Ok();
#endif
}

W2RepackDiagnostics LlamaCppBackend::GetW2RepackDiagnostics() const noexcept {
    W2RepackDiagnostics out{};
    if (!impl_) return out;
    out.calls = impl_->stat_w2_repack_calls.load(std::memory_order_relaxed);
    out.pq2_groups = impl_->stat_w2_repack_pq2_groups.load(std::memory_order_relaxed);
    out.q4_groups = impl_->stat_w2_repack_q4_groups.load(std::memory_order_relaxed);
    out.ccd1_pinned = impl_->stat_w2_repack_ccd1_pinned.load(std::memory_order_relaxed);
    out.last_elapsed_us = impl_->stat_w2_repack_last_elapsed_us.load(std::memory_order_relaxed);
    return out;
}

void LlamaCppBackend::SetWave15nLazyTree2Enabled(bool enabled) noexcept {
    if (!impl_) return;
    impl_->enable_wave15n_lazy_tree2.store(enabled, std::memory_order_release);
}

bool LlamaCppBackend::IsWave15nLazyTree2Enabled() const noexcept {
    if (!impl_) return false;
    return impl_->enable_wave15n_lazy_tree2.load(std::memory_order_acquire);
}

#if defined(SONDER_WAVE15K)
namespace {

[[nodiscard]] bool IsLowerHex64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (const char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

}  // namespace
#endif

W2RepackTierDecision SelectW2RepackExecutionTier(
    std::size_t group_count,
    bool igpu_available,
    double ccd1_us_per_group,
    bool training_active_zero_vram,
    double igpu_us_per_group,
    double igpu_dispatch_overhead_us) noexcept {
    W2RepackTierDecision out{};
    out.group_count = group_count;
    out.meets_2048_floor = (group_count >= 2048u);
    out.igpu_isolated_verified = igpu_available;
    if (!std::isfinite(ccd1_us_per_group) || ccd1_us_per_group <= 0.0 ||
        !std::isfinite(igpu_us_per_group) || igpu_us_per_group <= 0.0 ||
        !std::isfinite(igpu_dispatch_overhead_us) || igpu_dispatch_overhead_us < 0.0) {
        out.tier = W2RepackExecutionTier::kCpuCcd1Avx2;
        out.reason = "invalid_cost_model";
        return out;
    }
    out.estimated_ccd1_us = static_cast<double>(group_count) * ccd1_us_per_group;
    out.estimated_igpu_us =
        igpu_dispatch_overhead_us + static_cast<double>(group_count) * igpu_us_per_group;
    if (!std::isfinite(out.estimated_ccd1_us) || !std::isfinite(out.estimated_igpu_us)) {
        out.tier = W2RepackExecutionTier::kCpuCcd1Avx2;
        out.estimated_ccd1_us = 0.0;
        out.estimated_igpu_us = 0.0;
        out.reason = "invalid_cost_model";
        return out;
    }
    if (training_active_zero_vram) {
        out.tier = W2RepackExecutionTier::kCpuCcd1Avx2;
        out.reason = "training_active_zero_vram";
        return out;
    }
    if (!out.meets_2048_floor) {
        out.tier = W2RepackExecutionTier::kCpuCcd1Avx2;
        out.reason = "below_2048_group_floor";
        return out;
    }
    if (!igpu_available) {
        out.tier = W2RepackExecutionTier::kCpuCcd1Avx2;
        out.reason = "igpu_unavailable_or_unisolated";
        return out;
    }
    if (out.estimated_igpu_us < out.estimated_ccd1_us) {
        out.tier = W2RepackExecutionTier::kIgpuRdna2Background;
        out.reason = "igpu_crossover_win";
    } else {
        out.tier = W2RepackExecutionTier::kCpuCcd1Avx2;
        out.reason = "ccd1_faster_than_igpu";
    }
    return out;
}

W2RepackTierDecision SelectW2RepackExecutionTierWithPin(
    std::size_t group_count,
    const sonder::inference::VulkanIgpuPin& pin,
    std::span<const sonder::inference::VulkanIgpuPin::Observed> observed_devices,
    double ccd1_us_per_group,
    bool training_active_zero_vram,
    double igpu_us_per_group,
    double igpu_dispatch_overhead_us) noexcept {
    const bool isolated = pin.matches_isolated_set(observed_devices);
    W2RepackTierDecision decision = SelectW2RepackExecutionTier(
        group_count, isolated, ccd1_us_per_group, training_active_zero_vram,
        igpu_us_per_group, igpu_dispatch_overhead_us);
    decision.igpu_isolated_verified = isolated;
    return decision;
}

W2RepackTierDecision LlamaCppBackend::PlanW2RepackTier(
    std::size_t group_count,
    const sonder::inference::VulkanIgpuPin& pin,
    std::span<const sonder::inference::VulkanIgpuPin::Observed> observed_devices,
    double ccd1_us_per_group,
    bool training_active_zero_vram,
    double igpu_us_per_group,
    double igpu_dispatch_overhead_us) const noexcept {
    return SelectW2RepackExecutionTierWithPin(
        group_count, pin, observed_devices, ccd1_us_per_group,
        training_active_zero_vram, igpu_us_per_group, igpu_dispatch_overhead_us);
}

Tree2LazyDiagnostics LlamaCppBackend::GetTree2LazyDiagnostics() const {
    Tree2LazyDiagnostics out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->tree2_lazy_meta_mu);
    out.calls = impl_->stat_tree2_lazy_calls.load(std::memory_order_relaxed);
    out.ordinary_b1 = impl_->stat_tree2_lazy_ordinary_b1.load(std::memory_order_relaxed);
    out.root_b2 = impl_->stat_tree2_lazy_root_b2.load(std::memory_order_relaxed);
    out.preview_evals = impl_->stat_tree2_lazy_preview_evals.load(std::memory_order_relaxed);
    out.greedy_fixed_b3_plus = impl_->stat_tree2_lazy_greedy_fixed_b3_plus.load(std::memory_order_relaxed);
    out.fallback_uncalibrated = impl_->stat_tree2_lazy_fallback_uncalibrated.load(std::memory_order_relaxed);
    const std::uint64_t valid_evals =
        out.ordinary_b1 + out.root_b2 + out.preview_evals + out.greedy_fixed_b3_plus;
    out.active = impl_->enable_wave15n_lazy_tree2.load(std::memory_order_acquire) &&
                 (impl_->has_tree2_lazy_pregate.load(std::memory_order_acquire) || valid_evals > 0u);
    out.schema = impl_->tree2_lazy_schema;
    out.sha256 = impl_->tree2_lazy_sha256;
    return out;
}

Wave15nLazyEvalResult LlamaCppBackend::EvaluateWave15nLazyTree2(
    const Wave15nLazyEvalRequest& req,
    const std::function<void(Wave15nLazyDraft&)>& fill_root,
    const std::function<void(Wave15nLazyDraft&)>& fill_preview) {
    Wave15nLazyEvalResult out{};
#if !defined(SONDER_WAVE15K)
    (void)req; (void)fill_root; (void)fill_preview;
    return out;
#else
    if (!impl_ || !impl_->enable_wave15n_lazy_tree2.load(std::memory_order_acquire)) {
        return out;
    }
    out.used_lazy_policy = true;

    if ((!req.schema.empty() && req.schema != "cplm_tree2_lazy_pregate_v1") ||
        (!req.sha256.empty() && !IsLowerHex64(req.sha256))) {
        {
            std::lock_guard<std::mutex> lk(impl_->tree2_lazy_meta_mu);
            impl_->stat_tree2_lazy_fallback_uncalibrated.fetch_add(1u, std::memory_order_relaxed);
            impl_->stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        out.fallback_uncalibrated = true;
        out.action = static_cast<std::uint8_t>(wave15n::Action::ordinary);
        out.selected_budget = 1;
        return out;
    }

    if (req.has_greedy_fixed_budget && req.temperature == 0.0F && !req.greedy_dynamic_opt_in) {
        const int fixed_b = std::clamp(req.greedy_fixed_budget, 1, 4);
        out.action = (fixed_b == 1) ? static_cast<std::uint8_t>(wave15n::Action::ordinary)
                                    : static_cast<std::uint8_t>(wave15n::Action::root);
        out.selected_budget = fixed_b;
        Wave15nLazyDraft ext_draft{};
        if (fixed_b >= 2 && fill_root) {
            fill_root(ext_draft);
        }
        std::string new_schema;
        std::string new_sha;
        if (!req.schema.empty()) new_schema.assign(req.schema);
        if (!req.sha256.empty()) new_sha.assign(req.sha256);
        {
            std::lock_guard<std::mutex> lk(impl_->tree2_lazy_meta_mu);
            if (!new_schema.empty()) impl_->tree2_lazy_schema = std::move(new_schema);
            if (!new_sha.empty()) impl_->tree2_lazy_sha256 = std::move(new_sha);
            if (fixed_b == 1) {
                impl_->stat_tree2_lazy_ordinary_b1.fetch_add(1u, std::memory_order_relaxed);
            } else if (fixed_b == 2) {
                impl_->stat_tree2_lazy_root_b2.fetch_add(1u, std::memory_order_relaxed);
            } else {
                impl_->stat_tree2_lazy_greedy_fixed_b3_plus.fetch_add(1u, std::memory_order_relaxed);
            }
            impl_->stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        return out;
    }

    wave15n::Policy pol{};
    for (std::size_t s = 0u; s < 66u; ++s) {
        pol.gate.table[s] = {req.survival_pairs[s * 2u], req.survival_pairs[s * 2u + 1u]};
    }
    pol.gate.root_cut = req.root_cut;
    pol.gate.child_cut = req.child_cut;
    pol.cost = req.head_batch_costs;
    pol.preview_cost = req.preview_cost;

    const int slot = wave15n::bucket(req.history, req.uni_decile, req.bi_decile);
    if (slot < 0 || !pol.calibrated_stable()) {
        {
            std::lock_guard<std::mutex> lk(impl_->tree2_lazy_meta_mu);
            impl_->stat_tree2_lazy_fallback_uncalibrated.fetch_add(1u, std::memory_order_relaxed);
            impl_->stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        out.fallback_uncalibrated = true;
        out.action = static_cast<std::uint8_t>(wave15n::Action::ordinary);
        out.selected_budget = 1;
        return out;
    }

    const wave15n::Action action = pol.gate.choose(slot);
    out.action = static_cast<std::uint8_t>(action);
    wave15n::Draft draft{};
    Wave15nLazyDraft ext_draft{};
    out.selected_budget = wave15n::dispatch(
        action, draft,
        [&](wave15n::Draft& d) {
            if (fill_root) fill_root(ext_draft);
            d.primary = ext_draft.primary;
            d.sibling = ext_draft.sibling;
            d.first_weight = ext_draft.first_weight;
            d.second_weight = ext_draft.second_weight;
        },
        [&](wave15n::Draft& d) {
            if (fill_preview) fill_preview(ext_draft);
            d.child = ext_draft.child;
            return pol.preview(ext_draft.prob_primary, ext_draft.prob_sibling,
                               ext_draft.prob_child_given_primary);
        });
    std::string new_schema;
    std::string new_sha;
    if (!req.schema.empty()) new_schema.assign(req.schema);
    if (!req.sha256.empty()) new_sha.assign(req.sha256);
    {
        std::lock_guard<std::mutex> lk(impl_->tree2_lazy_meta_mu);
        if (!new_schema.empty()) impl_->tree2_lazy_schema = std::move(new_schema);
        if (!new_sha.empty()) impl_->tree2_lazy_sha256 = std::move(new_sha);
        if (action == wave15n::Action::ordinary) {
            impl_->stat_tree2_lazy_ordinary_b1.fetch_add(1u, std::memory_order_relaxed);
        } else if (action == wave15n::Action::root) {
            impl_->stat_tree2_lazy_root_b2.fetch_add(1u, std::memory_order_relaxed);
        } else {
            impl_->stat_tree2_lazy_preview_evals.fetch_add(1u, std::memory_order_relaxed);
        }
        impl_->stat_tree2_lazy_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    if (req.w15k_weights != nullptr && req.w15k_acts != nullptr &&
        req.vocab >= 8 && (req.vocab % 8) == 0 && req.blocks >= 1 &&
        out.selected_budget >= 1 && out.selected_budget <= 4 &&
        HasW2RepackRuntimeSupport()) {
        W15KPlan plan{};
        plan.vocab = req.vocab;
        plan.blocks = req.blocks;
        plan.batch = out.selected_budget;
        plan.k = 4;
        plan.temperature = req.temperature;
        for (int r = 0; r < plan.batch; ++r) {
            plan.row[r].seed = req.rng_seed + static_cast<std::uint64_t>(r) * 0x9e3779b97f4a7c15ULL;
        }
        out.configured_ok = wave15n::configure(plan, draft);
        const std::size_t needed_acts =
            static_cast<std::size_t>(plan.batch) * static_cast<std::size_t>(plan.blocks);
        if (out.configured_ok &&
            req.w15k_act_count >= needed_acts &&
            w15k_validate(&plan, req.w15k_weights, req.w15k_weight_count,
                          req.w15k_acts, needed_acts) == 1) {
            W15KPart part{};
            W15KResult results[4]{};
            const int tiles = plan.vocab / 8;
            if (w15k_run(&plan, req.w15k_weights, req.w15k_acts, 0, tiles, &part) == 1 &&
                w15k_merge(&plan, &part, 1, results) == 1) {
                const auto em = wave15n::resolve(
                    plan, draft,
                    std::span<const W15KResult>(results, static_cast<std::size_t>(plan.batch)),
                    std::max(1, req.remaining),
                    tree_spec::Stops{req.eos_token_id, req.sep_token_id},
                    [&](int row, int j) noexcept -> double {
                        const std::size_t idx = static_cast<std::size_t>(row) * 5u + static_cast<std::size_t>(j);
                        return idx < req.accept_uniforms.size() ? req.accept_uniforms[idx] : 0.5;
                    });
                if (em.count > 0) {
                    out.resolved_ok = true;
                    out.emitted_count = em.count;
                    for (int i = 0; i < em.count && i < 3; ++i) {
                        out.emitted_tokens[static_cast<std::size_t>(i)] = em.tokens[i];
                    }
                    out.attempts = em.attempts;
                    out.accepted = em.accepted;
                    out.retries = em.retries;
                }
            }
        }
    }
    return out;
#endif
}

BatchPlannerDiagnostics LlamaCppBackend::GetBatchPlannerDiagnostics() const {
    BatchPlannerDiagnostics out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->batch_planner_diag_mu);
    out = impl_->batch_planner_diag;
    return out;
}

CplmDiagnostics LlamaCppBackend::GetCplmDiagnostics() const noexcept {
    CplmDiagnostics out{};
    if (!impl_) return out;
    out.scored_tokens = impl_->stat_cplm_scored_tokens.load(std::memory_order_relaxed);
    out.total_touched_vocab = impl_->stat_cplm_touched_vocab_total.load(std::memory_order_relaxed);
    out.max_touched_vocab = impl_->stat_cplm_touched_vocab_max.load(std::memory_order_relaxed);
    out.last_touched_vocab = impl_->stat_cplm_touched_vocab_last.load(std::memory_order_relaxed);
    out.q8_projection_bytes = impl_->stat_cplm_q8_projection_bytes.load(std::memory_order_relaxed);
    out.max_pointer_key_bytes = impl_->stat_cplm_pointer_key_bytes_max.load(std::memory_order_relaxed);
    out.resident_payload_bytes = impl_->stat_cplm_resident_payload_bytes.load(std::memory_order_relaxed);
    return out;
}

SwaRollbackDiagnostics LlamaCppBackend::GetSwaRollbackDiagnostics() const noexcept {
    SwaRollbackDiagnostics out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->swa_rollback_diag_mu);
    out = impl_->swa_rollback_diag;
    return out;
}

SuffixCostDiagnostics LlamaCppBackend::GetSuffixCostDiagnostics() const noexcept {
    SuffixCostDiagnostics out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->suffix_cost_diag_mu);
    out = impl_->suffix_cost_diag;
    return out;
}

ConcurrentSpecCostDiagnostics LlamaCppBackend::GetConcurrentSpecCostDiagnostics() const noexcept {
    ConcurrentSpecCostDiagnostics out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->concurrent_cost_diag_mu);
    out = impl_->concurrent_cost_diag;
    return out;
}

Status LlamaCppBackend::ExecuteScopedLoraSingleSlot(
    const std::vector<std::pair<std::string, float>>& adapters,
    const std::function<Status()>& generate_fn,
    bool* out_restored) {
    if (out_restored) *out_restored = false;
    if (!impl_ || !IsLoaded() || impl_->lora_manager == nullptr) {
        return Status::Error(ErrorCode::kNotLoaded, "LoRA manager unavailable");
    }
    std::vector<LoraAdapterSpec> specs;
    specs.reserve(adapters.size());
    for (const auto& [path, scale] : adapters) {
        specs.push_back(LoraAdapterSpec{path, scale});
    }
    const auto outcome = ExecuteSingleSlotLoraOverride(
        *impl_->lora_manager,
        static_cast<std::int32_t>(SlotCount()),
        impl_->batch_worker_running.load(std::memory_order_acquire),
        specs,
        [&]() -> bool {
            std::lock_guard<std::mutex> qlock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire) ||
                impl_->batch_worker_running.load(std::memory_order_acquire) ||
                impl_->single_slot_active ||
                !impl_->pending_queue.empty()) {
                return false;
            }
            impl_->single_slot_active = true;
            return true;
        },
        [&]() { impl_->HandOffOrReleaseSingleSlot(); },
        generate_fn,
        [&](const Status&) {
            if (impl_->ctx != nullptr) {
                llama_memory_clear(llama_get_memory(impl_->ctx), true);
            }
            // Latch backend unhealthy AND drain queued single-slot waiters without
            // deadlocking on single_slot_active (still held by ticket_guard).
            std::deque<Impl::PendingRequest*> leftover;
            {
                std::lock_guard<std::mutex> qlock(impl_->queue_mu);
                impl_->worker_stop.store(true, std::memory_order_release);
                leftover.swap(impl_->pending_queue);
                impl_->queued_prompt_bytes_locked = 0;
                impl_->pending_prompt_bytes.store(0, std::memory_order_release);
                impl_->pending_count.store(0, std::memory_order_release);
                impl_->pending_exclusive_count.store(0, std::memory_order_release);
            }
            for (Impl::PendingRequest* task : leftover) {
                GenerateResult res;
                res.status = Status::Error(ErrorCode::kDecodeFailed,
                                           "backend unhealthy after scoped LoRA restore failure");
                res.stop_reason = StopReason::kError;
                std::lock_guard<std::mutex> dlock(task->done_mu);
                task->result = std::move(res);
                task->done = true;
                task->done_cv.notify_one();
            }
        });
    if (out_restored) *out_restored = outcome.restored;
    return outcome.status;
}

Status LlamaCppBackend::RunOfflineCpuSttJob(
    std::uint64_t total_pcm_samples,
    std::uint32_t sample_rate_hz,
    std::uint32_t frame_hop_samples,
    std::uint32_t encoder_downsample,
    std::uint32_t overlap_tokens,
    const std::function<Status(std::size_t slice_index, std::uint64_t offset, std::uint64_t count, bool decode_active)>& run_slice,
    const std::function<bool()>& should_cancel) {
    if (!impl_ || !IsLoaded() || !impl_->aux_gate) {
        return Status::Error(ErrorCode::kNotLoaded, "backend aux gate unavailable");
    }
    if (!run_slice) {
        return Status::Error(ErrorCode::kInvalidArgument, "STT run_slice callback is empty");
    }
    CpuSttRunConfig cfg{};
    cfg.plan.sample_rate_hz = sample_rate_hz;
    cfg.plan.frame_hop_samples = frame_hop_samples;
    cfg.plan.encoder_downsample = encoder_downsample;
    cfg.plan.overlap_tokens = overlap_tokens;
    return RunCpuOfflineSttSlices(
        *impl_->aux_gate,
        impl_->aux_domain,
        impl_->cpu_stt_permit,
        total_pcm_samples,
        cfg,
        [&](const SttAudioSlice& slice, bool decode_active) -> Status {
            return run_slice(slice.slice_index, slice.sample_offset, slice.sample_count, decode_active);
        },
        should_cancel);
}

bool LlamaCppBackend::TryFusedQ8LmHeadSummary(
    const void* q8_weights,
    std::size_t weight_blocks,
    const void* hidden_acts,
    std::size_t act_blocks,
    int vocab,
    int blocks,
    int batch,
    float temperature,
    bool compute_lse,
    int threads,
    std::int32_t* out_greedy_ids,
    double* out_logsumexp) const {
    if (!impl_) return false;
    return impl_->TryFusedQ8LmHeadSummaryImpl(
        q8_weights, weight_blocks, hidden_acts, act_blocks,
        vocab, blocks, batch, temperature, compute_lse, threads,
        out_greedy_ids, out_logsumexp);
}

bool LlamaCppBackend::BindOwnedQ8LmHead(
    const void* q8_weights,
    std::size_t weight_blocks,
    const void* hidden_acts,
    std::size_t act_blocks,
    int n_vocab,
    int n_embd,
    int threads) noexcept {
    if (!impl_) return false;
    auto clear_binding = [&]() noexcept {
        std::lock_guard<std::mutex> lk(impl_->owned_q8_lm_head_mu);
        impl_->owned_q8_lm_head.reset();
    };
    if (!q8_weights || !hidden_acts || n_vocab <= 0 || n_embd <= 0 || (n_embd % 32) != 0 ||
        (threads != 1 && threads != 2 && threads != 4 && threads != 8)) {
        clear_binding();
        return false;
    }
    const int blocks = n_embd / 32;
    const auto uv = static_cast<std::size_t>(n_vocab);
    const auto ub = static_cast<std::size_t>(blocks);
    if (ub > 0u && uv > (std::numeric_limits<std::size_t>::max() / ub)) {
        clear_binding();
        return false;
    }
    const std::size_t min_weight_blocks = uv * ub;
    if (weight_blocks < min_weight_blocks || act_blocks < ub) {
        clear_binding();
        return false;
    }
#if defined(SONDER_WAVE15K)
    static_assert(sizeof(Q8) == 34u, "Q8 block byte size mismatch");
    static_assert(sizeof(Act) == 36u, "Act block byte size mismatch");
    constexpr std::size_t kWeightBlockBytes = sizeof(Q8);
    constexpr std::size_t kActBlockBytes = sizeof(Act);
#else
    constexpr std::size_t kWeightBlockBytes = 34u;
    constexpr std::size_t kActBlockBytes = 36u;
#endif
    if (weight_blocks > (std::numeric_limits<std::size_t>::max() / kWeightBlockBytes) ||
        act_blocks > (std::numeric_limits<std::size_t>::max() / kActBlockBytes)) {
        clear_binding();
        return false;
    }
    const std::size_t weight_bytes = weight_blocks * kWeightBlockBytes;
    const std::size_t act_bytes = act_blocks * kActBlockBytes;
    try {
        auto snap = std::make_shared<Impl::OwnedQ8LmHeadSnapshot>();
        snap->q8_weights.resize(weight_bytes);
        snap->hidden_acts.resize(act_bytes);
        std::memcpy(snap->q8_weights.data(), q8_weights, weight_bytes);
        std::memcpy(snap->hidden_acts.data(), hidden_acts, act_bytes);
        snap->weight_blocks = weight_blocks;
        snap->act_blocks = act_blocks;
        snap->vocab = n_vocab;
        snap->blocks = blocks;
        snap->threads = threads;
        std::lock_guard<std::mutex> lk(impl_->owned_q8_lm_head_mu);
        impl_->owned_q8_lm_head = std::move(snap);
        return true;
    } catch (...) {
        clear_binding();
        return false;
    }
}

void LlamaCppBackend::ClearOwnedQ8LmHead() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->owned_q8_lm_head_mu);
    impl_->owned_q8_lm_head.reset();
}

bool LlamaCppBackend::RunOwnedLogitsSummary(
    bool is_q8_0_head,
    bool wants_full_logits,
    bool wants_logprobs,
    bool has_unsupported_filter,
    const void* q8_weights,
    std::size_t weight_blocks,
    const void* hidden_acts,
    std::size_t act_blocks,
    int vocab,
    int blocks,
    int batch,
    float temperature,
    bool compute_lse,
    int threads,
    std::int32_t* out_greedy_ids,
    double* out_logsumexp,
    const std::function<bool()>& standard_fallback,
    bool* out_used_fused) const {
    if (!impl_) {
        if (out_used_fused != nullptr) *out_used_fused = false;
        return standard_fallback ? standard_fallback() : false;
    }
    return impl_->RunOwnedLogitsSummary(
        is_q8_0_head, wants_full_logits, wants_logprobs, has_unsupported_filter,
        q8_weights, weight_blocks, hidden_acts, act_blocks,
        vocab, blocks, batch, temperature, compute_lse, threads,
        out_greedy_ids, out_logsumexp, standard_fallback, out_used_fused);
}

FusedQ8LmHeadDiagnostics LlamaCppBackend::GetFusedQ8LmHeadDiagnostics() const noexcept {
    FusedQ8LmHeadDiagnostics out{};
    if (!impl_) return out;
    out.calls = impl_->stat_fused_q8_lm_head_calls.load(std::memory_order_relaxed);
    out.hits = impl_->stat_fused_q8_lm_head_hits.load(std::memory_order_relaxed);
    out.fallbacks = impl_->stat_fused_q8_lm_head_fallbacks.load(std::memory_order_relaxed);
    out.topk_gumbel_calls =
        impl_->stat_fused_q8_lm_head_topk_gumbel_calls.load(std::memory_order_relaxed);
    out.topk_gumbel_hits =
        impl_->stat_fused_q8_lm_head_topk_gumbel_hits.load(std::memory_order_relaxed);
    out.topk_gumbel_fallbacks =
        impl_->stat_fused_q8_lm_head_topk_gumbel_fallbacks.load(std::memory_order_relaxed);
    out.wave15i_calls =
        impl_->stat_fused_q8_lm_head_wave15i_calls.load(std::memory_order_relaxed);
    out.wave15i_hits =
        impl_->stat_fused_q8_lm_head_wave15i_hits.load(std::memory_order_relaxed);
    out.wave15i_fallbacks =
        impl_->stat_fused_q8_lm_head_wave15i_fallbacks.load(std::memory_order_relaxed);
    return out;
}

int LlamaCppBackend::SampleOwnedQ8LmHeadTopK(
    std::span<const Q8LmHeadActBlock> x,
    float temperature,
    int k,
    std::uint64_t seed,
    std::span<Q8LmHeadTopKItem> out_sorted) const noexcept {
    if (!impl_) return -1;
    impl_->stat_fused_q8_lm_head_calls.fetch_add(1u, std::memory_order_relaxed);
    impl_->stat_fused_q8_lm_head_topk_gumbel_calls.fetch_add(1u, std::memory_order_relaxed);
#if defined(SONDER_WAVE15I)
    static_assert(sizeof(Q8LmHeadActBlock) == sizeof(Act));
    static_assert(alignof(Q8LmHeadActBlock) == alignof(Act));
    static_assert(offsetof(Q8LmHeadActBlock, d) == offsetof(Act, d));
    static_assert(offsetof(Q8LmHeadActBlock, code) == offsetof(Act, code));
    static_assert(sizeof(Q8LmHeadTopKItem) == sizeof(Item21));
    static_assert(alignof(Q8LmHeadTopKItem) == alignof(Item21));
    static_assert(offsetof(Q8LmHeadTopKItem, z) == offsetof(Item21, z));
    static_assert(offsetof(Q8LmHeadTopKItem, id) == offsetof(Item21, id));

    std::shared_ptr<const Impl::OwnedQ8LmHeadSnapshot> snap;
    {
        std::lock_guard<std::mutex> lk(impl_->owned_q8_lm_head_mu);
        snap = impl_->owned_q8_lm_head;
    }
    if (!snap || snap->vocab < 8 || (snap->vocab % 8) != 0 || snap->blocks <= 0 ||
        x.size() != static_cast<std::size_t>(snap->blocks) ||
        k < 1 || k > 8 || out_sorted.size() < static_cast<std::size_t>(k) ||
        !std::isfinite(temperature) || temperature < 0.0F) {
        impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_topk_gumbel_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return -1;
    }
    const std::size_t req_weight_blocks =
        static_cast<std::size_t>(snap->vocab) * static_cast<std::size_t>(snap->blocks);
    if (snap->weight_blocks < req_weight_blocks ||
        snap->q8_weights.size() < req_weight_blocks * sizeof(Q8)) {
        impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_topk_gumbel_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return -1;
    }
    try {
        Act stack_acts[256]{};
        std::vector<Act> heap_acts;
        Act* acts_ptr = stack_acts;
        if (x.size() > 256u) {
            heap_acts.resize(x.size());
            acts_ptr = heap_acts.data();
        }
        auto bytes = std::as_writable_bytes(std::span{acts_ptr, x.size()});
        std::memcpy(bytes.data(), x.data(), bytes.size());
        Item21 items[8]{};
        int n = -1;
        {
            std::lock_guard<std::mutex> team_lock(snap->team_mu);
            if (!snap->team) {
                snap->team = std::make_unique<RoutedMoeTeam>(snap->threads);
            }
            n = SampleFusedQ8HeadGumbel(
                std::span<const Q8>(reinterpret_cast<const Q8*>(snap->q8_weights.data()), req_weight_blocks),
                std::span<const Act>(acts_ptr, x.size()),
                snap->vocab, snap->blocks, temperature, k, seed, *snap->team, items, k);
        }
        if (n < 0) {
            impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            impl_->stat_fused_q8_lm_head_topk_gumbel_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            out_sorted[static_cast<std::size_t>(i)].z = items[i].z;
            out_sorted[static_cast<std::size_t>(i)].id = items[i].id;
        }
        impl_->stat_fused_q8_lm_head_hits.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_topk_gumbel_hits.fetch_add(1u, std::memory_order_relaxed);
        return n;
    } catch (...) {
        impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_topk_gumbel_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return -1;
    }
#else
    (void)x; (void)temperature; (void)k; (void)seed; (void)out_sorted;
    impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    impl_->stat_fused_q8_lm_head_topk_gumbel_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    return -1;
#endif
}

bool LlamaCppBackend::TrySampleOwnedQ8LmHeadWave15i(
    std::span<const Q8LmHeadActBlock> x,
    int top_k,
    float temperature,
    float min_p,
    bool temperature_before_min_p,
    std::uint64_t seed,
    bool token_only_unconstrained,
    int& out_chosen) const noexcept {
    out_chosen = -1;
    if (!impl_) return false;
    impl_->stat_fused_q8_lm_head_calls.fetch_add(1u, std::memory_order_relaxed);
    impl_->stat_fused_q8_lm_head_wave15i_calls.fetch_add(1u, std::memory_order_relaxed);
#if defined(SONDER_WAVE15I)
    static_assert(sizeof(Q8LmHeadActBlock) == sizeof(Act));
    std::shared_ptr<const Impl::OwnedQ8LmHeadSnapshot> snap;
    {
        std::lock_guard<std::mutex> lk(impl_->owned_q8_lm_head_mu);
        snap = impl_->owned_q8_lm_head;
    }
    if (!snap || !token_only_unconstrained || snap->vocab < 8 || (snap->vocab % 8) != 0 ||
        snap->blocks != 64 || x.size() != 64u || top_k < 1 || top_k > 64 ||
        !std::isfinite(temperature) || !(temperature > 0.0F) ||
        !std::isfinite(min_p) || !(min_p >= 0.0F && min_p <= 1.0F)) {
        impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_wave15i_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    const std::size_t req_weight_blocks = static_cast<std::size_t>(snap->vocab) * 64u;
    if (snap->weight_blocks < req_weight_blocks ||
        snap->q8_weights.size() < req_weight_blocks * sizeof(Q8)) {
        impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_wave15i_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    try {
        Act acts[64]{};
        auto bytes = std::as_writable_bytes(std::span{acts});
        std::memcpy(bytes.data(), x.data(), bytes.size());
        using S = sonder::inference::sampling::StageKind;
        static const std::vector<S> kOrderTempThenMinP{
            S::Penalties, S::TopK, S::TypicalP, S::TopP, S::Temperature, S::MinP};
        static const std::vector<S> kOrderMinPThenTemp{
            S::Penalties, S::TopK, S::TypicalP, S::TopP, S::MinP, S::Temperature};
        sonder::inference::sampling::SamplerConfig cfg{};
        cfg.greedy = false;
        cfg.top_k = top_k;
        cfg.temperature = temperature;
        cfg.min_p = min_p;
        cfg.min_keep = 0;
        cfg.typical_p = 1.0F;
        cfg.top_p = 1.0F;
        cfg.repeat_penalty = 1.0F;
        cfg.frequency_penalty = 0.0F;
        cfg.presence_penalty = 0.0F;
        cfg.stage_order = temperature_before_min_p ? kOrderTempThenMinP : kOrderMinPThenTemp;
        State21 rng{};
        w21_seed(&rng, static_cast<U64>(seed));
        int chosen = -1;
        bool ok = false;
        {
            std::lock_guard<std::mutex> team_lock(snap->team_mu);
            if (!snap->team) {
                snap->team = std::make_unique<RoutedMoeTeam>(snap->threads);
            }
            ok = TryWave15iHead(
                std::span<const Q8>(reinterpret_cast<const Q8*>(snap->q8_weights.data()), req_weight_blocks),
                std::span<const Act>(acts, 64u),
                snap->vocab, cfg, token_only_unconstrained, *snap->team, rng, chosen);
        }
        if (!ok) {
            impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            impl_->stat_fused_q8_lm_head_wave15i_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_chosen = chosen;
        impl_->stat_fused_q8_lm_head_hits.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_wave15i_hits.fetch_add(1u, std::memory_order_relaxed);
        return true;
    } catch (...) {
        out_chosen = -1;
        impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        impl_->stat_fused_q8_lm_head_wave15i_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
#else
    (void)x; (void)top_k; (void)temperature; (void)min_p;
    (void)temperature_before_min_p; (void)seed; (void)token_only_unconstrained;
    impl_->stat_fused_q8_lm_head_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    impl_->stat_fused_q8_lm_head_wave15i_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    return false;
#endif
}

TreeDraftDraw LlamaCppBackend::VerifyTreeDraftRow(
    std::span<double> logits,
    std::span<Token> order,
    double temperature,
    double top_p,
    std::span<const TreeDraftProposal> kids,
    const std::function<double()>& next_uniform) const noexcept {
    if (!impl_) return {};
    impl_->stat_tree_draft_verify_calls.fetch_add(1u, std::memory_order_relaxed);
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    if (kids.size() > 3u || logits.empty() || order.size() != logits.size() ||
        !std::isfinite(temperature) || temperature < 0.0 ||
        !std::isfinite(top_p) || !(top_p > 0.0 && top_p <= 1.0) ||
        (temperature > 0.0 && !next_uniform)) {
        impl_->stat_tree_draft_verify_invalid_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return {};
    }
    tree_spec::Proposal props[3]{};
    for (std::size_t i = 0u; i < kids.size(); ++i) {
        props[i] = {kids[i].token, kids[i].weight};
    }
    auto draw = impl_->tree_driver.VerifySpeculativeRow(
        logits, order, temperature, top_p,
        std::span<const tree_spec::Proposal>(props, kids.size()),
        [&]() -> double { return next_uniform ? next_uniform() : 0.0; });
    if (draw.token < 0) {
        impl_->stat_tree_draft_verify_invalid_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    } else if (draw.accepted) {
        impl_->stat_tree_draft_verify_accepted_draws.fetch_add(1u, std::memory_order_relaxed);
        if (draw.attempts > 0) {
            impl_->stat_tree_draft_verify_total_attempts.fetch_add(
                static_cast<std::uint64_t>(draw.attempts), std::memory_order_relaxed);
        }
    } else {
        impl_->stat_tree_draft_verify_resampled_draws.fetch_add(1u, std::memory_order_relaxed);
        if (draw.attempts > 0) {
            impl_->stat_tree_draft_verify_total_attempts.fetch_add(
                static_cast<std::uint64_t>(draw.attempts), std::memory_order_relaxed);
        }
    }
    return {draw.token, draw.accepted, draw.attempts};
#else
    (void)logits; (void)order; (void)temperature; (void)top_p; (void)kids; (void)next_uniform;
    impl_->stat_tree_draft_verify_invalid_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    return {};
#endif
}

TreeDraftVerifyDiagnostics LlamaCppBackend::GetTreeDraftVerifyDiagnostics() const noexcept {
    TreeDraftVerifyDiagnostics out{};
    if (!impl_) return out;
    out.calls = impl_->stat_tree_draft_verify_calls.load(std::memory_order_relaxed);
    out.invalid_fallbacks =
        impl_->stat_tree_draft_verify_invalid_fallbacks.load(std::memory_order_relaxed);
    out.accepted_draws =
        impl_->stat_tree_draft_verify_accepted_draws.load(std::memory_order_relaxed);
    out.resampled_draws =
        impl_->stat_tree_draft_verify_resampled_draws.load(std::memory_order_relaxed);
    out.total_attempts =
        impl_->stat_tree_draft_verify_total_attempts.load(std::memory_order_relaxed);
    return out;
}

bool LlamaCppBackend::DispatchPq2PlacementRow(
    const std::uint8_t* weights,
    const std::uint8_t* activations,
    float* output,
    std::size_t rows,
    std::size_t columns,
    unsigned batch,
    bool* out_used_avx2) const noexcept {
#if defined(SONDER_WAVE15K)
    return DispatchPq2Q8GemvB1B4(weights, activations, output, rows, columns, batch, out_used_avx2);
#else
    (void)weights; (void)activations; (void)output; (void)rows; (void)columns; (void)batch;
    if (out_used_avx2 != nullptr) *out_used_avx2 = false;
    return false;
#endif
}

bool LlamaCppBackend::RefreshCachedPrefixSoftLease(std::string_view cache_scope,
                                                   std::span<const Token> prefix,
                                                   std::string_view session_id,
                                                   std::uint64_t ttl_ms) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
    return impl_->radix_cache.RefreshSoftLease(prefix, session_id, ttl_ms, cache_scope);
}

RadixSoftLeaseDiagnostics LlamaCppBackend::GetRadixSoftLeaseDiagnostics() const noexcept {
    RadixSoftLeaseDiagnostics out{};
    if (!impl_) return out;
    out.renewals_ok = impl_->radix_cache.soft_lease_renewals_ok();
    out.renewals_missed = impl_->radix_cache.soft_lease_renewals_missed();
    out.pinned_entries = static_cast<std::uint64_t>(impl_->radix_cache.pinned_entries());
    out.active_leases = impl_->radix_cache.active_soft_leases();
    out.session_soft_lease_cap_bytes = impl_->radix_cache.session_soft_lease_cap_bytes();
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    out.hint_pinned_entries = static_cast<std::uint64_t>(impl_->kv_hint_receiver.Cache().pinned_entries());
#endif
    return out;
}

bool LlamaCppBackend::AuthorizeKvPrefixHintScope(
    const KvPrefixHintIdentity& owner,
    std::string_view calibration_sha256,
    std::string_view prefix_sha256,
    std::uint64_t shared_bytes,
    std::uint64_t selection_epoch,
    std::uint64_t policy_epoch,
    std::uint64_t revision,
    std::uint64_t generation,
    std::span<const Token> tokens) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return false;
    kv_hint::Binding b;
    b.owner = {owner.principal, owner.scope, owner.model, owner.tokenizer, owner.chat_template};
    b.calibration = std::string(calibration_sha256);
    b.prefix = std::string(prefix_sha256);
    b.bytes = shared_bytes;
    b.selection = selection_epoch;
    b.policy = policy_epoch;
    b.revision = revision;
    b.generation = generation;
    b.tokens.assign(tokens.begin(), tokens.end());
    return impl_->kv_hint_receiver.Authorize(std::move(b));
#else
    (void)owner; (void)calibration_sha256; (void)prefix_sha256; (void)shared_bytes;
    (void)selection_epoch; (void)policy_epoch; (void)revision; (void)generation; (void)tokens;
    return false;
#endif
}

KvPrefixHintOutcome LlamaCppBackend::ApplyKvPrefixHintJson(
    const KvPrefixHintIdentity& auth,
    std::string_view json) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return KvPrefixHintOutcome::kDenied;
    kv_hint::Identity id{auth.principal, auth.scope, auth.model, auth.tokenizer, auth.chat_template};
    kv_hint::LinkedHintTarget linked;
    const std::uint64_t epoch_before = impl_->kv_hint_l2_epoch.load(std::memory_order_acquire);
    const kv_hint::Result res = impl_->kv_hint_receiver.ApplyKvPrefixHintJson(id, json, &linked);
    bool epoch_mismatch = false;
    if (res == kv_hint::Result::accepted && !linked.tokens.empty() && !linked.session_key.empty()) {
        // Release kv_hint_receiver.mu_ before acquiring radix_control_mu (strict lock ordering).
        // Fail closed if a concurrent clock swap, L2 revoke drain, or whole-cache clear
        // advanced kv_hint_l2_epoch between L1 acceptance and L2 refresh.
        std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
        if (impl_->kv_hint_l2_epoch.load(std::memory_order_acquire) != epoch_before) {
            epoch_mismatch = true;
        } else if (!impl_->radix_cache.RefreshSoftLease(
                linked.tokens, linked.session_key, linked.ttl_ms, linked.cache_scope)) {
            return KvPrefixHintOutcome::kMiss;
        }
    }
    if (epoch_mismatch) {
        impl_->kv_hint_receiver.RollbackUnpreemptedAccept(id, linked.accept_seq);
        return KvPrefixHintOutcome::kBusy;
    }
    switch (res) {
        case kv_hint::Result::accepted: return KvPrefixHintOutcome::kAccepted;
        case kv_hint::Result::duplicate: return KvPrefixHintOutcome::kDuplicate;
        case kv_hint::Result::denied: return KvPrefixHintOutcome::kDenied;
        case kv_hint::Result::miss: return KvPrefixHintOutcome::kMiss;
        case kv_hint::Result::busy: return KvPrefixHintOutcome::kBusy;
    }
    return KvPrefixHintOutcome::kDenied;
#else
    (void)auth; (void)json;
    return KvPrefixHintOutcome::kDenied;
#endif
}

void LlamaCppBackend::NotifyKvPrefixHintForegroundStart() noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (impl_) impl_->kv_hint_receiver.OnForegroundRequestStart();
#endif
}

void LlamaCppBackend::NotifyKvPrefixHintForegroundEnd() {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (impl_) impl_->kv_hint_receiver.OnForegroundRequestEnd();
#endif
}

bool LlamaCppBackend::TickKvPrefixHints() noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return false;
    const bool ok = impl_->kv_hint_receiver.Tick();
    impl_->DrainPendingL2HintRevokes();
    return ok;
#else
    return false;
#endif
}

bool LlamaCppBackend::RevokeKvPrefixHintGeneration(
    const KvPrefixHintIdentity& auth,
    std::uint64_t minimum_generation) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return false;
    kv_hint::Identity id{auth.principal, auth.scope, auth.model, auth.tokenizer, auth.chat_template};
    const bool ok = impl_->kv_hint_receiver.RevokeKvPrefixGeneration(id, minimum_generation);
    if (ok) {
        impl_->DrainPendingL2HintRevokes();
    }
    return ok;
#else
    (void)auth; (void)minimum_generation;
    return false;
#endif
}

bool LlamaCppBackend::RevokeKvPrefixHintJson(
    const KvPrefixHintIdentity& auth,
    std::string_view json) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return false;
    kv_hint::RevokeHint rh;
    if (!kv_hint::ParseCanonicalRevoke(json, rh)) {
        return false;
    }
    if (rh.principal_sha256 != auth.principal || rh.scope_sha256 != auth.scope) {
        return false;
    }
    return RevokeKvPrefixHintGeneration(auth, rh.minimum_generation);
#else
    (void)auth; (void)json;
    return false;
#endif
}

bool LlamaCppBackend::RevokeKvPrefixHintByPrincipalScope(
    std::string_view principal,
    std::string_view scope,
    std::uint64_t minimum_generation) noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return false;
    const bool ok = impl_->kv_hint_receiver.RevokeKvPrefixByPrincipalScope(
        principal, scope, minimum_generation);
    if (ok) {
        impl_->DrainPendingL2HintRevokes();
    }
    return ok;
#else
    (void)principal; (void)scope; (void)minimum_generation;
    return false;
#endif
}

bool LlamaCppBackend::PublishVerifiedForegroundPrefix(
    const KvPrefixHintBinding& verified_binding,
    std::span<const std::uint8_t> state_blob,
    double estimated_recompute_ms,
    std::span<const std::uint8_t> dft_state_blob,
    std::span<const float> mtp_pending_h) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_ || state_blob.empty() || !std::isfinite(estimated_recompute_ms) ||
        estimated_recompute_ms < 0.0) {
        return false;
    }
    for (const float v : mtp_pending_h) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    kv_hint::Binding b;
    b.owner = {verified_binding.owner.principal, verified_binding.owner.scope,
               verified_binding.owner.model, verified_binding.owner.tokenizer,
               verified_binding.owner.chat_template};
    b.calibration = verified_binding.calibration_sha256;
    b.prefix = verified_binding.prefix_sha256;
    b.bytes = verified_binding.shared_bytes;
    b.selection = verified_binding.selection_epoch;
    b.policy = verified_binding.policy_epoch;
    b.revision = verified_binding.revision;
    b.generation = verified_binding.generation;
    b.tokens = verified_binding.tokens;
    RadixCacheEntry entry;
    entry.state_blob.assign(state_blob.begin(), state_blob.end());
    entry.dft_state_blob.assign(dft_state_blob.begin(), dft_state_blob.end());
    entry.mtp_pending_h.assign(mtp_pending_h.begin(), mtp_pending_h.end());
    entry.request_soft_lease = false;
    entry.estimated_recompute_ms = estimated_recompute_ms;
    return impl_->kv_hint_receiver.StoreResident(b, std::move(entry));
#else
    (void)verified_binding; (void)state_blob; (void)estimated_recompute_ms;
    (void)dft_state_blob; (void)mtp_pending_h;
    return false;
#endif
}

std::optional<KvPrefixHintInspectMetrics> LlamaCppBackend::InspectKvPrefixHint(
    const KvPrefixHintIdentity& owner_identity) const {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return std::nullopt;
    const kv_hint::Identity auth{
        owner_identity.principal, owner_identity.scope, owner_identity.model,
        owner_identity.tokenizer, owner_identity.chat_template};
    std::size_t l1_session_bytes = 0u;
    std::string l2_session_key;
    const auto m = impl_->kv_hint_receiver.Inspect(auth, &l1_session_bytes, &l2_session_key);
    if (!m.has_value()) {
        return std::nullopt;
    }
    KvPrefixHintInspectMetrics out{};
    out.payload_bytes = m->payload_bytes;
    out.metadata_overhead_bytes = m->metadata_overhead_bytes;
    out.retained_bytes = m->retained_bytes;
    out.token_count = m->token_count;
    out.reuse_count = m->reuse_count;
    out.shared_prefix_children = m->shared_prefix_children;
    out.last_access_ms = m->last_access_ms;
    out.soft_lease_active = m->soft_lease_active;
    out.soft_lease_expires_ms = m->soft_lease_expires_ms;
    out.last_restore_ms = m->last_restore_ms;
    out.predicted_restore_ms = m->predicted_restore_ms;
    out.recompute_ms = m->recompute_ms;
    out.value_score = m->value_score;
    out.pin_count = m->pin_count;
    out.dft_state_blob_bytes = m->dft_state_blob_bytes;
    out.mtp_pending_h_len = m->mtp_pending_h_len;
    const auto sl = GetRadixSoftLeaseDiagnostics();
    out.pinned_entries = sl.hint_pinned_entries + sl.pinned_entries;
    const std::size_t l2_session_bytes =
        l2_session_key.empty() ? 0u : impl_->radix_cache.session_bytes(l2_session_key);
    out.session_total_bytes = l2_session_bytes > 0u ? l2_session_bytes : l1_session_bytes;
    return out;
#else
    (void)owner_identity;
    return std::nullopt;
#endif
}

std::optional<KvPrefixHintInspectMetrics> LlamaCppBackend::InspectKvPrefixHintByPrincipalScope(
    std::string_view principal,
    std::string_view scope,
    std::string_view model_filter,
    std::string_view tokenizer_filter,
    std::string_view chat_template_filter) const {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return std::nullopt;
    std::size_t l1_session_bytes = 0u;
    std::string l2_session_key;
    const auto m = impl_->kv_hint_receiver.InspectByPrincipalScope(
        principal, scope, model_filter, tokenizer_filter, chat_template_filter,
        &l1_session_bytes, &l2_session_key);
    if (!m.has_value()) {
        return std::nullopt;
    }
    KvPrefixHintInspectMetrics out{};
    out.payload_bytes = m->payload_bytes;
    out.metadata_overhead_bytes = m->metadata_overhead_bytes;
    out.retained_bytes = m->retained_bytes;
    out.token_count = m->token_count;
    out.reuse_count = m->reuse_count;
    out.shared_prefix_children = m->shared_prefix_children;
    out.last_access_ms = m->last_access_ms;
    out.soft_lease_active = m->soft_lease_active;
    out.soft_lease_expires_ms = m->soft_lease_expires_ms;
    out.last_restore_ms = m->last_restore_ms;
    out.predicted_restore_ms = m->predicted_restore_ms;
    out.recompute_ms = m->recompute_ms;
    out.value_score = m->value_score;
    out.pin_count = m->pin_count;
    out.dft_state_blob_bytes = m->dft_state_blob_bytes;
    out.mtp_pending_h_len = m->mtp_pending_h_len;
    const auto sl = GetRadixSoftLeaseDiagnostics();
    out.pinned_entries = sl.hint_pinned_entries + sl.pinned_entries;
    const std::size_t l2_session_bytes =
        l2_session_key.empty() ? 0u : impl_->radix_cache.session_bytes(l2_session_key);
    out.session_total_bytes = l2_session_bytes > 0u ? l2_session_bytes : l1_session_bytes;
    return out;
#else
    (void)principal; (void)scope; (void)model_filter; (void)tokenizer_filter; (void)chat_template_filter;
    return std::nullopt;
#endif
}

void LlamaCppBackend::SetRadixCacheClock(std::function<std::uint64_t()> clock_ms) {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
        impl_->kv_hint_l2_epoch.fetch_add(1u, std::memory_order_acq_rel);
        impl_->radix_cache.SetClock(clock_ms);
    }
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    impl_->kv_hint_receiver.SetClock(std::move(clock_ms));
    impl_->DrainPendingL2HintRevokes();
#endif
}

std::size_t LlamaCppBackend::GetPendingL2HintRevokeCount() const noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_) return 0u;
    return impl_->kv_hint_receiver.PendingL2RevokeCount();
#else
    return 0u;
#endif
}

RadixCachePolicySnapshot LlamaCppBackend::UpdateRadixCachePolicy(const RadixCachePolicyUpdate& update) {
    RadixCachePolicySnapshot out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
    RadixCachePolicy p = impl_->radix_cache.policy();
    p.default_soft_lease_ttl_ms = update.default_soft_lease_ttl_ms;
    p.max_soft_lease_ttl_ms = update.max_soft_lease_ttl_ms;
    p.max_session_soft_lease_fraction = update.max_session_soft_lease_fraction;
    p.max_session_soft_lease_bytes = update.max_session_soft_lease_bytes;
    p.max_session_cache_fraction = update.max_session_cache_fraction;
    p.soft_lease_boost = update.soft_lease_boost;
    p.recency_half_life_ms = update.recency_half_life_ms;
    impl_->radix_cache.SetPolicy(p);
    ++impl_->radix_policy_revision;
    const RadixCachePolicy eff = impl_->radix_cache.policy();
    out.revision = impl_->radix_policy_revision;
    out.default_soft_lease_ttl_ms = eff.default_soft_lease_ttl_ms;
    out.max_soft_lease_ttl_ms = eff.max_soft_lease_ttl_ms;
    out.max_session_soft_lease_fraction = eff.max_session_soft_lease_fraction;
    out.max_session_soft_lease_bytes = eff.max_session_soft_lease_bytes;
    out.max_session_cache_fraction = eff.max_session_cache_fraction;
    out.soft_lease_boost = eff.soft_lease_boost;
    out.recency_half_life_ms = eff.recency_half_life_ms;
    return out;
}

RadixCachePolicySnapshot LlamaCppBackend::GetRadixCachePolicySnapshot() const noexcept {
    RadixCachePolicySnapshot out{};
    if (!impl_) return out;
    std::lock_guard<std::mutex> lk(impl_->radix_control_mu);
    const RadixCachePolicy eff = impl_->radix_cache.policy();
    out.revision = impl_->radix_policy_revision;
    out.default_soft_lease_ttl_ms = eff.default_soft_lease_ttl_ms;
    out.max_soft_lease_ttl_ms = eff.max_soft_lease_ttl_ms;
    out.max_session_soft_lease_fraction = eff.max_session_soft_lease_fraction;
    out.max_session_soft_lease_bytes = eff.max_session_soft_lease_bytes;
    out.max_session_cache_fraction = eff.max_session_cache_fraction;
    out.soft_lease_boost = eff.soft_lease_boost;
    out.recency_half_life_ms = eff.recency_half_life_ms;
    return out;
}

bool LlamaCppBackend::BindHybridRoutedBank(
    const void* const* expert_ptrs,
    const std::size_t* expert_bytes,
    const std::uint64_t* expert_freq,
    int num_experts,
    int width,
    int ffn,
    std::size_t vcache_budget_bytes,
    bool had32) {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_ || !expert_ptrs || !expert_bytes || !expert_freq || num_experts <= 0 ||
        width <= 0 || width > 2048 || (width % 128) != 0 ||
        ffn <= 0 || ffn > 65536 || (ffn % 32) != 0 || (ffn % 128) != 0) {
        return false;
    }
    auto checked_mul = [](std::size_t a, std::size_t b, std::size_t& out) noexcept -> bool {
        if (b != 0u && a > (std::numeric_limits<std::size_t>::max() / b)) return false;
        out = a * b;
        return true;
    };
    std::size_t base_units = 0u;
    std::size_t q4_bytes = 0u;
    std::size_t pq2_bytes = 0u;
    if (!checked_mul(static_cast<std::size_t>(ffn), static_cast<std::size_t>(width / 128), base_units) ||
        !checked_mul(base_units, 72u * 3u, q4_bytes) ||
        !checked_mul(base_units, 34u * 3u, pq2_bytes)) {
        return false;
    }
    std::vector<std::uint8_t> tiers(static_cast<std::size_t>(num_experts), TIER_PQ2_COLD);
    if (!ComputeHybridMoeTierPlan(expert_freq, num_experts, q4_bytes, pq2_bytes,
                                  vcache_budget_bytes, tiers.data())) {
        return false;
    }
    std::vector<HybridExpert> bank(static_cast<std::size_t>(num_experts));
    for (int i = 0; i < num_experts; ++i) {
        const std::size_t expected_bytes =
            (tiers[static_cast<std::size_t>(i)] == TIER_Q4_HOT) ? q4_bytes : pq2_bytes;
        if (!expert_ptrs[i] || expert_bytes[i] != expected_bytes) return false;
        bank[static_cast<std::size_t>(i)] = {
            static_cast<const std::uint8_t*>(expert_ptrs[i]),
            expert_bytes[i],
            static_cast<int>(tiers[static_cast<std::size_t>(i)])};
    }
    std::lock_guard<std::mutex> lk(impl_->hybrid_moe_mu);
    impl_->hybrid_bank = std::move(bank);
    impl_->hybrid_experts = num_experts;
    impl_->hybrid_width = width;
    impl_->hybrid_ffn = ffn;
    impl_->hybrid_had32 = had32 ? 1 : 0;
    impl_->hybrid_bound = true;
    return true;
#else
    (void)expert_ptrs; (void)expert_bytes; (void)expert_freq; (void)num_experts;
    (void)width; (void)ffn; (void)vcache_budget_bytes; (void)had32;
    return false;
#endif
}

bool LlamaCppBackend::ExecuteHybridRoutedMoe(
    int batch, int slots,
    const int (&ids)[4][3],
    const float (&weights)[4][3],
    const void* x_jq8, std::size_t nx,
    void* hidden_jq8, std::size_t nh,
    float* y, std::size_t ny) noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!impl_ || batch < 1 || batch > 4 || slots < 1 || slots > 3) return false;
    std::lock_guard<std::mutex> lk(impl_->hybrid_moe_mu);
    if (!impl_->hybrid_bound || impl_->hybrid_bank.empty()) return false;
    HybridRoutes routes{};
    routes.batch = batch;
    routes.slots = slots;
    routes.experts = impl_->hybrid_experts;
    routes.width = impl_->hybrid_width;
    routes.ffn = impl_->hybrid_ffn;
    routes.had32 = impl_->hybrid_had32;
    for (int t = 0; t < batch; ++t) {
        for (int s = 0; s < slots; ++s) {
            routes.id[t][s] = ids[t][s];
            routes.weight[t][s] = weights[t][s];
        }
    }
    const bool ok = cpu_moe::EvaluateHybridRouted(
        routes, impl_->hybrid_bank.data(), impl_->hybrid_bank.size(),
        static_cast<const RoutedMoeQ8*>(x_jq8), nx,
        static_cast<RoutedMoeQ8*>(hidden_jq8), nh, y, ny);
    if (ok) {
        impl_->stat_hybrid_moe_executed.fetch_add(1u, std::memory_order_relaxed);
    }
    return ok;
#else
    (void)batch; (void)slots; (void)ids; (void)weights;
    (void)x_jq8; (void)nx; (void)hidden_jq8; (void)nh; (void)y; (void)ny;
    return false;
#endif
}

bool LlamaCppBackend::ComputeHybridMoeTierPlan(
    const std::uint64_t* expert_freq,
    int num_experts,
    std::size_t q4_expert_bytes,
    std::size_t pq2_expert_bytes,
    std::size_t vcache_budget_bytes,
    std::uint8_t* out_tier) const noexcept {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (!::ComputeOptimalHybridTierPlan(expert_freq, num_experts, q4_expert_bytes,
                                        pq2_expert_bytes, vcache_budget_bytes, out_tier)) {
        return false;
    }
    if (impl_) {
        std::uint64_t hot = 0u, cold = 0u;
        for (int i = 0; i < num_experts; ++i) {
            if (out_tier[i] == TIER_Q4_HOT) ++hot;
            else ++cold;
        }
        impl_->stat_hybrid_moe_hot_experts.store(hot, std::memory_order_relaxed);
        impl_->stat_hybrid_moe_cold_experts.store(cold, std::memory_order_relaxed);
    }
    return true;
#else
    (void)expert_freq; (void)num_experts; (void)q4_expert_bytes;
    (void)pq2_expert_bytes; (void)vcache_budget_bytes; (void)out_tier;
    return false;
#endif
}

HybridMoeVcacheDiagnostics LlamaCppBackend::GetHybridMoeVcacheDiagnostics() const noexcept {
    HybridMoeVcacheDiagnostics out{};
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    out.compiled = true;
#else
    out.compiled = false;
#endif
    if (!impl_) return out;
    out.executed = impl_->stat_hybrid_moe_executed.load(std::memory_order_relaxed);
    out.hot_q4_experts = impl_->stat_hybrid_moe_hot_experts.load(std::memory_order_relaxed);
    out.cold_pq2_experts = impl_->stat_hybrid_moe_cold_experts.load(std::memory_order_relaxed);
    return out;
}

std::shared_ptr<DecodeAwareAuxGate> LlamaCppBackend::GetAuxGate() const noexcept {
    return (impl_ && IsLoaded()) ? impl_->aux_gate : nullptr;
}

std::string LlamaCppBackend::GetAuxExecutionDomain() const {
    return (impl_ && IsLoaded()) ? impl_->aux_domain : std::string{};
}

PrefixCheckpointCounters LlamaCppBackend::GetPrefixCheckpointStats() const noexcept {
    PrefixCheckpointCounters out;
    if (!impl_) return out;
    out.checkpoints_planned = impl_->stat_ckpt_planned.load(std::memory_order_relaxed);
    out.checkpoints_captured = impl_->stat_ckpt_captured.load(std::memory_order_relaxed);
    out.captured_bytes = impl_->stat_ckpt_captured_bytes.load(std::memory_order_relaxed);
    out.slot_hits = impl_->stat_ckpt_slot_hits.load(std::memory_order_relaxed);
    out.host_hits = impl_->stat_ckpt_host_hits.load(std::memory_order_relaxed);
    out.misses = impl_->stat_ckpt_misses.load(std::memory_order_relaxed);
    out.restored_tokens = impl_->stat_ckpt_restored_tokens.load(std::memory_order_relaxed);
    out.host_puts = impl_->stat_ckpt_host_puts.load(std::memory_order_relaxed);
    out.host_evictions = impl_->stat_ckpt_host_evictions.load(std::memory_order_relaxed);
    out.host_rejected = impl_->stat_ckpt_host_rejected.load(std::memory_order_relaxed);
    out.host_bytes = impl_->stat_ckpt_host_bytes.load(std::memory_order_relaxed);
    out.host_entries = impl_->stat_ckpt_host_entries.load(std::memory_order_relaxed);
    return out;
}

std::uint64_t LlamaCppBackend::GetKvObserveDropped() const noexcept {
    return (impl_ && impl_->kv_tel) ? impl_->kv_tel->ObserveFailed() : 0;
}

QueueStats LlamaCppBackend::GetQueueStats() const noexcept {
    QueueStats out;
    if (!impl_) return out;
    out.pending_requests = impl_->pending_count.load(std::memory_order_acquire);
    out.pending_prompt_bytes = impl_->pending_prompt_bytes.load(std::memory_order_acquire);
    out.max_pending_requests = impl_->effective_max_pending_requests.load(std::memory_order_acquire);
    out.max_pending_prompt_bytes = impl_->effective_max_pending_prompt_bytes.load(std::memory_order_acquire);
    out.rejected_requests = impl_->stat_queue_rejected.load(std::memory_order_relaxed);
    out.cancelled_pending_requests = impl_->stat_queue_cancelled.load(std::memory_order_relaxed);
    return out;
}

Status LlamaCppBackend::CaptureSequenceState(std::vector<std::uint8_t>& out_bytes, std::size_t max_bytes) {
    out_bytes.clear();
    if (max_bytes == 0) return Status::Error(ErrorCode::kInvalidArgument, "max_bytes must be > 0");
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (impl_->ctx == nullptr) return Status::Error(ErrorCode::kNotLoaded, "model loaded vocab-only; no context");

    return RunGuarded(ErrorCode::kDecodeFailed, "llama_state_seq_get_data", [&]() -> Status {
        const std::size_t state_size = llama_state_seq_get_size(impl_->ctx, 0);
        if (state_size == 0) {
            return Status::Error(ErrorCode::kDecodeFailed, "llama_state_seq_get_size returned 0");
        }
        if (state_size > max_bytes) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "sequence state size (" + std::to_string(state_size) + " bytes) exceeds max_bytes (" +
                                     std::to_string(max_bytes) + ")");
        }
        out_bytes.resize(state_size);
        const std::size_t written = llama_state_seq_get_data(impl_->ctx, out_bytes.data(), out_bytes.size(), 0);
        if (written == 0 || written > state_size) {
            out_bytes.clear();
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "llama_state_seq_get_data failed (wrote " + std::to_string(written) + " of " +
                                     std::to_string(state_size) + " bytes)");
        }
        out_bytes.resize(written);
        return Status::Ok();
    });
}

Status LlamaCppBackend::RestoreSequenceState(std::span<const std::uint8_t> bytes, std::size_t max_bytes) {
    if (bytes.empty()) {
        return Status::Error(ErrorCode::kInvalidArgument, "sequence state buffer is empty");
    }
    if (max_bytes == 0 || bytes.size() > max_bytes) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "sequence state size (" + std::to_string(bytes.size()) + " bytes) exceeds max_bytes (" +
                                 std::to_string(max_bytes) + ")");
    }
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (impl_->ctx == nullptr) return Status::Error(ErrorCode::kNotLoaded, "model loaded vocab-only; no context");
    return RunGuarded(ErrorCode::kDecodeFailed, "llama_state_seq_set_data", [&]() -> Status {
        const std::size_t read = llama_state_seq_set_data(impl_->ctx, bytes.data(), bytes.size(), 0);
        if (read == 0 || read != bytes.size()) {
            return Status::Error(ErrorCode::kDecodeFailed,
                                 "llama_state_seq_set_data failed (read " + std::to_string(read) + " of " +
                                     std::to_string(bytes.size()) + " bytes)");
        }
        if (!impl_->slots.empty()) {
            impl_->slots[0].tokens.clear();
            impl_->slots[0].session_key.clear();
            if (!impl_->slots[0].active) impl_->slots[0].owner_tag.clear();
            impl_->slots[0].last_used = 0;
        }
        return Status::Ok();
    });
}

Status LlamaCppBackend::SaveSlot(std::int32_t slot_id, std::string_view root_dir, std::string_view slot_filename) {
    if (!impl_) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
    if (impl_->model == nullptr || impl_->ctx == nullptr) {
        return Status::Error(ErrorCode::kNotLoaded, "no model context loaded");
    }
    auto utf8_ok = [](std::string_view s) noexcept -> bool {
        if (s.empty() || s.find('\0') != std::string_view::npos) return false;
        std::size_t i = 0;
        while (i < s.size()) {
            const auto b0 = static_cast<unsigned char>(s[i]);
            if (b0 < 0x80u) { ++i; continue; }
            std::size_t len = 0;
            std::uint32_t cp = 0;
            if ((b0 & 0xE0u) == 0xC0u) { len = 2; cp = b0 & 0x1Fu; }
            else if ((b0 & 0xF0u) == 0xE0u) { len = 3; cp = b0 & 0x0Fu; }
            else if ((b0 & 0xF8u) == 0xF0u) { len = 4; cp = b0 & 0x07u; }
            else return false;
            if (i + len > s.size()) return false;
            for (std::size_t k = 1; k < len; ++k) {
                const auto bk = static_cast<unsigned char>(s[i + k]);
                if ((bk & 0xC0u) != 0x80u) return false;
                cp = (cp << 6u) | (bk & 0x3Fu);
            }
            if ((len == 2 && cp < 0x80u) || (len == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) ||
                (len == 4 && (cp < 0x10000u || cp > 0x10FFFFu))) return false;
            i += len;
        }
        return true;
    };
    if (!utf8_ok(root_dir)) {
        return Status::Error(ErrorCode::kInvalidArgument, "slot root_dir is empty, contains NUL, or is invalid UTF-8");
    }
    const std::filesystem::path root_path(std::u8string(root_dir.begin(), root_dir.end()));
    std::filesystem::path resolved;
    if (const SlotStoreStatus ps = ResolveSlotFilePath(root_path, slot_filename, resolved); !ps.ok()) {
        return ps.ToBackendStatus();
    }

    auto run_save = [&]() -> Status {
        if (impl_->model == nullptr || impl_->ctx == nullptr) {
            return Status::Error(ErrorCode::kNotLoaded, "no model context loaded");
        }
        if (!impl_->has_slot_model_identity) {
            return Status::Error(ErrorCode::kUnsupported, "model identity unavailable for slot persistence");
        }
        if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= impl_->slots.size()) {
            return Status::Error(ErrorCode::kInvalidArgument, "slot_id out of range");
        }
        const auto idx = static_cast<std::size_t>(slot_id);
        if (idx < impl_->slot_busy.size() && impl_->slot_busy[idx] != 0u) {
            return Status::Error(ErrorCode::kInvalidArgument, "cannot save active busy slot");
        }
        SlotSaveMetadata meta{};
        meta.model_identity = impl_->slot_model_identity;
        meta.type_k = impl_->options.type_k;
        meta.type_v = impl_->options.type_v;
        meta.n_ctx = static_cast<std::uint32_t>(llama_n_ctx(impl_->ctx));
        meta.tokens = impl_->slots[idx].tokens;
        meta.token_count = static_cast<std::uint64_t>(meta.tokens.size());
        return RunGuarded(ErrorCode::kDecodeFailed, "SaveLlamaSequenceSlot", [&]() -> Status {
            const SlotStoreStatus st = SaveLlamaSequenceSlot(resolved, impl_->ctx, slot_id, meta);
            return st.ok() ? Status::Ok() : st.ToBackendStatus();
        });
    };

    GenerateRequest dummy_req{};
    Impl::PendingRequest task;
    task.req = &dummy_req;
    task.exclusive = false;
    task.queued_bytes = 0;
    task.enqueue_time_us = impl_->NowUs();
    if (impl_->batch_worker_running.load(std::memory_order_acquire)) {
        task.exclusive = true;
        task.admin_fn = run_save;
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire)) {
                return Status::Error(ErrorCode::kNotLoaded, "backend is unloading");
            }
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return Status::Error(ErrorCode::kOverloaded, "pending request queue full");
            }
            impl_->pending_queue.push_back(&task);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
            impl_->pending_exclusive_count.fetch_add(1, std::memory_order_release);
        }
        impl_->worker_cv.notify_one();
        std::unique_lock<std::mutex> dlock(task.done_mu);
        task.done_cv.wait(dlock, [&] { return task.done; });
        return std::move(task.result.status);
    }

    bool run_immediately = false;
    {
        std::lock_guard<std::mutex> lock(impl_->queue_mu);
        if (impl_->worker_stop.load(std::memory_order_acquire)) {
            return Status::Error(ErrorCode::kNotLoaded, "backend is unloading");
        }
        if (!impl_->single_slot_active && impl_->pending_queue.empty()) {
            impl_->single_slot_active = true;
            run_immediately = true;
        } else {
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return Status::Error(ErrorCode::kOverloaded, "pending request queue full");
            }
            impl_->pending_queue.push_back(&task);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
        }
    }
    if (!run_immediately) {
        std::unique_lock<std::mutex> dlock(task.done_mu);
        task.done_cv.wait(dlock, [&] { return task.done || task.granted_single_slot; });
        if (task.done) return std::move(task.result.status);
    }
    struct SingleSlotReleaseGuard {
        Impl* impl;
        ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
    } slot_guard{impl_.get()};
    return run_save();
}

Status LlamaCppBackend::RestoreSlot(std::int32_t slot_id, std::string_view root_dir, std::string_view slot_filename) {
    if (!impl_) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
    if (impl_->model == nullptr || impl_->ctx == nullptr) {
        return Status::Error(ErrorCode::kNotLoaded, "no model context loaded");
    }
    auto utf8_ok = [](std::string_view s) noexcept -> bool {
        if (s.empty() || s.find('\0') != std::string_view::npos) return false;
        std::size_t i = 0;
        while (i < s.size()) {
            const auto b0 = static_cast<unsigned char>(s[i]);
            if (b0 < 0x80u) { ++i; continue; }
            std::size_t len = 0;
            std::uint32_t cp = 0;
            if ((b0 & 0xE0u) == 0xC0u) { len = 2; cp = b0 & 0x1Fu; }
            else if ((b0 & 0xF0u) == 0xE0u) { len = 3; cp = b0 & 0x0Fu; }
            else if ((b0 & 0xF8u) == 0xF0u) { len = 4; cp = b0 & 0x07u; }
            else return false;
            if (i + len > s.size()) return false;
            for (std::size_t k = 1; k < len; ++k) {
                const auto bk = static_cast<unsigned char>(s[i + k]);
                if ((bk & 0xC0u) != 0x80u) return false;
                cp = (cp << 6u) | (bk & 0x3Fu);
            }
            if ((len == 2 && cp < 0x80u) || (len == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) ||
                (len == 4 && (cp < 0x10000u || cp > 0x10FFFFu))) return false;
            i += len;
        }
        return true;
    };
    if (!utf8_ok(root_dir)) {
        return Status::Error(ErrorCode::kInvalidArgument, "slot root_dir is empty, contains NUL, or is invalid UTF-8");
    }
    const std::filesystem::path root_path(std::u8string(root_dir.begin(), root_dir.end()));
    std::filesystem::path resolved;
    if (const SlotStoreStatus ps = ResolveSlotFilePath(root_path, slot_filename, resolved); !ps.ok()) {
        return ps.ToBackendStatus();
    }

    auto run_restore = [&]() -> Status {
        if (impl_->model == nullptr || impl_->ctx == nullptr) {
            return Status::Error(ErrorCode::kNotLoaded, "no model context loaded");
        }
        if (!impl_->has_slot_model_identity) {
            return Status::Error(ErrorCode::kUnsupported, "model identity unavailable for slot persistence");
        }
        if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= impl_->slots.size()) {
            return Status::Error(ErrorCode::kInvalidArgument, "slot_id out of range");
        }
        const auto idx = static_cast<std::size_t>(slot_id);
        if (idx < impl_->slot_busy.size() && impl_->slot_busy[idx] != 0u) {
            return Status::Error(ErrorCode::kInvalidArgument, "cannot restore into active busy slot");
        }
        SlotRestoreExpectation expected{};
        expected.model_identity = impl_->slot_model_identity;
        expected.type_k = impl_->options.type_k;
        expected.type_v = impl_->options.type_v;
        expected.n_ctx = static_cast<std::uint32_t>(llama_n_ctx(impl_->ctx));
        return RunGuarded(ErrorCode::kDecodeFailed, "RestoreLlamaSequenceSlot", [&]() -> Status {
            SlotRestoreResult restored{};
            const SlotStoreStatus st = RestoreLlamaSequenceSlot(resolved, impl_->ctx, slot_id, expected, &restored);
            if (!st.ok()) {
                return st.ToBackendStatus();
            }
            auto& slot = impl_->slots[idx];
            slot.tokens = std::move(restored.tokens);
            slot.session_key.clear();
            slot.cache_scope.clear();
            if (!slot.active) slot.owner_tag.clear();
            slot.last_used = ++impl_->slot_clock;
            if (idx < impl_->slot_mtp_synced.size()) impl_->slot_mtp_synced[idx] = false;
            if (idx < impl_->slot_mtp_pending_h_pos.size()) impl_->slot_mtp_pending_h_pos[idx] = -1;
            impl_->ClearSlotCheckpoints(idx, /*spill_to_host=*/false);
            impl_->shared_kv_lineage.ClearSlot(idx);
            if (idx < impl_->cplm_sessions.size()) impl_->cplm_sessions[idx].Reset();
            impl_->ResetSwaSlot(idx);
            if (llama_memory_t mem = llama_get_memory(impl_->ctx); mem != nullptr) {
                const int64_t pos_max = llama_memory_seq_pos_max(mem, slot_id);
                const std::uint64_t kv_len = (pos_max >= 0) ? (static_cast<std::uint64_t>(pos_max) + 1u) : 0u;
                impl_->AdvanceSwaSlot(idx, mem, slot_id, std::max<std::uint64_t>(slot.tokens.size(), kv_len));
            }
            return Status::Ok();
        });
    };

    GenerateRequest dummy_req{};
    Impl::PendingRequest task;
    task.req = &dummy_req;
    task.exclusive = false;
    task.queued_bytes = 0;
    task.enqueue_time_us = impl_->NowUs();
    if (impl_->batch_worker_running.load(std::memory_order_acquire)) {
        task.exclusive = true;
        task.admin_fn = run_restore;
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire)) {
                return Status::Error(ErrorCode::kNotLoaded, "backend is unloading");
            }
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return Status::Error(ErrorCode::kOverloaded, "pending request queue full");
            }
            impl_->pending_queue.push_back(&task);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
            impl_->pending_exclusive_count.fetch_add(1, std::memory_order_release);
        }
        impl_->worker_cv.notify_one();
        std::unique_lock<std::mutex> dlock(task.done_mu);
        task.done_cv.wait(dlock, [&] { return task.done; });
        return std::move(task.result.status);
    }

    bool run_immediately = false;
    {
        std::lock_guard<std::mutex> lock(impl_->queue_mu);
        if (impl_->worker_stop.load(std::memory_order_acquire)) {
            return Status::Error(ErrorCode::kNotLoaded, "backend is unloading");
        }
        if (!impl_->single_slot_active && impl_->pending_queue.empty()) {
            impl_->single_slot_active = true;
            run_immediately = true;
        } else {
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return Status::Error(ErrorCode::kOverloaded, "pending request queue full");
            }
            impl_->pending_queue.push_back(&task);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
        }
    }
    if (!run_immediately) {
        std::unique_lock<std::mutex> dlock(task.done_mu);
        task.done_cv.wait(dlock, [&] { return task.done || task.granted_single_slot; });
        if (task.done) return std::move(task.result.status);
    }
    struct SingleSlotReleaseGuard {
        Impl* impl;
        ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
    } slot_guard{impl_.get()};
    return run_restore();
}

Status LlamaCppBackend::ShiftSlot(std::int32_t slot_id, std::int32_t n_keep, std::int32_t n_discard) {
    if (!impl_) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    std::shared_lock<std::shared_mutex> life(impl_->model_life_mu);
    if (impl_->model == nullptr || impl_->ctx == nullptr) {
        return Status::Error(ErrorCode::kNotLoaded, "no model context loaded");
    }
    if (n_keep < 0 || n_discard <= 0) {
        return Status::Error(ErrorCode::kInvalidArgument, "n_keep must be >= 0 and n_discard must be > 0");
    }

    auto run_shift = [&]() -> Status {
        if (impl_->model == nullptr || impl_->ctx == nullptr) {
            return Status::Error(ErrorCode::kNotLoaded, "no model context loaded");
        }
        if (slot_id < 0 || static_cast<std::size_t>(slot_id) >= impl_->slots.size()) {
            return Status::Error(ErrorCode::kInvalidArgument, "slot_id out of range");
        }
        const auto idx = static_cast<std::size_t>(slot_id);
        if (idx < impl_->slot_busy.size() && impl_->slot_busy[idx] != 0u) {
            return Status::Error(ErrorCode::kInvalidArgument, "cannot shift active busy slot");
        }
        if (!llama_memory_can_shift(llama_get_memory(impl_->ctx))) {
            return Status::Error(ErrorCode::kUnsupported, "model memory does not support context shift");
        }
        llama_memory_t mem = llama_get_memory(impl_->ctx);
        if (mem == nullptr) {
            return Status::Error(ErrorCode::kNotLoaded, "model memory unavailable");
        }
        const auto sid = static_cast<llama_seq_id>(impl_->slots[idx].id);
        const int64_t pos_max = llama_memory_seq_pos_max(mem, sid);
        if (pos_max < 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "slot has no cached KV tokens to shift");
        }
        const int64_t p0 = static_cast<int64_t>(n_keep);
        const int64_t p1 = p0 + static_cast<int64_t>(n_discard);
        if (pos_max >= std::numeric_limits<llama_pos>::max() ||
            p1 > static_cast<int64_t>(std::numeric_limits<llama_pos>::max()) ||
            p1 > pos_max + 1) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "shift range [n_keep, n_keep + n_discard) exceeds cached KV length or llama_pos range");
        }
        return RunGuarded(ErrorCode::kDecodeFailed, "ShiftSlot", [&]() -> Status {
            if (!llama_memory_seq_rm(mem, sid, static_cast<llama_pos>(p0), static_cast<llama_pos>(p1))) {
                return Status::Error(ErrorCode::kDecodeFailed, "llama_memory_seq_rm failed during context shift");
            }
            llama_memory_seq_add(mem, sid, static_cast<llama_pos>(p1), -1, -static_cast<llama_pos>(n_discard));
            auto& slot = impl_->slots[idx];
            if (static_cast<std::size_t>(p1) <= slot.tokens.size()) {
                slot.tokens.erase(slot.tokens.begin() + p0, slot.tokens.begin() + p1);
            } else if (static_cast<std::size_t>(p0) < slot.tokens.size()) {
                slot.tokens.resize(static_cast<std::size_t>(p0));
            }
            slot.last_used = ++impl_->slot_clock;
            if (idx < impl_->slot_mtp_synced.size()) impl_->slot_mtp_synced[idx] = false;
            if (idx < impl_->slot_mtp_pending_h_pos.size()) impl_->slot_mtp_pending_h_pos[idx] = -1;
            impl_->ClearSlotCheckpoints(idx, /*spill_to_host=*/false);
            impl_->shared_kv_lineage.ClearSlot(idx);
            if (idx < impl_->cplm_sessions.size()) impl_->cplm_sessions[idx].Reset();
            impl_->ResetSwaSlot(idx);
            impl_->spec_verifier.reset_slot_distribution_observations(idx);
            const int64_t new_pos_max = llama_memory_seq_pos_max(mem, sid);
            const std::uint64_t new_kv_len =
                (new_pos_max >= 0) ? (static_cast<std::uint64_t>(new_pos_max) + 1u) : 0u;
            impl_->AdvanceSwaSlot(idx, mem, sid, std::max<std::uint64_t>(slot.tokens.size(), new_kv_len));
            if (impl_->kv_tel) {
                impl_->kv_tel->NoteShifted(static_cast<std::int64_t>(sid), p0, p1,
                                           -static_cast<std::int64_t>(n_discard),
                                           static_cast<std::uint64_t>(n_discard), Impl::KvNowMs());
            }
            return Status::Ok();
        });
    };

    GenerateRequest dummy_req{};
    Impl::PendingRequest task;
    task.req = &dummy_req;
    task.exclusive = false;
    task.queued_bytes = 0;
    task.enqueue_time_us = impl_->NowUs();
    if (impl_->batch_worker_running.load(std::memory_order_acquire)) {
        task.exclusive = true;
        task.admin_fn = run_shift;
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire)) {
                return Status::Error(ErrorCode::kNotLoaded, "backend is unloading");
            }
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return Status::Error(ErrorCode::kOverloaded, "pending request queue full");
            }
            impl_->pending_queue.push_back(&task);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
            impl_->pending_exclusive_count.fetch_add(1, std::memory_order_release);
        }
        impl_->worker_cv.notify_one();
        std::unique_lock<std::mutex> dlock(task.done_mu);
        task.done_cv.wait(dlock, [&] { return task.done; });
        return std::move(task.result.status);
    }

    bool run_immediately = false;
    {
        std::lock_guard<std::mutex> lock(impl_->queue_mu);
        if (impl_->worker_stop.load(std::memory_order_acquire)) {
            return Status::Error(ErrorCode::kNotLoaded, "backend is unloading");
        }
        if (!impl_->single_slot_active && impl_->pending_queue.empty()) {
            impl_->single_slot_active = true;
            run_immediately = true;
        } else {
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return Status::Error(ErrorCode::kOverloaded, "pending request queue full");
            }
            impl_->pending_queue.push_back(&task);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
        }
    }
    if (!run_immediately) {
        std::unique_lock<std::mutex> dlock(task.done_mu);
        task.done_cv.wait(dlock, [&] { return task.done || task.granted_single_slot; });
        if (task.done) return std::move(task.result.status);
    }
    struct SingleSlotReleaseGuard {
        Impl* impl;
        ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
    } slot_guard{impl_.get()};
    return run_shift();
}

namespace {

enum llama_pooling_type ToLlamaPooling(PoolingType pooling) noexcept {
    switch (pooling) {
        case PoolingType::kUnspecified: return LLAMA_POOLING_TYPE_UNSPECIFIED;
        case PoolingType::kNone: return LLAMA_POOLING_TYPE_NONE;
        case PoolingType::kMean: return LLAMA_POOLING_TYPE_MEAN;
        case PoolingType::kCls: return LLAMA_POOLING_TYPE_CLS;
        case PoolingType::kLast: return LLAMA_POOLING_TYPE_LAST;
        case PoolingType::kRank: return LLAMA_POOLING_TYPE_RANK;
    }
    return LLAMA_POOLING_TYPE_UNSPECIFIED;
}

PoolingType FromLlamaPooling(enum llama_pooling_type pooling) noexcept {
    switch (pooling) {
        case LLAMA_POOLING_TYPE_NONE: return PoolingType::kNone;
        case LLAMA_POOLING_TYPE_MEAN: return PoolingType::kMean;
        case LLAMA_POOLING_TYPE_CLS: return PoolingType::kCls;
        case LLAMA_POOLING_TYPE_LAST: return PoolingType::kLast;
        case LLAMA_POOLING_TYPE_RANK: return PoolingType::kRank;
        case LLAMA_POOLING_TYPE_UNSPECIFIED:
        default: return PoolingType::kUnspecified;
    }
}

std::int32_t QueryModelEmbeddingDim(const llama_model* model) noexcept {
    if (model == nullptr) return 0;
#if defined(SONDER_LLAMACPP_HAS_N_EMBD_OUT)
    int32_t n_embd = llama_model_n_embd_out(model);
    if (n_embd <= 0) {
        n_embd = llama_model_n_embd(model);
    }
    return n_embd;
#else
    return llama_model_n_embd(model);
#endif
}

// The pooling the model's GGUF metadata declares ("<arch>.pooling_type"), if any.
std::optional<PoolingType> QueryModelDefaultPooling(const llama_model* model) {
    if (model == nullptr) return std::nullopt;
    char arch[96] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) <= 0) return std::nullopt;
    const std::string key = PoolingMetadataKey(arch);
    char value[16] = {0};
    if (key.empty() || llama_model_meta_val_str(model, key.c_str(), value, sizeof value) <= 0) return std::nullopt;
    return ParsePoolingMetadata(value);
}

}  // namespace

bool LlamaCppBackend::SupportsReranking() const noexcept {
    if (!IsLoaded()) return false;
    if (impl_->ctx != nullptr && llama_pooling_type(impl_->ctx) == LLAMA_POOLING_TYPE_RANK) {
        return true;
    }
    if (impl_->model != nullptr) {
        if (llama_model_chat_template(impl_->model, "rerank") != nullptr) {
            return true;
        }
        if (llama_model_cls_label(impl_->model, 0) != nullptr) {
            return true;
        }
    }
    return false;
}

std::int32_t LlamaCppBackend::EmbeddingDimensions() const noexcept {
    if (!IsLoaded()) return 0;
    return std::max<std::int32_t>(0, QueryModelEmbeddingDim(impl_->model));
}

Status LlamaCppBackend::FormatRerankPair(std::string_view query, std::string_view document,
                                         std::vector<Token>& out) const {
    out.clear();
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (impl_->vocab == nullptr) return Status::Error(ErrorCode::kNotLoaded, "model vocab is unavailable");

    const char* rerank_prompt = llama_model_chat_template(impl_->model, "rerank");
    if (rerank_prompt != nullptr) {
        const auto segments = SplitRerankTemplate(rerank_prompt, query, document);
        bool first_non_empty = true;
        std::vector<Token> piece;
        for (const auto& seg : segments) {
            if (seg.text.empty()) continue;
            piece.clear();
            const bool add_special = first_non_empty;
            first_non_empty = false;
            if (Status s = Tokenize(seg.text, add_special, piece, seg.parse_special); !s.ok()) {
                out.clear();
                return s;
            }
            out.insert(out.end(), piece.begin(), piece.end());
        }
        if (out.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "rerank pair produced no tokens");
        }
        return Status::Ok();
    }

    std::vector<Token> query_tokens;
    std::vector<Token> doc_tokens;
    if (!query.empty()) {
        if (Status s = Tokenize(query, /*add_special=*/false, query_tokens, /*parse_special=*/false); !s.ok()) {
            return s;
        }
    }
    if (!document.empty()) {
        if (Status s = Tokenize(document, /*add_special=*/false, doc_tokens, /*parse_special=*/false); !s.ok()) {
            return s;
        }
    }

    const llama_vocab* vocab = impl_->vocab;
    const llama_token bos_token = llama_vocab_bos(vocab);
    const llama_token sep_token = llama_vocab_sep(vocab);
    llama_token eos_token = llama_vocab_eos(vocab);
    if (eos_token == LLAMA_TOKEN_NULL) {
        eos_token = sep_token;
    }

    out.reserve(query_tokens.size() + doc_tokens.size() + 4u);
    if (llama_vocab_get_add_bos(vocab) && bos_token != LLAMA_TOKEN_NULL) {
        out.push_back(bos_token);
    }
    out.insert(out.end(), query_tokens.begin(), query_tokens.end());
    if (llama_vocab_get_add_eos(vocab) && eos_token != LLAMA_TOKEN_NULL) {
        out.push_back(eos_token);
    }
    if (llama_vocab_get_add_sep(vocab) && sep_token != LLAMA_TOKEN_NULL) {
        out.push_back(sep_token);
    }
    out.insert(out.end(), doc_tokens.begin(), doc_tokens.end());
    if (llama_vocab_get_add_eos(vocab) && eos_token != LLAMA_TOKEN_NULL) {
        out.push_back(eos_token);
    }
    if (out.empty()) {
        return Status::Error(ErrorCode::kInvalidArgument, "rerank pair produced no tokens");
    }
    return Status::Ok();
}

Status LlamaCppBackend::Embed(const std::vector<std::vector<Token>>& inputs, bool normalize, EmbedOutput& out,
                              const CancelPredicate& should_cancel) {
    EmbedOptions opts;
    opts.normalize = normalize;
    return Embed(inputs, opts, out, should_cancel);
}

Status LlamaCppBackend::Embed(const std::vector<std::vector<Token>>& inputs, const EmbedOptions& options,
                              EmbedOutput& out, const CancelPredicate& should_cancel) {
    out = {};
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (impl_->ctx == nullptr) return Status::Error(ErrorCode::kNotLoaded, "model loaded vocab-only; no context");
    if (inputs.empty()) return Status::Error(ErrorCode::kInvalidArgument, "embedding inputs are empty");
    if (options.pooling == PoolingType::kRank) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "reranking/classification pooling is not supported for dense embeddings");
    }

    if (const DeviceHealthError dh = CheckBoundBackendDeviceHealth(this); !dh.ok()) {
        return Status::Error(ErrorCode::kDecodeFailed, dh.FormatMessage());
    }
    const int32_t n_vocab = llama_vocab_n_tokens(impl_->vocab);
    const int32_t n_embd = QueryModelEmbeddingDim(impl_->model);
    if (n_embd <= 0) {
        return Status::Error(ErrorCode::kDecodeFailed, "model reports invalid embedding dimension");
    }

    // Fail closed on dimensions: never silently truncate arbitrary models.
    if (options.dimensions.has_value()) {
        const std::size_t req_dims = *options.dimensions;
        if (req_dims == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "embedding dimensions must be positive");
        }
        if (req_dims > static_cast<std::size_t>(n_embd)) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "requested dimensions (" + std::to_string(req_dims) +
                                     ") exceeds native embedding dimension (" + std::to_string(n_embd) + ")");
        }
        if (req_dims < static_cast<std::size_t>(n_embd)) {
            return Status::Error(ErrorCode::kInvalidArgument,
                                 "model does not support dimensions reduction below native dimension " +
                                     std::to_string(n_embd));
        }
    }

    const uint32_t base_ctx = std::max<uint32_t>(256u, Impl::EffectiveCtxSeq(impl_->ctx));
    std::vector<std::size_t> lengths;
    lengths.reserve(inputs.size());
    for (const auto& seq : inputs) {
        if (seq.empty()) return Status::Error(ErrorCode::kInvalidArgument, "embedding input is empty");
        for (Token t : seq) {
            if (t < 0 || t >= n_vocab) {
                return Status::Error(ErrorCode::kInvalidArgument, "embedding token out of range");
            }
        }
        lengths.push_back(seq.size());
    }
    {
        EmbedLimits limits;
        limits.max_input_tokens = impl_->options.embed_max_input_tokens;
        limits.max_total_tokens = impl_->options.embed_max_total_tokens;
        if (const EmbedLimitCheck limit_check = CheckEmbedLimits(lengths, limits); !limit_check.ok) {
            return Status::Error(ErrorCode::kInvalidArgument, limit_check.message);
        }
    }

    const uint32_t configured_budget =
        options.max_batch_tokens > 0
            ? options.max_batch_tokens
            : (impl_->options.embed_batch_tokens > 0 ? impl_->options.embed_batch_tokens
                                                     : std::min<uint32_t>(base_ctx, kDefaultEmbedBatchTokens));
    uint32_t configured_seqs =
        options.max_sequences > 0
            ? options.max_sequences
            : (impl_->options.embed_max_sequences > 0 ? impl_->options.embed_max_sequences
                                                      : kDefaultEmbedMaxSequences);
    configured_seqs = std::clamp<uint32_t>(configured_seqs, 1u, kMaxEmbedSequences);
#if !defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    // Without kv_unified, llama.cpp partitions n_ctx across n_seq_max; keep single-seq fallback.
    configured_seqs = 1u;
#endif

    const bool aux_gate_enabled = impl_->options.aux_gate.enabled && impl_->aux_gate != nullptr;
    const std::uint32_t active_tok_cap = std::max<std::uint32_t>(1u, impl_->options.aux_gate.active_slice_max_tokens);
    const std::uint32_t active_seq_cap =
        std::clamp<std::uint32_t>(impl_->options.aux_gate.active_slice_max_sequences, 1u, kMaxEmbedSequences);
    uint32_t effective_budget = configured_budget;
    uint32_t effective_seqs = configured_seqs;
    if (aux_gate_enabled && impl_->aux_gate->IsDecodeActive(impl_->aux_domain)) {
        effective_budget = std::min<uint32_t>(effective_budget, active_tok_cap);
        effective_seqs = std::min<uint32_t>(effective_seqs, active_seq_cap);
    }

    EmbedBatchPlanConfig plan_cfg;
    plan_cfg.max_batch_tokens = std::max<std::size_t>(1u, static_cast<std::size_t>(effective_budget));
    plan_cfg.max_sequences_per_batch = static_cast<std::size_t>(effective_seqs);
    plan_cfg.max_single_input_tokens = static_cast<std::size_t>(base_ctx);
    plan_cfg.allow_oversized_single_batch = true;

    const EmbedBatchPlan plan = PlanEmbedBatches(lengths, plan_cfg);
    if (!plan.ok) {
        return Status::Error(plan.context_overflow ? ErrorCode::kContextOverflow : ErrorCode::kInvalidArgument,
                             plan.error);
    }

    // Lazily allocate an isolated multi-sequence embedding context sized to
    // the planned batch budget so Embed() never disturbs live KV prefix caches
    // or MTP/backend-sampler graphs. Align n_batch/n_ubatch to an exact multiple
    // of want_seqs so llama.cpp v1.0.0's graph_reserve(n_tokens, n_seqs, n_outputs)
    // never rounds n_tokens past n_outputs on MEAN pooling.
    // Pooling: the caller's explicit choice, else the model's own (GGUF "<arch>.pooling_type"),
    // else mean for decoder-only models / llama.cpp's default for encoders.
    const PoolingType resolved_pooling = ResolveEmbedPooling(
        options.pooling, QueryModelDefaultPooling(impl_->model), llama_model_has_encoder(impl_->model));
    if (resolved_pooling == PoolingType::kRank) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "reranking/classification pooling is not supported for dense embeddings");
    }
    const enum llama_pooling_type requested_pooling = ToLlamaPooling(resolved_pooling);
    const uint32_t want_seqs = static_cast<uint32_t>(std::max<std::size_t>(1u, plan.max_batch_sequences_used));
    const uint32_t min_batch = std::max<uint32_t>(256u, static_cast<uint32_t>(plan.max_batch_tokens_used));
    const uint32_t batch_aligned = ((min_batch + want_seqs - 1u) / want_seqs) * want_seqs;
    const uint32_t want_ctx = ((batch_aligned + 255u) / 256u) * 256u;
    const bool need_recreate = impl_->embed_ctx == nullptr ||
                               llama_n_ctx(impl_->embed_ctx) < want_ctx ||
                               impl_->embed_seq_max < want_seqs ||
                               impl_->embed_batch_cap < static_cast<int32_t>(batch_aligned) ||
                               impl_->embed_pooling_requested != requested_pooling;
    if (need_recreate && impl_->embed_ctx != nullptr) {
        if (impl_->embed_batch_allocated) {
            llama_compat::BatchFree(impl_->embed_batch);
            impl_->embed_batch = {};
            impl_->embed_batch_cap = 0;
            impl_->embed_seq_max = 0;
            impl_->embed_batch_allocated = false;
        }
        llama_free(impl_->embed_ctx);
        impl_->embed_ctx = nullptr;
    }
    if (impl_->embed_ctx == nullptr) {
        llama_context_params cp_emb = llama_context_default_params();
        cp_emb.n_ctx = want_ctx;
        cp_emb.n_batch = batch_aligned;
        cp_emb.n_ubatch = batch_aligned;
        cp_emb.n_seq_max = want_seqs;
        cp_emb.embeddings = true;
        cp_emb.pooling_type = requested_pooling;
        if (Status s = ResolveGgmlKvType(impl_->options.type_k, cp_emb.type_k); !s.ok()) return s;
        if (Status s = ResolveGgmlKvType(impl_->options.type_v, cp_emb.type_v); !s.ok()) return s;
        cp_emb.flash_attn_type = ToLlamaFlashAttn(impl_->options.flash_attn);
        cp_emb.offload_kqv = true;
        cp_emb.no_perf = true;
#if defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        cp_emb.kv_unified = true;
#endif
        if (impl_->options.n_threads > 0) {
            cp_emb.n_threads = impl_->options.n_threads;
            cp_emb.n_threads_batch = impl_->options.n_threads;
        }
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
        cp_emb.n_rs_seq = 0;
#endif
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
        cp_emb.n_outputs_max = cp_emb.n_batch;
        cp_emb.n_outputs_max_per_seq = cp_emb.n_batch;
#endif
        cp_emb.abort_callback = &Impl::AbortCallback;
        cp_emb.abort_callback_data = impl_.get();
        if (Status s = RunGuarded(ErrorCode::kDecodeFailed, "llama_init_from_model", [&] {
                ScopedGgmlCudaStreamPriority cuda_prio_guard(impl_->options.aux_stream_priority);
                impl_->embed_ctx = llama_init_from_model(impl_->model, cp_emb);
                return Status::Ok();
            });
            !s.ok()) {
            return s;
        }
        if (impl_->embed_ctx == nullptr) {
            return Status::Error(ErrorCode::kDecodeFailed, "failed to create embedding context");
        }
        const auto cap = static_cast<int32_t>(std::max<uint32_t>(1, llama_n_batch(impl_->embed_ctx)));
        impl_->embed_batch = llama_compat::BatchInit(cap, /*embd=*/0, /*n_seq_max=*/1);
        impl_->embed_batch_cap = cap;
        impl_->embed_seq_max = want_seqs;
        impl_->embed_pooling_requested = requested_pooling;
        impl_->embed_batch_allocated = true;
    }

    llama_context* ectx = impl_->embed_ctx;

    impl_->abort_requested.store(false, std::memory_order_relaxed);
    impl_->active_cancel = &should_cancel;
    struct EmbedGuard {
        Impl* impl;
        ~EmbedGuard() { impl->active_cancel = nullptr; }
    } guard{impl_.get()};

    auto cancelled = [&] {
        return impl_->abort_requested.load(std::memory_order_relaxed) || (should_cancel && should_cancel());
    };

    const enum llama_pooling_type pooling = llama_pooling_type(ectx);
    if (pooling == LLAMA_POOLING_TYPE_RANK) {
        return Status::Error(ErrorCode::kInvalidArgument,
                             "reranking/classification pooling is not supported for dense embeddings");
    }
    const bool encoder_only = llama_model_has_encoder(impl_->model) && !llama_model_has_decoder(impl_->model);
    const auto n_batch = static_cast<std::size_t>(std::max<int32_t>(1, impl_->embed_batch_cap));
    const auto n_ubatch = static_cast<int32_t>(std::max<uint32_t>(1, llama_n_ubatch(ectx)));
    const auto start = Clock::now();
    std::int64_t total_prompt_tokens = 0;
    Status batch_error = Status::Ok();
    std::size_t plan_batches_executed = 0;
    std::size_t slices_executed = 0;
    std::size_t gated_slices = 0;
    std::int64_t gate_wait_ns = 0;

    const EmbedBatchExecStatus exec_status = ExecuteEmbedBatchPlan<std::vector<float>>(
        plan, cancelled,
        [&](const PlannedEmbedBatch& planned_batch, std::vector<std::vector<float>>& batch_out) -> bool {
            const bool slice_now = aux_gate_enabled && impl_->aux_gate->IsDecodeActive(impl_->aux_domain);
            const std::vector<PlannedEmbedBatch> slices =
                slice_now ? SubslicePlannedBatch(planned_batch, active_tok_cap, active_seq_cap)
                          : std::vector<PlannedEmbedBatch>{planned_batch};
            batch_out.reserve(planned_batch.items.size());

            for (const PlannedEmbedBatch& slice : slices) {
                if (slice.total_tokens > static_cast<std::size_t>(INT32_MAX)) {
                    batch_error = Status::Error(ErrorCode::kContextOverflow, "embedding batch exceeds INT32_MAX");
                    return false;
                }
                if (Status s = ValidateBatchBounds(static_cast<int32_t>(slice.total_tokens),
                                                   static_cast<int32_t>(n_batch), n_ubatch, /*require_ubatch_fit=*/true);
                    !s.ok()) {
                    batch_error = std::move(s);
                    return false;
                }

                for (const EmbedBatchItem& item : slice.items) {
                    if (Status s = ValidateSeqId(static_cast<int32_t>(item.seq_id), impl_->embed_seq_max); !s.ok()) {
                        batch_error = std::move(s);
                        return false;
                    }
                }

                DecodeAwareAuxGate::AuxSliceScope gate_scope;
                if (aux_gate_enabled) {
                    gate_scope = impl_->aux_gate->AcquireAuxSlice(impl_->aux_domain, cancelled);
                    if (!gate_scope.acquired()) {
                        return false;
                    }
                    gate_wait_ns += gate_scope.wait_ns();
                    if (gate_scope.gated()) ++gated_slices;
                }

                std::vector<int32_t> last_tok_idx;
                last_tok_idx.reserve(slice.items.size());
                int32_t rc = 0;
                {
                    ScopedGgmlCudaStreamPriority cuda_prio_guard(impl_->options.aux_stream_priority);
                    if (llama_memory_t emem = llama_get_memory(ectx); emem != nullptr) {
                        llama_memory_clear(emem, true);
                    }
                    BatchClear(impl_->embed_batch);
                    for (const EmbedBatchItem& item : slice.items) {
                        const auto& seq = inputs[item.original_index];
                        const std::size_t n_tok = seq.size();
                        for (std::size_t t = 0; t < n_tok; ++t) {
                            const bool want_out = (pooling != LLAMA_POOLING_TYPE_NONE) || (t + 1 == n_tok);
                            BatchAdd(impl_->embed_batch, seq[t], static_cast<llama_pos>(t),
                                     static_cast<llama_seq_id>(item.seq_id), want_out);
                        }
                        last_tok_idx.push_back(impl_->embed_batch.n_tokens - 1);
                    }
                    rc = encoder_only ? impl_->RunEncode(ectx, impl_->embed_batch, &batch_error)
                                      : impl_->RunDecode(ectx, impl_->embed_batch, &batch_error);
                    impl_->SyncContextForAuxGate(ectx, nullptr, &gate_scope);
                }
                gate_scope.Release();

                if (rc != 0) {
                    if (!cancelled() && batch_error.ok()) {
                        batch_error = Status::Error(ErrorCode::kDecodeFailed,
                                                    "llama embedding pass failed (rc=" + std::to_string(rc) + ")");
                    }
                    return false;
                }

                for (std::size_t k = 0; k < slice.items.size(); ++k) {
                    const EmbedBatchItem& item = slice.items[k];
                    const float* raw = nullptr;
                    if (pooling != LLAMA_POOLING_TYPE_NONE) {
                        raw = llama_get_embeddings_seq(ectx, static_cast<llama_seq_id>(item.seq_id));
                    }
                    if (raw == nullptr) {
                        raw = llama_get_embeddings_ith(ectx, last_tok_idx[k]);
                    }
                    if (raw == nullptr && slice.items.size() == 1u) {
                        raw = llama_get_embeddings(ectx);
                    }
                    if (raw == nullptr) {
                        batch_error = Status::Error(ErrorCode::kDecodeFailed, "llama.cpp returned null embeddings");
                        return false;
                    }
                    std::vector<float> vec(raw, raw + static_cast<std::size_t>(n_embd));
                    if (options.normalize) {
                        L2Normalize(vec);
                    }
                    batch_out.push_back(std::move(vec));
                    total_prompt_tokens += static_cast<std::int64_t>(item.token_count);
                }
                ++slices_executed;
            }
            return true;
        },
        out.embeddings, &plan_batches_executed);

    if (exec_status == EmbedBatchExecStatus::kCancelled) {
        out = {};
        return Status::Error(ErrorCode::kDecodeFailed, "embedding cancelled");
    }
    if (exec_status != EmbedBatchExecStatus::kOk) {
        out = {};
        return !batch_error.ok() ? batch_error
                                 : Status::Error(ErrorCode::kDecodeFailed, "embedding batch execution failed");
    }

    out.prompt_tokens = static_cast<std::int32_t>(
        std::min<std::int64_t>(total_prompt_tokens, static_cast<std::int64_t>(INT32_MAX)));
    out.eval_ms = MsSince(start);
    out.dimensions = static_cast<std::size_t>(n_embd);
    out.pooling = FromLlamaPooling(pooling);
    out.batches_executed = slices_executed;
    out.gated_slices = gated_slices;
    out.gate_wait_ms = static_cast<double>(gate_wait_ns) / 1e6;
    return Status::Ok();
}

Status LlamaCppBackend::ScorePairs(const std::vector<std::vector<Token>>& pairs, ScoreOutput& out,
                                   const CancelPredicate& should_cancel, std::uint32_t max_batch_tokens,
                                   std::uint32_t max_sequences) {
    out = {};
    if (!IsLoaded()) return Status::Error(ErrorCode::kNotLoaded, "no model loaded");
    if (impl_->ctx == nullptr) return Status::Error(ErrorCode::kNotLoaded, "model loaded vocab-only; no context");
    if (pairs.empty()) return Status::Error(ErrorCode::kInvalidArgument, "rerank/score pairs are empty");
    if (!SupportsReranking()) {
        return Status::Error(ErrorCode::kUnsupported,
                             "loaded model does not support reranking (RANK pooling is required)");
    }

    if (const DeviceHealthError dh = CheckBoundBackendDeviceHealth(this); !dh.ok()) {
        return Status::Error(ErrorCode::kDecodeFailed, dh.FormatMessage());
    }
    const int32_t n_vocab = llama_vocab_n_tokens(impl_->vocab);
    const uint32_t base_ctx = std::max<uint32_t>(256u, Impl::EffectiveCtxSeq(impl_->ctx));
    std::vector<std::size_t> lengths;
    lengths.reserve(pairs.size());
    for (const auto& seq : pairs) {
        if (seq.empty()) return Status::Error(ErrorCode::kInvalidArgument, "rerank/score pair is empty");
        for (Token t : seq) {
            if (t < 0 || t >= n_vocab) {
                return Status::Error(ErrorCode::kInvalidArgument, "rerank/score token out of range");
            }
        }
        lengths.push_back(seq.size());
    }

    const uint32_t configured_budget =
        max_batch_tokens > 0
            ? max_batch_tokens
            : (impl_->options.embed_batch_tokens > 0 ? impl_->options.embed_batch_tokens
                                                     : std::min<uint32_t>(base_ctx, kDefaultEmbedBatchTokens));
    uint32_t configured_seqs =
        max_sequences > 0
            ? max_sequences
            : (impl_->options.embed_max_sequences > 0 ? impl_->options.embed_max_sequences
                                                      : kDefaultEmbedMaxSequences);
    configured_seqs = std::clamp<uint32_t>(configured_seqs, 1u, kMaxEmbedSequences);
#if !defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    configured_seqs = 1u;
#endif

    const bool aux_gate_enabled = impl_->options.aux_gate.enabled && impl_->aux_gate != nullptr;
    const std::uint32_t active_tok_cap = std::max<std::uint32_t>(1u, impl_->options.aux_gate.active_slice_max_tokens);
    const std::uint32_t active_seq_cap =
        std::clamp<std::uint32_t>(impl_->options.aux_gate.active_slice_max_sequences, 1u, kMaxEmbedSequences);
    uint32_t effective_budget = configured_budget;
    uint32_t effective_seqs = configured_seqs;
    if (aux_gate_enabled && impl_->aux_gate->IsDecodeActive(impl_->aux_domain)) {
        effective_budget = std::min<uint32_t>(effective_budget, active_tok_cap);
        effective_seqs = std::min<uint32_t>(effective_seqs, active_seq_cap);
    }

    EmbedBatchPlanConfig plan_cfg;
    plan_cfg.max_batch_tokens = std::max<std::size_t>(1u, static_cast<std::size_t>(effective_budget));
    plan_cfg.max_sequences_per_batch = static_cast<std::size_t>(effective_seqs);
    plan_cfg.max_single_input_tokens = static_cast<std::size_t>(base_ctx);
    plan_cfg.allow_oversized_single_batch = true;

    const EmbedBatchPlan plan = PlanEmbedBatches(lengths, plan_cfg);
    if (!plan.ok) {
        return Status::Error(plan.context_overflow ? ErrorCode::kContextOverflow : ErrorCode::kInvalidArgument,
                             plan.error);
    }

    const uint32_t want_seqs = static_cast<uint32_t>(std::max<std::size_t>(1u, plan.max_batch_sequences_used));
    const uint32_t min_batch = std::max<uint32_t>(256u, static_cast<uint32_t>(plan.max_batch_tokens_used));
    const uint32_t batch_aligned = ((min_batch + want_seqs - 1u) / want_seqs) * want_seqs;
    const uint32_t want_ctx = ((batch_aligned + 255u) / 256u) * 256u;
    const bool need_recreate = impl_->rank_ctx == nullptr ||
                               llama_n_ctx(impl_->rank_ctx) < want_ctx ||
                               impl_->rank_seq_max < want_seqs ||
                               impl_->rank_batch_cap < static_cast<int32_t>(batch_aligned);
    if (need_recreate && impl_->rank_ctx != nullptr) {
        if (impl_->rank_batch_allocated) {
            llama_compat::BatchFree(impl_->rank_batch);
            impl_->rank_batch = {};
            impl_->rank_batch_cap = 0;
            impl_->rank_seq_max = 0;
            impl_->rank_batch_allocated = false;
        }
        llama_free(impl_->rank_ctx);
        impl_->rank_ctx = nullptr;
    }
    if (impl_->rank_ctx == nullptr) {
        llama_context_params cp_rank = llama_context_default_params();
        cp_rank.n_ctx = want_ctx;
        cp_rank.n_batch = batch_aligned;
        cp_rank.n_ubatch = batch_aligned;
        cp_rank.n_seq_max = want_seqs;
        cp_rank.embeddings = true;
        cp_rank.pooling_type = LLAMA_POOLING_TYPE_RANK;
        if (Status s = ResolveGgmlKvType(impl_->options.type_k, cp_rank.type_k); !s.ok()) return s;
        if (Status s = ResolveGgmlKvType(impl_->options.type_v, cp_rank.type_v); !s.ok()) return s;
        cp_rank.flash_attn_type = ToLlamaFlashAttn(impl_->options.flash_attn);
        cp_rank.offload_kqv = true;
        cp_rank.no_perf = true;
#if defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        cp_rank.kv_unified = true;
#endif
        if (impl_->options.n_threads > 0) {
            cp_rank.n_threads = impl_->options.n_threads;
            cp_rank.n_threads_batch = impl_->options.n_threads;
        }
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
        cp_rank.n_rs_seq = 0;
#endif
#if defined(SONDER_LLAMACPP_HAS_N_OUTPUTS_MAX)
        cp_rank.n_outputs_max = cp_rank.n_batch;
        cp_rank.n_outputs_max_per_seq = cp_rank.n_batch;
#endif
        cp_rank.abort_callback = &Impl::AbortCallback;
        cp_rank.abort_callback_data = impl_.get();
        if (Status s = RunGuarded(ErrorCode::kDecodeFailed, "llama_init_from_model", [&] {
                ScopedGgmlCudaStreamPriority cuda_prio_guard(impl_->options.aux_stream_priority);
                impl_->rank_ctx = llama_init_from_model(impl_->model, cp_rank);
                return Status::Ok();
            });
            !s.ok()) {
            return s;
        }
        if (impl_->rank_ctx == nullptr) {
            return Status::Error(ErrorCode::kDecodeFailed, "failed to create reranking context");
        }
        const auto cap = static_cast<int32_t>(std::max<uint32_t>(1, llama_n_batch(impl_->rank_ctx)));
        impl_->rank_batch = llama_compat::BatchInit(cap, /*embd=*/0, /*n_seq_max=*/1);
        impl_->rank_batch_cap = cap;
        impl_->rank_seq_max = want_seqs;
        impl_->rank_batch_allocated = true;
    }

    llama_context* rctx = impl_->rank_ctx;
    if (llama_pooling_type(rctx) != LLAMA_POOLING_TYPE_RANK) {
        return Status::Error(ErrorCode::kUnsupported,
                             "reranking context did not activate RANK pooling for loaded model");
    }

    impl_->abort_requested.store(false, std::memory_order_relaxed);
    impl_->active_cancel = &should_cancel;
    struct RankGuard {
        Impl* impl;
        ~RankGuard() { impl->active_cancel = nullptr; }
    } guard{impl_.get()};

    auto cancelled = [&] {
        return impl_->abort_requested.load(std::memory_order_relaxed) || (should_cancel && should_cancel());
    };

    const bool encoder_only = llama_model_has_encoder(impl_->model) && !llama_model_has_decoder(impl_->model);
    const auto n_batch = static_cast<std::size_t>(std::max<int32_t>(1, impl_->rank_batch_cap));
    const auto n_ubatch = static_cast<int32_t>(std::max<uint32_t>(1, llama_n_ubatch(rctx)));
    const auto start = Clock::now();
    std::int64_t total_prompt_tokens = 0;
    Status batch_error = Status::Ok();
    std::size_t plan_batches_executed = 0;
    std::size_t slices_executed = 0;
    std::size_t gated_slices = 0;
    std::int64_t gate_wait_ns = 0;

    const EmbedBatchExecStatus exec_status = ExecuteEmbedBatchPlan<double>(
        plan, cancelled,
        [&](const PlannedEmbedBatch& planned_batch, std::vector<double>& batch_out) -> bool {
            const bool slice_now = aux_gate_enabled && impl_->aux_gate->IsDecodeActive(impl_->aux_domain);
            const std::vector<PlannedEmbedBatch> slices =
                slice_now ? SubslicePlannedBatch(planned_batch, active_tok_cap, active_seq_cap)
                          : std::vector<PlannedEmbedBatch>{planned_batch};
            batch_out.reserve(planned_batch.items.size());

            for (const PlannedEmbedBatch& slice : slices) {
                if (slice.total_tokens > static_cast<std::size_t>(INT32_MAX)) {
                    batch_error = Status::Error(ErrorCode::kContextOverflow, "rerank batch exceeds INT32_MAX");
                    return false;
                }
                if (Status s = ValidateBatchBounds(static_cast<int32_t>(slice.total_tokens),
                                                   static_cast<int32_t>(n_batch), n_ubatch, /*require_ubatch_fit=*/true);
                    !s.ok()) {
                    batch_error = std::move(s);
                    return false;
                }

                for (const EmbedBatchItem& item : slice.items) {
                    if (Status s = ValidateSeqId(static_cast<int32_t>(item.seq_id), impl_->rank_seq_max); !s.ok()) {
                        batch_error = std::move(s);
                        return false;
                    }
                }

                DecodeAwareAuxGate::AuxSliceScope gate_scope;
                if (aux_gate_enabled) {
                    gate_scope = impl_->aux_gate->AcquireAuxSlice(impl_->aux_domain, cancelled);
                    if (!gate_scope.acquired()) {
                        return false;
                    }
                    gate_wait_ns += gate_scope.wait_ns();
                    if (gate_scope.gated()) ++gated_slices;
                }

                std::vector<int32_t> last_tok_idx;
                last_tok_idx.reserve(slice.items.size());
                int32_t rc = 0;
                {
                    ScopedGgmlCudaStreamPriority cuda_prio_guard(impl_->options.aux_stream_priority);
                    if (llama_memory_t rmem = llama_get_memory(rctx); rmem != nullptr) {
                        llama_memory_clear(rmem, true);
                    }
                    BatchClear(impl_->rank_batch);
                    for (const EmbedBatchItem& item : slice.items) {
                        const auto& seq = pairs[item.original_index];
                        for (std::size_t t = 0; t < seq.size(); ++t) {
                            BatchAdd(impl_->rank_batch, seq[t], static_cast<llama_pos>(t),
                                     static_cast<llama_seq_id>(item.seq_id), /*logits=*/true);
                        }
                        last_tok_idx.push_back(impl_->rank_batch.n_tokens - 1);
                    }
                    rc = encoder_only ? impl_->RunEncode(rctx, impl_->rank_batch, &batch_error)
                                      : impl_->RunDecode(rctx, impl_->rank_batch, &batch_error);
                    impl_->SyncContextForAuxGate(rctx, nullptr, &gate_scope);
                }
                gate_scope.Release();

                if (rc != 0) {
                    if (!cancelled() && batch_error.ok()) {
                        batch_error = Status::Error(ErrorCode::kDecodeFailed,
                                                    "llama reranking pass failed (rc=" + std::to_string(rc) + ")");
                    }
                    return false;
                }

                for (std::size_t k = 0; k < slice.items.size(); ++k) {
                    const EmbedBatchItem& item = slice.items[k];
                    const float* raw = llama_get_embeddings_seq(rctx, static_cast<llama_seq_id>(item.seq_id));
                    if (raw == nullptr) {
                        raw = llama_get_embeddings_ith(rctx, last_tok_idx[k]);
                    }
                    if (raw == nullptr) {
                        batch_error = Status::Error(ErrorCode::kDecodeFailed, "llama.cpp returned null rerank score");
                        return false;
                    }
                    const double score = static_cast<double>(raw[0]);
                    if (!std::isfinite(score)) {
                        batch_error =
                            Status::Error(ErrorCode::kDecodeFailed, "llama.cpp returned non-finite rerank score");
                        return false;
                    }
                    batch_out.push_back(score);
                    total_prompt_tokens += static_cast<std::int64_t>(item.token_count);
                }
                ++slices_executed;
            }
            return true;
        },
        out.scores, &plan_batches_executed);

    if (exec_status == EmbedBatchExecStatus::kCancelled) {
        out = {};
        return Status::Error(ErrorCode::kDecodeFailed, "reranking cancelled");
    }
    if (exec_status != EmbedBatchExecStatus::kOk) {
        out = {};
        return !batch_error.ok() ? batch_error
                                 : Status::Error(ErrorCode::kDecodeFailed, "rerank batch execution failed");
    }

    out.prompt_tokens = static_cast<std::int32_t>(
        std::min<std::int64_t>(total_prompt_tokens, static_cast<std::int64_t>(INT32_MAX)));
    out.eval_ms = MsSince(start);
    out.batches_executed = slices_executed;
    out.gated_slices = gated_slices;
    out.gate_wait_ms = static_cast<double>(gate_wait_ns) / 1e6;
    return Status::Ok();
}

void LlamaCppBackend::Impl::StartBatchWorker() {
    if (batch_worker_running.load(std::memory_order_acquire)) return;
    worker_stop.store(false, std::memory_order_relaxed);
    batch_worker_running.store(true, std::memory_order_release);
    batch_worker = std::thread([this] { BatchWorkerLoop(); });
}

namespace {

std::size_t EstimateQueuedPromptBytes(const GenerateRequest& req) noexcept {
    auto sat_add = [](std::size_t a, std::size_t b) noexcept -> std::size_t {
        return (b > std::numeric_limits<std::size_t>::max() - a) ? std::numeric_limits<std::size_t>::max() : (a + b);
    };
    std::size_t total = req.prompt.size() * sizeof(Token);
    total = sat_add(total, req.restore_state.size());
    total = sat_add(total, req.media_prompt_text.size());
    for (const auto& blob : req.media_blobs) {
        total = sat_add(total, blob.size());
    }
    for (const auto& part : req.media_prompt_parts) {
        total = sat_add(total, part.text.size());
    }
    return total;
}

}  // namespace

GenerateResult LlamaCppBackend::Generate(const GenerateRequest& request, const TokenCallback& on_token,
                                         const CancelPredicate& should_cancel) {
    GenerateResult result;
    auto fail = [&](ErrorCode code, std::string msg) {
        result.status = Status::Error(code, std::move(msg));
        result.stop_reason = StopReason::kError;
        return result;
    };
    auto reject_overload = [&](std::string msg) {
        impl_->stat_queue_rejected.fetch_add(1, std::memory_order_relaxed);
        result.status = Status::Error(ErrorCode::kOverloaded, std::move(msg));
        result.stop_reason = StopReason::kError;
        result.queue_overloaded = true;
        return result;
    };

    if (!IsLoaded()) return fail(ErrorCode::kNotLoaded, "no model loaded");
    if (impl_->ctx == nullptr) return fail(ErrorCode::kNotLoaded, "model loaded vocab-only; no context");
    if (request.max_new_tokens < 0) return fail(ErrorCode::kInvalidArgument, "max_new_tokens < 0");
    if (request.target_ttft_ms.has_value() &&
        (!std::isfinite(*request.target_ttft_ms) || *request.target_ttft_ms <= 0.0)) {
        return fail(ErrorCode::kInvalidArgument, "target_ttft_ms must be finite and > 0");
    }
    if (request.target_itl_ms.has_value() &&
        (!std::isfinite(*request.target_itl_ms) || *request.target_itl_ms <= 0.0)) {
        return fail(ErrorCode::kInvalidArgument, "target_itl_ms must be finite and > 0");
    }
    if (Status s = ValidateMultimodalRequest(request, HasMmproj(), HasMtmdBuildSupport()); !s.ok()) {
        return fail(s.code, s.message);
    }

    const int32_t n_vocab = llama_vocab_n_tokens(impl_->vocab);
    if (Status s = ValidatePromptTokens(request.prompt, n_vocab); !s.ok()) return fail(s.code, s.message);
    if (Status s = ValidateSamplingRequestGuards(request.sampling, n_vocab); !s.ok()) {
        return fail(s.code, s.message);
    }
    if (!std::is_sorted(request.render_special_tokens.begin(), request.render_special_tokens.end())) {
        return fail(ErrorCode::kInvalidArgument, "render_special_tokens must be sorted ascending");
    }
    if (Status s = ValidateTokenIds(request.render_special_tokens, n_vocab, "render_special_tokens"); !s.ok()) {
        return fail(s.code, s.message);
    }

    if (const DeviceHealthError dh = CheckBoundBackendDeviceHealth(this); !dh.ok()) {
        return fail(ErrorCode::kDecodeFailed, dh.FormatMessage());
    }

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    struct ForegroundHintGuard {
        Impl* impl = nullptr;
        explicit ForegroundHintGuard(Impl* p) noexcept : impl(p) {
            if (impl != nullptr) {
                impl->kv_hint_receiver.OnForegroundRequestStart();
                (void)impl->kv_hint_receiver.Tick();
                impl->DrainPendingL2HintRevokes();
            }
        }
        ~ForegroundHintGuard() noexcept {
            if (impl != nullptr) impl->kv_hint_receiver.OnForegroundRequestEndNoexcept();
        }
        ForegroundHintGuard(const ForegroundHintGuard&) = delete;
        ForegroundHintGuard& operator=(const ForegroundHintGuard&) = delete;
    } fg_hint_guard(impl_.get());
#endif

    const std::size_t queued_bytes = EstimateQueuedPromptBytes(request);
    auto wait_for_queued_completion = [&](Impl::PendingRequest& task, bool allow_single_slot_grant,
                                          GenerateResult& completed_out) -> bool {
        auto ready = [&] { return task.done || (allow_single_slot_grant && task.granted_single_slot); };
        std::unique_lock<std::mutex> dlock(task.done_mu);
        if (!should_cancel) {
            task.done_cv.wait(dlock, ready);
        } else {
            while (!ready()) {
                if (task.done_cv.wait_for(dlock, std::chrono::milliseconds(5), ready)) {
                    break;
                }
                dlock.unlock();
                bool cancel_now = false;
                try {
                    cancel_now = should_cancel();
                } catch (...) {
                    cancel_now = true;
                }
                if (cancel_now) {
                    bool self_pruned = false;
                    {
                        std::lock_guard<std::mutex> qlock(impl_->queue_mu);
                        for (std::size_t i = 0; i < impl_->pending_queue.size(); ++i) {
                            if (impl_->pending_queue[i] == &task) {
                                (void)impl_->PopPendingAtLocked(i);
                                impl_->stat_queue_cancelled.fetch_add(1, std::memory_order_relaxed);
                                self_pruned = true;
                                break;
                            }
                        }
                    }
                    if (self_pruned) {
                        completed_out = GenerateResult{};
                        completed_out.status = Status::Ok();
                        completed_out.stop_reason = StopReason::kCancelled;
                        if (impl_->batch_worker_running.load(std::memory_order_acquire)) {
                            impl_->worker_cv.notify_one();
                        }
                        return true;
                    }
                    dlock.lock();
                    task.done_cv.wait(dlock, ready);
                    break;
                }
                dlock.lock();
            }
        }
        if (task.done) {
            completed_out = std::move(task.result);
            return true;
        }
        return false;
    };

    // When n_slots > 1, dispatch through the single-owner continuous-batching
    // worker loop so concurrent callers share the llama_context in lockstep.
    if (impl_->batch_worker_running.load(std::memory_order_acquire)) {
        const bool has_restore = !request.restore_state.empty() && request.restore_tokens > 0 &&
                                 request.restore_tokens < request.prompt.size();
        const bool has_capture = request.capture_at_tokens > 0 && request.capture_at_tokens <= request.prompt.size();
        const bool exclusive =
            has_restore || has_capture || !request.media_blobs.empty() || !request.reset_context;

        Impl::PendingRequest task;
        task.req = &request;
        task.on_token = &on_token;
        task.should_cancel = &should_cancel;
        task.exclusive = exclusive;
        task.queued_bytes = queued_bytes;
        task.enqueue_time_us = impl_->NowUs();
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire)) {
                return fail(ErrorCode::kNotLoaded, "backend is unloading");
            }
            const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
            const std::size_t max_bytes = impl_->effective_max_pending_prompt_bytes.load(std::memory_order_relaxed);
            if (impl_->pending_queue.size() >= max_reqs) {
                return reject_overload("pending request queue full (max_pending_requests=" +
                                       std::to_string(max_reqs) + ")");
            }
            if (queued_bytes > max_bytes || impl_->queued_prompt_bytes_locked > max_bytes - queued_bytes) {
                return reject_overload("pending request queue byte budget exceeded (max_pending_prompt_bytes=" +
                                       std::to_string(max_bytes) + ")");
            }
            impl_->pending_queue.push_back(&task);
            impl_->queued_prompt_bytes_locked += queued_bytes;
            impl_->pending_prompt_bytes.store(impl_->queued_prompt_bytes_locked, std::memory_order_release);
            impl_->pending_count.fetch_add(1, std::memory_order_release);
            if (exclusive) {
                impl_->pending_exclusive_count.fetch_add(1, std::memory_order_release);
            }
        }
        impl_->worker_cv.notify_one();

        GenerateResult completed;
        (void)wait_for_queued_completion(task, /*allow_single_slot_grant=*/false, completed);
        return completed;
    }

    // Single-slot execution (n_slots == 1): run uncontended requests directly on
    // the caller thread, while serializing concurrent callers through the same
    // bounded pending queue.
    {
        Impl::PendingRequest task;
        task.req = &request;
        task.on_token = &on_token;
        task.should_cancel = &should_cancel;
        task.exclusive = false;
        task.queued_bytes = queued_bytes;
        task.enqueue_time_us = impl_->NowUs();

        bool run_immediately = false;
        {
            std::lock_guard<std::mutex> lock(impl_->queue_mu);
            if (impl_->worker_stop.load(std::memory_order_acquire)) {
                return fail(ErrorCode::kNotLoaded, "backend is unloading");
            }
            if (!impl_->single_slot_active && impl_->pending_queue.empty()) {
                impl_->single_slot_active = true;
                run_immediately = true;
            } else {
                const std::size_t max_reqs = impl_->effective_max_pending_requests.load(std::memory_order_relaxed);
                const std::size_t max_bytes = impl_->effective_max_pending_prompt_bytes.load(std::memory_order_relaxed);
                if (impl_->pending_queue.size() >= max_reqs) {
                    return reject_overload("pending request queue full (max_pending_requests=" +
                                           std::to_string(max_reqs) + ")");
                }
                if (queued_bytes > max_bytes || impl_->queued_prompt_bytes_locked > max_bytes - queued_bytes) {
                    return reject_overload("pending request queue byte budget exceeded (max_pending_prompt_bytes=" +
                                           std::to_string(max_bytes) + ")");
                }
                impl_->pending_queue.push_back(&task);
                impl_->queued_prompt_bytes_locked += queued_bytes;
                impl_->pending_prompt_bytes.store(impl_->queued_prompt_bytes_locked, std::memory_order_release);
                impl_->pending_count.fetch_add(1, std::memory_order_release);
            }
        }

        if (!run_immediately) {
            GenerateResult completed;
            if (wait_for_queued_completion(task, /*allow_single_slot_grant=*/true, completed)) {
                return completed;
            }
        }
    }

    struct SingleSlotReleaseGuard {
        Impl* impl;
        ~SingleSlotReleaseGuard() noexcept { impl->HandOffOrReleaseSingleSlot(); }
    } slot_guard{impl_.get()};

    return impl_->GenerateSingleLocked(request, on_token, should_cancel);
}

GenerateResult LlamaCppBackend::Impl::GenerateSingleLocked(const GenerateRequest& request,
                                                           const TokenCallback& on_token,
                                                           const CancelPredicate& should_cancel) {
    GenerateResult result;
    auto fail = [&](ErrorCode code, std::string msg) {
        result.status = Status::Error(code, std::move(msg));
        result.stop_reason = StopReason::kError;
        return result;
    };

    const bool stage_prof = request.enable_stage_profiling;
    result.stage_timings.enabled = stage_prof;
    auto add_stage_ms = [](std::optional<double>& slot, double ms) noexcept {
        if (!std::isfinite(ms) || ms < 0.0) return;
        slot = slot.has_value() ? (*slot + ms) : ms;
    };

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    const auto n_ctx = static_cast<int64_t>(EffectiveCtxSeq(ctx));
    const auto n_prompt = static_cast<int64_t>(request.prompt.size());

    // Build and validate non-cached sampler chains (grammars, preserved tokens,
    // logprobs, etc.) upfront so an invalid grammar fails fast without wasting
    // slot selection or prefill compute. Eligible GPU-sampled requests defer
    // acquisition until `slot_idx` is known so they can reuse the persistent
    // per-slot backend sampler without triggering `sched_reserve()`.
    SamplerPtr sampler;
    SamplerPtr grammar_sampler;
    llama_sampler* active_sampler = nullptr;
    bool sampler_built_upfront = false;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
    const bool defer_slot_sampler =
        (cplm_head == nullptr) &&
        IsRequestEligibleForCachedGpuSampler(request.sampling, effective_spec_verification_mode);
#else
    const bool defer_slot_sampler = false;
#endif
    if (!defer_slot_sampler) {
        if (Status s = BuildSampler(request.sampling, vocab, n_vocab, static_cast<int32_t>(n_ctx), sampler,
                                    grammar_sampler, /*already_validated=*/true);
            !s.ok()) {
            return fail(s.code, s.message);
        }
        if (Status s = SeedSamplerFromPrompt(sampler.get(), request.sampling,
                                             std::span<const llama_token>(request.prompt.data(), request.prompt.size()),
                                             static_cast<int32_t>(n_ctx));
            !s.ok()) {
            return fail(s.code, s.message);
        }
        active_sampler = sampler.get();
        sampler_built_upfront = true;
    }

    abort_requested.store(false, std::memory_order_relaxed);
    active_cancel = &should_cancel;
    batch_abort_fn = nullptr;
    struct ClearCancel {
        Impl* impl;
        ~ClearCancel() {
            impl->active_cancel = nullptr;
            impl->batch_abort_fn = nullptr;
        }
    } clear_cancel{this};

    auto cancelled = [&] {
        return abort_requested.load(std::memory_order_relaxed) || (should_cancel && should_cancel());
    };

    // ---- Slot selection, recurrent checkpoint restore, L2 Radix cache, and prefix cache reuse ----
    std::size_t slot_idx = 0;
    llama_seq_id slot_id = 0;
    int64_t prefill_start_offset = 0;
    bool restored_from_l2 = false;
    bool l2_mtp_synced = false;
    last_single_touched_slot = 0;
    last_single_wiped_all_slots = false;
    const bool has_media = !request.media_blobs.empty();
    const bool has_restore = !has_media && !request.restore_state.empty() && request.restore_tokens > 0 &&
                             request.restore_tokens < request.prompt.size();
    const bool has_capture = !has_media && request.capture_at_tokens > 0 &&
                             request.capture_at_tokens <= request.prompt.size();

    if (cplm_head != nullptr && has_restore) {
        return fail(ErrorCode::kInvalidArgument,
                    "state restore is not yet supported with an active CPLM sidecar");
    }
    if (has_media) {
        llama_memory_seq_rm(mem, 0, -1, -1);
        shared_kv_lineage.ClearSlot(0);
        ClearSlotCheckpoints(0);
        if (!slots.empty()) {
            slots[0].tokens.clear();
            slots[0].session_key = request.session_key;
            slots[0].last_used = ++slot_clock;
            if (!slot_mtp_synced.empty()) slot_mtp_synced[0] = false;
        }
        if (!cplm_sessions.empty()) cplm_sessions[0].Reset();
    } else if (has_restore) {
        llama_memory_clear(mem, true);
        ResetAllSlots();
        const auto restore_start = Clock::now();
        Status rst = owner.load(std::memory_order_acquire)->RestoreSequenceState(request.restore_state,
                                                                                 request.max_capture_bytes);
        if (rst.ok()) {
            const int64_t restored_pos = llama_memory_seq_pos_max(mem, 0) + 1;
            if (restored_pos == static_cast<int64_t>(request.restore_tokens)) {
                result.state_restored = true;
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - restore_start).count();
                if (ns > 0) {
                    result.restore_ns = static_cast<std::uint64_t>(ns);
                    result.restored_bytes = request.restore_state.size();
                }
                prefill_start_offset = static_cast<int64_t>(request.restore_tokens);
                if (!slots.empty()) {
                    slots[0].tokens.assign(request.prompt.begin(),
                                           request.prompt.begin() + prefill_start_offset);
                    slots[0].session_key = request.session_key;
                    slots[0].last_used = ++slot_clock;
                }
                if (request.on_state_restored) {
                    request.on_state_restored();
                }
            } else {
                llama_memory_clear(mem, true);
                ResetAllSlots();
                result.restore_status = Status::Error(
                    ErrorCode::kDecodeFailed, "restored sequence position (" + std::to_string(restored_pos) +
                                                  ") does not match expected token_position (" +
                                                  std::to_string(request.restore_tokens) + ")");
            }
        } else {
            llama_memory_clear(mem, true);
            ResetAllSlots();
            result.restore_status = std::move(rst);
        }
    } else if (options.prefix_cache && request.reset_context && !has_capture && !slots.empty()) {
        const Clock::time_point lookup_start = stage_prof ? Clock::now() : Clock::time_point{};
        const SlotSelection sel =
            request.no_cache_retain
                ? SelectPrefixSlot(slots, {}, {})
                : SelectPrefixSlot(slots, request.prompt, request.session_key, request.cache_scope);
        slot_idx = sel.slot_index;
        last_single_touched_slot = slot_idx;
        slot_id = static_cast<llama_seq_id>(slots[slot_idx].id);
        std::size_t lcp = (request.no_cache_retain || slots[slot_idx].cache_scope != request.cache_scope)
                              ? 0u
                              : sel.matched_prefix;

        const int64_t kv_len_raw = llama_memory_seq_pos_max(mem, slot_id) + 1;
        const std::size_t kv_len = kv_len_raw > 0 ? static_cast<std::size_t>(kv_len_raw) : 0;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        const std::size_t prev_slot_len = slots[slot_idx].tokens.size();
#endif
        lcp = std::min(lcp, kv_len);
        if (cplm_head != nullptr &&
            (slot_idx >= cplm_sessions.size() || cplm_sessions[slot_idx].size() < lcp)) {
            lcp = 0;
        }
        if (stage_prof) {
            add_stage_ms(result.stage_timings.cache_lookup_ms, MsSince(lookup_start));
        }

        // Snapshot an evicted/diverged VRAM slot into the L2 Radix host-RAM
        // cache BEFORE overwriting or looking up L2 (prevents dangling pointers).
        if (radix_cache.enabled() && slots[slot_idx].tokens.size() >= kMinL2SnapshotTokens &&
            lcp < slots[slot_idx].tokens.size()) {
            SnapshotSlotToL2(slot_idx, slot_id);
        }

        // Check L2 Radix cache if VRAM did not already cover the prefix by at least
        // `kMinL2RestoreGainTokens` (avoids unnecessary LRU touches / stats churn).
        std::size_t l2_lcp = 0;
        bool l2_wiped = false;
        if (!request.no_cache_retain && cplm_head == nullptr && radix_cache.enabled() && request.prompt.size() > 1 &&
            request.prompt.size() - 1 > lcp && (request.prompt.size() - 1 - lcp) >= kMinL2RestoreGainTokens) {
            const auto l2_start = Clock::now();
            if (TryRestoreSlotFromL2(slot_idx, slot_id, request.prompt, request.session_key, lcp, l2_lcp,
                                     l2_mtp_synced, l2_wiped, request.cache_scope)) {
                const double l2_ms = MsSince(l2_start);
                lcp = l2_lcp;
                restored_from_l2 = true;
                shared_kv_lineage.ClearSlot(slot_idx);
                result.host_l2_restored_tokens =
                    static_cast<std::int32_t>(std::min<std::size_t>(l2_lcp, static_cast<std::size_t>(INT32_MAX)));
                result.host_l2_restore_ms = l2_ms;
                if (stage_prof) {
                    add_stage_ms(result.stage_timings.l2_restore_ms, l2_ms);
                }
                slots[slot_idx].tokens.assign(request.prompt.begin(),
                                              request.prompt.begin() + static_cast<std::ptrdiff_t>(lcp));
            } else if (l2_wiped) {
                lcp = 0;
                shared_kv_lineage.ClearSlot(slot_idx);
                slots[slot_idx].tokens.clear();
                if (slot_idx < slot_mtp_synced.size()) slot_mtp_synced[slot_idx] = false;
            }
        }

        if (!restored_from_l2) {
            if (lcp == 0) {
                llama_memory_seq_rm(mem, slot_id, -1, -1);
                ResetSwaSlot(slot_idx);
                ClearSlotCheckpoints(slot_idx, /*spill_to_host=*/true);
                if (slot_idx < slot_mtp_synced.size()) slot_mtp_synced[slot_idx] = true;
                if (slot_idx < cplm_sessions.size()) cplm_sessions[slot_idx].Reset();
            } else {
                bool restored_pending_h = false;
                if (lcp < kv_len) {
                    const bool swa_ok = CheckSwaRollback(slot_idx, mem, slot_id, static_cast<std::uint64_t>(lcp));
                    if (swa_ok && llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(lcp), -1)) {
                        PruneSlotCheckpointsAfter(slot_idx, lcp);
                    } else {
                        bool restored_from_ckpt = false;
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                        std::size_t ckpt_pos = 0;
                        if (!swa_compact_active &&
                            RestorePartialCheckpoint(slot_idx, slot_id, request.prompt, lcp, ckpt_pos,
                                                     restored_pending_h, request.cache_scope)) {
                            lcp = ckpt_pos;
                            restored_from_ckpt = true;
                        }
#endif
                        if (restored_from_ckpt && cplm_head != nullptr &&
                            (slot_idx >= cplm_sessions.size() || cplm_sessions[slot_idx].size() < lcp)) {
                            restored_from_ckpt = false;
                        }
                        if (!restored_from_ckpt) {
                            llama_memory_seq_rm(mem, slot_id, -1, -1);
                            ResetSwaSlot(slot_idx);
                            ClearSlotCheckpoints(slot_idx, /*spill_to_host=*/true);
                            lcp = 0;
                            if (slot_idx < cplm_sessions.size()) cplm_sessions[slot_idx].Reset();
                        }
                    }
                }
                if (lcp > 0 && slot_idx < cplm_sessions.size()) {
                    cplm_sessions[slot_idx].Truncate(lcp);
                }
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (ctx_dft != nullptr) {
                    if (lcp == 0) {
                        if (!mtp_mem_shared) {
                            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, -1, -1);
                        }
                        std::fill(mtp_pending_h[slot_idx].begin(), mtp_pending_h[slot_idx].end(), 0.0F);
                        if (slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[slot_idx] = -1;
                        mtp_deferred[slot_idx].Clear();
                        if (slot_idx < slot_mtp_synced.size()) slot_mtp_synced[slot_idx] = true;
                    } else {
                        if (!mtp_mem_shared) {
                            auto& d = mtp_deferred[slot_idx];
                            if (d.pending) {
                                const int64_t dft_len0 =
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot_id) + 1;
                                if (static_cast<int64_t>(lcp) > dft_len0 && !d.pos.empty() &&
                                    d.pos.front() == static_cast<llama_pos>(dft_len0) &&
                                    static_cast<int64_t>(d.pos.back()) + 1 >= static_cast<int64_t>(lcp)) {
                                    (void)MtpFlushDeferred(slot_id,
                                                           static_cast<int32_t>(static_cast<int64_t>(lcp) - dft_len0));
                                } else {
                                    d.Clear();
                                }
                            }
                            const int64_t dft_len = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot_id) + 1;
                            if (dft_len < static_cast<int64_t>(lcp)) {
                                llama_memory_seq_rm(mem, slot_id, -1, -1);
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, -1, -1);
                                ClearSlotCheckpoints(slot_idx);
                                std::fill(mtp_pending_h[slot_idx].begin(), mtp_pending_h[slot_idx].end(), 0.0F);
                                if (slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[slot_idx] = -1;
                                lcp = 0;
                            } else if (dft_len > static_cast<int64_t>(lcp)) {
                                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id,
                                                         static_cast<llama_pos>(lcp), -1)) {
                                    llama_memory_seq_rm(mem, slot_id, -1, -1);
                                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, -1, -1);
                                    ClearSlotCheckpoints(slot_idx);
                                    std::fill(mtp_pending_h[slot_idx].begin(), mtp_pending_h[slot_idx].end(), 0.0F);
                                    if (slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[slot_idx] = -1;
                                    lcp = 0;
                                }
                            }
                        }
                        if (lcp > 0 && lcp != prev_slot_len && !restored_pending_h) {
                            std::fill(mtp_pending_h[slot_idx].begin(), mtp_pending_h[slot_idx].end(), 0.0F);
                            if (slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[slot_idx] = -1;
                        }
                        if (slot_idx < slot_mtp_synced.size()) slot_mtp_synced[slot_idx] = true;
                    }
                }
#else
                (void)restored_pending_h;
#endif
            }
        }

        if (!restored_from_l2 && kv_tel && kv_len > lcp) {
            kv_tel->NoteEvicted(static_cast<std::int64_t>(slot_id), kv_len - lcp,
                                lcp == 0 ? "slot_reset" : "prefix_trim", KvNowMs());
        }

        prefill_start_offset = static_cast<int64_t>(lcp);
        const std::int32_t reused_i32 =
            static_cast<std::int32_t>(std::min<std::size_t>(lcp, static_cast<std::size_t>(INT32_MAX)));
        result.cached_tokens = reused_i32;
        if (!restored_from_l2) {
            result.device_prefix_reused_tokens = reused_i32;
        }
        slots[slot_idx].tokens.resize(lcp);
        slots[slot_idx].session_key = request.session_key;
        slots[slot_idx].cache_scope = request.cache_scope;
        slots[slot_idx].last_used = ++slot_clock;
    } else if (request.reset_context) {
        if (kv_tel) {
            for (const auto& s : slots) {
                const auto sid = static_cast<llama_seq_id>(s.id);
                const int64_t kv_max = llama_memory_seq_pos_max(mem, sid);
                const std::uint64_t evicted = std::max<std::uint64_t>(
                    s.tokens.size(), kv_max >= 0 ? static_cast<std::uint64_t>(kv_max) + 1u : 0u);
                if (evicted > 0) {
                    kv_tel->NoteEvicted(static_cast<std::int64_t>(sid), evicted, "context_reset", KvNowMs());
                }
            }
        }
        llama_memory_clear(mem, true);
        ResetAllSlots();
        if (!slots.empty()) {
            slots[0].session_key = request.session_key;
            slots[0].cache_scope = request.cache_scope;
            slots[0].last_used = ++slot_clock;
            if (!slot_mtp_synced.empty()) slot_mtp_synced[0] = true;
        }
    }

    // kv.sequence.usage: this request owns slot_idx until the function returns.
    struct SlotOwnerGuard {
        Impl* impl;
        std::size_t idx;
        bool armed;
        ~SlotOwnerGuard() noexcept {
            if (armed) impl->ReleaseSlotOwner(idx);
        }
    } owner_guard{this, slot_idx, !slots.empty()};
    if (owner_guard.armed) {
        StampSlotActive(slot_idx, request.owner_tag);
        ObserveAfterOwnerChange();
    }
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    if (slot_idx < tree_prior.size()) {
        tree_prior[slot_idx] = {};
        tree_prior[slot_idx].enabled = !request.no_cache_retain && request.spec_override == SpeculativeType::kAuto;
    }
#endif

    if (Status s = ValidateSeqId(slot_id, std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(slots.size())));
        !s.ok()) {
        return fail(s.code, s.message);
    }
    const int64_t n_past = llama_memory_seq_pos_max(mem, slot_id) + 1;
    const int64_t remaining_prompt = n_prompt - prefill_start_offset;
    if (!has_media) {
        if (Status s = ValidateContextPosition(n_past, remaining_prompt, n_ctx); !s.ok()) {
            return fail(s.code, s.message);
        }
    }

    (void)DrainPendingSuffixReset();
    const SpeculativeType req_spec = request.spec_override.value_or(active_spec);
    const int32_t req_draft_max = request.spec_draft_max_override.has_value()
                                      ? std::max<int32_t>(0, *request.spec_draft_max_override)
                                      : active_draft_max;
    if (!request.no_cache_retain) {
        if (req_spec == SpeculativeType::kSuffix && suffix_matcher == nullptr) {
            suffix_matcher = std::make_unique<SuffixMatcher>();
            RecordSuffixCostSnapshot(suffix_matcher.get());
        } else if (req_spec == SpeculativeType::kNgramMod && req_draft_max > 0) {
            const std::size_t min_draft =
                std::min<std::size_t>(NgramModTable::kDefaultMinDraft, static_cast<std::size_t>(req_draft_max));
            if (ngram_mod == nullptr) {
                ngram_mod = std::make_unique<NgramModTable>(NgramModTable::kDefaultMatchLen,
                                                            NgramModTable::kDefaultTableSize, min_draft,
                                                            static_cast<std::size_t>(req_draft_max));
            } else if (ngram_mod->n_min() != min_draft || ngram_mod->n_max() != static_cast<std::size_t>(req_draft_max)) {
                ngram_mod->Configure(min_draft, static_cast<std::size_t>(req_draft_max));
            }
        }
    }

#if defined(SONDER_LLAMACPP_HAS_MTP)
    bool use_mtp = (req_spec == SpeculativeType::kDraftMtp) && (ctx_dft != nullptr) && !result.state_restored &&
                   !has_media && (!restored_from_l2 || l2_mtp_synced);
#else
    bool use_mtp = false;
    (void)l2_mtp_synced;
#endif
    bool use_hybrid_suffix = use_mtp && !request.no_cache_retain && (suffix_matcher != nullptr);
    bool use_suffix = !use_mtp && !request.no_cache_retain && (req_spec == SpeculativeType::kSuffix) &&
                      (suffix_matcher != nullptr) && req_draft_max > 0 && !has_media;
    bool use_ngram_mod = !use_mtp && !use_suffix && !request.no_cache_retain &&
                         (req_spec == SpeculativeType::kNgramMod) && (ngram_mod != nullptr) &&
                         req_draft_max > 0 && !has_media;
    bool use_ngram_short =
        !use_mtp && !use_suffix && (req_spec == SpeculativeType::kNgram) && req_draft_max > 0 && !has_media;
    bool use_ngram = use_ngram_mod || use_ngram_short;
    if (architecture == sonder::inference::ModelArchitecture::recurrent || cplm_head != nullptr) {
        use_mtp = false;
        use_hybrid_suffix = false;
        use_suffix = false;
        use_ngram_mod = false;
        use_ngram_short = false;
        use_ngram = false;
    }
    uint32_t rs_cap = 0;
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
    if (architecture == sonder::inference::ModelArchitecture::hybrid) {
        rs_cap = llama_n_rs_seq(ctx);
    }
#endif
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
    const bool can_hybrid_spec_ckpt =
        (architecture == sonder::inference::ModelArchitecture::hybrid) && (PartialCheckpointFlags() != 0);
#else
    const bool can_hybrid_spec_ckpt = false;
#endif
    int32_t effective_draft_max = req_draft_max;
#if defined(SONDER_LLAMACPP_HAS_MTP)
    if (use_mtp && mtp_chain_heads && mtp_n_layers > 0) {
        effective_draft_max = std::min(effective_draft_max, mtp_n_layers);
    }
#endif
    if (architecture == sonder::inference::ModelArchitecture::hybrid) {
        if (use_mtp) {
            if (rs_cap == 0) {
                use_mtp = false;
                use_hybrid_suffix = false;
                effective_draft_max = 0;
            } else {
                effective_draft_max = std::min<int32_t>(effective_draft_max, static_cast<int32_t>(rs_cap));
            }
        } else if (use_suffix || use_ngram) {
            if (rs_cap == 0 && !can_hybrid_spec_ckpt) {
                use_suffix = false;
                use_ngram = false;
                use_ngram_mod = false;
                use_ngram_short = false;
                effective_draft_max = 0;
            }
        }
    }

    // Record configured vs effective speculation strategy and disable/fallback reason.
    result.configured_spec_method = !request.spec_configured_method.empty()
                                        ? request.spec_configured_method
                                        : std::string(ToString(requested_spec));
    result.configured_draft_limit = request.spec_configured_draft_limit.has_value()
                                        ? *request.spec_configured_draft_limit
                                        : (options.spec_draft_max > 0 ? options.spec_draft_max : active_draft_max);
    if (use_mtp) {
        result.effective_spec_method = use_hybrid_suffix ? "draft-mtp+suffix" : "draft-mtp";
        result.effective_draft_limit = effective_draft_max;
        result.draft_identity = use_hybrid_suffix ? "mtp:native+suffix" : "mtp:native";
        result.spec_fallback_reason = load_spec_fallback_reason;
    } else if (use_suffix) {
        result.effective_spec_method = "suffix";
        result.effective_draft_limit = effective_draft_max;
        result.draft_identity = "suffix";
        result.spec_fallback_reason = load_spec_fallback_reason;
    } else if (use_ngram_mod) {
        result.effective_spec_method = "ngram-mod";
        result.effective_draft_limit = effective_draft_max;
        result.draft_identity = "ngram-mod";
        result.spec_fallback_reason = load_spec_fallback_reason;
    } else if (use_ngram_short) {
        result.effective_spec_method = "ngram";
        result.effective_draft_limit = effective_draft_max;
        result.draft_identity = "ngram";
        result.spec_fallback_reason = load_spec_fallback_reason;
    } else {
        result.effective_spec_method = "none";
        result.effective_draft_limit = 0;
        if (!request.spec_fallback_reason_override.empty()) {
            result.spec_fallback_reason = request.spec_fallback_reason_override;
        } else if (req_spec != SpeculativeType::kNone) {
            if (has_media) {
                result.spec_fallback_reason = "media_exclusive";
            } else if (architecture == sonder::inference::ModelArchitecture::recurrent) {
                result.spec_fallback_reason = "recurrent_unsupported";
            } else if (architecture == sonder::inference::ModelArchitecture::hybrid) {
                result.spec_fallback_reason = "hybrid_unsupported";
            } else if (result.state_restored) {
                result.spec_fallback_reason = "state_restored";
            } else {
                result.spec_fallback_reason =
                    load_spec_fallback_reason.empty() ? "not_supported" : load_spec_fallback_reason;
            }
        } else {
            result.spec_fallback_reason = load_spec_fallback_reason;
        }
    }

    // Bind (or reuse persistent cached) GPU backend sampling when supported.
    // Disabled when a grammar, per-token logprobs, or stochastic rejection
    // verification is active so raw logits remain readable on CPU.
    [[maybe_unused]] bool target_gpu_sampled = false;
    [[maybe_unused]] bool clear_local_gpu_sampler = false;
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
    if (!sampler_built_upfront) {
        if (Status s = AcquireSlotSampler(slot_idx, slot_id, request.sampling, n_vocab, static_cast<int32_t>(n_ctx),
                                          sampler, grammar_sampler, active_sampler, target_gpu_sampled);
            !s.ok()) {
            return fail(s.code, s.message);
        }
        if (Status s = SeedSamplerFromPrompt(active_sampler, request.sampling,
                                             std::span<const llama_token>(request.prompt.data(), request.prompt.size()),
                                             static_cast<int32_t>(n_ctx));
            !s.ok()) {
            return fail(s.code, s.message);
        }
        clear_local_gpu_sampler = (target_gpu_sampled && sampler != nullptr);
    } else {
        DetachSlotBackendSampler(slot_idx, slot_id);
        if (cplm_head == nullptr && !grammar_sampler && !request.sampling.compute_logprobs &&
            request.sampling.telemetry_top_k <= 0 &&
            effective_spec_verification_mode != SpeculativeVerificationMode::StochasticRejection) {
            target_gpu_sampled = TrySetSampler(ctx, slot_id, sampler.get());
            clear_local_gpu_sampler = target_gpu_sampled;
        }
    }
    struct ClearTargetSampler {
        llama_context* c = nullptr;
        llama_seq_id sid = 0;
        bool active = false;
        ~ClearTargetSampler() {
            if (active && c != nullptr) {
                (void)TrySetSampler(c, sid, nullptr);
            }
        }
    } clear_target_sampler{ctx, slot_id, clear_local_gpu_sampler};
#endif
    result.backend_sampling_active = target_gpu_sampled;
    std::uint64_t telemetry_token_ordinal = 0;
    std::uint32_t telemetry_candidates_emitted = 0;

    auto sample_target = [&](int32_t idx, TokenLogprobInfo* out_lp = nullptr,
                             std::optional<Token> cplm_append_tok = std::nullopt) -> Token {
        const Clock::time_point t_samp = stage_prof ? Clock::now() : Clock::time_point{};
        const bool want_cands = ShouldCollectTelemetryCandidates(request.sampling, telemetry_token_ordinal,
                                                                 telemetry_candidates_emitted);
        const Token tok = SampleTokenAt(idx, request.sampling, active_sampler, grammar_sampler.get(),
                                        target_gpu_sampled, n_vocab, out_lp, want_cands,
                                        slot_idx, cplm_append_tok);
        if (stage_prof) {
            add_stage_ms(result.stage_timings.sampling_ms, MsSince(t_samp));
        }
        return tok;
    };

    bool slot_valid = true;
    auto invalidate_slot = [&]() {
        slot_valid = false;
        llama_memory_seq_rm(mem, slot_id, -1, -1);
        ResetSwaSlot(slot_idx);
        shared_kv_lineage.ClearSlot(slot_idx);
        if (slot_idx < slots.size()) {
            slots[slot_idx].tokens.clear();
            slots[slot_idx].session_key.clear();
            slots[slot_idx].cache_scope.clear();
            if (!slots[slot_idx].active) slots[slot_idx].owner_tag.clear();
            slots[slot_idx].last_used = 0;
        }
        if (slot_idx < cplm_sessions.size()) {
            cplm_sessions[slot_idx].Reset();
        }
        if (slot_idx < slot_mtp_synced.size()) {
            slot_mtp_synced[slot_idx] = false;
        }
        if (slot_idx < slot_mtp_pending_h_pos.size()) {
            slot_mtp_pending_h_pos[slot_idx] = -1;
        }
        ClearSlotCheckpoints(slot_idx);
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr) {
            if (!mtp_mem_shared) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, -1, -1);
            }
            if (slot_idx < mtp_pending_h.size()) {
                std::fill(mtp_pending_h[slot_idx].begin(), mtp_pending_h[slot_idx].end(), 0.0F);
            }
            if (slot_idx < mtp_deferred.size()) {
                mtp_deferred[slot_idx].Clear();
            }
        }
#endif
    };
    struct NoCacheRetainGuard {
        bool active;
        decltype(invalidate_slot)& wipe;
        ~NoCacheRetainGuard() noexcept {
            if (active) wipe();
        }
    } no_cache_retain_guard{request.no_cache_retain, invalidate_slot};

    // ---- Prefill ----
    const bool is_aux_workload = (options.workload_role == WorkloadRole::kAuxiliary);
    const bool gate_active = (aux_gate != nullptr && options.aux_gate.enabled);
    const StreamPriority exec_stream_prio = EffectiveMainStreamPriority(
        options.workload_role, options.main_stream_priority, options.aux_stream_priority);
    DecodeAwareAuxGate::DecodeSessionScope aux_session_guard;
    if (!is_aux_workload && gate_active) {
        aux_session_guard = aux_gate->EnterDecodeSession(aux_domain);
    }

    const auto n_batch = static_cast<int64_t>(std::max<int32_t>(1, batch_cap));
    const auto n_ubatch = static_cast<int64_t>(std::max<uint32_t>(1, llama_n_ubatch(ctx)));
    const int64_t prefill_chunk = use_mtp ? std::min(n_batch, n_ubatch) : n_batch;
    const bool want_capture = !has_media && request.capture_at_tokens > static_cast<std::size_t>(prefill_start_offset) &&
                              request.capture_at_tokens <= request.prompt.size();
    const int64_t capture_offset = want_capture ? static_cast<int64_t>(request.capture_at_tokens) : -1;
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
    const bool want_hybrid_prefix_ckpt =
        options.prefix_cache && !request.no_cache_retain && !has_capture && !has_media && !result.state_restored &&
        checkpoint_mode != CheckpointMode::kOff &&
        n_prompt >= static_cast<int64_t>(checkpoint_config.min_prompt_tokens) && PartialCheckpointFlags() != 0;
#else
    const bool want_hybrid_prefix_ckpt = false;
#endif
    const std::vector<std::size_t> planned_ckpts =
        want_hybrid_prefix_ckpt
            ? PlanCheckpointPositions(static_cast<std::size_t>(prefill_start_offset),
                                      static_cast<std::size_t>(n_prompt), checkpoint_mode, checkpoint_config)
            : std::vector<std::size_t>{};
    std::size_t next_ckpt_idx = 0;
    if (!planned_ckpts.empty()) {
        checkpoint_stats.OnPlanned(planned_ckpts.size());
        SyncCheckpointStats();
    }

    int64_t cur_pos = n_past;
    const auto prefill_start = Clock::now();
    if (has_media) {
#if defined(SONDER_LLAMACPP_HAS_MTMD)
        int32_t mm_prompt_tokens = 0;
        DecodeAwareAuxGate::DecodeStepScope mm_step_guard;
        DecodeAwareAuxGate::AuxSliceScope mm_slice_guard;
        if (gate_active) {
            if (is_aux_workload) {
                mm_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, cancelled);
                if (!mm_slice_guard.acquired()) {
                    result.stop_reason = StopReason::kCancelled;
                    result.prefill_ms = MsSince(prefill_start);
                    return result;
                }
            } else {
                mm_step_guard = aux_gate->EnterDecodeStep(aux_domain);
            }
        }
        Status mm_status = Status::Ok();
        {
            ScopedGgmlCudaStreamPriority cuda_prio_guard(exec_stream_prio);
            mm_status = EvaluateMultimodalPrompt(request, slot_id, static_cast<int32_t>(n_batch), n_ctx, cur_pos,
                                                 mm_prompt_tokens);
            SyncContextForAuxGate(ctx, &mm_step_guard, &mm_slice_guard);
        }
        mm_step_guard.Release();
        mm_slice_guard.Release();
        if (Status s = std::move(mm_status); !s.ok()) {
            invalidate_slot();
            if (cancelled()) {
                result.stop_reason = StopReason::kCancelled;
                result.prefill_ms = MsSince(prefill_start);
                return result;
            }
            return fail(s.code, s.message);
        }
        result.prompt_tokens = mm_prompt_tokens;
        slot_valid = false;  // Multimodal image KV is not text-token prefix cached.
#else
        return fail(ErrorCode::kInvalidArgument,
                    "media_blobs provided but this build has no libmtmd support");
#endif
    } else {
        // Hold one DecodeStepScope across consecutive main-decode prefill chunks
        // whenever no auxiliary slice is waiting, avoiding inter-chunk GPU stalls
        // (`llama_synchronize`) between 512-token prompt chunks while still
        // yielding immediately at chunk boundaries when aux work arrives.
        DecodeAwareAuxGate::DecodeStepScope pipelined_prefill_guard;
        for (int64_t off = prefill_start_offset; off < n_prompt;) {
            if (cancelled()) {
                SyncContextForAuxGate(ctx, &pipelined_prefill_guard, nullptr,
#if defined(SONDER_LLAMACPP_HAS_MTP)
                                      use_mtp ? ctx_dft : nullptr
#else
                                      nullptr
#endif
                );
                pipelined_prefill_guard.Release();
                result.stop_reason = StopReason::kCancelled;
                result.prefill_ms = MsSince(prefill_start);
                return result;
            }
            int64_t effective_prefill_chunk = prefill_chunk;
            if (is_aux_workload && gate_active && aux_gate->IsDecodeActive(aux_domain)) {
                effective_prefill_chunk = std::min<int64_t>(
                    effective_prefill_chunk,
                    std::max<int64_t>(1, static_cast<int64_t>(options.aux_gate.active_slice_max_tokens)));
            }
            int64_t step_end = std::min(n_prompt, off + effective_prefill_chunk);
            if (capture_offset > off && step_end > capture_offset) {
                step_end = capture_offset;
            }
            if (!planned_ckpts.empty()) {
                step_end = static_cast<int64_t>(ClampPrefillStepToCheckpoint(
                    planned_ckpts, next_ckpt_idx, static_cast<std::size_t>(off), static_cast<std::size_t>(step_end)));
            }
            const auto n = static_cast<int32_t>(step_end - off);
            if (Status s = ValidateBatchBounds(n, batch_cap, static_cast<int32_t>(n_ubatch),
                                               /*require_ubatch_fit=*/false);
                !s.ok()) {
                SyncContextForAuxGate(ctx, &pipelined_prefill_guard, nullptr);
                pipelined_prefill_guard.Release();
                return fail(s.code, s.message);
            }
            BatchClear(batch);
            for (int32_t j = 0; j < n; ++j) {
                const bool is_last_prompt_tok = (off + j + 1 == n_prompt);
                const bool want_logits = (cplm_head != nullptr) || is_last_prompt_tok;
                BatchAdd(batch, request.prompt[static_cast<std::size_t>(off + j)],
                         static_cast<llama_pos>(cur_pos + j), slot_id, want_logits);
            }
            DecodeAwareAuxGate::AuxSliceScope prefill_slice_guard;
            if (gate_active) {
                if (is_aux_workload) {
                    prefill_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, cancelled);
                    if (!prefill_slice_guard.acquired()) {
                        result.stop_reason = StopReason::kCancelled;
                        result.prefill_ms = MsSince(prefill_start);
                        return result;
                    }
                } else if (!pipelined_prefill_guard.active()) {
                    pipelined_prefill_guard = aux_gate->EnterDecodeStep(aux_domain_handle);
                }
            }
            Status decode_err;
            int32_t rc = 0;
            bool mtp_prefill_ok = true;
            const bool is_final_chunk = (step_end == n_prompt);
            const bool ckpt_due_at_step =
                next_ckpt_idx < planned_ckpts.size() &&
                static_cast<std::size_t>(step_end) == planned_ckpts[next_ckpt_idx];
            const bool need_chunk_boundary_sync =
                is_aux_workload || is_final_chunk || (capture_offset == step_end) || ckpt_due_at_step ||
                (gate_active && aux_gate->HasWaitingAuxSlices(aux_domain_handle));
            {
                ScopedGgmlCudaStreamPriority cuda_prio_guard(exec_stream_prio);
                rc = DecodeMainContext(batch, GraphEvalKind::kPrefill, &decode_err);
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (rc == 0 && use_mtp && !MtpProcessPrefill(batch, slot_id)) {
                    mtp_prefill_ok = false;
                }
                if (need_chunk_boundary_sync || rc != 0 || !mtp_prefill_ok) {
                    SyncContextForAuxGate(ctx, &pipelined_prefill_guard, &prefill_slice_guard,
                                          use_mtp ? ctx_dft : nullptr);
                }
#else
                if (need_chunk_boundary_sync || rc != 0 || !mtp_prefill_ok) {
                    SyncContextForAuxGate(ctx, &pipelined_prefill_guard, &prefill_slice_guard);
                }
#endif
            }
            if (need_chunk_boundary_sync || rc != 0 || !mtp_prefill_ok) {
                pipelined_prefill_guard.Release();
            }
            prefill_slice_guard.Release();
            if (rc == 2) {
                if (!llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(cur_pos), -1)) {
                    invalidate_slot();
                }
                result.stop_reason = StopReason::kCancelled;
                result.prefill_ms = MsSince(prefill_start);
                return result;
            }
            if (rc != 0) {
                if (!RecoverOrInvalidateAfterDecodeFailure(
                        owner.load(std::memory_order_acquire), rc,
                        [&] { return llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(cur_pos), -1); },
                        [&] { ClearHostPrefixCaches(); })) {
                    invalidate_slot();
                }
                if (!decode_err.ok()) return fail(decode_err.code, decode_err.message);
                return fail(ErrorCode::kDecodeFailed,
                            "llama_decode failed during prefill (rc=" + std::to_string(rc) + ")");
            }
            if (!mtp_prefill_ok) {
                if (HasBoundDeviceFault()) ClearHostPrefixCaches();
                invalidate_slot();
                if (cancelled()) {
                    result.stop_reason = StopReason::kCancelled;
                    result.prefill_ms = MsSince(prefill_start);
                    return result;
                }
                return fail(ErrorCode::kDecodeFailed, "MTP draft context prefill sync failed");
            }
            if (slot_idx < slots.size()) {
                auto& stoks = slots[slot_idx].tokens;
                stoks.insert(stoks.end(), request.prompt.begin() + off, request.prompt.begin() + step_end);
            }
            if (cplm_head != nullptr && slot_valid) {
                std::string cplm_err;
                if (!SyncCplmPrefillChunk(
                        slot_idx, 0, n,
                        std::span<const Token>(request.prompt.data() + off, static_cast<std::size_t>(n)),
                        &cplm_err)) {
                    invalidate_slot();
                    return fail(ErrorCode::kDecodeFailed, "CPLM prefill sync failed: " + cplm_err);
                }
            }
            result.prompt_tokens += n;
            cur_pos += n;
            AdvanceSwaSlot(slot_idx, mem, slot_id, static_cast<std::uint64_t>(cur_pos));
            off = step_end;
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
            if (ShouldCaptureAtOffset(planned_ckpts, next_ckpt_idx, static_cast<std::size_t>(off)) && slot_valid) {
                CapturePartialCheckpoint(slot_idx, slot_id, static_cast<std::size_t>(cur_pos));
            }
#endif
            if (capture_offset == off) {
                std::vector<std::uint8_t> captured;
                result.capture_status =
                    owner.load(std::memory_order_acquire)->CaptureSequenceState(captured, request.max_capture_bytes);
                if (result.capture_status.ok()) {
                    result.state_captured = true;
                    if (request.on_state_captured) {
                        request.on_state_captured(std::move(captured));
                    }
                }
            }
            if (request.on_safe_point && off < n_prompt) {
                SafePointInfo sp;
                sp.slot_index = slot_idx;
                sp.prompt_tokens = request.prompt.size();
                sp.prefill_completed_tokens = static_cast<std::size_t>(off);
                sp.generated_tokens = 0;
                sp.kv_pos = cur_pos;
                sp.active_peers = 0;
                sp.in_prefill = true;
                const SafePointDecision dec = request.on_safe_point(sp);
                if (dec.action != SuspendAction::kContinue) {
#if defined(SONDER_LLAMACPP_HAS_MTP)
                    SyncContextForAuxGate(ctx, &pipelined_prefill_guard, nullptr, use_mtp ? ctx_dft : nullptr);
#else
                    SyncContextForAuxGate(ctx, &pipelined_prefill_guard, nullptr);
#endif
                    pipelined_prefill_guard.Release();
                    result.suspended = true;
                    result.suspend_action = dec.action;
                    if (slot_idx < slots.size()) {
                        result.suspended_tokens = slots[slot_idx].tokens;
                    }
                    result.suspended_token_position = result.suspended_tokens.size();
                    if (dec.action == SuspendAction::kYieldSpill) {
                        CaptureSpill(ctx, slot_id, dec.max_spill_bytes, result);
                    }
                    invalidate_slot();
                    result.physical_slot_reclaimed = (llama_memory_seq_pos_max(mem, slot_id) < 0);
                    result.stop_reason = StopReason::kSuspended;
                    result.prefill_ms = MsSince(prefill_start);
                    Emit(TelemetryKind::kGenerationDone, result.generated_tokens, 0.0,
                         std::string(ToString(StopReason::kSuspended)));
                    return result;
                }
            }
        }
    }
    result.prefill_ms = MsSince(prefill_start);
    if (!has_media && !request.no_cache_retain && result.prompt_tokens > 0 && result.prefill_ms > 0.0) {
        radix_cache.ObservePrefill(static_cast<std::size_t>(result.prompt_tokens), result.prefill_ms);
    }
    Emit(TelemetryKind::kPrefillDone, result.prompt_tokens, result.prefill_ms);

    // ---- Streaming decode (with optional in-process speculation) ----
    Utf8StreamBuffer utf8;
    int64_t pos = cur_pos;
    std::size_t ngram_indexed = 0;
    const auto decode_start = Clock::now();
    auto finish = [&](StopReason reason) {
        result.stop_reason = reason;
        result.decode_ms = MsSince(decode_start);
        if (stage_prof) {
            result.stage_timings.prefill_ms = result.prefill_ms;
        }
        if (!request.no_cache_retain && use_ngram_mod && ngram_mod != nullptr && reason != StopReason::kError) {
            ngram_indexed = ngram_mod->IndexRange(ngram_history, ngram_indexed, ngram_history.size());
        }
        if (!request.no_cache_retain && (use_suffix || use_hybrid_suffix) &&
            reason != StopReason::kError) {
            if (!DrainPendingSuffixReset() && suffix_matcher != nullptr) {
                suffix_matcher->EndRequest();
            }
        }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
        if (!request.no_cache_retain && slot_valid && want_hybrid_prefix_ckpt && reason != StopReason::kError &&
            reason != StopReason::kCancelled && slot_idx < slots.size() && !slots[slot_idx].tokens.empty()) {
            bool mtp_ok = true;
#if defined(SONDER_LLAMACPP_HAS_MTP)
            if (use_mtp && !mtp_mem_shared && slot_idx < mtp_deferred.size() && mtp_deferred[slot_idx].pending) {
                mtp_ok = MtpFlushDeferred(slot_id);
                if (!mtp_ok) {
                    invalidate_slot();
                }
            }
#endif
            if (mtp_ok && slot_valid) {
                CapturePartialCheckpoint(slot_idx, slot_id, slots[slot_idx].tokens.size());
            }
        }
#endif
        if (request.no_cache_retain) {
            invalidate_slot();
        }
        if (reason != StopReason::kError) FlushUtf8Tail(utf8, &on_token, result.generated_tokens);
        Emit(TelemetryKind::kGenerationDone, result.generated_tokens, result.decode_ms,
             std::string(ToString(reason)));
        return result;
    };

    if (request.max_new_tokens == 0) return finish(StopReason::kMaxTokens);
    if (cancelled()) return finish(StopReason::kCancelled);

    std::string piece_buf;
    auto emit_token = [&](Token tok, TokenLogprobInfo&& lp, bool& keep_going) -> Status {
        const bool special = !request.render_special_tokens.empty() &&
                             std::binary_search(request.render_special_tokens.begin(),
                                                request.render_special_tokens.end(), tok);
        if (Status s = TokenToPieceFast(tok, n_vocab, piece_buf, special); !s.ok()) return s;
        TokenEvent ev;
        ev.token = tok;
        PushTokenPiece(utf8, piece_buf, ev);
        ev.index = result.generated_tokens;
        if (lp.valid) {
            ev.has_logprob = true;
            ev.logprob = lp.logprob;
            ev.top_logprobs = std::move(lp.top_logprobs);
        }
        if (lp.sampled_prob.valid) {
            ev.has_sampled_probability = true;
            ev.sampled_probability = lp.sampled_prob.probability;
            ev.sampled_probability_post_sampling = lp.sampled_prob.post_sampling;
            ev.sampled_candidates = std::move(lp.sampled_prob.candidates);
            if (!ev.text.empty()) {
                ++telemetry_token_ordinal;
                if (!ev.sampled_candidates.empty()) ++telemetry_candidates_emitted;
            }
        }
        if (lp.has_cplm_copy_gate) {
            ev.has_cplm_copy_gate = true;
            ev.cplm_copy_gate = lp.cplm_copy_gate;
        }
        if (lp.has_cplm_telemetry) {
            ev.has_cplm_telemetry = true;
            ev.cplm_lex_format = lp.cplm_lex_format;
            ev.cplm_lex_resident_bytes = lp.cplm_lex_resident_bytes;
            ev.cplm_novel_lex_alpha = lp.cplm_novel_lex_alpha;
            ev.cplm_support_tilt = lp.cplm_support_tilt;
            ev.cplm_dirichlet_lam_bi = lp.cplm_dirichlet_lam_bi;
            ev.cplm_touched_vocab = lp.cplm_touched_vocab;
            RecordCommittedCplmTouchedVocab(lp.cplm_touched_vocab);
        }
        ++result.generated_tokens;
        keep_going = on_token ? on_token(ev) : true;
        return Status::Ok();
    };

    // Sample first generated token from the prefill's final logits.
    const auto first_tok_start = Clock::now();
    TokenLogprobInfo first_lp;
    const bool collect_token_probs =
        (cplm_head != nullptr) || request.sampling.compute_logprobs || request.sampling.telemetry_top_k > 0;
    Token cur_tok = sample_target(-1, collect_token_probs ? &first_lp : nullptr, std::nullopt);
    if (cur_tok == LLAMA_TOKEN_NULL) {
        const std::string msg = last_cplm_error.empty()
                                    ? "sampler produced no valid token (grammar deadlock)"
                                    : ("CPLM sampling failed: " + last_cplm_error);
        result.status = Status::Error(ErrorCode::kDecodeFailed, msg);
        return finish(StopReason::kError);
    }
    if (llama_vocab_is_eog(vocab, cur_tok)) return finish(StopReason::kEndOfGeneration);
    {
        bool keep_going = true;
        if (Status s = emit_token(cur_tok, std::move(first_lp), keep_going); !s.ok()) {
            result.status = s;
            return finish(StopReason::kError);
        }
        if (!keep_going) return finish(StopReason::kCancelled);
        Emit(TelemetryKind::kTokenDecoded, 1, MsSince(first_tok_start));
        if (result.generated_tokens >= request.max_new_tokens) return finish(StopReason::kMaxTokens);
        if (pos >= n_ctx) return finish(StopReason::kContextFull);
    }

    auto poll_single_safe_point = [&](Token pending_tok) -> bool {
        if (!request.on_safe_point) return false;
        SafePointInfo sp;
        sp.slot_index = slot_idx;
        sp.prompt_tokens = request.prompt.size();
        sp.prefill_completed_tokens = request.prompt.size();
        sp.generated_tokens = result.generated_tokens;
        sp.kv_pos = pos;
        sp.active_peers = 0;
        sp.in_prefill = false;
        const SafePointDecision dec = request.on_safe_point(sp);
        if (dec.action == SuspendAction::kContinue) return false;

        result.suspended = true;
        result.suspend_action = dec.action;
        if (slot_idx < slots.size()) {
            result.suspended_tokens = slots[slot_idx].tokens;
        }
        // S3: record evaluated KV rows separately from logical tokens including un-evaluated `pending_tok`.
        result.suspended_token_position = result.suspended_tokens.size();
        if (pending_tok != LLAMA_TOKEN_NULL) {
            result.suspended_tokens.push_back(pending_tok);
        }
        if (dec.action == SuspendAction::kYieldSpill) {
            CaptureSpill(ctx, slot_id, dec.max_spill_bytes, result);
        }
        invalidate_slot();
        result.physical_slot_reclaimed = (llama_memory_seq_pos_max(mem, slot_id) < 0);
        return true;
    };

    if (poll_single_safe_point(cur_tok)) return finish(StopReason::kSuspended);

    // Initialize suffix / n-gram index over prompt tokens.
    AdaptiveDraftController adaptive_ctrl(effective_draft_max);
    (void)DrainPendingSuffixReset();
    if ((use_suffix || use_hybrid_suffix) && suffix_matcher != nullptr) {
        suffix_matcher->BeginRequest(request.prompt);
    }
    if (use_ngram_mod && ngram_mod != nullptr) {
        ngram_history.assign(request.prompt.begin(), request.prompt.end());
        ngram_mod->BeginRequest(ngram_history);
        ngram_indexed =
            ngram_history.size() > ngram_mod->n_match() ? ngram_history.size() - ngram_mod->n_match() : 0;
    } else if (use_ngram_short) {
        ngram_matcher.Reset();
        ngram_history.assign(request.prompt.begin(), request.prompt.end());
        ngram_matcher.IndexRange(ngram_history, 0, ngram_history.size());
        ngram_indexed = ngram_history.size();
    }

    auto& draft_tokens = draft_scratch;
    auto& accepted_tokens = accepted_scratch;
    auto& accepted_lps = accepted_logprobs_scratch;
    const std::uint64_t verify_seed =
        request.sampling.seed == 0xFFFFFFFFU ? std::random_device{}() : static_cast<std::uint64_t>(request.sampling.seed);
    std::mt19937_64 verify_rng(verify_seed ^ 0x517CC1B727220A95ULL);
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
    tree_spec::Controller tree_policy{};
#endif

    while (true) {
        if (cancelled()) return finish(StopReason::kCancelled);
        if (poll_single_safe_point(cur_tok)) return finish(StopReason::kSuspended);

        const auto step_start = Clock::now();
        const int64_t rem_gen =
            static_cast<int64_t>(request.max_new_tokens) - static_cast<int64_t>(result.generated_tokens);
        const int64_t max_k = std::min<int64_t>({rem_gen - 1, n_ctx - pos - 1, n_batch - 1, n_ubatch - 1});
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        if (!tree_prior.empty() && slot_valid && !has_media && !restored_from_l2 &&
            !target_gpu_sampled && !grammar_sampler && !stage_prof && max_k > 0 &&
            request.spec_override == SpeculativeType::kAuto && req_draft_max > 0) {
            TreeJob job{request, result, verify_rng, tree_policy, active_sampler, slot_idx, slot_id,
                        pos, cur_tok, nullptr, cancelled, invalidate_slot, emit_token};
            if (TryTreeBatch({&job, 1}, n_vocab, n_ctx)) {
                if (job.stop) return finish(*job.stop);
                continue;
            }
        }
#endif

        DecodeAwareAuxGate::DecodeStepScope step_gpu_guard;
        DecodeAwareAuxGate::AuxSliceScope step_aux_guard;
        if (gate_active) {
            if (is_aux_workload) {
                step_aux_guard = aux_gate->AcquireAuxSlice(aux_domain, cancelled);
                if (!step_aux_guard.acquired()) {
                    return finish(StopReason::kCancelled);
                }
            } else {
                step_gpu_guard = aux_gate->EnterDecodeStep(aux_domain_handle);
            }
        }
        std::optional<ScopedGgmlCudaStreamPriority> step_prio_guard(std::in_place, exec_stream_prio);

        draft_tokens.clear();
        bool step_used_suffix = false;
        const bool spec_enabled_step = use_mtp || use_suffix || use_ngram_mod || use_ngram_short;
        const Clock::time_point draft_start =
            (stage_prof && spec_enabled_step && max_k > 0) ? Clock::now() : Clock::time_point{};
        if (max_k > 0) {
#if defined(SONDER_LLAMACPP_HAS_MTP)
            if (use_mtp) {
                // Hybrid draft-mtp + suffix escalation: burst 6..16 tokens on
                // high-confidence verbatim matches >= 6 tokens.
                if (use_hybrid_suffix && suffix_matcher != nullptr &&
                    (architecture != sonder::inference::ModelArchitecture::hybrid || can_hybrid_spec_ckpt ||
                     rs_cap >= SuffixMatcher::kHybridMtpMinBurstDraft)) {
                    if (suffix_matcher->paused()) {
                        suffix_matcher->NoteSkippedStep();
                    } else {
                        const std::size_t hybrid_cap =
                            (architecture == sonder::inference::ModelArchitecture::hybrid && !can_hybrid_spec_ckpt)
                                ? std::min<std::size_t>(static_cast<std::size_t>(max_k), static_cast<std::size_t>(rs_cap))
                                : static_cast<std::size_t>(max_k);
                        SuffixMatchResult burst = suffix_matcher->TryHybridMtpBurstForCurrent(cur_tok, hybrid_cap);
                        if (!burst.draft.empty()) {
                            draft_tokens = std::move(burst.draft);
                            for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                                if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                                    draft_tokens.resize(j + 1);
                                    break;
                                }
                            }
                            step_used_suffix = !draft_tokens.empty();
                        }
                    }
                }
                if (!step_used_suffix) {
                    const auto k_lim = static_cast<int32_t>(std::min<int64_t>(max_k, effective_draft_max));
                    if (!MtpDraft(slot_id, cur_tok, pos, k_lim, draft_tokens, request.spec_p_min)) {
                        if (cancelled()) {
                            SyncContextForAuxGate(ctx, &step_gpu_guard, &step_aux_guard, ctx_dft);
                            step_prio_guard.reset();
                            step_gpu_guard.Release();
                            step_aux_guard.Release();
                            return finish(StopReason::kCancelled);
                        }
                        if (HasBoundDeviceFault()) {
                            step_prio_guard.reset();
                            step_gpu_guard.Release();
                            step_aux_guard.Release();
                            ClearHostPrefixCaches();
                            invalidate_slot();
                            result.status = Status::Error(ErrorCode::kDecodeFailed, "MTP draft decode device fault");
                            return finish(StopReason::kError);
                        }
                        use_mtp = false;
                        use_hybrid_suffix = false;
                        result.spec_transitioned_during_request = true;
                        result.effective_spec_method = "none";
                        result.effective_draft_limit = 0;
                        result.spec_fallback_reason = "draft_sync_failed";
                        slot_valid = false;
                        if (slot_idx < slots.size()) {
                            slots[slot_idx].tokens.clear();
                            slots[slot_idx].session_key.clear();
                            if (!slots[slot_idx].active) slots[slot_idx].owner_tag.clear();
                        }
                        if (slot_idx < slot_mtp_synced.size()) slot_mtp_synced[slot_idx] = false;
                        ClearSlotCheckpoints(slot_idx);
                        draft_tokens.clear();
                    }
                }
            } else
#endif
            if (use_suffix && suffix_matcher != nullptr) {
                if (suffix_matcher->paused()) {
                    suffix_matcher->NoteSkippedStep();
                } else {
                    const auto k_lim = static_cast<std::size_t>(std::min<int64_t>(max_k, effective_draft_max));
                    SuffixMatchResult m = suffix_matcher->DraftForCurrent(cur_tok, k_lim);
                    if (!m.draft.empty()) {
                        draft_tokens = std::move(m.draft);
                        for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                            if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                                draft_tokens.resize(j + 1);
                                break;
                            }
                        }
                        step_used_suffix = !draft_tokens.empty();
                    }
                }
            } else if (use_ngram_mod && ngram_mod != nullptr) {
                const auto k_lim = static_cast<std::size_t>(std::min<int64_t>(max_k, effective_draft_max));
                ngram_mod->Draft(ngram_history, cur_tok, k_lim, draft_tokens);
                for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                    if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                        draft_tokens.resize(j + 1);
                        break;
                    }
                }
            } else if (use_ngram_short) {
                const int32_t ctrl_len = adaptive_ctrl.NextDraftLength();
                if (ctrl_len > 0) {
                    ngram_history.push_back(cur_tok);
                    const auto k_lim = static_cast<std::size_t>(std::min<int64_t>(max_k, ctrl_len));
                    ngram_matcher.Draft(ngram_history, k_lim, draft_tokens);
                    ngram_history.pop_back();
                    for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                        if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                            draft_tokens.resize(j + 1);
                            break;
                        }
                    }
                } else {
                    adaptive_ctrl.NoteSkippedStep();
                }
            }
        }
        if (stage_prof && spec_enabled_step && max_k > 0) {
            add_stage_ms(result.stage_timings.draft_ms, MsSince(draft_start));
        }

        [[maybe_unused]] bool have_spec_ckpt = false;
        if (cplm_head != nullptr) {
            draft_tokens.clear();
            step_used_suffix = false;
        }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
        if (!draft_tokens.empty() && architecture == sonder::inference::ModelArchitecture::hybrid &&
            draft_tokens.size() > static_cast<std::size_t>(rs_cap)) {
            const llama_state_seq_flags flags = PartialCheckpointFlags();
            const std::size_t sz = flags != 0 ? llama_state_seq_get_size_ext(ctx, slot_id, flags) : 0;
            if (sz > 0 && sz <= kMaxPartialCheckpointBytes) {
                if (spec_ckpt_buf.size() < sz) {
                    spec_ckpt_buf.resize(sz);
                }
                const std::size_t written =
                    TryStateSeqGetDataExt(ctx, spec_ckpt_buf.data(), sz, slot_id, flags);
                if (written > 0 && written <= sz) {
                    spec_ckpt_size = written;
                    have_spec_ckpt = true;
                }
            }
            if (!have_spec_ckpt) {
                draft_tokens.clear();
                step_used_suffix = false;
            }
        }
#endif

        BatchClear(batch);
        BatchAdd(batch, cur_tok, static_cast<llama_pos>(pos), slot_id, /*logits=*/true);
        for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
            BatchAdd(batch, draft_tokens[j], static_cast<llama_pos>(pos + 1 + static_cast<int64_t>(j)), slot_id,
                     /*logits=*/true);
        }

        const Clock::time_point verify_start =
            (stage_prof && !draft_tokens.empty()) ? Clock::now() : Clock::time_point{};
        Status decode_err;
        const int32_t rc = DecodeMainContext(batch, GraphEvalKind::kDecode, &decode_err);
        // Fast path: non-speculative single-token decode without MTP samples
        // inside the gate scope so `SampleTokenAt` (`llama_get_sampled_token_ith`
        // / `llama_get_logits_ith`) performs the single `ctx->synchronize()`.
        const bool sample_sync_single = (rc == 0 && draft_tokens.empty() && !use_mtp);
        Token next_tok_presampled = LLAMA_TOKEN_NULL;
        TokenLogprobInfo step_lp_presampled;
        if (sample_sync_single) {
            next_tok_presampled = sample_target(0, collect_token_probs ? &step_lp_presampled : nullptr, cur_tok);
            RecordContextAlreadySyncedForAuxGate(&step_gpu_guard, &step_aux_guard);
        } else {
#if defined(SONDER_LLAMACPP_HAS_MTP)
            SyncContextForAuxGate(ctx, &step_gpu_guard, &step_aux_guard, use_mtp ? ctx_dft : nullptr);
#else
            SyncContextForAuxGate(ctx, &step_gpu_guard, &step_aux_guard);
#endif
        }
        step_prio_guard.reset();
        step_gpu_guard.Release();
        step_aux_guard.Release();
        if (stage_prof && !draft_tokens.empty()) {
            add_stage_ms(result.stage_timings.verify_ms, MsSince(verify_start));
        }
        if (rc != 0) {
            const bool rolled_back = RecoverOrInvalidateAfterDecodeFailure(
                owner.load(std::memory_order_acquire), rc,
                [&] {
                    bool ok = CheckSwaRollback(slot_idx, mem, slot_id, static_cast<std::uint64_t>(pos)) &&
                              llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(pos), -1);
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                    if (!ok && have_spec_ckpt && !swa_compact_active) {
                        const llama_state_seq_flags flags = PartialCheckpointFlags();
                        const std::size_t read =
                            TryStateSeqSetDataExt(ctx, spec_ckpt_buf.data(), spec_ckpt_size, slot_id, flags);
                        ok = (read > 0) && llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(pos), -1);
                    }
#endif
                    return ok;
                },
                [&] { ClearHostPrefixCaches(); });
            if (!rolled_back) {
                invalidate_slot();
            }
            if (rc == 2) return finish(StopReason::kCancelled);
            if (rc == 1) return finish(StopReason::kContextFull);
            result.status = !decode_err.ok()
                                ? std::move(decode_err)
                                : Status::Error(ErrorCode::kDecodeFailed,
                                                "llama_decode failed (rc=" + std::to_string(rc) + ")");
            return finish(StopReason::kError);
        }

        // Fast path: non-speculative single-token step.
        if (draft_tokens.empty()) {
#if defined(SONDER_LLAMACPP_HAS_MTP)
            if (use_mtp && !MtpCommitVerified(batch, slot_id, 0)) {
                if (HasBoundDeviceFault()) ClearHostPrefixCaches();
                invalidate_slot();
                result.status = Status::Error(ErrorCode::kDecodeFailed, "MTP draft context sync failed");
                return finish(StopReason::kError);
            }
#endif
            if (slot_valid && slot_idx < slots.size()) {
                slots[slot_idx].tokens.push_back(cur_tok);
            }
            AdvanceSwaSlot(slot_idx, mem, slot_id, static_cast<std::uint64_t>(pos + 1));
            if ((use_suffix || use_hybrid_suffix) && suffix_matcher != nullptr) {
                suffix_matcher->CommitToken(cur_tok);
            }
            if (use_ngram_mod && ngram_mod != nullptr) {
                ngram_history.push_back(cur_tok);
                ngram_indexed = ngram_mod->IndexRange(ngram_history, ngram_indexed, ngram_history.size());
            } else if (use_ngram_short) {
                ngram_history.push_back(cur_tok);
                ngram_matcher.IndexRange(ngram_history, ngram_indexed, ngram_history.size());
                ngram_indexed = ngram_history.size();
            }
            ++pos;

            TokenLogprobInfo step_lp;
            const Token next_tok = sample_sync_single
                                       ? (step_lp = std::move(step_lp_presampled), next_tok_presampled)
                                       : sample_target(0, collect_token_probs ? &step_lp : nullptr, cur_tok);
            if (next_tok == LLAMA_TOKEN_NULL) {
                const std::string msg = last_cplm_error.empty()
                                            ? "sampler produced no valid token (grammar deadlock)"
                                            : ("CPLM sampling failed: " + last_cplm_error);
                result.status = Status::Error(ErrorCode::kDecodeFailed, msg);
                return finish(StopReason::kError);
            }
            if (llama_vocab_is_eog(vocab, next_tok)) return finish(StopReason::kEndOfGeneration);

            bool keep_going = true;
            if (Status s = emit_token(next_tok, std::move(step_lp), keep_going); !s.ok()) {
                result.status = s;
                return finish(StopReason::kError);
            }
            if (!keep_going) return finish(StopReason::kCancelled);
            Emit(TelemetryKind::kTokenDecoded, 1, MsSince(step_start));
            if (result.generated_tokens >= request.max_new_tokens) {
                if (use_ngram_mod) ngram_history.push_back(next_tok);
                if ((use_suffix || use_hybrid_suffix) && suffix_matcher != nullptr) {
                    suffix_matcher->CommitToken(next_tok);
                }
                return finish(StopReason::kMaxTokens);
            }
            if (pos >= n_ctx) return finish(StopReason::kContextFull);
            cur_tok = next_tok;
            continue;
        }

        // Speculative verification: verify draft tokens [0..k) + bonus token at k.
        // Built-in deterministic/greedy proposers pass empty proposal_dists and
        // stay on the exact TargetMatch reference path; StochasticRejection
        // activates only when opted in AND a stochastic proposer supplies real q.
        const std::size_t k = draft_tokens.size();
        const Token step_base_tok = cur_tok;
        result.draft_tokens += static_cast<std::int32_t>(k);
        std::size_t n_accepted = 0;
        const std::span<const std::vector<double>> no_proposal_dists{};
        const Clock::time_point spec_samp_start = stage_prof ? Clock::now() : Clock::time_point{};
        // No grammar retry here: with the built-in proposers (TargetMatch) a speculative step
        // samples position j from the same logits and sampler state a plain step would use, and a
        // grammar failure (lazy-trigger replay that throws in llama_grammar_accept_impl) is a
        // deterministic function of the token sequence. Restoring a snapshot and re-sampling
        // reproduces the same token and the same failure, so the step fails the request. The real
        // fix is upstream ggml-org/llama.cpp#32934 (transactional trigger activation, unmerged,
        // not in the b11195 pin). The batch worker's per-slot verification behaves the same way.
        const bool sample_deadlock = !VerifySpeculativeBatch(
            draft_tokens, no_proposal_dists, request.sampling, active_sampler, grammar_sampler.get(),
            target_gpu_sampled, n_vocab, verify_rng, accepted_tokens, accepted_lps, n_accepted, result,
            telemetry_token_ordinal, telemetry_candidates_emitted, slot_idx, step_base_tok);
        if (stage_prof) {
            add_stage_ms(result.stage_timings.sampling_ms, MsSince(spec_samp_start));
        }
        if (sample_deadlock) {
            invalidate_slot();
            result.status =
                Status::Error(ErrorCode::kDecodeFailed, "sampler produced no valid token (grammar deadlock)");
            return finish(StopReason::kError);
        }
        result.draft_accepted_tokens += static_cast<std::int32_t>(n_accepted);
        if (step_used_suffix && suffix_matcher != nullptr) {
            suffix_matcher->Observe(k, n_accepted);
            RecordSuffixCostSnapshot(suffix_matcher.get());
        } else if (use_ngram_mod && ngram_mod != nullptr) {
            if (ngram_mod->Observe(k, n_accepted)) {
                ngram_indexed = 0;
            }
            const std::size_t cap_now = std::clamp<std::size_t>(
                ngram_mod->current_draft_cap(), ngram_mod->n_min(), ngram_mod->n_max());
            ngram_mod_last_draft_cap.store(cap_now, std::memory_order_relaxed);
            ngram_mod_cap_present.store(true, std::memory_order_release);
        } else if (use_ngram_short) {
            adaptive_ctrl.Observe(static_cast<std::int32_t>(k), static_cast<std::int32_t>(n_accepted));
        }

        if (slot_valid && slot_idx < slots.size()) {
            slots[slot_idx].tokens.push_back(step_base_tok);
        }
        if ((use_suffix || use_hybrid_suffix) && suffix_matcher != nullptr) {
            suffix_matcher->CommitToken(step_base_tok);
        }
        if (use_ngram) {
            ngram_history.push_back(step_base_tok);
        }
        int64_t new_pos = pos + 1;
        std::size_t committed_drafts = 0;

        auto rollback_rejected = [&](int64_t keep_pos, std::size_t keep_drafts) -> bool {
            const Clock::time_point rb_start = stage_prof ? Clock::now() : Clock::time_point{};
            auto finish_rb = [&](bool ok) {
                if (stage_prof) {
                    add_stage_ms(result.stage_timings.rollback_ms, MsSince(rb_start));
                }
                return ok;
            };
#if defined(SONDER_LLAMACPP_HAS_MTP)
            if (use_mtp && !MtpCommitVerified(batch, slot_id, static_cast<int32_t>(keep_drafts))) {
                if (HasBoundDeviceFault()) ClearHostPrefixCaches();
                invalidate_slot();
                return finish_rb(false);
            }
#endif
            const int64_t batch_end_pos = pos + 1 + static_cast<int64_t>(k);
            AdvanceSwaSlot(slot_idx, mem, slot_id, static_cast<std::uint64_t>(batch_end_pos));
            if (keep_pos < batch_end_pos) {
                const bool swa_ok = CheckSwaRollback(slot_idx, mem, slot_id, static_cast<std::uint64_t>(keep_pos));
                if (!swa_ok || !llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(keep_pos), -1)) {
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                    if (have_spec_ckpt && !swa_compact_active) {
                        const llama_state_seq_flags flags = PartialCheckpointFlags();
                        const std::size_t read = TryStateSeqSetDataExt(ctx, spec_ckpt_buf.data(), spec_ckpt_size,
                                                                       slot_id, flags);
                        if (read == 0 || !llama_memory_seq_rm(mem, slot_id, static_cast<llama_pos>(pos), -1)) {
                            invalidate_slot();
                            return finish_rb(false);
                        }
                        BatchClear(batch);
                        BatchAdd(batch, step_base_tok, static_cast<llama_pos>(pos), slot_id, /*logits=*/false);
                        for (std::size_t j = 0; j < keep_drafts; ++j) {
                            BatchAdd(batch, draft_tokens[j],
                                     static_cast<llama_pos>(pos + 1 + static_cast<int64_t>(j)), slot_id,
                                     /*logits=*/false);
                        }
                        DecodeAwareAuxGate::DecodeStepScope rb_step_guard;
                        DecodeAwareAuxGate::AuxSliceScope rb_slice_guard;
                        if (gate_active) {
                            if (is_aux_workload) {
                                rb_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, cancelled);
                                if (!rb_slice_guard.acquired()) {
                                    invalidate_slot();
                                    return finish_rb(false);
                                }
                            } else {
                                rb_step_guard = aux_gate->EnterDecodeStep(aux_domain);
                            }
                        }
                        int32_t rb_rc = 0;
                        {
                            ScopedGgmlCudaStreamPriority cuda_prio_guard(exec_stream_prio);
                            rb_rc = DecodeMainContext(batch, GraphEvalKind::kDecode);
                            SyncContextForAuxGate(ctx, &rb_step_guard, &rb_slice_guard);
                        }
                        rb_step_guard.Release();
                        rb_slice_guard.Release();
                        if (rb_rc != 0) {
                            if (HasBoundDeviceFault() && (ClassifyDecodeStatus(rb_rc) != DeviceFaultReason::kNone)) {
                                ClearHostPrefixCaches();
                            }
                            invalidate_slot();
                            return finish_rb(false);
                        }
                        return finish_rb(true);
                    }
#else
                    (void)step_base_tok;
                    (void)keep_drafts;
#endif
                    invalidate_slot();
                    return finish_rb(false);
                }
            }
            return finish_rb(true);
        };

        for (std::size_t m = 0; m < accepted_tokens.size(); ++m) {
            const Token tok = accepted_tokens[m];
            const bool is_bonus = (m == n_accepted);
            if (llama_vocab_is_eog(vocab, tok)) {
                (void)rollback_rejected(new_pos, committed_drafts);
                if (m > 0) {
                    Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(m), MsSince(step_start));
                }
                return finish(StopReason::kEndOfGeneration);
            }
            bool keep_going = true;
            if (Status s = emit_token(tok, std::move(accepted_lps[m]), keep_going); !s.ok()) {
                (void)rollback_rejected(new_pos, committed_drafts);
                result.status = s;
                return finish(StopReason::kError);
            }
            if (!is_bonus) {
                if (slot_valid && slot_idx < slots.size()) {
                    slots[slot_idx].tokens.push_back(tok);
                }
                if ((use_suffix || use_hybrid_suffix) && suffix_matcher != nullptr) {
                    suffix_matcher->CommitToken(tok);
                }
                if (use_ngram) {
                    ngram_history.push_back(tok);
                }
                ++new_pos;
                ++committed_drafts;
            }
            if (!keep_going || cancelled()) {
                (void)rollback_rejected(new_pos, committed_drafts);
                return finish(StopReason::kCancelled);
            }
            if (result.generated_tokens >= request.max_new_tokens) {
                if (is_bonus && use_ngram_mod) ngram_history.push_back(tok);
                if (is_bonus && (use_suffix || use_hybrid_suffix) && suffix_matcher != nullptr) {
                    suffix_matcher->CommitToken(tok);
                }
                (void)rollback_rejected(new_pos, committed_drafts);
                Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(m + 1), MsSince(step_start));
                return finish(StopReason::kMaxTokens);
            }
            if (is_bonus) {
                cur_tok = tok;
            }
        }

        if (!rollback_rejected(new_pos, committed_drafts)) {
            if (cancelled()) {
                return finish(StopReason::kCancelled);
            }
            result.status = Status::Error(ErrorCode::kDecodeFailed, "failed to trim rejected speculative KV tail");
            return finish(StopReason::kError);
        }
        if (use_ngram_mod && ngram_mod != nullptr) {
            ngram_indexed = ngram_mod->IndexRange(ngram_history, ngram_indexed, ngram_history.size());
        } else if (use_ngram_short) {
            ngram_matcher.IndexRange(ngram_history, ngram_indexed, ngram_history.size());
            ngram_indexed = ngram_history.size();
        }
        Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(accepted_tokens.size()), MsSince(step_start));
        pos = new_pos;
        if (pos >= n_ctx) return finish(StopReason::kContextFull);
    }
}

void LlamaCppBackend::Impl::BatchWorkerLoop() {
    struct ActiveBatchSlot {
        PendingRequest* task = nullptr;
        std::size_t slot_idx = 0;
        llama_seq_id slot_id = 0;
        BatchSlotPhase phase = BatchSlotPhase::kPrefill;
        std::size_t prefill_offset = 0;
        int64_t pos = 0;
        Token cur_tok = LLAMA_TOKEN_NULL;
        SamplerPtr sampler;
        llama_sampler* active_sampler = nullptr;
        SamplerPtr grammar_sampler;
        Utf8StreamBuffer utf8;
        Clock::time_point prefill_start{};
        Clock::time_point decode_start{};
        std::int64_t enqueue_time_us = 0;
        std::int64_t last_service_time_us = 0;
        bool prefill_done = false;
        bool slot_valid = true;
        bool no_cache_retain = false;
        bool mtp_enabled = false;
        bool hybrid_suffix_enabled = false;
        bool suffix_enabled = false;
        bool ngram_mod_enabled = false;
        bool ngram_short_enabled = false;
        bool spec_initialized = false;
        bool target_gpu_sampled = false;
        std::uint64_t telemetry_token_ordinal = 0;
        std::uint32_t telemetry_candidates_emitted = 0;
        bool want_hybrid_prefix_ckpt = false;
        std::vector<std::size_t> planned_ckpts;
        std::size_t next_ckpt_idx = 0;
        int32_t effective_draft_max = 0;
        AdaptiveDraftController adaptive_ctrl{0};
        std::mt19937_64 verify_rng{};
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        tree_spec::Controller tree_policy{};
#endif
        std::size_t ngram_indexed = 0;
        int32_t batch_logit_idx = -1;
        // Per-request isolated speculation transition state, exact committed
        // token history, local drafters, and proposal/verification buffers.
        SpeculationTransitionState spec_transition;
        std::vector<Token> committed_tokens;
        std::unique_ptr<SuffixMatcher> local_suffix_matcher;
        std::unique_ptr<NgramMatcher> local_ngram_matcher;
        bool local_matcher_synced = false;
        std::vector<Token> draft_tokens;
        std::vector<Token> accepted_tokens;
        std::vector<TokenLogprobInfo> accepted_lps;
        int32_t batch_start_idx = -1;
        std::size_t step_n_accepted = 0;
        bool step_sample_deadlock = false;
        SlotSpecMode concurrent_step_mode = SlotSpecMode::kNone;
        std::uint64_t admit_order = 0;
        GenerateResult result{};

        [[nodiscard]] bool IsCancelled() const {
            return task != nullptr && task->should_cancel != nullptr && *task->should_cancel &&
                   (*task->should_cancel)();
        }
    };

    auto add_stage_ms = [](std::optional<double>& slot, double ms) noexcept {
        if (!std::isfinite(ms) || ms < 0.0) return;
        slot = slot.has_value() ? (*slot + ms) : ms;
    };

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    const auto n_ctx = static_cast<int64_t>(EffectiveCtxSeq(ctx));
    const auto n_batch = static_cast<int32_t>(std::max<int32_t>(1, batch_cap));
    const auto n_ubatch = static_cast<int32_t>(std::max<uint32_t>(1u, llama_n_ubatch(ctx)));
    const int32_t step_token_budget = std::min<int32_t>(n_batch, n_ubatch);
    const int32_t step_output_budget = std::max<int32_t>(1, static_cast<int32_t>(slots.size()));
    const int32_t concurrent_output_budget =
        std::min<int32_t>(step_token_budget, ctx_outputs_max > 0 ? ctx_outputs_max : step_token_budget);
    const int32_t per_seq_output_budget =
        std::min<int32_t>(concurrent_output_budget,
                          ctx_outputs_max_per_seq > 0 ? ctx_outputs_max_per_seq : concurrent_output_budget);

    SpeculationReactivationPolicy reactivation_policy;
    reactivation_policy.cooldown_steps = options.spec_reactivation_cooldown_steps;

    ConcurrentSpecPolicy concurrent_spec_policy;
    concurrent_spec_policy.enabled = options.spec_batch_enabled;
    concurrent_spec_policy.max_concurrent_slots = std::clamp<std::uint32_t>(options.spec_batch_max_slots, 1u, kMaxSlots);
    if (options.spec_batch_enabled) {
        const SpecSlotAdvice conc_advice = AdviseSpecSlots(
            static_cast<std::uint32_t>(slots.size()), concurrent_spec_policy.max_per_slot_draft_tokens,
            static_cast<std::uint32_t>(std::max<int32_t>(0, ctx_outputs_max)),
            concurrent_spec_policy.max_concurrent_slots);
        concurrent_spec_policy.max_concurrent_slots = conc_advice.n_parallel;
        if (conc_advice.n_max > 0) {
            concurrent_spec_policy.max_per_slot_draft_tokens = conc_advice.n_max;
        }
    }
    concurrent_spec_policy.max_aggregate_draft_tokens =
        options.spec_batch_max_aggregate_draft_tokens > 0 ? options.spec_batch_max_aggregate_draft_tokens : 16;
    ConcurrentSpecCostGate concurrent_cost_gate;
    std::size_t conc_rr_cursor = 0;

    uint32_t rs_cap = 0;
#if defined(SONDER_LLAMACPP_HAS_N_RS_SEQ)
    if (architecture == sonder::inference::ModelArchitecture::hybrid) {
        rs_cap = llama_n_rs_seq(ctx);
    }
#endif
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
    const bool can_hybrid_spec_ckpt =
        (architecture == sonder::inference::ModelArchitecture::hybrid) && (PartialCheckpointFlags() != 0);
#else
    const bool can_hybrid_spec_ckpt = false;
#endif

    std::vector<std::unique_ptr<ActiveBatchSlot>> active;
    std::vector<std::uint8_t> slot_no_cache_retain(slots.size(), 0u);
    if (shared_kv_lineage.size() != slots.size()) {
        shared_kv_lineage.Resize(slots.size());
    }
    auto clear_slot_shared_kv = [&](std::size_t idx) noexcept {
        shared_kv_lineage.ClearSlot(idx);
    };
    auto clamp_slot_shared_kv = [&](std::size_t idx, std::size_t keep_len) noexcept {
        shared_kv_lineage.ClampSlot(idx, keep_len);
    };
    auto link_shared_kv_clone = [&](std::size_t src_idx, std::size_t dst_idx, std::size_t shared_len) noexcept {
        shared_kv_lineage.LinkClone(src_idx, dst_idx, shared_len);
    };
    std::size_t rr_cursor = 0;
    const auto coalesce_clock_origin = Clock::now();
    auto coalesce_now_ms = [&]() -> std::uint64_t {
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - coalesce_clock_origin).count();
        return elapsed > 0 ? static_cast<std::uint64_t>(elapsed) : 0u;
    };

    auto find_active_by_slot = [&](std::size_t slot_index) -> ActiveBatchSlot* {
        for (auto& sp : active) {
            if (sp->slot_idx == slot_index) return sp.get();
        }
        return nullptr;
    };

    // Materializes zero-copy VRAM KV clones for followers released by a
    // producer publishing `[0, clone_prefix_len)` (or a partial chunk on
    // timeout). Falls back safely to independent prefill if the clone fails.
    auto apply_coalesce_releases = [&](const std::vector<CoalesceReleaseAction>& actions) {
        if (actions.empty()) return;
        for (const CoalesceReleaseAction& act : actions) {
            if (act.clone_prefix_len == 0) continue;
            ActiveBatchSlot* follower = find_active_by_slot(act.follower_slot);
            ActiveBatchSlot* producer = find_active_by_slot(act.producer_slot);
            if (follower == nullptr || follower->task == nullptr || follower->IsCancelled()) {
                prefix_coalescer.OnCloneFailed(act.follower_slot,
                                               follower != nullptr ? follower->prefill_offset : 0u,
                                               act.tokens_saved);
                continue;
            }
            const bool can_clone =
                architecture == sonder::inference::ModelArchitecture::attention_only &&
                producer != nullptr && producer->slot_valid && producer->task != nullptr &&
                producer->task->req->cache_scope == follower->task->req->cache_scope &&
                act.clone_prefix_len < follower->task->req->prompt.size() &&
                (cplm_head == nullptr ||
                 (producer->slot_idx < cplm_sessions.size() &&
                  follower->slot_idx < cplm_sessions.size() &&
                  cplm_sessions[producer->slot_idx].size() >= act.clone_prefix_len)) &&
                CanCloneSwaSource(producer->slot_idx, mem, producer->slot_id,
                                  static_cast<std::uint64_t>(act.clone_prefix_len));
            bool cloned_ok = false;
            if (can_clone) {
                const int64_t src_kv = llama_memory_seq_pos_max(mem, producer->slot_id) + 1;
                if (src_kv >= static_cast<int64_t>(act.clone_prefix_len)) {
                    llama_memory_seq_rm(mem, follower->slot_id, -1, -1);
                    ResetSwaSlot(follower->slot_idx);
                    ClearSlotCheckpoints(follower->slot_idx);
                    llama_memory_seq_cp(mem, producer->slot_id, follower->slot_id, 0,
                                        static_cast<llama_pos>(act.clone_prefix_len));
                    if (llama_memory_seq_pos_max(mem, follower->slot_id) + 1 ==
                        static_cast<int64_t>(act.clone_prefix_len)) {
                        const bool cloned_cplm_ok =
                            (cplm_head == nullptr) ||
                            (producer->slot_idx < cplm_sessions.size() &&
                             follower->slot_idx < cplm_sessions.size() &&
                             cplm_sessions[follower->slot_idx].CloneFrom(
                                 cplm_sessions[producer->slot_idx], act.clone_prefix_len));
                        if (!cloned_cplm_ok) {
                            llama_memory_seq_rm(mem, follower->slot_id, -1, -1);
                            clear_slot_shared_kv(follower->slot_idx);
                            slots[follower->slot_idx].tokens.clear();
                            if (follower->slot_idx < cplm_sessions.size()) {
                                cplm_sessions[follower->slot_idx].Reset();
                            }
                            follower->committed_tokens.clear();
                            follower->prefill_offset = 0;
                            follower->pos = 0;
                            follower->result.cached_tokens = 0;
                            follower->result.device_prefix_reused_tokens = 0;
                            follower->result.device_cross_slot_reused_tokens = 0;
                        } else {
                            cloned_ok = true;
                            link_shared_kv_clone(producer->slot_idx, follower->slot_idx, act.clone_prefix_len);
                            SyncClonedSwaSlot(follower->slot_idx, producer->slot_idx, mem, follower->slot_id,
                                              static_cast<std::uint64_t>(act.clone_prefix_len));
                            const auto& fprompt = follower->task->req->prompt;
                            slots[follower->slot_idx].tokens.assign(
                                fprompt.begin(),
                                fprompt.begin() + static_cast<std::ptrdiff_t>(act.clone_prefix_len));
                            slots[follower->slot_idx].last_used = ++slot_clock;
                            follower->committed_tokens.assign(
                                fprompt.begin(),
                                fprompt.begin() + static_cast<std::ptrdiff_t>(act.clone_prefix_len));
                            follower->prefill_offset = act.clone_prefix_len;
                            follower->pos = static_cast<int64_t>(act.clone_prefix_len);
                            follower->result.cached_tokens = static_cast<std::int32_t>(
                                std::min<std::size_t>(act.clone_prefix_len, static_cast<std::size_t>(INT32_MAX)));
                            follower->result.device_prefix_reused_tokens = follower->result.cached_tokens;
                            follower->result.device_cross_slot_reused_tokens = follower->result.cached_tokens;
                            if (follower->slot_idx < slot_mtp_synced.size()) {
                                slot_mtp_synced[follower->slot_idx] = false;
                            }
                            if (follower->slot_idx < slot_mtp_pending_h_pos.size()) {
                                slot_mtp_pending_h_pos[follower->slot_idx] = -1;
                            }
#if defined(SONDER_LLAMACPP_HAS_MTP)
                            if (ctx_dft != nullptr && follower->slot_idx < mtp_pending_h.size()) {
                                if (!mtp_mem_shared) {
                                    llama_memory_seq_rm(llama_get_memory(ctx_dft), follower->slot_id, -1, -1);
                                }
                                std::fill(mtp_pending_h[follower->slot_idx].begin(),
                                          mtp_pending_h[follower->slot_idx].end(), 0.0F);
                                if (follower->slot_idx < mtp_deferred.size()) {
                                    mtp_deferred[follower->slot_idx].Clear();
                                }
                            }
#endif
                        }
                    } else {
                        llama_memory_seq_rm(mem, follower->slot_id, -1, -1);
                        clear_slot_shared_kv(follower->slot_idx);
                        slots[follower->slot_idx].tokens.clear();
                        if (follower->slot_idx < cplm_sessions.size()) {
                            cplm_sessions[follower->slot_idx].Reset();
                        }
                        follower->committed_tokens.clear();
                        follower->prefill_offset = 0;
                        follower->pos = 0;
                        follower->result.cached_tokens = 0;
                        follower->result.device_prefix_reused_tokens = 0;
                        follower->result.device_cross_slot_reused_tokens = 0;
                        if (follower->slot_idx < slot_mtp_synced.size()) {
                            slot_mtp_synced[follower->slot_idx] = false;
                        }
                        if (follower->slot_idx < slot_mtp_pending_h_pos.size()) {
                            slot_mtp_pending_h_pos[follower->slot_idx] = -1;
                        }
                    }
                }
            }
            if (!cloned_ok) {
                prefix_coalescer.OnCloneFailed(follower->slot_idx, follower->prefill_offset, act.tokens_saved);
            }
        }
        SyncCoalescerStats();
    };

    auto sync_slot_flags_from_transition = [](ActiveBatchSlot& s) noexcept {
        const SlotSpecMode m = s.spec_transition.active_mode();
        s.mtp_enabled = (m == SlotSpecMode::kDraftMtp);
        s.hybrid_suffix_enabled = (m == SlotSpecMode::kDraftMtp) && s.spec_transition.active_hybrid_suffix();
        s.suffix_enabled = (m == SlotSpecMode::kSuffix);
        s.ngram_mod_enabled = (m == SlotSpecMode::kNgramMod);
        s.ngram_short_enabled = (m == SlotSpecMode::kNgramShort);
        s.effective_draft_max = s.spec_transition.active_draft_max();
    };

    auto mark_slot_mtp_drifted = [&](ActiveBatchSlot& s) noexcept {
        if (s.slot_idx < slot_mtp_synced.size()) {
            slot_mtp_synced[s.slot_idx] = false;
        }
        if (s.slot_idx < slot_mtp_pending_h_pos.size()) {
            slot_mtp_pending_h_pos[s.slot_idx] = -1;
        }
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (s.slot_idx < mtp_deferred.size()) {
            mtp_deferred[s.slot_idx].Clear();
        }
#endif
    };

    auto build_mtp_readiness = [&](const ActiveBatchSlot& s) -> MtpReadinessState {
        MtpReadinessState st;
        st.slot_valid = s.slot_valid;
        st.target_pos = s.pos;
        st.slot_mtp_synced = (s.slot_idx < slot_mtp_synced.size()) ? slot_mtp_synced[s.slot_idx] : false;
        st.pending_features_pos =
            (s.slot_idx < slot_mtp_pending_h_pos.size()) ? slot_mtp_pending_h_pos[s.slot_idx] : -1;
        st.pending_features_valid = (st.pending_features_pos >= 0);
#if defined(SONDER_LLAMACPP_HAS_MTP)
        st.draft_ctx_available = (ctx_dft != nullptr);
        st.mem_shared = mtp_mem_shared;
        st.pending_features_size_ok =
            (mtp_n_embd > 0) && (s.slot_idx < mtp_pending_h.size()) &&
            (mtp_pending_h[s.slot_idx].size() == static_cast<std::size_t>(mtp_n_embd));
        if (ctx_dft != nullptr && !mtp_mem_shared) {
            st.draft_pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), s.slot_id) + 1;
            if (s.slot_idx < mtp_deferred.size() && mtp_deferred[s.slot_idx].pending) {
                const auto& d = mtp_deferred[s.slot_idx];
                st.has_deferred = true;
                st.deferred_count = d.tokens.size();
                if (!d.pos.empty()) {
                    st.deferred_first_pos = static_cast<std::int64_t>(d.pos.front());
                    st.deferred_last_pos = static_cast<std::int64_t>(d.pos.back());
                }
            }
        } else if (ctx_dft != nullptr && mtp_mem_shared) {
            st.draft_pos = s.pos;
        }
#endif
        return st;
    };

    auto rebuild_slot_history_drafter = [&](ActiveBatchSlot& s, SlotSpecMode mode, bool enable_hybrid_suffix) -> bool {
        if (!s.slot_valid || s.pos <= 0 || s.committed_tokens.size() != static_cast<std::size_t>(s.pos)) {
            return false;
        }
        if (mode == SlotSpecMode::kSuffix || enable_hybrid_suffix) {
            (void)DrainPendingSuffixReset();
            if (!s.local_suffix_matcher) {
                s.local_suffix_matcher = std::make_unique<SuffixMatcher>(
                    BoundedSuffixAutomaton::kMinCapacity, BoundedSuffixAutomaton::kDefaultCapacity);
            }
            s.local_suffix_matcher->BeginRequest(s.committed_tokens);
        }
        if (mode == SlotSpecMode::kNgramMod) {
            if (ngram_mod == nullptr) return false;
            ngram_mod->BeginRequest(s.committed_tokens);
            s.ngram_indexed = s.committed_tokens.size() > ngram_mod->n_match()
                                  ? s.committed_tokens.size() - ngram_mod->n_match()
                                  : 0;
        } else if (mode == SlotSpecMode::kNgramShort) {
            if (!s.local_ngram_matcher) {
                s.local_ngram_matcher = std::make_unique<NgramMatcher>(/*exact_scan_fallback=*/true);
            }
            s.local_ngram_matcher->Reset();
            s.local_ngram_matcher->IndexRange(s.committed_tokens, 0, s.committed_tokens.size());
            s.ngram_indexed = s.committed_tokens.size();
        }
        s.spec_initialized = true;
        s.spec_transition.MarkHistorySynced(true);
        s.local_matcher_synced = s.spec_transition.history_synced();
        return true;
    };

    struct SpecTransitionSnap {
        bool perm_disabled = false;
        std::uint32_t suspends = 0;
        std::uint32_t reactivations = 0;
        std::uint64_t low_steps = 0;
        std::uint8_t reason = 0;
    };
    auto snapshot_spec_transition = [](const SpeculationTransitionState& st) noexcept -> SpecTransitionSnap {
        return {st.permanently_disabled(), st.suspend_count(), st.reactivation_count(),
                static_cast<std::uint64_t>(st.low_concurrency_steps()),
                static_cast<std::uint8_t>(st.last_suspend_reason())};
    };
    auto record_spec_transition_delta = [&](const SpeculationTransitionState& st,
                                            const SpecTransitionSnap& prev,
                                            bool count_perm_disable = true,
                                            std::uint32_t peak_low_steps = 0u) {
        const auto sat_add_u64 = [](std::uint64_t& dst, std::uint64_t delta) noexcept {
            dst = (dst > std::numeric_limits<std::uint64_t>::max() - delta)
                      ? std::numeric_limits<std::uint64_t>::max()
                      : (dst + delta);
        };
        const bool next_perm_disabled = st.permanently_disabled();
        const std::uint32_t next_suspends = st.suspend_count();
        const std::uint32_t next_reactivations = st.reactivation_count();
        const std::uint64_t next_low_steps = static_cast<std::uint64_t>(st.low_concurrency_steps());
        const std::uint64_t eff_low_steps =
            std::max<std::uint64_t>(next_low_steps, static_cast<std::uint64_t>(peak_low_steps));
        const std::uint8_t next_reason = static_cast<std::uint8_t>(st.last_suspend_reason());
        // Callers pass count_perm_disable = (cap.configured_mode != SlotSpecMode::kNone) at Configure(cap)
        // so plain non-speculative requests never count as disables, while MarkMtpRuntimeFailure()
        // (which clears capability_.configured_mode to kNone) still records its permanent disable.
        const bool perm_delta = count_perm_disable && !prev.perm_disabled && next_perm_disabled;
        const std::uint64_t suspend_delta =
            (next_suspends > prev.suspends) ? static_cast<std::uint64_t>(next_suspends - prev.suspends) : 0u;
        const std::uint64_t react_delta =
            (next_reactivations > prev.reactivations)
                ? static_cast<std::uint64_t>(next_reactivations - prev.reactivations)
                : 0u;
        const bool reason_update =
            (next_reason != 0u) && (next_reason != prev.reason || suspend_delta > 0u || perm_delta);
        if (!perm_delta && suspend_delta == 0u && react_delta == 0u &&
            eff_low_steps <= prev.low_steps && !reason_update) {
            return;
        }
        std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
        if (perm_delta) {
            sat_add_u64(batch_planner_diag.spec_permanently_disabled_slots, 1u);
        }
        if (suspend_delta > 0u) {
            sat_add_u64(batch_planner_diag.spec_batch_suspends, suspend_delta);
        }
        if (react_delta > 0u) {
            sat_add_u64(batch_planner_diag.spec_reactivations, react_delta);
        }
        batch_planner_diag.spec_max_low_concurrency_steps =
            std::max<std::uint64_t>(batch_planner_diag.spec_max_low_concurrency_steps, eff_low_steps);
        if (reason_update) {
            batch_planner_diag.spec_last_suspend_reason = next_reason;
        }
    };

    auto suspend_slot_for_batch = [&](ActiveBatchSlot& s, SpecSuspendReason reason) {
        if (s.local_suffix_matcher != nullptr) {
            s.local_suffix_matcher->ClearActive();
        }
        const SpecTransitionSnap prev = snapshot_spec_transition(s.spec_transition);
        s.spec_transition.SuspendForBatch(reason);
        record_spec_transition_delta(s.spec_transition, prev);
        sync_slot_flags_from_transition(s);
        s.spec_initialized = false;
        s.local_matcher_synced = s.local_matcher_synced && s.spec_transition.history_synced();
        s.batch_logit_idx = -1;
    };
    std::uint64_t next_admit_order = 1;

    auto complete_task = [](PendingRequest* task, GenerateResult&& res) {
        if (task == nullptr) return;
        // Notify while holding `done_mu` so the waiting caller cannot wake,
        // return, and destroy its stack-allocated `PendingRequest` before
        // `done_cv.notify_one()` finishes.
        std::lock_guard<std::mutex> dlock(task->done_mu);
        task->result = std::move(res);
        task->done = true;
        task->done_cv.notify_one();
    };

    auto detach_gpu_sampler = [&](ActiveBatchSlot& s) {
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
        // Only detach non-cached local GPU samplers; cached per-slot samplers
        // remain attached across requests to preserve CUDA graphs.
        if (s.target_gpu_sampled && s.sampler != nullptr) {
            (void)TrySetSampler(ctx, s.slot_id, nullptr);
            s.target_gpu_sampled = false;
        }
#else
        (void)s;
#endif
    };

    auto invalidate_slot = [&](ActiveBatchSlot& s) {
        s.slot_valid = false;
        const SpecTransitionSnap prev = snapshot_spec_transition(s.spec_transition);
        s.spec_transition.MarkSlotInvalidated();
        record_spec_transition_delta(s.spec_transition, prev);
        sync_slot_flags_from_transition(s);
        s.committed_tokens.clear();
        s.local_matcher_synced = s.local_matcher_synced && s.spec_transition.history_synced();
        if (s.local_suffix_matcher != nullptr) {
            s.local_suffix_matcher->ClearActive();
        }
        if (prefix_coalescer.IsEnabled()) {
            (void)prefix_coalescer.OnSlotRemoved(s.slot_idx);
            SyncCoalescerStats();
        }
        llama_memory_seq_rm(mem, s.slot_id, -1, -1);
        ResetSwaSlot(s.slot_idx);
        clear_slot_shared_kv(s.slot_idx);
        if (s.slot_idx < slots.size()) {
            slots[s.slot_idx].tokens.clear();
            slots[s.slot_idx].session_key.clear();
            slots[s.slot_idx].cache_scope.clear();
            if (!slots[s.slot_idx].active) slots[s.slot_idx].owner_tag.clear();
            slots[s.slot_idx].last_used = 0;
        }
        if (s.slot_idx < cplm_sessions.size()) {
            cplm_sessions[s.slot_idx].Reset();
        }
        if (s.slot_idx < slot_mtp_synced.size()) {
            slot_mtp_synced[s.slot_idx] = false;
        }
        if (s.slot_idx < slot_mtp_pending_h_pos.size()) {
            slot_mtp_pending_h_pos[s.slot_idx] = -1;
        }
        ClearSlotCheckpoints(s.slot_idx);
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr) {
            if (!mtp_mem_shared) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), s.slot_id, -1, -1);
            }
            if (s.slot_idx < mtp_pending_h.size()) {
                std::fill(mtp_pending_h[s.slot_idx].begin(), mtp_pending_h[s.slot_idx].end(), 0.0F);
            }
            if (s.slot_idx < mtp_deferred.size()) {
                mtp_deferred[s.slot_idx].Clear();
            }
        }
#endif
    };

    std::string batch_piece_buf;
    auto emit_slot_token = [&](ActiveBatchSlot& s, Token tok, TokenLogprobInfo&& lp, bool& keep_going) -> Status {
        const std::vector<Token>& special_ids = s.task->req->render_special_tokens;
        const bool special =
            !special_ids.empty() && std::binary_search(special_ids.begin(), special_ids.end(), tok);
        if (Status st = TokenToPieceFast(tok, n_vocab, batch_piece_buf, special); !st.ok()) return st;
        TokenEvent ev;
        ev.token = tok;
        PushTokenPiece(s.utf8, batch_piece_buf, ev);
        ev.index = s.result.generated_tokens;
        if (lp.valid) {
            ev.has_logprob = true;
            ev.logprob = lp.logprob;
            ev.top_logprobs = std::move(lp.top_logprobs);
        }
        if (lp.sampled_prob.valid) {
            ev.has_sampled_probability = true;
            ev.sampled_probability = lp.sampled_prob.probability;
            ev.sampled_probability_post_sampling = lp.sampled_prob.post_sampling;
            ev.sampled_candidates = std::move(lp.sampled_prob.candidates);
            if (!ev.text.empty()) {
                ++s.telemetry_token_ordinal;
                if (!ev.sampled_candidates.empty()) ++s.telemetry_candidates_emitted;
            }
        }
        if (lp.has_cplm_copy_gate) {
            ev.has_cplm_copy_gate = true;
            ev.cplm_copy_gate = lp.cplm_copy_gate;
        }
        if (lp.has_cplm_telemetry) {
            ev.has_cplm_telemetry = true;
            ev.cplm_lex_format = lp.cplm_lex_format;
            ev.cplm_lex_resident_bytes = lp.cplm_lex_resident_bytes;
            ev.cplm_novel_lex_alpha = lp.cplm_novel_lex_alpha;
            ev.cplm_support_tilt = lp.cplm_support_tilt;
            ev.cplm_dirichlet_lam_bi = lp.cplm_dirichlet_lam_bi;
            ev.cplm_touched_vocab = lp.cplm_touched_vocab;
            RecordCommittedCplmTouchedVocab(lp.cplm_touched_vocab);
        }
        ++s.result.generated_tokens;
        keep_going = (s.task->on_token != nullptr && *s.task->on_token) ? (*s.task->on_token)(ev) : true;
        return Status::Ok();
    };

    auto finish_slot = [&](ActiveBatchSlot& s, StopReason reason) {
        if (prefix_coalescer.IsEnabled()) {
            (void)prefix_coalescer.OnSlotRemoved(s.slot_idx);
            SyncCoalescerStats();
        }
        detach_gpu_sampler(s);
        s.result.stop_reason = reason;
        if (s.prefill_done) {
            s.result.decode_ms = MsSince(s.decode_start);
        } else {
            s.result.prefill_ms = MsSince(s.prefill_start);
        }
        if (s.result.stage_timings.enabled) {
            s.result.stage_timings.prefill_ms = s.result.prefill_ms;
        }
        if (reason != StopReason::kError && !s.no_cache_retain) {
            if ((s.ngram_mod_enabled || s.spec_transition.configured_mode() == SlotSpecMode::kNgramMod) &&
                ngram_mod != nullptr && !s.committed_tokens.empty()) {
                s.ngram_indexed =
                    ngram_mod->IndexRange(s.committed_tokens, s.ngram_indexed, s.committed_tokens.size());
            }
            const bool suffix_was_reset = DrainPendingSuffixReset();
            if (!suffix_was_reset && suffix_matcher != nullptr) {
                if (s.slot_valid && s.slot_idx < slots.size() && !slots[s.slot_idx].tokens.empty()) {
                    suffix_matcher->IngestSessionSequence(slots[s.slot_idx].tokens);
                } else if (!s.committed_tokens.empty()) {
                    suffix_matcher->IngestSessionSequence(s.committed_tokens);
                }
            }
        }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
        if (!s.no_cache_retain && s.slot_valid && s.want_hybrid_prefix_ckpt && reason != StopReason::kError &&
            reason != StopReason::kCancelled && s.slot_idx < slots.size() && !slots[s.slot_idx].tokens.empty()) {
            bool mtp_ok = true;
#if defined(SONDER_LLAMACPP_HAS_MTP)
            if (s.mtp_enabled && !mtp_mem_shared && s.slot_idx < mtp_deferred.size() &&
                mtp_deferred[s.slot_idx].pending) {
                mtp_ok = MtpFlushDeferred(s.slot_id);
                if (!mtp_ok) {
                    invalidate_slot(s);
                }
            }
#endif
            if (mtp_ok && s.slot_valid) {
                CapturePartialCheckpoint(s.slot_idx, s.slot_id, slots[s.slot_idx].tokens.size());
            }
        }
#endif
        if (s.no_cache_retain) {
            invalidate_slot(s);
        }
        if (reason != StopReason::kError) FlushUtf8Tail(s.utf8, s.task->on_token, s.result.generated_tokens);
        Emit(TelemetryKind::kGenerationDone, s.result.generated_tokens, s.result.decode_ms,
             std::string(ToString(reason)));
        if (s.slot_idx < slot_busy.size()) {
            slot_busy[s.slot_idx] = 0u;
        }
        if (s.slot_idx < slot_no_cache_retain.size()) {
            slot_no_cache_retain[s.slot_idx] = 0u;
        }
        ReleaseSlotOwner(s.slot_idx);
        complete_task(s.task, std::move(s.result));
        s.task = nullptr;
    };

    // Backend-owned safe-point suspension: parks ONE slot, optionally spills its
    // sequence state blob (bounded by max_spill_bytes), actively reclaims THAT
    // slot's physical KV memory, and completes its task without stalling peers.
    auto suspend_slot = [&](ActiveBatchSlot& s, SuspendAction action, std::size_t max_spill_bytes) {
        detach_gpu_sampler(s);
        s.result.suspended = true;
        s.result.suspend_action = action;
        if (s.slot_idx < slots.size()) {
            s.result.suspended_tokens = slots[s.slot_idx].tokens;
        }
        // S3: record evaluated KV rows separately from logical tokens including un-evaluated `s.cur_tok`.
        s.result.suspended_token_position = s.result.suspended_tokens.size();
        if (s.phase == BatchSlotPhase::kDecode && s.cur_tok != LLAMA_TOKEN_NULL) {
            s.result.suspended_tokens.push_back(s.cur_tok);
        }
        if (action == SuspendAction::kYieldSpill && s.slot_valid) {
            CaptureSpill(ctx, s.slot_id, max_spill_bytes, s.result);
            if (!s.no_cache_retain && options.prefix_cache && radix_cache.enabled() && s.slot_idx < slots.size() &&
                slots[s.slot_idx].tokens.size() >= kMinL2SnapshotTokens) {
                SnapshotSlotToL2(s.slot_idx, s.slot_id);
            }
        }
        invalidate_slot(s);
        s.result.physical_slot_reclaimed = (llama_memory_seq_pos_max(mem, s.slot_id) < 0);
        finish_slot(s, StopReason::kSuspended);
    };

    auto poll_slot_safe_point = [&](ActiveBatchSlot& s) -> bool {
        if (s.task == nullptr || s.task->req == nullptr || !s.task->req->on_safe_point) {
            return false;
        }
        SafePointInfo sp;
        sp.slot_index = s.slot_idx;
        sp.prompt_tokens = s.task->req->prompt.size();
        sp.prefill_completed_tokens = s.prefill_offset;
        sp.generated_tokens = s.result.generated_tokens;
        sp.kv_pos = s.pos;
        sp.active_peers = active.size() > 1 ? (active.size() - 1) : 0;
        sp.in_prefill = (s.phase == BatchSlotPhase::kPrefill);
        const SafePointDecision dec = s.task->req->on_safe_point(sp);
        if (dec.action == SuspendAction::kContinue) {
            return false;
        }
        suspend_slot(s, dec.action, dec.max_spill_bytes);
        return true;
    };

    auto admit_request = [&](PendingRequest* task, const SlotSelection& sel,
                             bool allow_l2_snapshot) -> std::unique_ptr<ActiveBatchSlot> {
        auto s = std::make_unique<ActiveBatchSlot>();
        s->task = task;
        s->slot_idx = sel.slot_index;
        s->slot_id = static_cast<llama_seq_id>(slots[s->slot_idx].id);
        s->admit_order = next_admit_order++;
        s->prefill_start = Clock::now();
        s->enqueue_time_us = task->enqueue_time_us;
        s->last_service_time_us = 0;
        slot_busy[s->slot_idx] = 1u;
        // Observed after the prefix trim below, so the first event does not show the
        // previous owner's positions (as on the single path).
        StampSlotActive(s->slot_idx, task->req->owner_tag);

        const GenerateRequest& req = *task->req;
        const bool prev_no_cache =
            (s->slot_idx < slot_no_cache_retain.size() && slot_no_cache_retain[s->slot_idx] != 0u);
        s->no_cache_retain = req.no_cache_retain;
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        if (s->slot_idx < tree_prior.size()) {
            tree_prior[s->slot_idx] = {};
            tree_prior[s->slot_idx].enabled = !req.no_cache_retain && req.spec_override == SpeculativeType::kAuto;
        }
#endif
        if (s->slot_idx < slot_no_cache_retain.size()) {
            slot_no_cache_retain[s->slot_idx] = req.no_cache_retain ? 1u : 0u;
        }
        const std::uint64_t verify_seed =
            req.sampling.seed == 0xFFFFFFFFU ? std::random_device{}() : static_cast<std::uint64_t>(req.sampling.seed);
        s->verify_rng.seed(verify_seed ^ 0x517CC1B727220A95ULL);
#if defined(SONDER_LLAMACPP_HAS_SET_SAMPLER)
        // Acquire (or reuse cached persistent) GPU backend sampler for this slot
        // so consecutive requests with identical sampling params reset via
        // `llama_sampler_reset()` instead of calling `llama_set_sampler()` and
        // invalidating CUDA graphs.
        if (Status st = AcquireSlotSampler(s->slot_idx, s->slot_id, req.sampling, n_vocab, static_cast<int32_t>(n_ctx),
                                           s->sampler, s->grammar_sampler, s->active_sampler, s->target_gpu_sampled);
            !st.ok()) {
            s->result.status = std::move(st);
            finish_slot(*s, StopReason::kError);
            return nullptr;
        }
#else
        if (Status st = BuildSampler(req.sampling, vocab, n_vocab, static_cast<int32_t>(n_ctx), s->sampler,
                                     s->grammar_sampler, /*already_validated=*/true);
            !st.ok()) {
            s->result.status = std::move(st);
            finish_slot(*s, StopReason::kError);
            return nullptr;
        }
        s->active_sampler = s->sampler.get();
#endif
        if (Status st = SeedSamplerFromPrompt(s->active_sampler, req.sampling,
                                              std::span<const llama_token>(req.prompt.data(), req.prompt.size()),
                                              static_cast<int32_t>(n_ctx));
            !st.ok()) {
            s->result.status = std::move(st);
            finish_slot(*s, StopReason::kError);
            return nullptr;
        }
        s->result.backend_sampling_active = s->target_gpu_sampled;

        std::size_t lcp =
            (options.prefix_cache && !req.no_cache_retain && slots[s->slot_idx].cache_scope == req.cache_scope)
                ? sel.matched_prefix
                : 0u;
        const int64_t kv_len_raw = llama_memory_seq_pos_max(mem, s->slot_id) + 1;
        const std::size_t kv_len = kv_len_raw > 0 ? static_cast<std::size_t>(kv_len_raw) : 0;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        const std::size_t prev_slot_len = slots[s->slot_idx].tokens.size();
#endif
        lcp = std::min(lcp, kv_len);
        if (cplm_head != nullptr &&
            (s->slot_idx >= cplm_sessions.size() || cplm_sessions[s->slot_idx].size() < lcp)) {
            lcp = 0;
        }

        if (allow_l2_snapshot && !prev_no_cache && options.prefix_cache && radix_cache.enabled() &&
            slots[s->slot_idx].tokens.size() >= kMinL2SnapshotTokens && lcp < slots[s->slot_idx].tokens.size()) {
            SnapshotSlotToL2(s->slot_idx, s->slot_id);
        }

        const bool stage_prof = req.enable_stage_profiling;
        s->result.stage_timings.enabled = stage_prof;
        const Clock::time_point lookup_start = stage_prof ? Clock::now() : Clock::time_point{};
        // Zero-copy VRAM-to-VRAM shared prefix clone on attention-only unified
        // KV caches: if another slot (active or idle) already holds a materially
        // longer matching prefix in VRAM, share its [0, best_lcp) cells via
        // llama_memory_seq_cp instead of paying PCIe L2 restore or re-prefill.
        bool cloned_from_vram = false;
        bool l2_mtp_synced = false;
        if (options.prefix_cache && !req.no_cache_retain &&
            architecture == sonder::inference::ModelArchitecture::attention_only &&
            req.prompt.size() > 1 && lcp + 32 < req.prompt.size()) {
            const std::size_t max_reuse = req.prompt.size() - 1;
            std::size_t best_src_idx = slots.size();
            std::size_t best_src_lcp = lcp;
            for (std::size_t j = 0; j < slots.size(); ++j) {
                if (j == s->slot_idx || slots[j].tokens.empty() || slots[j].cache_scope != req.cache_scope ||
                    (j < slot_no_cache_retain.size() && slot_no_cache_retain[j] != 0u)) {
                    continue;
                }
                const std::size_t cand = std::min(LongestCommonPrefix(slots[j].tokens, req.prompt), max_reuse);
                if (cand <= best_src_lcp) continue;
                const auto src_sid = static_cast<llama_seq_id>(slots[j].id);
                const int64_t src_kv = llama_memory_seq_pos_max(mem, src_sid) + 1;
                if (src_kv >= static_cast<int64_t>(cand) &&
                    CanCloneSwaSource(j, mem, src_sid, static_cast<std::uint64_t>(cand))) {
                    best_src_idx = j;
                    best_src_lcp = cand;
                }
            }
            if (best_src_idx < slots.size() && best_src_lcp >= lcp + 32u) {
                const auto src_sid = static_cast<llama_seq_id>(slots[best_src_idx].id);
                llama_memory_seq_rm(mem, s->slot_id, -1, -1);
                ResetSwaSlot(s->slot_idx);
                ClearSlotCheckpoints(s->slot_idx);
                llama_memory_seq_cp(mem, src_sid, s->slot_id, 0, static_cast<llama_pos>(best_src_lcp));
                if (llama_memory_seq_pos_max(mem, s->slot_id) + 1 == static_cast<int64_t>(best_src_lcp)) {
                    const bool cloned_cplm_ok =
                        (cplm_head == nullptr) ||
                        (best_src_idx < cplm_sessions.size() && s->slot_idx < cplm_sessions.size() &&
                         cplm_sessions[best_src_idx].size() >= best_src_lcp &&
                         cplm_sessions[s->slot_idx].CloneFrom(cplm_sessions[best_src_idx], best_src_lcp));
                    if (cloned_cplm_ok) {
                        lcp = best_src_lcp;
                        cloned_from_vram = true;
                        link_shared_kv_clone(best_src_idx, s->slot_idx, lcp);
                        SyncClonedSwaSlot(s->slot_idx, best_src_idx, mem, s->slot_id, static_cast<std::uint64_t>(lcp));
                        slots[s->slot_idx].tokens.assign(req.prompt.begin(),
                                                         req.prompt.begin() + static_cast<std::ptrdiff_t>(lcp));
                    } else {
                        llama_memory_seq_rm(mem, s->slot_id, -1, -1);
                        clear_slot_shared_kv(s->slot_idx);
                        lcp = 0;
                        slots[s->slot_idx].tokens.clear();
                        if (s->slot_idx < cplm_sessions.size()) cplm_sessions[s->slot_idx].Reset();
                    }
#if defined(SONDER_LLAMACPP_HAS_MTP)
                    if (ctx_dft != nullptr && s->slot_idx < mtp_pending_h.size()) {
                        mtp_deferred[s->slot_idx].Clear();
                        std::fill(mtp_pending_h[s->slot_idx].begin(), mtp_pending_h[s->slot_idx].end(), 0.0F);
                        if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                        if (mtp_mem_shared) {
                            l2_mtp_synced = true;
                        } else {
                            llama_memory_t mem_dft = llama_get_memory(ctx_dft);
                            llama_memory_seq_rm(mem_dft, s->slot_id, -1, -1);
                            const bool src_dft_ready =
                                best_src_idx < slot_mtp_synced.size() && slot_mtp_synced[best_src_idx] &&
                                (best_src_idx >= mtp_deferred.size() || !mtp_deferred[best_src_idx].pending) &&
                                (llama_memory_seq_pos_max(mem_dft, src_sid) + 1 >= static_cast<int64_t>(lcp));
                            if (src_dft_ready) {
                                llama_memory_seq_cp(mem_dft, src_sid, s->slot_id, 0, static_cast<llama_pos>(lcp));
                                l2_mtp_synced =
                                    (llama_memory_seq_pos_max(mem_dft, s->slot_id) + 1 == static_cast<int64_t>(lcp));
                                if (!l2_mtp_synced) {
                                    llama_memory_seq_rm(mem_dft, s->slot_id, -1, -1);
                                }
                            } else {
                                l2_mtp_synced = false;
                            }
                        }
                        if (s->slot_idx < slot_mtp_synced.size()) {
                            slot_mtp_synced[s->slot_idx] = l2_mtp_synced;
                        }
                    }
#endif
                } else {
                    llama_memory_seq_rm(mem, s->slot_id, -1, -1);
                    clear_slot_shared_kv(s->slot_idx);
                    lcp = 0;
                    slots[s->slot_idx].tokens.clear();
                    if (s->slot_idx < slot_mtp_synced.size()) slot_mtp_synced[s->slot_idx] = false;
                    if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                }
            }
        }

        if (stage_prof) {
            add_stage_ms(s->result.stage_timings.cache_lookup_ms, MsSince(lookup_start));
        }

        bool restored_from_l2 = cloned_from_vram;
        bool physically_restored_from_l2 = false;
        std::size_t l2_lcp = 0;
        bool l2_wiped = false;
        if (!restored_from_l2 && !req.no_cache_retain && cplm_head == nullptr && options.prefix_cache && radix_cache.enabled() &&
            req.prompt.size() > 1 && req.prompt.size() - 1 > lcp &&
            (req.prompt.size() - 1 - lcp) >= kMinL2RestoreGainTokens) {
            const auto l2_start = Clock::now();
            if (TryRestoreSlotFromL2(s->slot_idx, s->slot_id, req.prompt, req.session_key, lcp, l2_lcp, l2_mtp_synced,
                                     l2_wiped, req.cache_scope)) {
                const double l2_ms = MsSince(l2_start);
                lcp = l2_lcp;
                restored_from_l2 = true;
                physically_restored_from_l2 = true;
                clear_slot_shared_kv(s->slot_idx);
                s->result.host_l2_restored_tokens =
                    static_cast<std::int32_t>(std::min<std::size_t>(l2_lcp, static_cast<std::size_t>(INT32_MAX)));
                s->result.host_l2_restore_ms = l2_ms;
                if (stage_prof) {
                    add_stage_ms(s->result.stage_timings.l2_restore_ms, l2_ms);
                }
                slots[s->slot_idx].tokens.assign(req.prompt.begin(),
                                                 req.prompt.begin() + static_cast<std::ptrdiff_t>(lcp));
            } else if (l2_wiped) {
                lcp = 0;
                clear_slot_shared_kv(s->slot_idx);
                slots[s->slot_idx].tokens.clear();
                if (s->slot_idx < slot_mtp_synced.size()) slot_mtp_synced[s->slot_idx] = false;
                if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
            }
        }

        if (!restored_from_l2) {
            if (lcp == 0) {
                llama_memory_seq_rm(mem, s->slot_id, -1, -1);
                ResetSwaSlot(s->slot_idx);
                clear_slot_shared_kv(s->slot_idx);
                ClearSlotCheckpoints(s->slot_idx, /*spill_to_host=*/!prev_no_cache);
                if (s->slot_idx < slot_mtp_synced.size()) slot_mtp_synced[s->slot_idx] = true;
                if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                if (s->slot_idx < cplm_sessions.size()) cplm_sessions[s->slot_idx].Reset();
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (ctx_dft != nullptr) {
                    if (!mtp_mem_shared) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), s->slot_id, -1, -1);
                    }
                    std::fill(mtp_pending_h[s->slot_idx].begin(), mtp_pending_h[s->slot_idx].end(), 0.0F);
                    mtp_deferred[s->slot_idx].Clear();
                }
#endif
            } else {
                bool restored_pending_h = false;
                if (lcp < kv_len) {
                    const bool swa_ok = CheckSwaRollback(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(lcp));
                    if (swa_ok && llama_memory_seq_rm(mem, s->slot_id, static_cast<llama_pos>(lcp), -1)) {
                        PruneSlotCheckpointsAfter(s->slot_idx, lcp);
                        clamp_slot_shared_kv(s->slot_idx, lcp);
                    } else {
                        bool restored_from_ckpt = false;
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                        std::size_t ckpt_pos = 0;
                        if (!swa_compact_active &&
                            RestorePartialCheckpoint(s->slot_idx, s->slot_id, req.prompt, lcp, ckpt_pos,
                                                     restored_pending_h, req.cache_scope)) {
                            lcp = ckpt_pos;
                            restored_from_ckpt = true;
                            clear_slot_shared_kv(s->slot_idx);
                        }
#endif
                        if (restored_from_ckpt && cplm_head != nullptr &&
                            (s->slot_idx >= cplm_sessions.size() || cplm_sessions[s->slot_idx].size() < lcp)) {
                            restored_from_ckpt = false;
                        }
                        if (!restored_from_ckpt) {
                            llama_memory_seq_rm(mem, s->slot_id, -1, -1);
                            ResetSwaSlot(s->slot_idx);
                            clear_slot_shared_kv(s->slot_idx);
                            ClearSlotCheckpoints(s->slot_idx, /*spill_to_host=*/true);
                            lcp = 0;
                            if (s->slot_idx < cplm_sessions.size()) cplm_sessions[s->slot_idx].Reset();
                        }
                    }
                }
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (ctx_dft != nullptr) {
                    if (lcp == 0) {
                        if (!mtp_mem_shared) {
                            llama_memory_seq_rm(llama_get_memory(ctx_dft), s->slot_id, -1, -1);
                        }
                        std::fill(mtp_pending_h[s->slot_idx].begin(), mtp_pending_h[s->slot_idx].end(), 0.0F);
                        if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                        mtp_deferred[s->slot_idx].Clear();
                        if (s->slot_idx < slot_mtp_synced.size()) slot_mtp_synced[s->slot_idx] = true;
                    } else {
                        const bool was_synced =
                            s->slot_idx < slot_mtp_synced.size() ? slot_mtp_synced[s->slot_idx] : false;
                        if (!was_synced) {
                            if (!mtp_mem_shared) {
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), s->slot_id, -1, -1);
                            }
                            std::fill(mtp_pending_h[s->slot_idx].begin(), mtp_pending_h[s->slot_idx].end(), 0.0F);
                            if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                            mtp_deferred[s->slot_idx].Clear();
                        } else if (!mtp_mem_shared) {
                            auto& d = mtp_deferred[s->slot_idx];
                            if (d.pending) {
                                const int64_t dft_len0 =
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_dft), s->slot_id) + 1;
                                if (static_cast<int64_t>(lcp) > dft_len0 && !d.pos.empty() &&
                                    d.pos.front() == static_cast<llama_pos>(dft_len0) &&
                                    static_cast<int64_t>(d.pos.back()) + 1 >= static_cast<int64_t>(lcp)) {
                                    (void)MtpFlushDeferred(s->slot_id,
                                                           static_cast<int32_t>(static_cast<int64_t>(lcp) - dft_len0));
                                } else {
                                    d.Clear();
                                }
                            }
                            const int64_t dft_len = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), s->slot_id) + 1;
                            if (dft_len < static_cast<int64_t>(lcp) ||
                                (dft_len > static_cast<int64_t>(lcp) &&
                                 !llama_memory_seq_rm(llama_get_memory(ctx_dft), s->slot_id,
                                                      static_cast<llama_pos>(lcp), -1))) {
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), s->slot_id, -1, -1);
                                std::fill(mtp_pending_h[s->slot_idx].begin(), mtp_pending_h[s->slot_idx].end(), 0.0F);
                                if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                                if (s->slot_idx < slot_mtp_synced.size()) slot_mtp_synced[s->slot_idx] = false;
                            }
                        }
                        if (lcp > 0 && lcp != prev_slot_len && !restored_pending_h) {
                            std::fill(mtp_pending_h[s->slot_idx].begin(), mtp_pending_h[s->slot_idx].end(), 0.0F);
                            if (s->slot_idx < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[s->slot_idx] = -1;
                        }
                    }
                }
#else
                (void)restored_pending_h;
#endif
            }
        }

        if (!restored_from_l2 && kv_tel && kv_len > lcp) {
            kv_tel->NoteEvicted(static_cast<std::int64_t>(s->slot_id), kv_len - lcp,
                                lcp == 0 ? "slot_reset" : "prefix_trim", KvNowMs());
        }

        const int64_t n_past = llama_memory_seq_pos_max(mem, s->slot_id) + 1;
        const auto n_prompt = static_cast<int64_t>(req.prompt.size());
        const int64_t rem_prompt = n_prompt - static_cast<int64_t>(lcp);
        if (Status st = ValidateContextPosition(n_past, rem_prompt, n_ctx); !st.ok()) {
            invalidate_slot(*s);
            s->result.status = std::move(st);
            finish_slot(*s, StopReason::kError);
            return nullptr;
        }

        s->prefill_offset = lcp;
        s->pos = n_past;
        const std::int32_t reused_i32 =
            static_cast<std::int32_t>(std::min<std::size_t>(lcp, static_cast<std::size_t>(INT32_MAX)));
        s->result.cached_tokens = reused_i32;
        if (!physically_restored_from_l2) {
            s->result.device_prefix_reused_tokens = reused_i32;
            if (cloned_from_vram) {
                s->result.device_cross_slot_reused_tokens = reused_i32;
            }
        }
        slots[s->slot_idx].tokens.resize(lcp);
        if (cplm_head != nullptr && s->slot_idx < cplm_sessions.size()) {
            if (lcp == 0u) {
                cplm_sessions[s->slot_idx].Reset();
            } else {
                cplm_sessions[s->slot_idx].Truncate(lcp);
            }
        }
        slots[s->slot_idx].session_key = req.session_key;
        slots[s->slot_idx].cache_scope = req.cache_scope;
        slots[s->slot_idx].last_used = ++slot_clock;
        ObserveAfterOwnerChange();
        s->committed_tokens.assign(slots[s->slot_idx].tokens.begin(), slots[s->slot_idx].tokens.end());

        const SpeculativeType req_spec = req.spec_override.value_or(active_spec);
        const int32_t req_draft_max = req.spec_draft_max_override.has_value()
                                          ? std::max<int32_t>(0, *req.spec_draft_max_override)
                                          : active_draft_max;
        if (!req.no_cache_retain) {
            if (req_spec == SpeculativeType::kSuffix && suffix_matcher == nullptr) {
                suffix_matcher = std::make_unique<SuffixMatcher>();
            } else if (req_spec == SpeculativeType::kNgramMod && req_draft_max > 0) {
                const std::size_t min_draft =
                    std::min<std::size_t>(NgramModTable::kDefaultMinDraft, static_cast<std::size_t>(req_draft_max));
                if (ngram_mod == nullptr) {
                    ngram_mod = std::make_unique<NgramModTable>(NgramModTable::kDefaultMatchLen,
                                                                NgramModTable::kDefaultTableSize, min_draft,
                                                                static_cast<std::size_t>(req_draft_max));
                } else if (ngram_mod->n_min() != min_draft ||
                           ngram_mod->n_max() != static_cast<std::size_t>(req_draft_max)) {
                    ngram_mod->Configure(min_draft, static_cast<std::size_t>(req_draft_max));
                }
            }
        }

        SpecModelCaps slot_caps;
        slot_caps.architecture = architecture;
        slot_caps.hybrid_rs_cap = static_cast<std::int32_t>(rs_cap);
        slot_caps.can_hybrid_spec_ckpt = can_hybrid_spec_ckpt;
        SpecDecision slot_dec;
        slot_dec.n_max = (cplm_head != nullptr) ? 0 : req_draft_max;
#if defined(SONDER_LLAMACPP_HAS_MTP)
        const bool mtp_ok = (req_spec == SpeculativeType::kDraftMtp) && (ctx_dft != nullptr) &&
                            (!restored_from_l2 || l2_mtp_synced) &&
                            (s->slot_idx < slot_mtp_synced.size() && slot_mtp_synced[s->slot_idx]);
        slot_caps.mtp_available = mtp_ok;
        if (mtp_ok && req_draft_max > 0) {
            slot_dec.mode = SpecStrategy::kDraftMtp;
            if (mtp_chain_heads && mtp_n_layers > 0) {
                slot_dec.n_max = std::min(slot_dec.n_max, mtp_n_layers);
            }
        }
#else
        (void)l2_mtp_synced;
#endif
        if (slot_dec.mode == SpecStrategy::kNone && req_draft_max > 0) {
            if (!req.no_cache_retain && req_spec == SpeculativeType::kSuffix && suffix_matcher != nullptr) {
                slot_dec.mode = SpecStrategy::kSuffix;
            } else if (!req.no_cache_retain && req_spec == SpeculativeType::kNgramMod && ngram_mod != nullptr) {
                slot_dec.mode = SpecStrategy::kNgramMod;
            } else if (req_spec == SpeculativeType::kNgram) {
                slot_dec.mode = SpecStrategy::kNgram;
            }
        }
        SlotSpecCapability cap = BuildSlotSpecCapability(
            slot_dec, slot_caps, !req.no_cache_retain && suffix_matcher != nullptr,
            req.no_cache_retain ? nullptr : suffix_matcher.get());
        if (options.spec_draft_max > 0) {
            cap.fallback_suffix_draft_max = options.spec_draft_max;
        }
        s->spec_transition.Configure(cap);
        record_spec_transition_delta(s->spec_transition, SpecTransitionSnap{},
                                     cap.configured_mode != SlotSpecMode::kNone);
        sync_slot_flags_from_transition(*s);
        s->adaptive_ctrl.Reset(s->effective_draft_max);
        s->result.configured_spec_method = !req.spec_configured_method.empty()
                                               ? req.spec_configured_method
                                               : std::string(ToString(requested_spec));
        s->result.configured_draft_limit = req.spec_configured_draft_limit.has_value()
                                               ? *req.spec_configured_draft_limit
                                               : (options.spec_draft_max > 0 ? options.spec_draft_max : active_draft_max);
        if (s->mtp_enabled) {
            s->result.effective_spec_method = s->hybrid_suffix_enabled ? "draft-mtp+suffix" : "draft-mtp";
            s->result.effective_draft_limit = s->effective_draft_max;
            s->result.draft_identity = s->hybrid_suffix_enabled ? "mtp:native+suffix" : "mtp:native";
            s->result.spec_fallback_reason = load_spec_fallback_reason;
        } else if (s->suffix_enabled) {
            s->result.effective_spec_method = "suffix";
            s->result.effective_draft_limit = s->effective_draft_max;
            s->result.draft_identity = "suffix";
            s->result.spec_fallback_reason = load_spec_fallback_reason;
        } else if (s->ngram_mod_enabled) {
            s->result.effective_spec_method = "ngram-mod";
            s->result.effective_draft_limit = s->effective_draft_max;
            s->result.draft_identity = "ngram-mod";
            s->result.spec_fallback_reason = load_spec_fallback_reason;
        } else if (s->ngram_short_enabled) {
            s->result.effective_spec_method = "ngram";
            s->result.effective_draft_limit = s->effective_draft_max;
            s->result.draft_identity = "ngram";
            s->result.spec_fallback_reason = load_spec_fallback_reason;
        } else {
            s->result.effective_spec_method = "none";
            s->result.effective_draft_limit = 0;
            if (!req.spec_fallback_reason_override.empty()) {
                s->result.spec_fallback_reason = req.spec_fallback_reason_override;
            } else if (req_spec != SpeculativeType::kNone) {
                if (architecture == sonder::inference::ModelArchitecture::recurrent) {
                    s->result.spec_fallback_reason = "recurrent_unsupported";
                } else if (architecture == sonder::inference::ModelArchitecture::hybrid) {
                    s->result.spec_fallback_reason = "hybrid_unsupported";
                } else {
                    s->result.spec_fallback_reason =
                        load_spec_fallback_reason.empty() ? "not_supported" : load_spec_fallback_reason;
                }
            } else {
                s->result.spec_fallback_reason = load_spec_fallback_reason;
            }
        }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
        s->want_hybrid_prefix_ckpt =
            options.prefix_cache && !req.no_cache_retain && checkpoint_mode != CheckpointMode::kOff &&
            n_prompt >= static_cast<int64_t>(checkpoint_config.min_prompt_tokens) && PartialCheckpointFlags() != 0;
#else
        s->want_hybrid_prefix_ckpt = false;
#endif
        if (s->want_hybrid_prefix_ckpt) {
            s->planned_ckpts = PlanCheckpointPositions(lcp, static_cast<std::size_t>(n_prompt), checkpoint_mode,
                                                       checkpoint_config);
            if (!s->planned_ckpts.empty()) {
                checkpoint_stats.OnPlanned(s->planned_ckpts.size());
                SyncCheckpointStats();
            }
        }
        return s;
    };

    // Evicts the least-recently-used idle (`slot_busy[i] == 0`) slot that still
    // holds cached KV tokens so unified KV pools (`kv_unified=true`) reclaim
    // space before failing with rc == 1 (`kContextFull`).
    auto evict_one_idle_slot = [&]() -> bool {
        std::size_t victim = slots.size();
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (i < slot_busy.size() && slot_busy[i] != 0u) continue;
            const auto sid = static_cast<llama_seq_id>(slots[i].id);
            const int64_t kv_max = llama_memory_seq_pos_max(mem, sid);
            if (kv_max < 0 && slots[i].tokens.empty()) continue;
            if (victim == slots.size() || slots[i].last_used < oldest) {
                victim = i;
                oldest = slots[i].last_used;
            }
        }
        if (victim == slots.size()) return false;
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        kv_hint_receiver.OnMemoryPressure(true);
        DrainPendingL2HintRevokes();
#endif
        const auto sid = static_cast<llama_seq_id>(slots[victim].id);
        const bool victim_no_cache =
            (victim < slot_no_cache_retain.size() && slot_no_cache_retain[victim] != 0u);
        if (!victim_no_cache && options.prefix_cache && radix_cache.enabled() &&
            slots[victim].tokens.size() >= kMinL2SnapshotTokens) {
            SnapshotSlotToL2(victim, sid);
        }
        if (kv_tel) {
            const int64_t victim_kv_max = llama_memory_seq_pos_max(mem, sid);
            const std::uint64_t evicted_tokens = std::max<std::uint64_t>(
                slots[victim].tokens.size(), victim_kv_max >= 0 ? static_cast<std::uint64_t>(victim_kv_max) + 1u : 0u);
            if (evicted_tokens > 0) {
                kv_tel->NoteEvicted(static_cast<std::int64_t>(sid), evicted_tokens, "idle_lru", KvNowMs());
            }
        }
        llama_memory_seq_rm(mem, sid, -1, -1);
        ResetSwaSlot(victim);
        clear_slot_shared_kv(victim);
        slots[victim].tokens.clear();
        if (victim < cplm_sessions.size()) cplm_sessions[victim].Reset();
        slots[victim].session_key.clear();
        slots[victim].cache_scope.clear();
        if (!slots[victim].active) slots[victim].owner_tag.clear();
        slots[victim].last_used = 0;
        if (victim < slot_mtp_synced.size()) slot_mtp_synced[victim] = false;
        if (victim < slot_mtp_pending_h_pos.size()) slot_mtp_pending_h_pos[victim] = -1;
        ClearSlotCheckpoints(victim, /*spill_to_host=*/!victim_no_cache);
#if defined(SONDER_LLAMACPP_HAS_MTP)
        if (ctx_dft != nullptr) {
            if (!mtp_mem_shared) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), sid, -1, -1);
            }
            if (victim < mtp_pending_h.size()) {
                std::fill(mtp_pending_h[victim].begin(), mtp_pending_h[victim].end(), 0.0F);
            }
            if (victim < mtp_deferred.size()) mtp_deferred[victim].Clear();
        }
#endif
        return true;
    };

    struct SampledStepOutcome {
        std::size_t slot_index = 0;
        Token tok = LLAMA_TOKEN_NULL;
        TokenLogprobInfo lp;
        std::string error_msg;
        bool has_sample = false;
    };
    std::vector<BatchSlotPlanView> views;
    std::vector<PendingQueueSlotView> pending_views;
    std::vector<SampledStepOutcome> outcomes;
    views.reserve(slots.size());
    outcomes.reserve(slots.size());

    PendingRequest* inflight_exclusive = nullptr;
    PendingRequest* inflight_admit = nullptr;
    std::size_t inflight_admit_slot = slots.size();

    const bool is_aux_workload = (options.workload_role == WorkloadRole::kAuxiliary);
    const bool gate_active = (aux_gate != nullptr && options.aux_gate.enabled);
    const StreamPriority exec_stream_prio = EffectiveMainStreamPriority(
        options.workload_role, options.main_stream_priority, options.aux_stream_priority);
    DecodeAwareAuxGate::DecodeSessionScope worker_decode_session;
    // Track monotonic queue-cancellation count so self-pruning arrivals between
    // iterations still reset sustained low-concurrency cooldown timers.
    std::uint64_t seen_queue_cancelled = stat_queue_cancelled.load(std::memory_order_acquire);
    auto note_pending_disruption = [&](bool before_prune) {
        const std::uint64_t cur_qc = stat_queue_cancelled.load(std::memory_order_acquire);
        const bool saw_qc = (cur_qc != seen_queue_cancelled);
        if (saw_qc) seen_queue_cancelled = cur_qc;
        if (active.empty()) return;
        const bool has_pending = before_prune && (pending_count.load(std::memory_order_acquire) > 0);
        if (!has_pending && !saw_qc) return;
        const SpecSuspendReason reason =
            (has_pending && pending_exclusive_count.load(std::memory_order_acquire) > 0)
                ? SpecSuspendReason::kExclusivePending
                : SpecSuspendReason::kPendingRequest;
        for (auto& sp : active) {
            const SpecTransitionSnap prev_spec = snapshot_spec_transition(sp->spec_transition);
            sp->spec_transition.NoteConcurrencyDisruption(reason);
            record_spec_transition_delta(sp->spec_transition, prev_spec);
        }
    };

    try {
    while (true) {
        // 0. Drain all active slots cleanly if StopBatchWorker() requested shutdown.
        if (worker_stop.load(std::memory_order_acquire)) {
            worker_decode_session.Release();
            for (auto& sp : active) {
                if (sp && sp->task != nullptr) {
                    finish_slot(*sp, StopReason::kCancelled);
                }
            }
            active.clear();
            prefix_coalescer.ResetActive();
            SyncCoalescerStats();
            shared_prefix_decode_planner.ClearActiveStep();
            SyncSharedPrefixDecodeStats();
            break;
        }

        // 0a. Drain any sticky privacy suffix-matcher reset before admitting or decoding.
        (void)DrainPendingSuffixReset();

        // 0b. Prune cancelled pending requests independently of slot availability.
        note_pending_disruption(/*before_prune=*/true);
        if (pending_count.load(std::memory_order_acquire) > 0) {
            PruneCancelledPending();
        }
        note_pending_disruption(/*before_prune=*/false);

        // 1. Sleep cleanly when no active requests are in flight.
        if (active.empty()) {
            worker_decode_session.Release();
            shared_prefix_decode_planner.ClearActiveStep();
            SyncSharedPrefixDecodeStats();
            std::unique_lock<std::mutex> qlock(queue_mu);
            worker_cv.wait(qlock, [&] {
                return worker_stop.load(std::memory_order_acquire) ||
                       suffix_reset_pending.load(std::memory_order_acquire) ||
                       !pending_queue.empty();
            });
            if (worker_stop.load(std::memory_order_acquire)) {
                break;
            }
            if (pending_queue.empty()) {
                qlock.unlock();
                (void)DrainPendingSuffixReset();
                continue;
            }
            const std::size_t wait_min =
                (detail::g_test_min_pending_before_admit.load(std::memory_order_acquire) > 0u)
                    ? detail::g_test_min_pending_before_admit.exchange(0u, std::memory_order_acq_rel)
                    : 0u;
            if (wait_min > 0u) {
                const std::uint32_t wait_ms =
                    detail::g_test_min_pending_timeout_ms.load(std::memory_order_relaxed);
                const auto deadline = Clock::now() + std::chrono::milliseconds(wait_ms > 0u ? wait_ms : 5000u);
                worker_cv.wait_until(qlock, deadline, [&] {
                    return worker_stop.load(std::memory_order_acquire) || pending_queue.size() >= wait_min;
                });
                if (worker_stop.load(std::memory_order_acquire)) {
                    break;
                }
            }
        }

        // 2. Admit pending requests into free slots (zero lock overhead when queue is empty).
        if (pending_count.load(std::memory_order_acquire) > 0) {
            while (true) {
                note_pending_disruption(/*before_prune=*/true);
                PruneCancelledPending();
                note_pending_disruption(/*before_prune=*/false);
                PendingRequest* exclusive_task = nullptr;
                PendingRequest* admitted_task = nullptr;
                SlotSelection sel{};
                {
                    std::lock_guard<std::mutex> qlock(queue_mu);
                    if (pending_queue.empty()) break;
                    pending_views.clear();
                    pending_views.reserve(pending_queue.size());
                    for (const PendingRequest* p : pending_queue) {
                        PendingQueueSlotView pv;
                        pv.priority = p->req->priority;
                        pv.enqueue_time_us = p->enqueue_time_us;
                        pv.target_ttft_ms = p->req->target_ttft_ms;
                        pv.exclusive = p->exclusive;
                        pending_views.push_back(pv);
                    }
                    const auto pick =
                        SelectNextPendingRequest(pending_views, !active.empty(), NowUs(), batch_planner_config);
                    if (!pick.has_value()) break;
                    PendingRequest* picked = pending_queue[*pick];
                    if (picked->exclusive) {
                        exclusive_task = PopPendingAtLocked(*pick);
                    } else {
                        const auto chosen =
                            picked->req->no_cache_retain
                                ? SelectAvailablePrefixSlot(slots, slot_busy, {}, {})
                                : SelectAvailablePrefixSlot(slots, slot_busy, picked->req->prompt,
                                                            picked->req->session_key, picked->req->cache_scope);
                        if (!chosen.has_value()) break;  // all n_slots busy
                        admitted_task = PopPendingAtLocked(*pick);
                        sel = *chosen;
                        slot_busy[sel.slot_index] = 1u;
                    }
                }
                if (exclusive_task != nullptr) {
                    if (exclusive_task->admin_fn) {
                        GenerateResult res;
                        try {
                            res.status = exclusive_task->admin_fn();
                        } catch (const std::exception& ex) {
                            res.status = Status::Error(ErrorCode::kDecodeFailed, ex.what());
                            res.stop_reason = StopReason::kError;
                        } catch (...) {
                            res.status = Status::Error(ErrorCode::kDecodeFailed, "admin task failed");
                            res.stop_reason = StopReason::kError;
                        }
                        complete_task(exclusive_task, std::move(res));
                        continue;
                    }
                    inflight_exclusive = exclusive_task;
                    GenerateResult res = GenerateSingleLocked(*exclusive_task->req, *exclusive_task->on_token,
                                                              *exclusive_task->should_cancel);
                    inflight_exclusive = nullptr;
                    std::vector<std::size_t> surviving_slot_lens(slots.size(), 0u);
                    for (std::size_t si = 0; si < slots.size(); ++si) {
                        const auto sid = static_cast<llama_seq_id>(slots[si].id);
                        const int64_t kv_max = (mem != nullptr) ? (llama_memory_seq_pos_max(mem, sid) + 1) : 0;
                        const std::size_t kv_sz = (kv_max > 0) ? static_cast<std::size_t>(kv_max) : 0u;
                        surviving_slot_lens[si] = std::min(slots[si].tokens.size(), kv_sz);
                    }
                    shared_kv_lineage.OnExclusiveTaskCompleted(last_single_touched_slot, last_single_wiped_all_slots,
                                                               surviving_slot_lens);
                    complete_task(exclusive_task, std::move(res));
                    continue;
                }
                if (admitted_task != nullptr) {
                    inflight_admit = admitted_task;
                    inflight_admit_slot = sel.slot_index;
                    const bool allow_l2_snapshot =
                        active.empty() && pending_count.load(std::memory_order_acquire) == 0;
                    if (auto slot_obj = admit_request(admitted_task, sel, allow_l2_snapshot)) {
                        if (!admitted_task->req->no_cache_retain && prefix_coalescer.IsEnabled() &&
                            slot_obj->phase == BatchSlotPhase::kPrefill &&
                            slot_obj->prefill_offset < admitted_task->req->prompt.size()) {
                            (void)prefix_coalescer.OnAdmit(slot_obj->slot_idx, admitted_task->req->prompt,
                                                           slot_obj->prefill_offset, coalesce_now_ms(),
                                                           admitted_task->req->cache_scope);
                            SyncCoalescerStats();
                        }
                        active.push_back(std::move(slot_obj));
                    }
                    inflight_admit = nullptr;
                    inflight_admit_slot = slots.size();
                }
            }
        }

        // 3. Evict cancelled or selectively suspended slots before running the next batch step.
        for (auto it = active.begin(); it != active.end();) {
            if ((*it)->IsCancelled()) {
                const SpecTransitionSnap prev = snapshot_spec_transition((*it)->spec_transition);
                (*it)->spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kCancelled);
                record_spec_transition_delta((*it)->spec_transition, prev);
                finish_slot(**it, StopReason::kCancelled);
                it = active.erase(it);
            } else if (poll_slot_safe_point(**it)) {
                it = active.erase(it);
            } else {
                ++it;
            }
        }
        if (active.empty()) {
            worker_decode_session.Release();
            if (worker_stop.load(std::memory_order_acquire) && pending_count.load(std::memory_order_acquire) == 0) {
                break;
            }
            continue;
        }
        if (!is_aux_workload && gate_active && !worker_decode_session.active()) {
            worker_decode_session = aux_gate->EnterDecodeSession(aux_domain);
        }

#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        // Use the same owner transaction before either the single remaining
        // worker fast path or the multi-request continuous-batching path.
        if (!tree_prior.empty() && active.size() <= 4u && prefix_coalescer.HeldFollowerCount() == 0u &&
            std::all_of(active.begin(), active.end(), [](const auto& ptr) {
                return ptr->phase == BatchSlotPhase::kDecode && ptr->slot_valid &&
                       !ptr->target_gpu_sampled && !ptr->grammar_sampler && !ptr->result.stage_timings.enabled;
            }) && std::any_of(active.begin(), active.end(), [](const auto& ptr) {
                return ptr->task->req->spec_override == SpeculativeType::kAuto;
            })) {
            std::vector<TreeJob> jobs;
            jobs.reserve(active.size());
            for (auto& ptr : active) {
                auto& s = *ptr;
                jobs.push_back(TreeJob{*s.task->req, s.result, s.verify_rng, s.tree_policy, s.active_sampler,
                    s.slot_idx, s.slot_id, s.pos, s.cur_tok, &s.committed_tokens,
                    [&, item = ptr.get()] { return worker_stop.load(std::memory_order_relaxed) || item->IsCancelled(); },
                    [&, item = ptr.get()] { invalidate_slot(*item); },
                    [&, item = ptr.get()](Token t, TokenLogprobInfo&& lp, bool& keep) {
                        return emit_slot_token(*item, t, std::move(lp), keep);
                    }});
            }
            abort_requested.store(false, std::memory_order_relaxed);
            active_cancel = nullptr;
            batch_abort_fn = [&] {
                return worker_stop.load(std::memory_order_relaxed) ||
                    std::all_of(active.begin(), active.end(), [](const auto& p) { return p->IsCancelled(); });
            };
            const bool handled = TryTreeBatch(jobs, n_vocab, n_ctx);
            batch_abort_fn = nullptr;
            if (handled) {
                for (std::size_t j = 0; j < jobs.size(); ++j) {
                    if (jobs[j].stop) {
                        if (*jobs[j].stop == StopReason::kCancelled) {
                            const SpecTransitionSnap prev = snapshot_spec_transition(active[j]->spec_transition);
                            active[j]->spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kCancelled);
                            record_spec_transition_delta(active[j]->spec_transition, prev);
                        } else if (jobs.size() > 1u) {
                            const SpecTransitionSnap prev = snapshot_spec_transition(active[j]->spec_transition);
                            active[j]->spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kMultiRequestBatch);
                            record_spec_transition_delta(active[j]->spec_transition, prev);
                        }
                        finish_slot(*active[j], *jobs[j].stop);
                    } else {
                        if (jobs.size() > 1u) {
                            const SpecTransitionSnap prev = snapshot_spec_transition(active[j]->spec_transition);
                            active[j]->spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kMultiRequestBatch);
                            record_spec_transition_delta(active[j]->spec_transition, prev);
                        }
                        active[j]->last_service_time_us = NowUs();
                    }
                }
                active.erase(std::remove_if(active.begin(), active.end(),
                                            [](const auto& p) { return p->task == nullptr; }), active.end());
                continue;
            }
        }
#endif

        // 4. Case A: Zero-overhead single-request fast path when exactly 1
        // request is active and no other request is waiting in the queue.
        if (CanUseSingleRequestFastPath(active.size(), pending_count.load(std::memory_order_acquire), false)) {
            ActiveBatchSlot& s = *active[0];
            const GenerateRequest& req = *s.task->req;

            abort_requested.store(false, std::memory_order_relaxed);
            active_cancel = nullptr;
            batch_abort_fn = [&]() -> bool {
                return worker_stop.load(std::memory_order_relaxed) || s.IsCancelled();
            };

            if (s.phase == BatchSlotPhase::kPrefill) {
                const auto n_prompt = static_cast<int64_t>(req.prompt.size());
                const auto off = static_cast<int64_t>(s.prefill_offset);
                int64_t prefill_cap = static_cast<int64_t>(step_token_budget);
                if (is_aux_workload && gate_active && aux_gate->IsDecodeActive(aux_domain)) {
                    prefill_cap = std::min<int64_t>(
                        prefill_cap,
                        std::max<int64_t>(1, static_cast<int64_t>(options.aux_gate.active_slice_max_tokens)));
                }
                int64_t step_end = std::min<int64_t>(n_prompt, off + prefill_cap);
                if (!s.planned_ckpts.empty()) {
                    step_end = static_cast<int64_t>(ClampPrefillStepToCheckpoint(
                        s.planned_ckpts, s.next_ckpt_idx, static_cast<std::size_t>(off),
                        static_cast<std::size_t>(step_end)));
                }
                const auto n = static_cast<int32_t>(step_end - off);
                BatchClear(batch);
                for (int32_t j = 0; j < n; ++j) {
                    const bool is_last = (off + j + 1 == n_prompt);
                    const bool want_logits = (cplm_head != nullptr) || is_last;
                    BatchAdd(batch, req.prompt[static_cast<std::size_t>(off + j)],
                             static_cast<llama_pos>(s.pos + j), s.slot_id, want_logits);
                }
                DecodeAwareAuxGate::DecodeStepScope fast_prefill_step_guard;
                DecodeAwareAuxGate::AuxSliceScope fast_prefill_slice_guard;
                if (gate_active) {
                    if (is_aux_workload) {
                        fast_prefill_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, batch_abort_fn);
                        if (!fast_prefill_slice_guard.acquired()) {
                            batch_abort_fn = nullptr;
                            finish_slot(s, StopReason::kCancelled);
                            active.clear();
                            continue;
                        }
                    } else {
                        fast_prefill_step_guard = aux_gate->EnterDecodeStep(aux_domain_handle);
                    }
                }
                auto decode_start = Clock::now();
                Status decode_err;
                int32_t rc = 0;
                bool mtp_prefill_ok = true;
                {
                    ScopedGgmlCudaStreamPriority cuda_prio_guard(exec_stream_prio);
                    rc = DecodeMainContext(batch, GraphEvalKind::kPrefill, &decode_err);
                    while (rc == 1 && evict_one_idle_slot()) {
                        abort_requested.store(false, std::memory_order_relaxed);
                        decode_start = Clock::now();
                        rc = DecodeMainContext(batch, GraphEvalKind::kPrefill, &decode_err);
                    }
#if defined(SONDER_LLAMACPP_HAS_MTP)
                    if (rc == 0 && s.mtp_enabled && !MtpProcessPrefill(batch, s.slot_id)) {
                        mtp_prefill_ok = false;
                    }
                    SyncContextForAuxGate(ctx, &fast_prefill_step_guard, &fast_prefill_slice_guard,
                                          s.mtp_enabled ? ctx_dft : nullptr);
#else
                    SyncContextForAuxGate(ctx, &fast_prefill_step_guard, &fast_prefill_slice_guard);
#endif
                }
                fast_prefill_step_guard.Release();
                fast_prefill_slice_guard.Release();
                const double prefill_decode_ms = MsSince(decode_start);
                batch_abort_fn = nullptr;
                active_cancel = nullptr;
                if (rc != 0) {
                    if (!RecoverOrInvalidateAfterDecodeFailure(
                            owner.load(std::memory_order_acquire), rc,
                            [&] { return llama_memory_seq_rm(mem, s.slot_id, static_cast<llama_pos>(s.pos), -1); },
                            [&] { ClearHostPrefixCaches(); })) {
                        invalidate_slot(s);
                    }
                    if (rc == 2) {
                        finish_slot(s, StopReason::kCancelled);
                    } else if (rc == 1) {
                        finish_slot(s, StopReason::kContextFull);
                    } else {
                        s.result.status = !decode_err.ok()
                                              ? std::move(decode_err)
                                              : Status::Error(ErrorCode::kDecodeFailed,
                                                              "llama_decode failed during prefill (rc=" +
                                                                  std::to_string(rc) + ")");
                        finish_slot(s, StopReason::kError);
                    }
                    active.clear();
                    continue;
                }
                step_cost_estimator.Observe(
                    StepCostObservation{0, n, std::max<std::int64_t>(0, s.pos), prefill_decode_ms});
                {
                    std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
                    RecordStepCostEstimatorSnapshotLocked();
                }
                s.last_service_time_us = NowUs();
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (!mtp_prefill_ok) {
                    if (HasBoundDeviceFault()) ClearHostPrefixCaches();
                    invalidate_slot(s);
                    if (s.IsCancelled()) {
                        finish_slot(s, StopReason::kCancelled);
                    } else {
                        s.result.status = Status::Error(ErrorCode::kDecodeFailed, "MTP draft context prefill sync failed");
                        finish_slot(s, StopReason::kError);
                    }
                    active.clear();
                    continue;
                }
                if (!s.mtp_enabled) {
                    mark_slot_mtp_drifted(s);
                }
#endif
                if (s.slot_idx < slots.size()) {
                    auto& stoks = slots[s.slot_idx].tokens;
                    stoks.insert(stoks.end(), req.prompt.begin() + off, req.prompt.begin() + step_end);
                }
                if (cplm_head != nullptr && s.slot_valid) {
                    std::string cplm_err;
                    if (!SyncCplmPrefillChunk(
                            s.slot_idx, 0, n,
                            std::span<const Token>(req.prompt.data() + off, static_cast<std::size_t>(n)),
                            &cplm_err)) {
                        invalidate_slot(s);
                        s.result.status = Status::Error(ErrorCode::kDecodeFailed, "CPLM prefill sync failed: " + cplm_err);
                        finish_slot(s, StopReason::kError);
                        active.clear();
                        continue;
                    }
                }
                s.committed_tokens.insert(s.committed_tokens.end(), req.prompt.begin() + off,
                                          req.prompt.begin() + step_end);
                s.result.prompt_tokens += n;
                s.pos += n;
                AdvanceSwaSlot(s.slot_idx, mem, s.slot_id, static_cast<std::uint64_t>(s.pos));
                s.prefill_offset = static_cast<std::size_t>(step_end);
                if (prefix_coalescer.IsEnabled() && s.slot_valid) {
                    const auto published = prefix_coalescer.OnProducerProgress(s.slot_idx, s.prefill_offset);
                    apply_coalesce_releases(published);
                }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                if (ShouldCaptureAtOffset(s.planned_ckpts, s.next_ckpt_idx, s.prefill_offset) && s.slot_valid) {
                    CapturePartialCheckpoint(s.slot_idx, s.slot_id, static_cast<std::size_t>(s.pos));
                }
#endif
                if (step_end == n_prompt) {
                    s.prefill_done = true;
                    s.result.prefill_ms = MsSince(s.prefill_start);
                    if (!s.no_cache_retain && s.result.prompt_tokens > 0 && s.result.prefill_ms > 0.0) {
                        radix_cache.ObservePrefill(static_cast<std::size_t>(s.result.prompt_tokens),
                                                   s.result.prefill_ms);
                    }
                    Emit(TelemetryKind::kPrefillDone, s.result.prompt_tokens, s.result.prefill_ms);
                    s.decode_start = Clock::now();
                    if (req.max_new_tokens == 0) {
                        finish_slot(s, StopReason::kMaxTokens);
                        active.clear();
                        continue;
                    }
                    const auto first_start = Clock::now();
                    TokenLogprobInfo first_lp;
                    const bool first_want_cands = ShouldCollectTelemetryCandidates(
                        req.sampling, s.telemetry_token_ordinal, s.telemetry_candidates_emitted);
                    const Token first_tok = SampleTokenAt(
                        batch.n_tokens - 1, req.sampling, s.active_sampler, s.grammar_sampler.get(),
                        s.target_gpu_sampled, n_vocab,
                        (cplm_head != nullptr || req.sampling.compute_logprobs || req.sampling.telemetry_top_k > 0)
                            ? &first_lp
                            : nullptr,
                        first_want_cands, s.slot_idx, std::nullopt);
                    if (first_tok == LLAMA_TOKEN_NULL) {
                        const std::string msg = last_cplm_error.empty()
                                                    ? "sampler produced no valid token (grammar deadlock)"
                                                    : ("CPLM sampling failed: " + last_cplm_error);
                        s.result.status = Status::Error(ErrorCode::kDecodeFailed, msg);
                        finish_slot(s, StopReason::kError);
                        active.clear();
                        continue;
                    }
                    if (llama_vocab_is_eog(vocab, first_tok)) {
                        finish_slot(s, StopReason::kEndOfGeneration);
                        active.clear();
                        continue;
                    }
                    bool keep_going = true;
                    if (Status st = emit_slot_token(s, first_tok, std::move(first_lp), keep_going); !st.ok()) {
                        s.result.status = std::move(st);
                        finish_slot(s, StopReason::kError);
                        active.clear();
                        continue;
                    }
                    if (!keep_going) {
                        finish_slot(s, StopReason::kCancelled);
                        active.clear();
                        continue;
                    }
                    Emit(TelemetryKind::kTokenDecoded, 1, MsSince(first_start));
                    if (s.result.generated_tokens >= req.max_new_tokens) {
                        finish_slot(s, StopReason::kMaxTokens);
                        active.clear();
                        continue;
                    }
                    if (s.pos >= n_ctx) {
                        finish_slot(s, StopReason::kContextFull);
                        active.clear();
                        continue;
                    }
                    s.cur_tok = first_tok;
                    s.phase = BatchSlotPhase::kDecode;
                }
                continue;
            }

            // Single-request fast-path decode step (with safe post-batch
            // reactivation and full per-slot isolated speculation!).
            if (s.spec_transition.suspended_for_batch()) {
                SpeculationReactivationInput rin;
                rin.active_count = active.size();
                rin.pending_count = pending_count.load(std::memory_order_acquire);
                rin.pending_exclusive = pending_exclusive_count.load(std::memory_order_acquire) > 0;
                rin.cancelled = s.IsCancelled();
                rin.in_decode_phase = (s.phase == BatchSlotPhase::kDecode);
                rin.slot_valid = s.slot_valid;
                rin.remaining_max_tokens =
                    static_cast<std::int64_t>(req.max_new_tokens) - static_cast<std::int64_t>(s.result.generated_tokens);
                rin.remaining_ctx_tokens = n_ctx - s.pos;
                rin.target_pos = s.pos;
                rin.committed_history_len = s.committed_tokens.size();
                rin.history_matches_target_pos =
                    s.slot_valid && s.pos > 0 && s.committed_tokens.size() == static_cast<std::size_t>(s.pos);
                rin.mtp_readiness = build_mtp_readiness(s);

                const SpecTransitionSnap prev = snapshot_spec_transition(s.spec_transition);
                const SpeculationTransitionDecision dec =
                    s.spec_transition.EvaluateSingleRequestStep(rin, reactivation_policy);
                const std::uint32_t step_low = s.spec_transition.low_concurrency_steps();
                if (!dec.should_reactivate &&
                    (dec.block_reason == SpecSuspendReason::kMultiRequestBatch ||
                     dec.block_reason == SpecSuspendReason::kPendingRequest ||
                     dec.block_reason == SpecSuspendReason::kExclusivePending ||
                     dec.block_reason == SpecSuspendReason::kCancelled)) {
                    s.spec_transition.NoteConcurrencyDisruption(dec.block_reason);
                }
                if (dec.should_reactivate) {
                    bool ready_ok = true;
                    if (dec.requires_history_rebuild) {
                        ready_ok = rebuild_slot_history_drafter(s, dec.target_mode, dec.enable_hybrid_suffix);
                    }
                    if (ready_ok) {
                        s.spec_transition.CommitReactivation(dec);
                        record_spec_transition_delta(s.spec_transition, prev, /*count_perm_disable=*/true, step_low);
                        sync_slot_flags_from_transition(s);
                        s.adaptive_ctrl.Reset(s.effective_draft_max);
                        s.result.spec_transitioned_during_request = true;
                        s.result.effective_draft_limit = s.effective_draft_max;
                        if (s.mtp_enabled) {
                            s.result.effective_spec_method = s.hybrid_suffix_enabled ? "draft-mtp+suffix" : "draft-mtp";
                            s.result.draft_identity = s.hybrid_suffix_enabled ? "mtp:native+suffix" : "mtp:native";
                            s.result.spec_fallback_reason = load_spec_fallback_reason;
                        } else if (s.suffix_enabled) {
                            s.result.effective_spec_method = "suffix";
                            s.result.draft_identity = "suffix";
                            s.result.spec_fallback_reason =
                                (s.spec_transition.configured_mode() == SlotSpecMode::kDraftMtp)
                                    ? "mtp_drifted_fallback_suffix"
                                    : load_spec_fallback_reason;
                        } else if (s.ngram_mod_enabled) {
                            s.result.effective_spec_method = "ngram-mod";
                            s.result.draft_identity = "ngram-mod";
                            s.result.spec_fallback_reason = load_spec_fallback_reason;
                        } else if (s.ngram_short_enabled) {
                            s.result.effective_spec_method = "ngram";
                            s.result.draft_identity = "ngram";
                            s.result.spec_fallback_reason = load_spec_fallback_reason;
                        }
                    } else {
                        record_spec_transition_delta(s.spec_transition, prev);
                    }
                } else {
                    record_spec_transition_delta(s.spec_transition, prev);
                }
            } else if (!s.spec_initialized && s.spec_transition.active_mode() != SlotSpecMode::kNone) {
                const SlotSpecMode cur_mode = s.spec_transition.active_mode();
                if (IsHistoryBasedSpecMode(cur_mode) || s.hybrid_suffix_enabled) {
                    (void)rebuild_slot_history_drafter(s, cur_mode, s.hybrid_suffix_enabled);
                } else {
                    s.spec_initialized = true;
                }
            }

            const auto step_start = Clock::now();
            const int64_t rem_gen =
                static_cast<int64_t>(req.max_new_tokens) - static_cast<int64_t>(s.result.generated_tokens);
            const int64_t max_k = std::min<int64_t>(
                {rem_gen - 1, n_ctx - s.pos - 1, static_cast<int64_t>(step_token_budget) - 1});

            auto& draft_tokens = s.draft_tokens;
            auto& accepted_tokens = s.accepted_tokens;
            auto& accepted_lps = s.accepted_lps;
            draft_tokens.clear();
            bool step_used_suffix = false;
            (void)DrainPendingSuffixReset();
            const BoundedSuffixAutomaton* shared_ring =
                (suffix_matcher != nullptr) ? &suffix_matcher->session_ring() : nullptr;
            const bool slot_stage_prof = s.result.stage_timings.enabled;
            const bool slot_spec_active =
                s.mtp_enabled || s.suffix_enabled || s.ngram_mod_enabled || s.ngram_short_enabled;
            const Clock::time_point draft_start =
                (slot_stage_prof && slot_spec_active && max_k > 0) ? Clock::now() : Clock::time_point{};

            DecodeAwareAuxGate::DecodeStepScope fast_dec_step_guard;
            DecodeAwareAuxGate::AuxSliceScope fast_dec_slice_guard;
            if (gate_active) {
                if (is_aux_workload) {
                    fast_dec_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, batch_abort_fn);
                    if (!fast_dec_slice_guard.acquired()) {
                        batch_abort_fn = nullptr;
                        const SpecTransitionSnap prev = snapshot_spec_transition(s.spec_transition);
                        s.spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kCancelled);
                        record_spec_transition_delta(s.spec_transition, prev);
                        finish_slot(s, StopReason::kCancelled);
                        active.clear();
                        continue;
                    }
                } else {
                    fast_dec_step_guard = aux_gate->EnterDecodeStep(aux_domain_handle);
                }
            }
            std::optional<ScopedGgmlCudaStreamPriority> fast_dec_prio_guard(std::in_place, exec_stream_prio);

            if (max_k > 0) {
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (s.mtp_enabled) {
                    if (s.hybrid_suffix_enabled && s.local_suffix_matcher != nullptr &&
                        (architecture != sonder::inference::ModelArchitecture::hybrid || can_hybrid_spec_ckpt ||
                         rs_cap >= SuffixMatcher::kHybridMtpMinBurstDraft)) {
                        if (s.local_suffix_matcher->paused()) {
                            s.local_suffix_matcher->NoteSkippedStep();
                        } else {
                            const std::size_t hybrid_cap =
                                (architecture == sonder::inference::ModelArchitecture::hybrid && !can_hybrid_spec_ckpt)
                                    ? std::min<std::size_t>(static_cast<std::size_t>(max_k), static_cast<std::size_t>(rs_cap))
                                    : static_cast<std::size_t>(max_k);
                            SuffixMatchResult burst = s.local_suffix_matcher->TryHybridMtpBurstForCurrent(
                                s.cur_tok, hybrid_cap, shared_ring);
                            if (!burst.draft.empty()) {
                                draft_tokens = std::move(burst.draft);
                                for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                                    if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                                        draft_tokens.resize(j + 1);
                                        break;
                                    }
                                }
                                step_used_suffix = !draft_tokens.empty();
                            }
                        }
                    }
                    if (!step_used_suffix) {
                        const auto k_lim = static_cast<int32_t>(std::min<int64_t>(max_k, s.effective_draft_max));
                        if (!MtpDraft(s.slot_id, s.cur_tok, s.pos, k_lim, draft_tokens, s.task->req->spec_p_min)) {
                            active_cancel = nullptr;
                            if (s.IsCancelled()) {
                                SyncContextForAuxGate(ctx, &fast_dec_step_guard, &fast_dec_slice_guard, ctx_dft);
                                fast_dec_prio_guard.reset();
                                fast_dec_step_guard.Release();
                                fast_dec_slice_guard.Release();
                                batch_abort_fn = nullptr;
                                finish_slot(s, StopReason::kCancelled);
                                active.clear();
                                continue;
                            }
                            if (HasBoundDeviceFault()) {
                                ClearHostPrefixCaches();
                                invalidate_slot(s);
                                s.result.status = Status::Error(ErrorCode::kDecodeFailed, "MTP draft decode device fault");
                                finish_slot(s, StopReason::kError);
                                active.clear();
                                continue;
                            }
                            const SpecTransitionSnap prev = snapshot_spec_transition(s.spec_transition);
                            s.spec_transition.MarkMtpRuntimeFailure();
                            s.spec_transition.MarkSlotInvalidated();
                            record_spec_transition_delta(s.spec_transition, prev);
                            sync_slot_flags_from_transition(s);
                            s.local_matcher_synced = s.local_matcher_synced && s.spec_transition.history_synced();
                            s.result.spec_transitioned_during_request = true;
                            s.result.effective_spec_method = "none";
                            s.result.effective_draft_limit = 0;
                            s.result.spec_fallback_reason = "draft_sync_failed";
                            s.slot_valid = false;
                            s.committed_tokens.clear();
                            if (s.slot_idx < slots.size()) {
                                slots[s.slot_idx].tokens.clear();
                                slots[s.slot_idx].session_key.clear();
                                if (!slots[s.slot_idx].active) slots[s.slot_idx].owner_tag.clear();
                            }
                            mark_slot_mtp_drifted(s);
                            ClearSlotCheckpoints(s.slot_idx);
                            draft_tokens.clear();
                        }
                    }
                } else
#endif
                if (s.suffix_enabled && s.local_suffix_matcher != nullptr) {
                    if (s.local_suffix_matcher->paused()) {
                        s.local_suffix_matcher->NoteSkippedStep();
                    } else {
                        const auto k_lim = static_cast<std::size_t>(std::min<int64_t>(max_k, s.effective_draft_max));
                        SuffixMatchResult m = s.local_suffix_matcher->DraftForCurrent(
                            s.cur_tok, k_lim, SuffixMatcher::kDefaultMinMatchLen, shared_ring);
                        if (!m.draft.empty()) {
                            draft_tokens = std::move(m.draft);
                            for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                                if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                                    draft_tokens.resize(j + 1);
                                    break;
                                }
                            }
                            step_used_suffix = !draft_tokens.empty();
                        }
                    }
                } else if (s.ngram_mod_enabled && ngram_mod != nullptr) {
                    const auto k_lim = static_cast<std::size_t>(std::min<int64_t>(max_k, s.effective_draft_max));
                    ngram_mod->Draft(s.committed_tokens, s.cur_tok, k_lim, draft_tokens);
                    for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                        if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                            draft_tokens.resize(j + 1);
                            break;
                        }
                    }
                } else if (s.ngram_short_enabled && s.local_ngram_matcher != nullptr) {
                    const int32_t ctrl_len = s.adaptive_ctrl.NextDraftLength();
                    if (ctrl_len > 0) {
                        s.committed_tokens.push_back(s.cur_tok);
                        const auto k_lim = static_cast<std::size_t>(std::min<int64_t>(max_k, ctrl_len));
                        s.local_ngram_matcher->Draft(s.committed_tokens, k_lim, draft_tokens);
                        s.committed_tokens.pop_back();
                        for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                            if (llama_vocab_is_eog(vocab, draft_tokens[j])) {
                                draft_tokens.resize(j + 1);
                                break;
                            }
                        }
                    } else {
                        s.adaptive_ctrl.NoteSkippedStep();
                    }
                }
            }
            if (slot_stage_prof && slot_spec_active && max_k > 0) {
                add_stage_ms(s.result.stage_timings.draft_ms, MsSince(draft_start));
            }

            [[maybe_unused]] bool have_spec_ckpt = false;
            if (cplm_head != nullptr) {
                draft_tokens.clear();
                step_used_suffix = false;
            }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
            if (!draft_tokens.empty() && architecture == sonder::inference::ModelArchitecture::hybrid &&
                draft_tokens.size() > static_cast<std::size_t>(rs_cap)) {
                const llama_state_seq_flags flags = PartialCheckpointFlags();
                const std::size_t sz = flags != 0 ? llama_state_seq_get_size_ext(ctx, s.slot_id, flags) : 0;
                if (sz > 0 && sz <= kMaxPartialCheckpointBytes) {
                    if (spec_ckpt_buf.size() < sz) spec_ckpt_buf.resize(sz);
                    const std::size_t written =
                        TryStateSeqGetDataExt(ctx, spec_ckpt_buf.data(), sz, s.slot_id, flags);
                    if (written > 0 && written <= sz) {
                        spec_ckpt_size = written;
                        have_spec_ckpt = true;
                    }
                }
                if (!have_spec_ckpt) {
                    draft_tokens.clear();
                    step_used_suffix = false;
                }
            }
#endif

            BatchClear(batch);
            BatchAdd(batch, s.cur_tok, static_cast<llama_pos>(s.pos), s.slot_id, /*logits=*/true);
            for (std::size_t j = 0; j < draft_tokens.size(); ++j) {
                BatchAdd(batch, draft_tokens[j], static_cast<llama_pos>(s.pos + 1 + static_cast<int64_t>(j)), s.slot_id,
                         /*logits=*/true);
            }

            auto decode_start = Clock::now();
            Status decode_err;
            int32_t rc = DecodeMainContext(batch, GraphEvalKind::kDecode, &decode_err);
            while (rc == 1 && evict_one_idle_slot()) {
                abort_requested.store(false, std::memory_order_relaxed);
                decode_start = Clock::now();
                rc = DecodeMainContext(batch, GraphEvalKind::kDecode, &decode_err);
            }
            const bool fast_sample_sync_single = (rc == 0 && draft_tokens.empty() && !s.mtp_enabled);
            Token fast_presampled_tok = LLAMA_TOKEN_NULL;
            TokenLogprobInfo fast_presampled_lp;
            if (fast_sample_sync_single) {
                const Clock::time_point samp_start = slot_stage_prof ? Clock::now() : Clock::time_point{};
                const bool step_want_cands = ShouldCollectTelemetryCandidates(
                    req.sampling, s.telemetry_token_ordinal, s.telemetry_candidates_emitted);
                fast_presampled_tok = SampleTokenAt(
                    0, req.sampling, s.active_sampler, s.grammar_sampler.get(), s.target_gpu_sampled, n_vocab,
                    (cplm_head != nullptr || req.sampling.compute_logprobs || req.sampling.telemetry_top_k > 0)
                        ? &fast_presampled_lp
                        : nullptr,
                    step_want_cands, s.slot_idx, s.cur_tok);
                if (slot_stage_prof) {
                    add_stage_ms(s.result.stage_timings.sampling_ms, MsSince(samp_start));
                }
                RecordContextAlreadySyncedForAuxGate(&fast_dec_step_guard, &fast_dec_slice_guard);
            } else {
#if defined(SONDER_LLAMACPP_HAS_MTP)
                SyncContextForAuxGate(ctx, &fast_dec_step_guard, &fast_dec_slice_guard,
                                      s.mtp_enabled ? ctx_dft : nullptr);
#else
                SyncContextForAuxGate(ctx, &fast_dec_step_guard, &fast_dec_slice_guard);
#endif
            }
            fast_dec_prio_guard.reset();
            fast_dec_step_guard.Release();
            fast_dec_slice_guard.Release();
            const double decode_call_ms = MsSince(decode_start);
            if (slot_stage_prof && !draft_tokens.empty()) {
                add_stage_ms(s.result.stage_timings.verify_ms, decode_call_ms);
            }
            batch_abort_fn = nullptr;
            active_cancel = nullptr;
            if (rc != 0) {
                const bool rolled_back = RecoverOrInvalidateAfterDecodeFailure(
                    owner.load(std::memory_order_acquire), rc,
                    [&] {
                        bool ok = CheckSwaRollback(s.slot_idx, mem, s.slot_id, static_cast<std::uint64_t>(s.pos)) &&
                                  llama_memory_seq_rm(mem, s.slot_id, static_cast<llama_pos>(s.pos), -1);
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                        if (!ok && have_spec_ckpt && !swa_compact_active) {
                            const llama_state_seq_flags flags = PartialCheckpointFlags();
                            const std::size_t read = TryStateSeqSetDataExt(ctx, spec_ckpt_buf.data(),
                                                                                  spec_ckpt_size, s.slot_id, flags);
                            ok = (read > 0) && llama_memory_seq_rm(mem, s.slot_id, static_cast<llama_pos>(s.pos), -1);
                        }
#endif
                        return ok;
                    },
                    [&] { ClearHostPrefixCaches(); });
                if (!rolled_back) invalidate_slot(s);
                if (rc == 2) {
                    finish_slot(s, StopReason::kCancelled);
                } else if (rc == 1) {
                    finish_slot(s, StopReason::kContextFull);
                } else {
                    s.result.status = !decode_err.ok()
                                          ? std::move(decode_err)
                                          : Status::Error(ErrorCode::kDecodeFailed,
                                                          "llama_decode failed (rc=" + std::to_string(rc) + ")");
                    finish_slot(s, StopReason::kError);
                }
                active.clear();
                continue;
            }
            if (draft_tokens.empty()) {
                step_cost_estimator.Observe(
                    StepCostObservation{1, 0, std::max<std::int64_t>(0, s.pos), decode_call_ms});
                {
                    std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
                    RecordStepCostEstimatorSnapshotLocked();
                }
            }
            s.last_service_time_us = NowUs();

            if (draft_tokens.empty()) {
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (s.mtp_enabled && !MtpCommitVerified(batch, s.slot_id, 0)) {
                    if (HasBoundDeviceFault()) ClearHostPrefixCaches();
                    invalidate_slot(s);
                    s.result.status = Status::Error(ErrorCode::kDecodeFailed, "MTP draft context sync failed");
                    finish_slot(s, StopReason::kError);
                    active.clear();
                    continue;
                }
                if (!s.mtp_enabled) {
                    mark_slot_mtp_drifted(s);
                }
#endif
                if (s.slot_valid && s.slot_idx < slots.size()) slots[s.slot_idx].tokens.push_back(s.cur_tok);
                s.committed_tokens.push_back(s.cur_tok);
                if ((s.suffix_enabled || s.hybrid_suffix_enabled) && s.local_suffix_matcher != nullptr) {
                    s.local_suffix_matcher->CommitToken(s.cur_tok);
                    s.local_suffix_matcher->ObserveBaselineStep(decode_call_ms, 1u);
                    RecordSuffixCostSnapshot(s.local_suffix_matcher.get());
                }
                if (s.ngram_mod_enabled && ngram_mod != nullptr) {
                    s.ngram_indexed = ngram_mod->IndexRange(s.committed_tokens, s.ngram_indexed, s.committed_tokens.size());
                } else if (s.ngram_short_enabled && s.local_ngram_matcher != nullptr) {
                    s.local_ngram_matcher->IndexRange(s.committed_tokens, s.ngram_indexed, s.committed_tokens.size());
                    s.ngram_indexed = s.committed_tokens.size();
                }
                ++s.pos;
                AdvanceSwaSlot(s.slot_idx, mem, s.slot_id, static_cast<std::uint64_t>(s.pos));

                TokenLogprobInfo step_lp;
                Token next_tok = LLAMA_TOKEN_NULL;
                if (fast_sample_sync_single) {
                    step_lp = std::move(fast_presampled_lp);
                    next_tok = fast_presampled_tok;
                } else {
                    const Clock::time_point samp_start = slot_stage_prof ? Clock::now() : Clock::time_point{};
                    const bool step_want_cands = ShouldCollectTelemetryCandidates(
                        req.sampling, s.telemetry_token_ordinal, s.telemetry_candidates_emitted);
                    next_tok = SampleTokenAt(
                        0, req.sampling, s.active_sampler, s.grammar_sampler.get(), s.target_gpu_sampled, n_vocab,
                        (cplm_head != nullptr || req.sampling.compute_logprobs || req.sampling.telemetry_top_k > 0)
                            ? &step_lp
                            : nullptr,
                        step_want_cands, s.slot_idx, s.cur_tok);
                    if (slot_stage_prof) {
                        add_stage_ms(s.result.stage_timings.sampling_ms, MsSince(samp_start));
                    }
                }
                if (next_tok == LLAMA_TOKEN_NULL) {
                    const std::string msg = last_cplm_error.empty()
                                                ? "sampler produced no valid token (grammar deadlock)"
                                                : ("CPLM sampling failed: " + last_cplm_error);
                    s.result.status = Status::Error(ErrorCode::kDecodeFailed, msg);
                    finish_slot(s, StopReason::kError);
                    active.clear();
                    continue;
                }
                if (llama_vocab_is_eog(vocab, next_tok)) {
                    finish_slot(s, StopReason::kEndOfGeneration);
                    active.clear();
                    continue;
                }
                bool keep_going = true;
                if (Status st = emit_slot_token(s, next_tok, std::move(step_lp), keep_going); !st.ok()) {
                    s.result.status = std::move(st);
                    finish_slot(s, StopReason::kError);
                    active.clear();
                    continue;
                }
                if (!keep_going) {
                    finish_slot(s, StopReason::kCancelled);
                    active.clear();
                    continue;
                }
                Emit(TelemetryKind::kTokenDecoded, 1, MsSince(step_start));
                if (s.result.generated_tokens >= req.max_new_tokens) {
                    if (s.ngram_mod_enabled) s.committed_tokens.push_back(next_tok);
                    if ((s.suffix_enabled || s.hybrid_suffix_enabled) && s.local_suffix_matcher != nullptr) {
                        s.local_suffix_matcher->CommitToken(next_tok);
                    }
                    finish_slot(s, StopReason::kMaxTokens);
                    active.clear();
                    continue;
                }
                if (s.pos >= n_ctx) {
                    finish_slot(s, StopReason::kContextFull);
                    active.clear();
                    continue;
                }
                s.cur_tok = next_tok;
                continue;
            }

            // Speculative verification on single-request fast path.
            const std::size_t k = draft_tokens.size();
            const Token step_base_tok = s.cur_tok;
            s.result.draft_tokens += static_cast<std::int32_t>(k);
            std::size_t n_accepted = 0;
            const std::span<const std::vector<double>> no_proposal_dists{};
            const Clock::time_point spec_samp_start = slot_stage_prof ? Clock::now() : Clock::time_point{};
            const bool sample_deadlock = !VerifySpeculativeBatch(
                draft_tokens, no_proposal_dists, req.sampling, s.active_sampler, s.grammar_sampler.get(),
                s.target_gpu_sampled, n_vocab, s.verify_rng, accepted_tokens, accepted_lps, n_accepted, s.result,
                s.telemetry_token_ordinal, s.telemetry_candidates_emitted);
            if (slot_stage_prof) {
                add_stage_ms(s.result.stage_timings.sampling_ms, MsSince(spec_samp_start));
            }
            if (sample_deadlock) {
                invalidate_slot(s);
                s.result.status =
                    Status::Error(ErrorCode::kDecodeFailed, "sampler produced no valid token (grammar deadlock)");
                finish_slot(s, StopReason::kError);
                active.clear();
                continue;
            }
            s.result.draft_accepted_tokens += static_cast<std::int32_t>(n_accepted);
            if (step_used_suffix && s.local_suffix_matcher != nullptr) {
                s.local_suffix_matcher->ObserveWithCost(k, n_accepted, decode_call_ms, accepted_tokens.size());
                RecordSuffixCostSnapshot(s.local_suffix_matcher.get());
            } else if (s.ngram_mod_enabled && ngram_mod != nullptr) {
                if (ngram_mod->Observe(k, n_accepted)) s.ngram_indexed = 0;
                const std::size_t cap_now = std::clamp<std::size_t>(
                    ngram_mod->current_draft_cap(), ngram_mod->n_min(), ngram_mod->n_max());
                ngram_mod_last_draft_cap.store(cap_now, std::memory_order_relaxed);
                ngram_mod_cap_present.store(true, std::memory_order_release);
            } else if (s.ngram_short_enabled) {
                s.adaptive_ctrl.Observe(static_cast<std::int32_t>(k), static_cast<std::int32_t>(n_accepted));
            }

            if (s.slot_valid && s.slot_idx < slots.size()) slots[s.slot_idx].tokens.push_back(step_base_tok);
            s.committed_tokens.push_back(step_base_tok);
            if ((s.suffix_enabled || s.hybrid_suffix_enabled) && s.local_suffix_matcher != nullptr) {
                s.local_suffix_matcher->CommitToken(step_base_tok);
            }

            int64_t new_pos = s.pos + 1;
            std::size_t committed_drafts = 0;
            auto rollback_rejected = [&](int64_t keep_pos, std::size_t keep_drafts) -> bool {
                const Clock::time_point rb_start = slot_stage_prof ? Clock::now() : Clock::time_point{};
                auto finish_rb = [&](bool ok) {
                    if (slot_stage_prof) {
                        add_stage_ms(s.result.stage_timings.rollback_ms, MsSince(rb_start));
                    }
                    return ok;
                };
#if defined(SONDER_LLAMACPP_HAS_MTP)
                if (s.mtp_enabled && !MtpCommitVerified(batch, s.slot_id, static_cast<int32_t>(keep_drafts))) {
                    if (HasBoundDeviceFault()) ClearHostPrefixCaches();
                    invalidate_slot(s);
                    return finish_rb(false);
                }
                if (!s.mtp_enabled) {
                    mark_slot_mtp_drifted(s);
                }
#endif
                const SlotKvRollbackRange rb = ComputeSlotRollbackRange(s.slot_id, s.pos, k, keep_drafts);
                if (!rb.valid) {
                    invalidate_slot(s);
                    return finish_rb(false);
                }
                AdvanceSwaSlot(s.slot_idx, mem, s.slot_id, static_cast<std::uint64_t>(rb.batch_end_pos));
                if (rb.needs_rollback || keep_pos < rb.batch_end_pos) {
                    const int64_t rm_pos = std::min(keep_pos, rb.rm_from_pos);
                    const bool swa_ok =
                        CheckSwaRollback(s.slot_idx, mem, s.slot_id, static_cast<std::uint64_t>(rm_pos));
                    if (!swa_ok || !llama_memory_seq_rm(mem, s.slot_id, static_cast<llama_pos>(rm_pos), -1)) {
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                        if (have_spec_ckpt && !swa_compact_active) {
                            const llama_state_seq_flags flags = PartialCheckpointFlags();
                            const std::size_t read = TryStateSeqSetDataExt(ctx, spec_ckpt_buf.data(),
                                                                           spec_ckpt_size, s.slot_id, flags);
                            if (read == 0 || !llama_memory_seq_rm(mem, s.slot_id, static_cast<llama_pos>(s.pos), -1)) {
                                invalidate_slot(s);
                                return finish_rb(false);
                            }
                            BatchClear(batch);
                            BatchAdd(batch, step_base_tok, static_cast<llama_pos>(s.pos), s.slot_id, /*logits=*/false);
                            for (std::size_t j = 0; j < keep_drafts; ++j) {
                                BatchAdd(batch, draft_tokens[j],
                                         static_cast<llama_pos>(s.pos + 1 + static_cast<int64_t>(j)), s.slot_id,
                                         /*logits=*/false);
                            }
                            DecodeAwareAuxGate::DecodeStepScope rb_step_guard;
                            DecodeAwareAuxGate::AuxSliceScope rb_slice_guard;
                            if (gate_active) {
                                if (is_aux_workload) {
                                    rb_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, [&]() {
                                        return worker_stop.load(std::memory_order_relaxed) || s.IsCancelled();
                                    });
                                    if (!rb_slice_guard.acquired()) {
                                        invalidate_slot(s);
                                        return finish_rb(false);
                                    }
                                } else {
                                    rb_step_guard = aux_gate->EnterDecodeStep(aux_domain);
                                }
                            }
                            int32_t rb_rc = 0;
                            {
                                ScopedGgmlCudaStreamPriority cuda_prio_guard(exec_stream_prio);
                                rb_rc = DecodeMainContext(batch, GraphEvalKind::kDecode);
                                SyncContextForAuxGate(ctx, &rb_step_guard, &rb_slice_guard);
                            }
                            rb_step_guard.Release();
                            rb_slice_guard.Release();
                            if (rb_rc != 0) {
                                if (HasBoundDeviceFault() &&
                                    (ClassifyDecodeStatus(rb_rc) != DeviceFaultReason::kNone)) {
                                    ClearHostPrefixCaches();
                                }
                                invalidate_slot(s);
                                return finish_rb(false);
                            }
                            return finish_rb(true);
                        }
#else
                        (void)step_base_tok;
                        (void)keep_drafts;
#endif
                        invalidate_slot(s);
                        return finish_rb(false);
                    }
                }
                return finish_rb(true);
            };

            bool slot_finished = false;
            for (std::size_t m = 0; m < accepted_tokens.size(); ++m) {
                const Token tok = accepted_tokens[m];
                const bool is_bonus = (m == n_accepted);
                if (llama_vocab_is_eog(vocab, tok)) {
                    (void)rollback_rejected(new_pos, committed_drafts);
                    if (m > 0) {
                        Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(m), MsSince(step_start));
                    }
                    finish_slot(s, StopReason::kEndOfGeneration);
                    slot_finished = true;
                    break;
                }
                bool keep_going = true;
                if (Status st = emit_slot_token(s, tok, std::move(accepted_lps[m]), keep_going); !st.ok()) {
                    (void)rollback_rejected(new_pos, committed_drafts);
                    s.result.status = std::move(st);
                    finish_slot(s, StopReason::kError);
                    slot_finished = true;
                    break;
                }
                if (!is_bonus) {
                    if (s.slot_valid && s.slot_idx < slots.size()) slots[s.slot_idx].tokens.push_back(tok);
                    s.committed_tokens.push_back(tok);
                    if ((s.suffix_enabled || s.hybrid_suffix_enabled) && s.local_suffix_matcher != nullptr) {
                        s.local_suffix_matcher->CommitToken(tok);
                    }
                    ++new_pos;
                    ++committed_drafts;
                }
                if (!keep_going || s.IsCancelled()) {
                    (void)rollback_rejected(new_pos, committed_drafts);
                    finish_slot(s, StopReason::kCancelled);
                    slot_finished = true;
                    break;
                }
                if (s.result.generated_tokens >= req.max_new_tokens) {
                    if (is_bonus && s.ngram_mod_enabled) s.committed_tokens.push_back(tok);
                    if (is_bonus && (s.suffix_enabled || s.hybrid_suffix_enabled) && s.local_suffix_matcher != nullptr) {
                        s.local_suffix_matcher->CommitToken(tok);
                    }
                    (void)rollback_rejected(new_pos, committed_drafts);
                    Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(m + 1), MsSince(step_start));
                    finish_slot(s, StopReason::kMaxTokens);
                    slot_finished = true;
                    break;
                }
                if (is_bonus) {
                    s.cur_tok = tok;
                }
            }
            if (slot_finished) {
                active.clear();
                continue;
            }
            if (!rollback_rejected(new_pos, committed_drafts)) {
                if (s.IsCancelled()) {
                    finish_slot(s, StopReason::kCancelled);
                } else {
                    s.result.status =
                        Status::Error(ErrorCode::kDecodeFailed, "failed to trim rejected speculative KV tail");
                    finish_slot(s, StopReason::kError);
                }
                active.clear();
                continue;
            }
            if (s.ngram_mod_enabled && ngram_mod != nullptr) {
                s.ngram_indexed = ngram_mod->IndexRange(s.committed_tokens, s.ngram_indexed, s.committed_tokens.size());
            } else if (s.ngram_short_enabled && s.local_ngram_matcher != nullptr) {
                s.local_ngram_matcher->IndexRange(s.committed_tokens, s.ngram_indexed, s.committed_tokens.size());
                s.ngram_indexed = s.committed_tokens.size();
            }
            Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(accepted_tokens.size()), MsSince(step_start));
            s.pos = new_pos;
            if (s.pos >= n_ctx) {
                finish_slot(s, StopReason::kContextFull);
                active.clear();
            }
            continue;
        }

        // 5. Case B: Multi-request continuous batching.
        // First attempt opt-in, cost-gated bounded small-batch concurrent linear
        // speculation when pure-decode slots are within threshold and rollback-safe;
        // otherwise immediately fall back to ordinary 1-token continuous batching.
        std::size_t decoding_count = 0;
        std::size_t prefill_count = 0;
        for (const auto& sp : active) {
            if (sp->IsCancelled()) continue;
            if (sp->phase == BatchSlotPhase::kDecode) {
                ++decoding_count;
            } else if (sp->phase == BatchSlotPhase::kPrefill) {
                ++prefill_count;
            }
        }

        bool ran_concurrent_spec = false;
        const bool any_decode_spec =
            active_spec != SpeculativeType::kNone ||
            std::any_of(active.begin(), active.end(), [](const auto& sp) {
                return !sp->IsCancelled() && sp->phase == BatchSlotPhase::kDecode &&
                       sp->spec_transition.capability().configured_mode != SlotSpecMode::kNone;
            });
        if (concurrent_spec_policy.enabled && !concurrent_cost_gate.IsRegressed() && prefill_count == 0u &&
            prefix_coalescer.HeldFollowerCount() == 0u &&
            decoding_count >= 2u && decoding_count <= static_cast<std::size_t>(concurrent_spec_policy.max_concurrent_slots) &&
            architecture != sonder::inference::ModelArchitecture::recurrent &&
            !(architecture == sonder::inference::ModelArchitecture::hybrid && rs_cap == 0u) && any_decode_spec) {
            (void)DrainPendingSuffixReset();
            const BoundedSuffixAutomaton* shared_ring =
                (suffix_matcher != nullptr) ? &suffix_matcher->session_ring() : nullptr;

            std::vector<ConcurrentSpecSlotInput> conc_inputs;
            conc_inputs.reserve(active.size());
            for (auto& sp : active) {
                ActiveBatchSlot& s = *sp;
                s.draft_tokens.clear();
                s.concurrent_step_mode = SlotSpecMode::kNone;

                ConcurrentSpecSlotInput in;
                in.slot_index = s.slot_idx;
                in.seq_id = static_cast<std::int32_t>(s.slot_id);
                in.base_pos = s.pos;
                in.is_prefill = (s.phase == BatchSlotPhase::kPrefill);
                in.cancelled = s.IsCancelled();

                if (!in.cancelled && !in.is_prefill && !s.no_cache_retain && s.slot_valid && s.pos > 0 &&
                    s.committed_tokens.size() == static_cast<std::size_t>(s.pos)) {
                    const GenerateRequest& req = *s.task->req;
                    const SlotSpecCapability& cap = s.spec_transition.capability();
                    SlotSpecMode cmode = cap.configured_mode;
                    std::int32_t req_draft_cap = cap.configured_draft_max;
                    if (cmode == SlotSpecMode::kDraftMtp) {
                        if (cap.suffix_fallback_available && suffix_matcher != nullptr) {
                            cmode = SlotSpecMode::kSuffix;
                            req_draft_cap = cap.fallback_suffix_draft_max;
                        } else {
                            cmode = SlotSpecMode::kNone;
                            req_draft_cap = 0;
                        }
                    }
                    const ArchitectureSpecGuardResult guard = CheckArchitectureSpecGuard(
                        architecture, cmode, req_draft_cap, static_cast<std::int32_t>(rs_cap),
                        can_hybrid_spec_ckpt, /*allow_partial_checkpoint=*/false);

                    const int64_t rem_gen =
                        static_cast<int64_t>(req.max_new_tokens) - static_cast<int64_t>(s.result.generated_tokens);
                    const int64_t rem_ctx = n_ctx - s.pos;
                    const int64_t slot_lim = std::min<int64_t>({
                        rem_gen - 1,
                        rem_ctx - 1,
                        static_cast<int64_t>(guard.effective_draft_max),
                        static_cast<int64_t>(concurrent_spec_policy.max_per_slot_draft_tokens),
                        static_cast<int64_t>(per_seq_output_budget) - 1,
                    });

                    if (guard.allowed && slot_lim > 0) {
                        s.concurrent_step_mode = cmode;
                        if (!s.local_matcher_synced) {
                            (void)rebuild_slot_history_drafter(s, cmode, /*enable_hybrid_suffix=*/false);
                        }
                        if (cmode == SlotSpecMode::kSuffix && s.local_suffix_matcher != nullptr) {
                            if (s.local_suffix_matcher->paused()) {
                                s.local_suffix_matcher->NoteSkippedStep();
                            } else {
                                SuffixMatchResult m = s.local_suffix_matcher->DraftForCurrent(
                                    s.cur_tok, static_cast<std::size_t>(slot_lim),
                                    SuffixMatcher::kDefaultMinMatchLen, shared_ring);
                                if (!m.draft.empty()) {
                                    s.draft_tokens = std::move(m.draft);
                                }
                            }
                        } else if (cmode == SlotSpecMode::kNgramMod && ngram_mod != nullptr) {
                            ngram_mod->Draft(s.committed_tokens, s.cur_tok, static_cast<std::size_t>(slot_lim),
                                             s.draft_tokens);
                        } else if (cmode == SlotSpecMode::kNgramShort && s.local_ngram_matcher != nullptr) {
                            const int32_t ctrl_len = s.adaptive_ctrl.NextDraftLength();
                            if (ctrl_len > 0) {
                                const auto k_lim = static_cast<std::size_t>(
                                    std::min<int64_t>(slot_lim, static_cast<int64_t>(ctrl_len)));
                                s.committed_tokens.push_back(s.cur_tok);
                                s.local_ngram_matcher->Draft(s.committed_tokens, k_lim, s.draft_tokens);
                                s.committed_tokens.pop_back();
                            } else {
                                s.adaptive_ctrl.NoteSkippedStep();
                            }
                        }
                        for (std::size_t j = 0; j < s.draft_tokens.size(); ++j) {
                            if (llama_vocab_is_eog(vocab, s.draft_tokens[j])) {
                                s.draft_tokens.resize(j + 1);
                                break;
                            }
                        }
                        if (!s.draft_tokens.empty()) {
                            in.eligible_for_spec = true;
                            in.max_draft_for_slot = static_cast<std::int32_t>(slot_lim);
                            in.proposed_draft_count = s.draft_tokens.size();
                        }
                    }
                }
                conc_inputs.push_back(in);
            }

            const ConcurrentSpecBatchPlan cplan = PlanConcurrentLinearSpeculation(
                conc_inputs, concurrent_spec_policy, step_token_budget, concurrent_output_budget,
                per_seq_output_budget, architecture, static_cast<std::int32_t>(rs_cap),
                concurrent_cost_gate.IsRegressed(), conc_rr_cursor);

            if (cplan.use_concurrent_spec && cplan.total_draft_tokens > 0) {
                BatchClear(batch);
                for (const ConcurrentSpecSlotPlan& item : cplan.slots) {
                    ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                    if (s == nullptr) continue;
                    s->draft_tokens.resize(static_cast<std::size_t>(item.allocated_draft_tokens));
                    s->batch_start_idx = batch.n_tokens;
                    BatchAdd(batch, s->cur_tok, static_cast<llama_pos>(s->pos), s->slot_id, /*logits=*/true);
                    for (std::int32_t j = 0; j < item.allocated_draft_tokens; ++j) {
                        BatchAdd(batch, s->draft_tokens[static_cast<std::size_t>(j)],
                                 static_cast<llama_pos>(s->pos + 1 + j), s->slot_id, /*logits=*/true);
                    }
                }

                abort_requested.store(false, std::memory_order_relaxed);
                active_cancel = nullptr;
                batch_abort_fn = [&]() -> bool {
                    if (worker_stop.load(std::memory_order_relaxed)) return true;
                    for (const auto& sp : active) {
                        if (!sp->IsCancelled()) return false;
                    }
                    return true;
                };

                DecodeAwareAuxGate::DecodeStepScope conc_step_guard;
                DecodeAwareAuxGate::AuxSliceScope conc_slice_guard;
                if (gate_active) {
                    if (is_aux_workload) {
                        conc_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, batch_abort_fn);
                    } else {
                        conc_step_guard = aux_gate->EnterDecodeStep(aux_domain);
                    }
                }
                const auto step_start = Clock::now();
                auto decode_start = step_start;
                Status decode_err;
                int32_t rc = 2;
                if (!is_aux_workload || !gate_active || conc_slice_guard.acquired()) {
                    ScopedGgmlCudaStreamPriority cuda_prio_guard(exec_stream_prio);
                    rc = DecodeMainContext(batch, GraphEvalKind::kBatch, &decode_err);
                    while (rc == 1 && evict_one_idle_slot()) {
                        abort_requested.store(false, std::memory_order_relaxed);
                        decode_start = Clock::now();
                        rc = DecodeMainContext(batch, GraphEvalKind::kBatch, &decode_err);
                    }
                    SyncContextForAuxGate(ctx, &conc_step_guard, &conc_slice_guard);
                }
                conc_step_guard.Release();
                conc_slice_guard.Release();
                const double decode_call_ms = MsSince(decode_start);
                batch_abort_fn = nullptr;

                if (rc == 1) {
                    // KV pressure during concurrent speculation: clean up per-slot
                    // speculative tails and fall through immediately to ordinary
                    // 1-token continuous batching.
                    for (const ConcurrentSpecSlotPlan& item : cplan.slots) {
                        ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                        if (s == nullptr) continue;
                        const bool swa_ok =
                            CheckSwaRollback(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(s->pos));
                        if (!swa_ok || !llama_memory_seq_rm(mem, s->slot_id, static_cast<llama_pos>(s->pos), -1)) {
                            invalidate_slot(*s);
                        }
                        s->draft_tokens.clear();
                    }
                } else if (rc != 0) {
                    ran_concurrent_spec = true;
                    const bool stopping = worker_stop.load(std::memory_order_acquire);
                    const bool fatal_device_fault =
                        HasBoundDeviceFault() && (ClassifyDecodeStatus(rc) != DeviceFaultReason::kNone);
                    if (fatal_device_fault) ClearHostPrefixCaches();
                    for (const ConcurrentSpecSlotPlan& item : cplan.slots) {
                        ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                        if (s == nullptr) continue;
                        if (!RecoverOrInvalidateAfterDecodeFailure(
                                owner.load(std::memory_order_acquire), rc,
                                [&] {
                                    return CheckSwaRollback(s->slot_idx, mem, s->slot_id,
                                                            static_cast<std::uint64_t>(s->pos)) &&
                                           llama_memory_seq_rm(mem, s->slot_id, static_cast<llama_pos>(s->pos), -1);
                                },
                                {})) {
                            invalidate_slot(*s);
                        }
                        if (rc == 2 && (s->IsCancelled() || stopping)) {
                            finish_slot(*s, StopReason::kCancelled);
                        } else if (rc != 2) {
                            s->result.status = !decode_err.ok()
                                                   ? decode_err
                                                   : Status::Error(ErrorCode::kDecodeFailed,
                                                                   "llama_decode failed (rc=" + std::to_string(rc) +
                                                                       ")");
                            finish_slot(*s, StopReason::kError);
                        }
                    }
                    active.erase(std::remove_if(active.begin(), active.end(),
                                                [](const auto& sp) { return sp->task == nullptr; }),
                                 active.end());
                } else {
                    ran_concurrent_spec = true;
                    const double step_ms = MsSince(step_start);
                    const std::int64_t serviced_us = NowUs();

                    // Phase 1: Extract every slot's verified tokens from ONLY its
                    // own disjoint `[batch_start_idx, batch_start_idx + k_i]` span
                    // and its own isolated sampler BEFORE any callbacks or KV writes.
                    for (const ConcurrentSpecSlotPlan& item : cplan.slots) {
                        ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                        if (s == nullptr || s->task == nullptr) continue;
                        const GenerateRequest& req = *s->task->req;
                        const std::size_t k_i = static_cast<std::size_t>(item.allocated_draft_tokens);
                        const auto verify_start = Clock::now();
                        s->accepted_tokens.clear();
                        s->accepted_lps.clear();
                        s->step_n_accepted = 0;
                        s->step_sample_deadlock = false;

                        const bool collect_slot_lp = req.sampling.compute_logprobs || req.sampling.telemetry_top_k > 0;
                        std::uint64_t slot_proj_ord = s->telemetry_token_ordinal;
                        std::uint32_t slot_proj_emitted = s->telemetry_candidates_emitted;
                        for (std::size_t j = 0; j < k_i; ++j) {
                            const bool want_cands =
                                ShouldCollectTelemetryCandidates(req.sampling, slot_proj_ord, slot_proj_emitted);
                            TokenLogprobInfo lp;
                            const Token sampled = SampleTokenAt(
                                s->batch_start_idx + static_cast<int32_t>(j), req.sampling, s->active_sampler,
                                s->grammar_sampler.get(), s->target_gpu_sampled, n_vocab,
                                collect_slot_lp ? &lp : nullptr, want_cands);
                            if (sampled == LLAMA_TOKEN_NULL) {
                                s->step_sample_deadlock = true;
                                break;
                            }
                            if (lp.sampled_prob.valid) {
                                ++slot_proj_ord;
                                if (!lp.sampled_prob.candidates.empty()) ++slot_proj_emitted;
                            }
                            s->accepted_tokens.push_back(sampled);
                            s->accepted_lps.push_back(std::move(lp));
                            if (sampled == s->draft_tokens[j]) {
                                ++s->step_n_accepted;
                            } else {
                                break;
                            }
                        }
                        bool sampled_bonus = false;
                        if (!s->step_sample_deadlock && s->step_n_accepted == k_i) {
                            const bool want_cands =
                                ShouldCollectTelemetryCandidates(req.sampling, slot_proj_ord, slot_proj_emitted);
                            TokenLogprobInfo bonus_lp;
                            const Token bonus = SampleTokenAt(
                                s->batch_start_idx + static_cast<int32_t>(k_i), req.sampling, s->active_sampler,
                                s->grammar_sampler.get(), s->target_gpu_sampled, n_vocab,
                                collect_slot_lp ? &bonus_lp : nullptr, want_cands);
                            if (bonus == LLAMA_TOKEN_NULL) {
                                s->step_sample_deadlock = true;
                            } else {
                                s->accepted_tokens.push_back(bonus);
                                s->accepted_lps.push_back(std::move(bonus_lp));
                                sampled_bonus = true;
                            }
                        }
                        if (!s->step_sample_deadlock && k_i > 0u) {
                            const double verify_us =
                                std::chrono::duration<double, std::micro>(Clock::now() - verify_start).count();
                            const double safe_us = (std::isfinite(verify_us) && verify_us > 0.0) ? verify_us : 0.0;
                            s->result.spec_verifier_mode = SpeculativeVerificationMode::TargetMatch;
                            s->result.spec_verify_overhead_us += safe_us;
                            spec_verifier.record_external_step(SpeculativeVerificationMode::TargetMatch, k_i,
                                                               s->step_n_accepted, s->step_n_accepted < k_i,
                                                               sampled_bonus, safe_us);
                        }
                    }

                    // Phase 2: Commit per slot with exact isolated per-sequence
                    // `llama_memory_seq_rm` rollback so one slot's rejection never
                    // affects any sibling slot's KV or sampler history.
                    std::size_t total_committed_step = 0;
                    std::size_t total_drafted_step = 0;
                    std::size_t total_accepted_step = 0;

                    for (const ConcurrentSpecSlotPlan& item : cplan.slots) {
                        ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                        if (s == nullptr || s->task == nullptr) continue;
                        s->last_service_time_us = serviced_us;
                        const GenerateRequest& req = *s->task->req;
                        const std::size_t k_i = static_cast<std::size_t>(item.allocated_draft_tokens);
                        const Token step_base_tok = s->cur_tok;
                        const int64_t batch_end_pos = s->pos + 1 + static_cast<int64_t>(k_i);
                        AdvanceSwaSlot(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(batch_end_pos));

                        mark_slot_mtp_drifted(*s);
                        if (s->spec_transition.configured_mode() == SlotSpecMode::kDraftMtp) {
                            const SpecTransitionSnap prev = snapshot_spec_transition(s->spec_transition);
                            s->spec_transition.SuspendForBatch(SpecSuspendReason::kMultiRequestBatch);
                            record_spec_transition_delta(s->spec_transition, prev);
                            sync_slot_flags_from_transition(*s);
                        } else if (s->spec_transition.suspended_for_batch()) {
                            const SpecTransitionSnap prev = snapshot_spec_transition(s->spec_transition);
                            s->spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kMultiRequestBatch);
                            record_spec_transition_delta(s->spec_transition, prev);
                        }

                        if (s->step_sample_deadlock) {
                            const bool swa_ok =
                                CheckSwaRollback(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(s->pos));
                            if (!swa_ok || !llama_memory_seq_rm(mem, s->slot_id, static_cast<llama_pos>(s->pos), -1)) {
                                invalidate_slot(*s);
                            }
                            s->result.status = Status::Error(
                                ErrorCode::kDecodeFailed, "sampler produced no valid token (grammar deadlock)");
                            finish_slot(*s, StopReason::kError);
                            continue;
                        }

                        if (k_i > 0) {
                            s->result.draft_tokens += static_cast<std::int32_t>(k_i);
                            s->result.draft_accepted_tokens += static_cast<std::int32_t>(s->step_n_accepted);
                            if (s->concurrent_step_mode == SlotSpecMode::kSuffix) {
                                s->result.effective_spec_method = "suffix";
                                s->result.draft_identity = "suffix";
                            } else if (s->concurrent_step_mode == SlotSpecMode::kNgramMod) {
                                s->result.effective_spec_method = "ngram-mod";
                                s->result.draft_identity = "ngram-mod";
                            } else if (s->concurrent_step_mode == SlotSpecMode::kNgramShort) {
                                s->result.effective_spec_method = "ngram";
                                s->result.draft_identity = "ngram";
                            }
                            s->result.effective_draft_limit =
                                std::max(s->result.effective_draft_limit, static_cast<std::int32_t>(k_i));
                            if (s->spec_transition.configured_mode() == SlotSpecMode::kDraftMtp) {
                                s->result.spec_transitioned_during_request = true;
                                s->result.spec_fallback_reason = "concurrency_batch";
                            }
                            if (s->result.stage_timings.enabled) {
                                add_stage_ms(s->result.stage_timings.verify_ms, decode_call_ms);
                                s->result.stage_timings.stages_may_overlap = true;
                            }
                            total_drafted_step += k_i;
                            total_accepted_step += s->step_n_accepted;
                            if (s->concurrent_step_mode == SlotSpecMode::kSuffix && s->local_suffix_matcher != nullptr) {
                                s->local_suffix_matcher->ObserveWithCost(k_i, s->step_n_accepted, decode_call_ms,
                                                                         s->accepted_tokens.size());
                                RecordSuffixCostSnapshot(s->local_suffix_matcher.get());
                            } else if (s->concurrent_step_mode == SlotSpecMode::kNgramShort) {
                                s->adaptive_ctrl.Observe(static_cast<std::int32_t>(k_i),
                                                         static_cast<std::int32_t>(s->step_n_accepted));
                            }
                        }

                        if (s->slot_valid && s->slot_idx < slots.size()) {
                            slots[s->slot_idx].tokens.push_back(step_base_tok);
                        }
                        s->committed_tokens.push_back(step_base_tok);
                        if (s->local_suffix_matcher != nullptr && s->local_matcher_synced) {
                            s->local_suffix_matcher->CommitToken(step_base_tok);
                        }

                        int64_t new_pos = s->pos + 1;
                        std::size_t committed_drafts = 0;
                        auto rollback_slot_tail = [&](std::size_t keep_drafts) -> bool {
                            const SlotKvRollbackRange rb =
                                ComputeSlotRollbackRange(s->slot_id, s->pos, k_i, keep_drafts);
                            if (!rb.valid) {
                                invalidate_slot(*s);
                                return false;
                            }
                            if (rb.needs_rollback) {
                                const bool swa_ok = CheckSwaRollback(s->slot_idx, mem, s->slot_id,
                                                                     static_cast<std::uint64_t>(rb.rm_from_pos));
                                if (!swa_ok ||
                                    !llama_memory_seq_rm(mem, s->slot_id, static_cast<llama_pos>(rb.rm_from_pos), -1)) {
                                    invalidate_slot(*s);
                                    return false;
                                }
                            }
                            return true;
                        };

                        bool slot_finished = false;
                        for (std::size_t m = 0; m < s->accepted_tokens.size(); ++m) {
                            const Token tok = s->accepted_tokens[m];
                            const bool is_bonus = (m == s->step_n_accepted);
                            if (llama_vocab_is_eog(vocab, tok)) {
                                (void)rollback_slot_tail(committed_drafts);
                                if (m > 0) {
                                    Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(m), step_ms);
                                    total_committed_step += m;
                                }
                                finish_slot(*s, StopReason::kEndOfGeneration);
                                slot_finished = true;
                                break;
                            }
                            bool keep_going = true;
                            if (Status st = emit_slot_token(*s, tok, std::move(s->accepted_lps[m]), keep_going); !st.ok()) {
                                (void)rollback_slot_tail(committed_drafts);
                                s->result.status = std::move(st);
                                finish_slot(*s, StopReason::kError);
                                slot_finished = true;
                                break;
                            }
                            if (!is_bonus) {
                                if (s->slot_valid && s->slot_idx < slots.size()) {
                                    slots[s->slot_idx].tokens.push_back(tok);
                                }
                                s->committed_tokens.push_back(tok);
                                if (s->local_suffix_matcher != nullptr && s->local_matcher_synced) {
                                    s->local_suffix_matcher->CommitToken(tok);
                                }
                                ++new_pos;
                                ++committed_drafts;
                            }
                            if (!keep_going || s->IsCancelled()) {
                                (void)rollback_slot_tail(committed_drafts);
                                finish_slot(*s, StopReason::kCancelled);
                                slot_finished = true;
                                break;
                            }
                            if (s->result.generated_tokens >= req.max_new_tokens) {
                                if (is_bonus && s->concurrent_step_mode == SlotSpecMode::kNgramMod) {
                                    s->committed_tokens.push_back(tok);
                                }
                                if (is_bonus && s->local_suffix_matcher != nullptr && s->local_matcher_synced) {
                                    s->local_suffix_matcher->CommitToken(tok);
                                }
                                (void)rollback_slot_tail(committed_drafts);
                                Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(m + 1), step_ms);
                                total_committed_step += m + 1;
                                finish_slot(*s, StopReason::kMaxTokens);
                                slot_finished = true;
                                break;
                            }
                            if (is_bonus) {
                                s->cur_tok = tok;
                            }
                        }
                        if (slot_finished) continue;

                        if (!rollback_slot_tail(committed_drafts)) {
                            s->result.status = Status::Error(
                                ErrorCode::kDecodeFailed, "failed to trim rejected concurrent speculative KV tail");
                            finish_slot(*s, StopReason::kError);
                            continue;
                        }
                        if (s->concurrent_step_mode == SlotSpecMode::kNgramMod && ngram_mod != nullptr) {
                            s->ngram_indexed =
                                ngram_mod->IndexRange(s->committed_tokens, s->ngram_indexed, s->committed_tokens.size());
                        } else if (s->concurrent_step_mode == SlotSpecMode::kNgramShort &&
                                   s->local_ngram_matcher != nullptr) {
                            s->local_ngram_matcher->IndexRange(s->committed_tokens, s->ngram_indexed,
                                                               s->committed_tokens.size());
                            s->ngram_indexed = s->committed_tokens.size();
                        }
                        Emit(TelemetryKind::kTokenDecoded, static_cast<std::int32_t>(s->accepted_tokens.size()), step_ms);
                        total_committed_step += s->accepted_tokens.size();
                        s->pos = new_pos;
                        if (s->pos >= n_ctx) {
                            finish_slot(*s, StopReason::kContextFull);
                        }
                    }

                    (void)concurrent_cost_gate.ObserveSpecStep(step_ms, total_committed_step, total_drafted_step,
                                                               total_accepted_step, concurrent_spec_policy);
                    RecordConcurrentSpecCostSnapshot(concurrent_cost_gate.Snapshot());

                    active.erase(std::remove_if(active.begin(), active.end(),
                                                [](const auto& sp) { return sp->task == nullptr; }),
                                 active.end());
                }
            }
        }

        if (ran_concurrent_spec) {
            continue;
        }

        // Ordinary Case B: True Continuous Batching + Chunked Prefill across
        // concurrent slots in lockstep (1 decode token per decoding slot +
        // chunked prefill <= n_ubatch packed into ONE llama_decode call!).
        // Suspend speculation cleanly WITHOUT permanently zeroing configured
        // capability so trailing requests can safely reactivate after drain.
        const SpecSuspendReason batch_suspend_reason = [&]() noexcept {
            if (pending_exclusive_count.load(std::memory_order_acquire) > 0) {
                return SpecSuspendReason::kExclusivePending;
            }
            if (active.size() == 1u && pending_count.load(std::memory_order_acquire) > 0) {
                return SpecSuspendReason::kPendingRequest;
            }
            if (concurrent_spec_policy.enabled && concurrent_cost_gate.IsRegressed()) {
                return SpecSuspendReason::kVerifyCostRegression;
            }
            return SpecSuspendReason::kMultiRequestBatch;
        }();
        for (auto& sp : active) {
            const bool had_spec_enabled =
                sp->mtp_enabled || sp->suffix_enabled || sp->ngram_mod_enabled || sp->ngram_short_enabled;
            const bool slot_cancelled = sp->IsCancelled();
            suspend_slot_for_batch(*sp, batch_suspend_reason);
            if (slot_cancelled) {
                const SpecTransitionSnap prev = snapshot_spec_transition(sp->spec_transition);
                sp->spec_transition.NoteConcurrencyDisruption(SpecSuspendReason::kCancelled);
                record_spec_transition_delta(sp->spec_transition, prev);
            }
            if (had_spec_enabled) {
                sp->result.spec_transitioned_during_request = true;
                sp->result.effective_spec_method = "none";
                sp->result.effective_draft_limit = 0;
                sp->result.spec_fallback_reason =
                    (batch_suspend_reason == SpecSuspendReason::kVerifyCostRegression)
                        ? "disabled_by_policy"
                        : "concurrency_batch";
            }
        }

        if (prefix_coalescer.IsEnabled()) {
            const auto timed_out = prefix_coalescer.PollTimeouts(coalesce_now_ms());
            apply_coalesce_releases(timed_out);
        }

        const std::int64_t plan_now_us = NowUs();
        auto build_views = [&]() {
            views.clear();
            for (const auto& sp : active) {
                if (prefix_coalescer.IsFollowerHeld(sp->slot_idx)) {
                    continue;
                }
                BatchSlotPlanView view;
                view.slot_index = sp->slot_idx;
                view.seq_id = static_cast<std::int32_t>(sp->slot_id);
                view.phase = sp->phase;
                view.prompt_len = sp->task->req->prompt.size();
                view.prefill_offset = sp->prefill_offset;
                view.pos = sp->pos;
                view.cancelled = sp->IsCancelled();
                view.priority = sp->task->req->priority;
                view.target_ttft_ms = sp->task->req->target_ttft_ms;
                view.target_itl_ms = sp->task->req->target_itl_ms;
                view.enqueue_time_us = sp->enqueue_time_us;
                view.last_service_time_us = sp->last_service_time_us;
                view.kv_context_tokens = std::max<std::int64_t>(0, sp->pos);
                views.push_back(view);
            }
        };
        build_views();
        if (views.empty() && !active.empty() && prefix_coalescer.HeldFollowerCount() > 0) {
            // Defensive anti-deadlock guard (unreachable under coalescer invariants).
            (void)prefix_coalescer.ReleaseAllFollowers();
            SyncCoalescerStats();
            build_views();
        }

        // Adapt mixed decode+prefill chunk size from measured step cost and
        // active foreground ITL targets (protecting decode ITL while aging
        // queued prefills/background work), while letting pure-prefill waves
        // utilize the full `n_batch` window in one GPU pass.
        AdaptiveBudgetDecision budget_decision{};
        PlannedBatchStep plan =
            PlanLatencyAwareBatchStep(views, step_token_budget, n_batch, step_output_budget, rr_cursor, plan_now_us,
                                      step_cost_estimator, batch_planner_config, &budget_decision);
        if (plan.items.empty()) {
            continue;
        }

        // When a producer has waiting followers and a material non-shared
        // suffix tail in this chunk, align the chunk to the earliest follower
        // publish boundary so followers can clone and join the very next step.
        if (prefix_coalescer.IsEnabled()) {
            const std::size_t min_split_tail = prefix_coalescer.config().min_coalesce_prefix_tokens;
            for (PlannedBatchItem& item : plan.items) {
                if (!item.is_prefill) continue;
                const auto boundary = prefix_coalescer.SuggestedProducerPublishBoundary(item.slot_index);
                if (!boundary.has_value()) continue;
                const std::size_t step_end = item.token_offset + static_cast<std::size_t>(item.token_count);
                if (item.token_offset < *boundary && step_end > *boundary &&
                    (step_end - *boundary) >= min_split_tail) {
                    const auto trimmed = static_cast<std::int32_t>(*boundary - item.token_offset);
                    plan.total_tokens -= (item.token_count - trimmed);
                    item.token_count = trimmed;
                    if (item.request_logits) {
                        item.request_logits = false;
                        plan.total_outputs -= 1;
                    }
                }
            }
        }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
        for (PlannedBatchItem& item : plan.items) {
            if (!item.is_prefill) continue;
            ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
            if (s == nullptr || !s->slot_valid || s->planned_ckpts.empty()) continue;
            const std::size_t step_end = item.token_offset + static_cast<std::size_t>(item.token_count);
            const std::size_t clamped =
                ClampPrefillStepToCheckpoint(s->planned_ckpts, s->next_ckpt_idx, item.token_offset, step_end);
            if (clamped < step_end) {
                const auto trimmed = static_cast<std::int32_t>(clamped - item.token_offset);
                plan.total_tokens -= (item.token_count - trimmed);
                item.token_count = trimmed;
                if (item.request_logits) {
                    item.request_logits = false;
                    plan.total_outputs -= 1;
                }
            }
        }
#endif
        SharedPrefixDecodeStepPlan decode_group_plan;
        auto recompute_decode_group_plan = [&](PlannedBatchStep& step_to_plan) {
            decode_group_plan = {};
            if (!shared_prefix_decode_planner.IsEnabled() || step_to_plan.decode_slots < 2u) {
                return;
            }
            std::vector<DecodeSlotPrefixView> decode_views;
            decode_views.reserve(step_to_plan.decode_slots);
            for (const PlannedBatchItem& item : step_to_plan.items) {
                if (item.is_prefill) continue;
                ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                // Enforce `no_cache_retain` (`X-Sonder-No-Capture`) privacy isolation and require
                // physically shared unified-KV prefix cells (`llama_memory_seq_cp` lineage).
                if (s == nullptr || !s->slot_valid || s->no_cache_retain) continue;
                DecodeSlotPrefixView dv;
                dv.slot_index = s->slot_idx;
                dv.committed_tokens = s->committed_tokens;
                dv.kv_pos = static_cast<std::size_t>(std::max<std::int64_t>(0, item.pos_start));
                dv.require_physical_kv_sharing = true;
                dv.physical_kv_lineage = shared_kv_lineage.lineage(s->slot_idx);
                dv.physical_shared_kv_len = shared_kv_lineage.shared_len(s->slot_idx);
                decode_views.push_back(dv);
            }
            if (decode_views.size() >= 2u) {
                decode_group_plan = shared_prefix_decode_planner.PlanStep(decode_views, step_to_plan.items);
            }
        };
        recompute_decode_group_plan(plan);

        auto pack_plan = [&](const PlannedBatchStep& p) {
            BatchClear(batch);
            for (auto& sp : active) sp->batch_logit_idx = -1;
            for (const PlannedBatchItem& item : p.items) {
                ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                if (s == nullptr) continue;
                if (item.is_prefill) {
                    const auto& prompt = s->task->req->prompt;
                    s->batch_start_idx = batch.n_tokens;
                    for (int32_t j = 0; j < item.token_count; ++j) {
                        const bool want_logits =
                            (cplm_head != nullptr) || (item.request_logits && (j + 1 == item.token_count));
                        BatchAdd(batch, prompt[item.token_offset + static_cast<std::size_t>(j)],
                                 static_cast<llama_pos>(item.pos_start + j), s->slot_id, want_logits);
                        if (item.request_logits && j + 1 == item.token_count) {
                            s->batch_logit_idx = batch.n_tokens - 1;
                        }
                    }
                } else {
                    BatchAdd(batch, s->cur_tok, static_cast<llama_pos>(item.pos_start), s->slot_id, /*logits=*/true);
                    s->batch_logit_idx = batch.n_tokens - 1;
                }
            }
        };

        pack_plan(plan);

        abort_requested.store(false, std::memory_order_relaxed);
        active_cancel = nullptr;
        batch_abort_fn = [&]() -> bool {
            if (worker_stop.load(std::memory_order_relaxed)) return true;
            for (const auto& sp : active) {
                if (!sp->IsCancelled()) return false;
            }
            return true;
        };

        DecodeAwareAuxGate::DecodeStepScope batch_step_guard;
        DecodeAwareAuxGate::AuxSliceScope batch_slice_guard;
        if (gate_active) {
            if (is_aux_workload) {
                batch_slice_guard = aux_gate->AcquireAuxSlice(aux_domain, batch_abort_fn);
            } else {
                batch_step_guard = aux_gate->EnterDecodeStep(aux_domain_handle);
            }
        }
        std::optional<ScopedGgmlCudaStreamPriority> batch_prio_guard(std::in_place, exec_stream_prio);
        const auto step_start = Clock::now();
        auto decode_start = step_start;
        Status decode_err;
        // Opt-in live CPU BF16 / Q8_0 / Q4_0 shared-prefix FlashAttention hook (Patch 0009):
        // attaches `ggml_custom_4d` only when CPU-only, BF16, Q8_0 or Q4_0 KV cache, and at least one
        // `SlotSharedKvLineageTable`-verified `seq_cp` decode group is packed in `plan`.
        LiveSharedPrefixFaHookState live_fa_hook_state;
        const bool kv_pair_bf16 = (options.type_k == KvCacheType::kBF16 && options.type_v == KvCacheType::kBF16);
        const bool kv_pair_q8_0 = (options.type_k == KvCacheType::kQ8_0 && options.type_v == KvCacheType::kQ8_0);
        const bool kv_pair_q4_0 = (options.type_k == KvCacheType::kQ4_0 && options.type_v == KvCacheType::kQ4_0);
        const bool can_install_live_fa_hook =
            options.enable_shared_prefix_gqa_cpu_hook &&
            (options.n_gpu_layers == 0) &&
            (kv_pair_bf16 || kv_pair_q8_0 || kv_pair_q4_0) &&
            (decode_group_plan.fused_groups > 0u) &&
            (!is_aux_workload || !gate_active || batch_slice_guard.acquired());
        auto build_live_fa_hook_state = [&](const PlannedBatchStep& step_plan,
                                            const SharedPrefixDecodeStepPlan& grp_plan) {
            live_fa_hook_state.groups.clear();
            live_fa_hook_state.layer_states.clear();
            live_fa_hook_state.batch_n_tokens = static_cast<std::size_t>(std::max<int32_t>(0, batch.n_tokens));
            live_fa_hook_state.allow_avx2 = true;
            live_fa_hook_state.enable_q8_native = kv_pair_q8_0;
            live_fa_hook_state.enable_q4_native = kv_pair_q4_0;
            live_fa_hook_state.pool = shared_prefix_gqa_pool.get();
            live_fa_hook_state.callback_invocations.store(0u, std::memory_order_relaxed);
            live_fa_hook_state.failed_layers.store(0u, std::memory_order_relaxed);
            live_fa_hook_state.executed_saved_kv_reads.store(0u, std::memory_order_relaxed);
            live_fa_hook_state.executed_saved_kv_bytes.store(0u, std::memory_order_relaxed);
            if (!can_install_live_fa_hook || grp_plan.fused_groups == 0u || grp_plan.groups.empty()) {
                return;
            }
            // Map each slot_index to its exact token offset inside `batch` (matching `pack_plan`).
            std::unordered_map<std::size_t, std::size_t> slot_tok_offset;
            slot_tok_offset.reserve(step_plan.items.size());
            std::size_t tok_cursor = 0u;
            for (const PlannedBatchItem& item : step_plan.items) {
                ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                if (s == nullptr) continue;
                if (item.is_prefill) {
                    tok_cursor += static_cast<std::size_t>(std::max<int32_t>(0, item.token_count));
                } else {
                    slot_tok_offset[item.slot_index] = tok_cursor;
                    ++tok_cursor;
                }
            }
            for (const SharedPrefixDecodeGroup& g : grp_plan.groups) {
                if (g.slot_indices.size() < 2u || g.shared_prefix_len == 0u) continue;
                std::size_t first_tok = 0u;
                bool contiguous = true;
                for (std::size_t i = 0; i < g.slot_indices.size(); ++i) {
                    const auto it = slot_tok_offset.find(g.slot_indices[i]);
                    if (it == slot_tok_offset.end()) {
                        contiguous = false;
                        break;
                    }
                    if (i == 0u) {
                        first_tok = it->second;
                    } else if (it->second != first_tok + i) {
                        contiguous = false;
                        break;
                    }
                }
                if (!contiguous) continue;
                LiveSharedPrefixFaGroupHint hint;
                hint.tok_start = first_tok;
                hint.num_agents = g.slot_indices.size();
                hint.verified_shared_len = g.shared_prefix_len;
                live_fa_hook_state.groups.push_back(hint);
            }
        };
        struct ScopedLiveFaHook {
            llama_context* lctx = nullptr;
            bool installed = false;
            void Install(llama_context* c, LiveSharedPrefixFaHookState& st) noexcept {
                if (c != nullptr && !st.groups.empty()) {
                    lctx = c;
                    installed = true;
                    llama_sonder_set_shared_prefix_fa_hook(c, &BuildLiveSharedPrefixFaCustom4dNode, &st);
                }
            }
            void Uninstall() noexcept {
                if (installed && lctx != nullptr) {
                    llama_sonder_set_shared_prefix_fa_hook(lctx, nullptr, nullptr);
                    installed = false;
                }
            }
            ~ScopedLiveFaHook() noexcept { Uninstall(); }
        };
        ScopedLiveFaHook live_fa_hook_guard;
        if (can_install_live_fa_hook) {
            build_live_fa_hook_state(plan, decode_group_plan);
            live_fa_hook_guard.Install(ctx, live_fa_hook_state);
        }
        int32_t rc = (!is_aux_workload || !gate_active || batch_slice_guard.acquired())
                         ? DecodeMainContext(batch, GraphEvalKind::kBatch, &decode_err)
                         : 2;

        // Under unified KV (`kv_unified=true`), recover from KV-capacity pressure (`rc == 1`) in
        // strict S2 order:
        //   1. Evict LRU idle cached slots and retry the full planned batch.
        //   2. On a mixed prefill+decode batch, defer prefill and retry decode-only BEFORE
        //      preempting any active slot so active decoders complete and free KV naturally.
        //   3. Only if `rc == 1` still persists, selectively preempt lowest-priority active victims.
        PhysicalPreemptionCostParams cost_params;
        cost_params.max_requeue_count = options.preempt_max_requeue_count;
        cost_params.anti_starvation_cap = options.preempt_anti_starvation_cap;
        if (step_cost_estimator.HasPrefillSamples() &&
            std::isfinite(step_cost_estimator.ms_per_prefill_token()) &&
            step_cost_estimator.ms_per_prefill_token() > 0.0) {
            cost_params.prefill_tokens_per_sec = 1000.0 / step_cost_estimator.ms_per_prefill_token();
        }
        if (radix_cache.enabled()) {
            const std::size_t radix_avail = radix_cache.max_bytes() > radix_cache.used_bytes()
                                                ? (radix_cache.max_bytes() - radix_cache.used_bytes())
                                                : 0u;
            const std::size_t total_cap = radix_cache.max_bytes() + checkpoint_host_tier.max_bytes();
            const std::size_t total_used = radix_cache.used_bytes() + checkpoint_host_tier.bytes();
            const std::size_t total_avail = total_cap > total_used ? (total_cap - total_used) : 0u;
            cost_params.available_spill_bytes = std::min(radix_avail, total_avail);
            cost_params.has_spill_budget = true;
        }
        std::vector<PhysicalPreemptionChoice> executed_preemptions;
        rc = RecoverBatchStepFromKvFull(
            rc, plan, evict_one_idle_slot,
            [&](PlannedBatchStep& step_plan, bool plan_mutated) -> int32_t {
                {
                    std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
                    ++batch_planner_diag.retry_steps;
                }
                live_fa_hook_state.layer_states.clear();
                live_fa_hook_state.callback_invocations.store(0u, std::memory_order_relaxed);
                live_fa_hook_state.failed_layers.store(0u, std::memory_order_relaxed);
                live_fa_hook_state.executed_saved_kv_reads.store(0u, std::memory_order_relaxed);
                live_fa_hook_state.executed_saved_kv_bytes.store(0u, std::memory_order_relaxed);
                if (plan_mutated) {
                    live_fa_hook_guard.Uninstall();
                    recompute_decode_group_plan(step_plan);
                    pack_plan(step_plan);
                    if (options.enable_shared_prefix_gqa_cpu_hook &&
                        options.n_gpu_layers == 0 && (kv_pair_bf16 || kv_pair_q8_0 || kv_pair_q4_0)) {
                        build_live_fa_hook_state(step_plan, decode_group_plan);
                        live_fa_hook_guard.Install(ctx, live_fa_hook_state);
                    }
                }
                abort_requested.store(false, std::memory_order_relaxed);
                decode_start = Clock::now();
                return DecodeMainContext(batch, GraphEvalKind::kBatch, &decode_err);
            },
            [&]() -> std::vector<PreemptionVictimView> {
                std::vector<PreemptionVictimView> victim_views;
                if (active.size() <= 1u) {
                    return victim_views;
                }
                victim_views.reserve(active.size());
                for (const auto& sp : active) {
                    if (!sp || sp->task == nullptr) continue;
                    if (prefix_coalescer.IsFollowerHeld(sp->slot_idx)) continue;
                    PreemptionVictimView vv;
                    vv.slot_index = sp->slot_idx;
                    vv.seq_id = static_cast<std::int32_t>(sp->slot_id);
                    vv.priority_rank = sp->task->req->priority_rank;
                    vv.kv_tokens = sp->pos > 0 ? static_cast<std::size_t>(sp->pos) : 0u;
                    vv.admit_order = sp->admit_order;
                    vv.requeue_count = sp->task->req->requeue_count;
                    vv.cancelled = sp->IsCancelled();
                    vv.suspended = false;
                    vv.allow_spill = sp->task->req->allow_preempt_spill;
                    victim_views.push_back(vv);
                }
                return victim_views;
            },
            cost_params,
            [&](const PhysicalPreemptionChoice& choice) -> bool {
                ActiveBatchSlot* victim_slot = find_active_by_slot(choice.victim_slot_index);
                if (victim_slot == nullptr || victim_slot->task == nullptr) {
                    return false;
                }
                const bool use_spill = choice.policy == PhysicalPreemptionPolicy::kSpillToCheckpoint;
                const SuspendAction act = use_spill ? SuspendAction::kYieldSpill
                                                    : SuspendAction::kYieldRecompute;
                suspend_slot(*victim_slot, act, kMaxSequenceStateBytes);
                active.erase(std::remove_if(active.begin(), active.end(),
                                            [](const auto& sp) { return sp->task == nullptr; }),
                             active.end());
                {
                    std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
                    ++batch_planner_diag.active_preemptions;
                    if (use_spill) {
                        ++batch_planner_diag.preemption_spills;
                    } else {
                        ++batch_planner_diag.preemption_recomputes;
                    }
                    if (choice.budget_exceeded) {
                        ++batch_planner_diag.preemption_budget_exceeded;
                    }
                    if (choice.hit_requeue_limit) {
                        ++batch_planner_diag.preemption_requeue_limit_hits;
                    }
                    if (choice.bypassed_protected_peer) {
                        ++batch_planner_diag.preemption_protected_bypasses;
                    }
                    batch_planner_diag.has_last_preemption_choice = true;
                    batch_planner_diag.last_preemption_recompute_cost_us = choice.recompute_cost_us;
                    batch_planner_diag.last_preemption_spill_cost_us = choice.spill_restore_cost_us;
                    batch_planner_diag.last_preemption_used_spill = use_spill;
                }
                if (plan.items.size() <= 1u) {
                    decode_group_plan = {};
                }
                return true;
            },
            &executed_preemptions,
            /*allow_last_slot=*/false);
        outcomes.clear();
        bool batch_sampled_any = false;
        if (rc == 0) {
            if (cplm_head != nullptr) {
                for (const PlannedBatchItem& item : plan.items) {
                    if (!item.is_prefill) continue;
                    ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                    if (s == nullptr || s->task == nullptr || !s->slot_valid) continue;
                    const auto& req = *s->task->req;
                    std::string cplm_err;
                    if (!SyncCplmPrefillChunk(
                            s->slot_idx, s->batch_start_idx, item.token_count,
                            std::span<const Token>(req.prompt.data() + item.token_offset,
                                                   static_cast<std::size_t>(item.token_count)),
                            &cplm_err)) {
                        invalidate_slot(*s);
                        s->result.status =
                            Status::Error(ErrorCode::kDecodeFailed, "CPLM prefill sync failed: " + cplm_err);
                        finish_slot(*s, StopReason::kError);
                    }
                }
            }
            // Extract every slot's sampled token + optional logprobs while the
            // gate scope is still held so `llama_get_sampled_token_ith` /
            // `llama_get_logits_ith` performs the single `ctx->synchronize()`.
            for (const PlannedBatchItem& item : plan.items) {
                SampledStepOutcome out;
                out.slot_index = item.slot_index;
                ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                if (s != nullptr && s->task != nullptr && s->batch_logit_idx >= 0) {
                    out.has_sample = true;
                    batch_sampled_any = true;
                    const auto& slot_sp = s->task->req->sampling;
                    const bool slot_want_cands = ShouldCollectTelemetryCandidates(
                        slot_sp, s->telemetry_token_ordinal, s->telemetry_candidates_emitted);
                    const bool is_decode_item = !item.is_prefill;
                    out.tok = SampleTokenAt(
                        s->batch_logit_idx, slot_sp, s->active_sampler,
                        s->grammar_sampler.get(), s->target_gpu_sampled, n_vocab,
                        (cplm_head != nullptr || slot_sp.compute_logprobs || slot_sp.telemetry_top_k > 0)
                            ? &out.lp
                            : nullptr,
                        slot_want_cands, s->slot_idx,
                        is_decode_item ? std::optional<Token>(s->cur_tok) : std::nullopt);
                    if (out.tok == LLAMA_TOKEN_NULL && !last_cplm_error.empty()) {
                        out.error_msg = "CPLM sampling failed: " + last_cplm_error;
                    }
                }
                outcomes.push_back(std::move(out));
            }
        }
        if (batch_sampled_any) {
            RecordContextAlreadySyncedForAuxGate(&batch_step_guard, &batch_slice_guard);
        } else {
            SyncContextForAuxGate(ctx, &batch_step_guard, &batch_slice_guard);
        }
        batch_prio_guard.reset();
        batch_step_guard.Release();
        batch_slice_guard.Release();
        const double decode_call_ms = MsSince(decode_start);
        batch_abort_fn = nullptr;

        if (rc != 0) {
            {
                std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
                ++batch_planner_diag.aborted_plans;
            }
            const bool stopping = worker_stop.load(std::memory_order_acquire);
            const bool fatal_device_fault =
                HasBoundDeviceFault() && (ClassifyDecodeStatus(rc) != DeviceFaultReason::kNone);
            if (fatal_device_fault) ClearHostPrefixCaches();
            for (const PlannedBatchItem& item : plan.items) {
                ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
                if (s == nullptr) continue;
                if (!RecoverOrInvalidateAfterDecodeFailure(
                        owner.load(std::memory_order_acquire), rc,
                        [&] {
                            return CheckSwaRollback(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(s->pos)) &&
                                   llama_memory_seq_rm(mem, s->slot_id, static_cast<llama_pos>(s->pos), -1);
                        },
                        {})) {
                    invalidate_slot(*s);
                }
                if (rc == 2 && (s->IsCancelled() || stopping)) {
                    finish_slot(*s, StopReason::kCancelled);
                } else if (rc == 1) {
                    finish_slot(*s, StopReason::kContextFull);
                } else if (rc != 2) {
                    s->result.status = !decode_err.ok()
                                           ? decode_err
                                           : Status::Error(ErrorCode::kDecodeFailed,
                                                           "llama_decode failed (rc=" + std::to_string(rc) + ")");
                    finish_slot(*s, StopReason::kError);
                }
            }
            active.erase(std::remove_if(active.begin(), active.end(),
                                        [](const auto& sp) { return sp->task == nullptr; }),
                         active.end());
            continue;
        }

        {
            std::int32_t exec_decode = 0;
            std::int32_t exec_prefill = 0;
            std::int64_t exec_kv = 0;
            for (const PlannedBatchItem& item : plan.items) {
                if (item.is_prefill) {
                    exec_prefill += item.token_count;
                } else {
                    exec_decode += item.token_count;
                }
                exec_kv = detail::SaturatingAddI64(exec_kv, std::max<std::int64_t>(0, item.pos_start));
            }
            step_cost_estimator.Observe(StepCostObservation{exec_decode, exec_prefill, exec_kv, decode_call_ms});
            {
                std::lock_guard<std::mutex> lk(batch_planner_diag_mu);
                ++batch_planner_diag.planned_steps;
                ++batch_planner_diag.observed_steps;
                if (budget_decision.starvation_floor_applied || budget_decision.min_chunk_floor_applied) {
                    ++batch_planner_diag.floor_bound_steps;
                }
                if (budget_decision.starvation_floor_applied) {
                    ++batch_planner_diag.starvation_floor_steps;
                }
                if (budget_decision.min_chunk_floor_applied) {
                    ++batch_planner_diag.min_chunk_floor_steps;
                }
                batch_planner_diag.last_predicted_step_ms = budget_decision.predicted_step_ms;
                batch_planner_diag.last_observed_step_ms = decode_call_ms;
                batch_planner_diag.last_target_itl_ms =
                    budget_decision.tightest_itl_ms.has_value() ? *budget_decision.tightest_itl_ms : 0.0;
                batch_planner_diag.last_effective_budget = budget_decision.total_token_budget;
                batch_planner_diag.last_prefill_budget = budget_decision.prefill_token_budget;
                batch_planner_diag.last_used_cost_estimator = budget_decision.used_cost_estimator;
                batch_planner_diag.last_used_fallback_default = budget_decision.used_fallback_default;
                RecordStepCostEstimatorSnapshotLocked();
            }
            const std::uint64_t hook_calls =
                live_fa_hook_state.callback_invocations.load(std::memory_order_relaxed);
            const std::uint64_t hook_failed =
                live_fa_hook_state.failed_layers.load(std::memory_order_relaxed);
            const std::uint64_t hook_saved_reads =
                live_fa_hook_state.executed_saved_kv_reads.load(std::memory_order_relaxed);
            const std::uint64_t hook_saved_bytes =
                live_fa_hook_state.executed_saved_kv_bytes.load(std::memory_order_relaxed);
            live_fa_hook_guard.Uninstall();
            if (decode_group_plan.fused_groups > 0u) {
                if (hook_calls > 0u && hook_failed == 0u && hook_saved_bytes > 0u) {
                    // Normalize summed per-layer saved reads to the single-step token-read unit
                    // used by `decode_group_plan.kv_token_reads_saved` (`executed_saved_kv_bytes`
                    // stays exact summed across all executed layers).
                    const std::uint64_t normalized_saved_reads = hook_saved_reads / hook_calls;
                    shared_prefix_decode_planner.CommitStepExecuted(
                        decode_group_plan, normalized_saved_reads, hook_saved_bytes);
                } else {
                    shared_prefix_decode_planner.CommitStep(decode_group_plan, /*kernel_executed=*/false);
                }
                SyncSharedPrefixDecodeStats();
            } else if (exec_decode > 0) {
                shared_prefix_decode_planner.ClearActiveStep();
                SyncSharedPrefixDecodeStats();
            }
        }

        // Advance each planned slot and stream tokens to callbacks.
        const double step_ms = MsSince(step_start);
        const std::int64_t serviced_us = NowUs();
        std::size_t plain_decode_committed = 0;
        for (std::size_t idx = 0; idx < plan.items.size(); ++idx) {
            const PlannedBatchItem& item = plan.items[idx];
            ActiveBatchSlot* s = find_active_by_slot(item.slot_index);
            if (s == nullptr || s->task == nullptr) continue;
            s->last_service_time_us = serviced_us;
            const GenerateRequest& req = *s->task->req;

            // Target KV advanced without MTP draft context sync -> mark drifted.
            mark_slot_mtp_drifted(*s);

            if (item.is_prefill) {
                if (s->slot_valid && s->slot_idx < slots.size()) {
                    auto& stoks = slots[s->slot_idx].tokens;
                    stoks.insert(stoks.end(),
                                 req.prompt.begin() + static_cast<std::ptrdiff_t>(item.token_offset),
                                 req.prompt.begin() +
                                     static_cast<std::ptrdiff_t>(item.token_offset + static_cast<std::size_t>(item.token_count)));
                }
                s->committed_tokens.insert(
                    s->committed_tokens.end(),
                    req.prompt.begin() + static_cast<std::ptrdiff_t>(item.token_offset),
                    req.prompt.begin() +
                        static_cast<std::ptrdiff_t>(item.token_offset + static_cast<std::size_t>(item.token_count)));
                s->prefill_offset += static_cast<std::size_t>(item.token_count);
                s->pos += item.token_count;
                AdvanceSwaSlot(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(s->pos));
                s->result.prompt_tokens += item.token_count;

                // Publish newly computed prefix KV to waiting followers BEFORE
                // this producer could finish (max_new_tokens==0 / EOG / error)
                // or release its slot.
                if (prefix_coalescer.IsEnabled() && s->slot_valid) {
                    const auto published = prefix_coalescer.OnProducerProgress(s->slot_idx, s->prefill_offset);
                    apply_coalesce_releases(published);
                }
#if defined(SONDER_LLAMACPP_HAS_STATE_SEQ_EXT)
                if (ShouldCaptureAtOffset(s->planned_ckpts, s->next_ckpt_idx, s->prefill_offset) && s->slot_valid) {
                    CapturePartialCheckpoint(s->slot_idx, s->slot_id, static_cast<std::size_t>(s->pos));
                }
#endif

                if (s->prefill_offset >= req.prompt.size()) {
                    s->prefill_done = true;
                    s->result.prefill_ms = MsSince(s->prefill_start);
                    if (!s->no_cache_retain && s->result.prompt_tokens > 0 && s->result.prefill_ms > 0.0) {
                        radix_cache.ObservePrefill(static_cast<std::size_t>(s->result.prompt_tokens),
                                                   s->result.prefill_ms);
                    }
                    Emit(TelemetryKind::kPrefillDone, s->result.prompt_tokens, s->result.prefill_ms);
                    s->decode_start = Clock::now();
                    if (req.max_new_tokens == 0) {
                        finish_slot(*s, StopReason::kMaxTokens);
                        continue;
                    }
                    if (!outcomes[idx].has_sample || outcomes[idx].tok == LLAMA_TOKEN_NULL) {
                        const std::string msg = outcomes[idx].error_msg.empty()
                                                    ? "sampler produced no valid token (grammar deadlock)"
                                                    : outcomes[idx].error_msg;
                        s->result.status = Status::Error(ErrorCode::kDecodeFailed, msg);
                        finish_slot(*s, StopReason::kError);
                        continue;
                    }
                    const Token first_tok = outcomes[idx].tok;
                    if (llama_vocab_is_eog(vocab, first_tok)) {
                        finish_slot(*s, StopReason::kEndOfGeneration);
                        continue;
                    }
                    bool keep_going = true;
                    if (Status st = emit_slot_token(*s, first_tok, std::move(outcomes[idx].lp), keep_going); !st.ok()) {
                        s->result.status = std::move(st);
                        finish_slot(*s, StopReason::kError);
                        continue;
                    }
                    if (!keep_going || s->IsCancelled()) {
                        finish_slot(*s, StopReason::kCancelled);
                        continue;
                    }
                    Emit(TelemetryKind::kTokenDecoded, 1, step_ms);
                    if (s->result.generated_tokens >= req.max_new_tokens) {
                        finish_slot(*s, StopReason::kMaxTokens);
                        continue;
                    }
                    if (s->pos >= n_ctx) {
                        finish_slot(*s, StopReason::kContextFull);
                        continue;
                    }
                    s->cur_tok = first_tok;
                    s->phase = BatchSlotPhase::kDecode;
                    (void)poll_slot_safe_point(*s);
                } else {
                    (void)poll_slot_safe_point(*s);
                }
            } else {
                if (s->slot_valid && s->slot_idx < slots.size()) {
                    slots[s->slot_idx].tokens.push_back(s->cur_tok);
                }
                s->committed_tokens.push_back(s->cur_tok);
                s->pos += 1;
                AdvanceSwaSlot(s->slot_idx, mem, s->slot_id, static_cast<std::uint64_t>(s->pos));

                if (!outcomes[idx].has_sample || outcomes[idx].tok == LLAMA_TOKEN_NULL) {
                    const std::string msg = outcomes[idx].error_msg.empty()
                                                ? "sampler produced no valid token (grammar deadlock)"
                                                : outcomes[idx].error_msg;
                    s->result.status = Status::Error(ErrorCode::kDecodeFailed, msg);
                    finish_slot(*s, StopReason::kError);
                    continue;
                }
                const Token next_tok = outcomes[idx].tok;
                if (llama_vocab_is_eog(vocab, next_tok)) {
                    finish_slot(*s, StopReason::kEndOfGeneration);
                    continue;
                }
                bool keep_going = true;
                if (Status st = emit_slot_token(*s, next_tok, std::move(outcomes[idx].lp), keep_going); !st.ok()) {
                    s->result.status = std::move(st);
                    finish_slot(*s, StopReason::kError);
                    continue;
                }
                if (!keep_going || s->IsCancelled()) {
                    finish_slot(*s, StopReason::kCancelled);
                    continue;
                }
                Emit(TelemetryKind::kTokenDecoded, 1, step_ms);
                ++plain_decode_committed;
                if (s->result.generated_tokens >= req.max_new_tokens) {
                    finish_slot(*s, StopReason::kMaxTokens);
                    continue;
                }
                if (s->pos >= n_ctx) {
                    finish_slot(*s, StopReason::kContextFull);
                    continue;
                }
                s->cur_tok = next_tok;
                (void)poll_slot_safe_point(*s);
            }
        }

        if (plan.prefill_slots == 0u && plain_decode_committed >= 2u) {
            concurrent_cost_gate.ObservePlainStep(step_ms, plain_decode_committed);
            if (concurrent_cost_gate.IsRegressed()) {
                concurrent_cost_gate.NotePlainStepInCooldown();
            }
            RecordConcurrentSpecCostSnapshot(concurrent_cost_gate.Snapshot());
        }

        active.erase(std::remove_if(active.begin(), active.end(),
                                    [](const auto& sp) { return sp->task == nullptr; }),
                     active.end());
    }
    } catch (const std::exception& ex) {
        batch_abort_fn = nullptr;
        active_cancel = nullptr;
        const std::string err_msg = FormatBoundedExceptionMessage("batch_worker", &ex);
        if (inflight_exclusive != nullptr) {
            GenerateResult res;
            res.status = Status::Error(ErrorCode::kDecodeFailed, err_msg);
            res.stop_reason = StopReason::kError;
            complete_task(inflight_exclusive, std::move(res));
            inflight_exclusive = nullptr;
        }
        if (inflight_admit != nullptr) {
            if (inflight_admit_slot < slot_busy.size()) slot_busy[inflight_admit_slot] = 0u;
            StampSlotReleased(inflight_admit_slot);
            GenerateResult res;
            res.status = Status::Error(ErrorCode::kDecodeFailed, err_msg);
            res.stop_reason = StopReason::kError;
            complete_task(inflight_admit, std::move(res));
            inflight_admit = nullptr;
        }
        for (auto& sp : active) {
            if (sp && sp->task != nullptr) {
                sp->result.status = Status::Error(ErrorCode::kDecodeFailed, err_msg);
                finish_slot(*sp, StopReason::kError);
            }
        }
        active.clear();
        prefix_coalescer.ResetActive();
        SyncCoalescerStats();
        std::fill(slot_busy.begin(), slot_busy.end(), std::uint8_t{0});
        ReleaseAllSlotOwners();
    } catch (...) {
        batch_abort_fn = nullptr;
        active_cancel = nullptr;
        if (inflight_exclusive != nullptr) {
            GenerateResult res;
            res.status = Status::Error(ErrorCode::kDecodeFailed, "batch worker internal exception");
            res.stop_reason = StopReason::kError;
            complete_task(inflight_exclusive, std::move(res));
            inflight_exclusive = nullptr;
        }
        if (inflight_admit != nullptr) {
            if (inflight_admit_slot < slot_busy.size()) slot_busy[inflight_admit_slot] = 0u;
            StampSlotReleased(inflight_admit_slot);
            GenerateResult res;
            res.status = Status::Error(ErrorCode::kDecodeFailed, "batch worker internal exception");
            res.stop_reason = StopReason::kError;
            complete_task(inflight_admit, std::move(res));
            inflight_admit = nullptr;
        }
        for (auto& sp : active) {
            if (sp && sp->task != nullptr) {
                sp->result.status = Status::Error(ErrorCode::kDecodeFailed, "batch worker internal exception");
                finish_slot(*sp, StopReason::kError);
            }
        }
        active.clear();
        prefix_coalescer.ResetActive();
        SyncCoalescerStats();
        std::fill(slot_busy.begin(), slot_busy.end(), std::uint8_t{0});
        ReleaseAllSlotOwners();
    }

    // Mark stopped under `queue_mu` BEFORE draining so no new caller can enqueue
    // onto an exited worker thread after an abnormal termination.
    std::deque<PendingRequest*> leftover;
    {
        std::lock_guard<std::mutex> qlock(queue_mu);
        worker_stop.store(true, std::memory_order_release);
        leftover.swap(pending_queue);
        queued_prompt_bytes_locked = 0;
        pending_prompt_bytes.store(0, std::memory_order_release);
        pending_count.store(0, std::memory_order_relaxed);
        pending_exclusive_count.store(0, std::memory_order_relaxed);
    }
    for (PendingRequest* task : leftover) {
        GenerateResult res;
        res.status = Status::Error(ErrorCode::kNotLoaded, "backend unloaded before request started");
        res.stop_reason = StopReason::kError;
        complete_task(task, std::move(res));
    }
}

}  // namespace sonder::backends::llamacpp
