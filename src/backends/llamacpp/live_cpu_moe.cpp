#include "live_cpu_moe.hpp"
#include "gguf_q4_moe_pack.hpp"
#include "routed_cpu_moe.hpp"
#include "routed_moe_swiglu.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sonder::backends::llamacpp {
using predispatch::width;

struct LiveCpuMoe {
    struct Block {
        LiveCpuMoe* owner;
        RoutedMoeLayerPacked bank;
        cpu_moe::Layer layer;
    };
    std::vector<std::unique_ptr<Block>> blocks;
    cpu_moe::Scratch scratch;
    std::unique_ptr<RoutedMoeTeam> team;
    std::atomic<std::uint64_t>* counter = nullptr;
    std::atomic<bool> failed{false};
    std::atomic<bool> has_route_observer{false};
    std::mutex route_observer_mu;
    LiveCpuMoeRouteObserver route_observer;
    std::uint64_t resident_bytes = 0;
    bool down_had32 = false;
    std::string down_encoding = "native";
    LiveCpuMoePq2DispatchFn pq2_dispatch = nullptr;
    void* pq2_ctx = nullptr;
    adaptive_moe::Counters adaptive_counters{};
};

namespace {
// Cap temporary FP32 staging buffers used by opt-in PackRoutedMoeLayerB5Had32 conversion.
constexpr std::size_t kMaxB5Fp32StagingBytes = std::size_t{512} << 20;

// No reinterpretation of CPU_REPACK, accelerator buffers or non-native views.
bool Native(const ggml_tensor* t, ggml_type type, int64_t d, int64_t rows, int64_t count = 1) {
    return t && t->type == type && t->data && t->buffer &&
           ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_buffer_type() &&
           t->ne[0] == d && t->ne[1] == rows && t->ne[2] == count && t->ne[3] == 1 &&
           ggml_is_contiguous(t) && t->nb[0] == ggml_type_size(type);
}

gguf_moe::Q4TensorView View(const ggml_tensor* t) {
    const std::span<const std::byte> bytes(static_cast<const std::byte*>(t->data), ggml_nbytes(t));
    return {{bytes, nullptr, 0}, 0, static_cast<std::uint64_t>(t->ne[2]),
            static_cast<std::uint64_t>(t->ne[1]), static_cast<std::uint64_t>(t->ne[0]),
            t->nb[0], t->nb[1], t->nb[2], static_cast<std::uint32_t>(t->type)};
}

bool CheckedMul(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) return false;
    out = a * b;
    return true;
}

std::uint64_t SatAddU64(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b ? std::numeric_limits<std::uint64_t>::max() : a + b;
}

std::uint64_t SatMulU64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return a > std::numeric_limits<std::uint64_t>::max() / b ? std::numeric_limits<std::uint64_t>::max() : a * b;
}

std::uint64_t BankBytes(const RoutedMoeLayerPacked& bank) noexcept {
    std::uint64_t bytes = 0;
    for (const auto& ex : bank.experts) {
        bytes = SatAddU64(bytes, SatMulU64(static_cast<std::uint64_t>(ex.gate_up.size()), sizeof(RoutedMoePair)));
        bytes = SatAddU64(bytes, SatMulU64(static_cast<std::uint64_t>(ex.down.size()), sizeof(RoutedMoePanel)));
    }
    return bytes;
}

bool ModelMetadataSaysHad32(const llama_model* model) noexcept {
    if (!model) return false;
    char buf[64]{};
    const int32_t n = llama_model_meta_val_str(model, "sonder.moe.down_had32", buf, sizeof(buf));
    if (n <= 0) return false;
    const std::size_t len = static_cast<std::size_t>(std::min<int32_t>(n, static_cast<int32_t>(sizeof(buf) - 1)));
    for (std::size_t i = 0; i < len; ++i) {
        buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(buf[i])));
    }
    const std::string_view val(buf, len);
    return val == "true" || val == "1" || val == "yes" || val == "already_had32_rotated";
}

bool DequantQ4RowToF32(const ggml_tensor* t, std::int64_t expert_idx, std::int64_t row_idx,
                       std::size_t cols, float* dst) noexcept {
    const auto* type_traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    if (!type_traits || !type_traits->to_float) return false;
    const std::byte* base = static_cast<const std::byte*>(t->data);
    const std::byte* src = base + static_cast<std::size_t>(expert_idx) * t->nb[2] +
                           static_cast<std::size_t>(row_idx) * t->nb[1];
    type_traits->to_float(src, dst, static_cast<int64_t>(cols));
    return true;
}

bool PackBlockB5Had32(const llama_sonder_moe_layer& l, int e_routed, int h,
                      RoutedMoeLayerPacked& out, std::string& why) {
    const int total_e = e_routed + 1;  // expert 0 = shared, 1..e_routed = routed
    std::size_t mat_elems = 0;
    std::size_t per_expert_bytes = 0;
    std::size_t total_staging_bytes = 0;
    if (!CheckedMul(static_cast<std::size_t>(h), static_cast<std::size_t>(width), mat_elems) ||
        !CheckedMul(mat_elems, 3u * sizeof(float), per_expert_bytes) ||
        !CheckedMul(static_cast<std::size_t>(total_e), per_expert_bytes, total_staging_bytes)) {
        why = "b5_had32_size_overflow";
        return false;
    }
    if (total_staging_bytes > kMaxB5Fp32StagingBytes) {
        why = "b5_had32_budget_exceeded";
        return false;
    }

    std::size_t all_gate_elems = 0;
    if (!CheckedMul(static_cast<std::size_t>(total_e), mat_elems, all_gate_elems)) {
        why = "b5_had32_size_overflow";
        return false;
    }
    std::vector<float> gate_f32(all_gate_elems);
    std::vector<float> up_f32(all_gate_elems);
    std::vector<float> down_f32(all_gate_elems);
    std::vector<const float*> gate_ptrs(static_cast<std::size_t>(total_e), nullptr);
    std::vector<const float*> up_ptrs(static_cast<std::size_t>(total_e), nullptr);
    std::vector<const float*> down_ptrs(static_cast<std::size_t>(total_e), nullptr);

    for (int ei = 0; ei < total_e; ++ei) {
        const bool is_shared = (ei == 0);
        const std::int64_t src_e = is_shared ? 0 : (ei - 1);
        const ggml_tensor* tg = is_shared ? l.shared_gate : l.gate;
        const ggml_tensor* tu = is_shared ? l.shared_up : l.up;
        const ggml_tensor* td = is_shared ? l.shared_down : l.down;
        const std::size_t base_off = static_cast<std::size_t>(ei) * mat_elems;
        float* g_dst = gate_f32.data() + base_off;
        float* u_dst = up_f32.data() + base_off;
        float* d_dst = down_f32.data() + base_off;
        for (int r = 0; r < h; ++r) {
            if (!DequantQ4RowToF32(tg, src_e, r, width, g_dst + static_cast<std::size_t>(r) * width) ||
                !DequantQ4RowToF32(tu, src_e, r, width, u_dst + static_cast<std::size_t>(r) * width)) {
                why = "b5_had32_dequant_failed";
                return false;
            }
        }
        for (int r = 0; r < width; ++r) {
            if (!DequantQ4RowToF32(td, src_e, r, static_cast<std::size_t>(h),
                                   d_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(h))) {
                why = "b5_had32_dequant_failed";
                return false;
            }
        }
        gate_ptrs[static_cast<std::size_t>(ei)] = g_dst;
        up_ptrs[static_cast<std::size_t>(ei)] = u_dst;
        down_ptrs[static_cast<std::size_t>(ei)] = d_dst;
    }

    RoutedMoeFitResult gu_fit{};
    RoutedMoeFitResult dn_fit{};
    if (!PackRoutedMoeLayerB5Had32(width, h, total_e, gate_ptrs, up_ptrs, down_ptrs,
                                   /*calib_inputs=*/nullptr, /*expert_route_sq=*/nullptr,
                                   out, gu_fit, dn_fit, /*fit_down_scales=*/false, &why,
                                   /*allow_avx2=*/HasRoutedMoeAvx2Support())) {
        if (why.empty()) why = "b5_had32_pack_failed";
        return false;
    }
    return true;
}

void RouteObserverTrampoline(void* ctx, int layer_id, const int* expert_ids, int count) {
    auto* state = static_cast<LiveCpuMoe*>(ctx);
    if (!state || !expert_ids || count <= 0 || layer_id < 0 ||
        !state->has_route_observer.load(std::memory_order_acquire)) {
        return;
    }
    LiveCpuMoeRouteObserver cb;
    {
        std::lock_guard<std::mutex> lk(state->route_observer_mu);
        cb = state->route_observer;
    }
    if (!cb) return;
    const auto u_layer = static_cast<std::uint32_t>(layer_id);
    for (int i = 0; i < count; ++i) {
        if (expert_ids[i] >= 0) {
            cb(u_layer, static_cast<std::uint32_t>(expert_ids[i]));
        }
    }
}

bool PrepareBlock(LiveCpuMoe::Block& dst, int layer_idx, const llama_sonder_moe_layer& l,
                  CpuMoeDownEncoding effective_encoding, const LiveCpuMoeAdaptiveOptions& adaptive,
                  int& out_resolved_max_k, std::string& why) {
    auto reject = [&](const char* reason) { why = reason; return false; };
    if (!l.router || !l.gate || !l.shared_gate) return reject("missing_moe_tensor");
    const auto e = l.router->ne[1];
    const auto h = l.gate->ne[1];
    if (e < 3 || e > 16 || h <= 0 || h > std::numeric_limits<int>::max() || h % 32 ||
        !std::isfinite(l.eps) || l.eps <= 0) return reject("unsupported_moe_geometry");
    if (!Native(l.router, GGML_TYPE_F32, width, e) || !Native(l.gamma, GGML_TYPE_F32, width, 1) ||
        !Native(l.bias, GGML_TYPE_F32, e, 1)) return reject("unsupported_router_or_norm_layout");
    const std::span rows(static_cast<const float*>(l.router->data), static_cast<std::size_t>(width * e));
    const std::span gamma(static_cast<const float*>(l.gamma->data), static_cast<std::size_t>(width));
    for (auto v : rows) if (!std::isfinite(v)) return reject("nonfinite_router");
    for (auto v : gamma) if (!std::isfinite(v)) return reject("nonfinite_gamma");
    for (int i = 0; i < e; ++i)
        if (static_cast<const float*>(l.bias->data)[i] != 0.f) return reject("unsupported_expert_bias");
    for (const auto* t : {l.gate, l.up, l.down, l.shared_gate, l.shared_up, l.shared_down}) {
        if (!t || t->type != GGML_TYPE_Q4_0) return reject("expected_q4_0_experts");
    }
    if (!Native(l.gate, GGML_TYPE_Q4_0, width, h, e) || !Native(l.up, GGML_TYPE_Q4_0, width, h, e) ||
        !Native(l.down, GGML_TYPE_Q4_0, h, width, e) ||
        !Native(l.shared_gate, GGML_TYPE_Q4_0, width, h) || !Native(l.shared_up, GGML_TYPE_Q4_0, width, h) ||
        !Native(l.shared_down, GGML_TYPE_Q4_0, h, width)) return reject("unsupported_expert_layout");

    if (effective_encoding == CpuMoeDownEncoding::kB5Had32) {
        if (!PackBlockB5Had32(l, static_cast<int>(e), static_cast<int>(h), dst.bank, why)) return false;
    } else {
        const gguf_moe::DownEncoding pack_enc =
            (effective_encoding == CpuMoeDownEncoding::kAlreadyHad32Rotated)
                ? gguf_moe::DownEncoding::AlreadyHad32Rotated
                : gguf_moe::DownEncoding::Native;
        // Read immutable loaded bytes directly, in bounded stripes, without reopening a GGUF.
        const gguf_moe::TensorTriplet routed{View(l.gate), View(l.up), View(l.down)};
        const gguf_moe::TensorTriplet shared{View(l.shared_gate), View(l.shared_up), View(l.shared_down)};
        if (!gguf_moe::PackLayer(routed, &shared, pack_enc,
                                 std::numeric_limits<std::size_t>::max(), dst.bank, &why)) return false;
    }
    if (!cpu_moe::Prepare(dst.layer, dst.bank, rows, gamma, l.eps, 1.f)) return reject("moe_prepare_failed");
    dst.layer.layer_id = layer_idx;
    // Wire unconditionally once at load time so SetLiveCpuMoeRouteObserver never mutates layer fields concurrently.
    dst.layer.route_observer = &RouteObserverTrampoline;
    dst.layer.route_observer_ctx = dst.owner;
    if (dst.owner != nullptr && dst.owner->pq2_dispatch != nullptr) {
        dst.layer.pq2_routed_dispatch = dst.owner->pq2_dispatch;
        dst.layer.pq2_routed_ctx = dst.owner->pq2_ctx;
    }
    if (adaptive.enabled) {
        adaptive_moe::Policy layer_policy = adaptive.policy;
        layer_policy.max_k = std::min(layer_policy.max_k, dst.layer.router.experts);
        if (!adaptive_moe::Valid(layer_policy, dst.layer.router.experts)) {
            return reject("invalid_adaptive_moe_policy");
        }
        dst.layer.adaptive_enabled = true;
        dst.layer.adaptive_policy = layer_policy;
        dst.layer.adaptive_counters = dst.owner != nullptr ? &dst.owner->adaptive_counters : nullptr;
        out_resolved_max_k = std::max(out_resolved_max_k, layer_policy.max_k);
    }
    return true;
}

// Only ggml worker zero owns the callback. The dedicated team handles all expert parallelism.
// The context serializes graph execution, so blocks can share scratch and team.
void Execute(ggml_tensor* dst, const ggml_tensor* src, int ith, int, void* data) noexcept {
    if (ith != 0) return;  // Some CPU plans call every ggml worker even with n_tasks = 1.
    auto& block = *static_cast<LiveCpuMoe::Block*>(data);
    auto& state = *block.owner;
    try {
        if (cpu_moe::Evaluate(block.layer, static_cast<int>(src->ne[1]), static_cast<const float*>(src->data),
                              static_cast<float*>(dst->data), state.scratch, *state.team, cpu_moe::Path::Fused)) {
            state.counter->fetch_add(1, std::memory_order_relaxed);
            return;
        }
    } catch (...) {
        // No exceptions across ggml's C callback boundary.
    }
    std::memset(dst->data, 0, ggml_nbytes(dst));
    state.failed.store(true, std::memory_order_release);
}

bool Failed(void* data) noexcept {
    return static_cast<LiveCpuMoe*>(data)->failed.exchange(false, std::memory_order_acq_rel);
}

ggml_tensor* Build(ggml_context* ctx, ggml_tensor* x, int il, void* data) noexcept {
    auto& state = *static_cast<LiveCpuMoe*>(data);
    if (!ctx || !x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        x->ne[0] != width || x->ne[1] < 1 || x->ne[1] > 8 || x->ne[2] != 1 || x->ne[3] != 1 ||
        il < 0 || static_cast<std::size_t>(il) >= state.blocks.size() || !state.blocks[il]) return nullptr;
    return ggml_map_custom1(ctx, x, Execute, 1, state.blocks[il].get());
}
}  // namespace

std::shared_ptr<LiveCpuMoe> InstallCpuMoe(llama_context* ctx, int threads,
                                          std::atomic<std::uint64_t>& counter, std::string& reason,
                                          CpuMoeDownEncoding requested_encoding,
                                          LiveCpuMoeInstallResult* out_info,
                                          LiveCpuMoeRouteObserver route_observer,
                                          LiveCpuMoePq2DispatchFn pq2_dispatch,
                                          void* pq2_ctx,
                                          LiveCpuMoeAdaptiveOptions adaptive) {
    if (out_info) *out_info = {};
    if (!ctx || std::endian::native != std::endian::little) {
        reason = "unsupported_context_or_endianness";
        return {};
    }
    if (adaptive.enabled &&
        (!std::isfinite(adaptive.policy.p) || adaptive.policy.p <= 0.0F || adaptive.policy.p > 1.0F ||
         adaptive.policy.min_k < 1 || adaptive.policy.min_k > adaptive.policy.max_k ||
         adaptive.policy.max_k > adaptive_moe::kMaxSelected)) {
        reason = "invalid_adaptive_moe_policy";
        return {};
    }
    CpuMoeDownEncoding effective_encoding = requested_encoding;
    if (effective_encoding == CpuMoeDownEncoding::kAuto) {
        effective_encoding = ModelMetadataSaysHad32(llama_get_model(ctx))
                                 ? CpuMoeDownEncoding::kAlreadyHad32Rotated
                                 : CpuMoeDownEncoding::kNative;
    } else if (effective_encoding != CpuMoeDownEncoding::kNative &&
               effective_encoding != CpuMoeDownEncoding::kAlreadyHad32Rotated &&
               effective_encoding != CpuMoeDownEncoding::kB5Had32) {
        reason = "invalid_cpu_moe_down_encoding";
        return {};
    }
    try {
        const int count = llama_model_n_layer(llama_get_model(ctx));
        auto state = std::make_shared<LiveCpuMoe>();
        state->counter = &counter;
        state->pq2_dispatch = pq2_dispatch;
        state->pq2_ctx = pq2_ctx;
        if (route_observer) {
            state->route_observer = std::move(route_observer);
            state->has_route_observer.store(true, std::memory_order_release);
        }
        state->down_encoding = std::string(ToString(effective_encoding));
        state->down_had32 = (effective_encoding != CpuMoeDownEncoding::kNative);
        int max_hidden = 0;
        int resolved_max_k = 0;
        std::uint64_t total_bytes = 0;
        for (int il = 0; il < count; ++il) {
            llama_sonder_moe_layer view{};
            const int eligible = llama_sonder_get_moe_layer(ctx, il, &view);
            if (eligible < 0) {
                reason = "unsupported_architecture_or_routing";
                return {};
            }
            state->blocks.emplace_back();
            if (!eligible) continue;
            auto block = std::make_unique<LiveCpuMoe::Block>();
            block->owner = state.get();
            if (!PrepareBlock(*block, il, view, effective_encoding, adaptive, resolved_max_k, reason)) {
                return {};
            }
            max_hidden = std::max(max_hidden, block->bank.ffn_dim);
            total_bytes = SatAddU64(total_bytes, BankBytes(block->bank));
            state->blocks.back() = std::move(block);
        }
        if (!max_hidden) {
            reason = "no_routed_layers";
            return {};
        }
        state->resident_bytes = total_bytes;
        const std::size_t workspace_slots =
            adaptive.enabled ? static_cast<std::size_t>(1 + adaptive_moe::kMaxSelected) : std::size_t{3};
        state->scratch.q.Ensure(8, workspace_slots, width, max_hidden);
        state->team = std::make_unique<RoutedMoeTeam>(
            threads >= 8 ? 8 : threads >= 4 ? 4 : threads >= 2 ? 2 : 1);
        llama_sonder_set_moe_hook(ctx, Build, Failed, state.get());
        if (out_info) {
            out_info->down_had32 = state->down_had32;
            out_info->down_encoding = state->down_encoding;
            out_info->resident_bytes = state->resident_bytes;
            out_info->adaptive_enabled = adaptive.enabled;
            out_info->adaptive_top_p = adaptive.enabled ? adaptive.policy.p : 0.0F;
            out_info->adaptive_max_k = adaptive.enabled ? resolved_max_k : 0;
        }
        return state;
    } catch (const std::exception&) {
        reason = "cpu_moe_resource_failure";
        return {};
    }
}

void SetLiveCpuMoeRouteObserver(LiveCpuMoe* state, LiveCpuMoeRouteObserver route_observer) {
    if (!state) return;
    const bool has_cb = static_cast<bool>(route_observer);
    {
        std::lock_guard<std::mutex> lk(state->route_observer_mu);
        state->route_observer = std::move(route_observer);
    }
    state->has_route_observer.store(has_cb, std::memory_order_release);
}

std::uint64_t GetLiveCpuMoeResidentBytes(const LiveCpuMoe* state) noexcept {
    return state ? state->resident_bytes : 0u;
}

adaptive_moe::Snapshot GetLiveCpuMoeAdaptiveSnapshot(const LiveCpuMoe* state) noexcept {
    return state ? state->adaptive_counters.Read() : adaptive_moe::Snapshot{};
}
}  // namespace sonder::backends::llamacpp
