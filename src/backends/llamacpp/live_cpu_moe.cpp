#include "live_cpu_moe.hpp"
#include "gguf_q4_moe_pack.hpp"
#include "routed_cpu_moe.hpp"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <span>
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
};

namespace {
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

bool PrepareBlock(LiveCpuMoe::Block& dst, const llama_sonder_moe_layer& l, std::string& why) {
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
    // Read immutable loaded bytes directly, in bounded stripes, without reopening a GGUF.
    const gguf_moe::TensorTriplet routed{View(l.gate), View(l.up), View(l.down)};
    const gguf_moe::TensorTriplet shared{View(l.shared_gate), View(l.shared_up), View(l.shared_down)};
    if (!gguf_moe::PackLayer(routed, &shared, gguf_moe::DownEncoding::Native,
                             std::numeric_limits<std::size_t>::max(), dst.bank, &why)) return false;
    if (!cpu_moe::Prepare(dst.layer, dst.bank, rows, gamma, l.eps, 1.f)) return reject("moe_prepare_failed");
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
                                         std::atomic<std::uint64_t>& counter, std::string& reason) {
    if (!ctx || std::endian::native != std::endian::little) {
        reason = "unsupported_context_or_endianness";
        return {};
    }
    try {
        const int count = llama_model_n_layer(llama_get_model(ctx));
        auto state = std::make_shared<LiveCpuMoe>();
        state->counter = &counter;
        int max_hidden = 0;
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
            if (!PrepareBlock(*block, view, reason)) return {};
            max_hidden = std::max(max_hidden, block->bank.ffn_dim);
            state->blocks.back() = std::move(block);
        }
        if (!max_hidden) {
            reason = "no_routed_layers";
            return {};
        }
        state->scratch.q.Ensure(8, 3, width, max_hidden);
        state->team = std::make_unique<RoutedMoeTeam>(
            threads >= 8 ? 8 : threads >= 4 ? 4 : threads >= 2 ? 2 : 1);
        llama_sonder_set_moe_hook(ctx, Build, Failed, state.get());
        return state;
    } catch (const std::exception&) {
        reason = "cpu_moe_resource_failure";
        return {};
    }
}
}  // namespace sonder::backends::llamacpp
