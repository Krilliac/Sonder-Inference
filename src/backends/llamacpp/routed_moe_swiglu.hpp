// Wave-14 lane04 B3 Coupled-Scale INT4 Fused AVX2 Routed SwiGLU CPU Microkernel.
//
// Features:
//   - Single-pass FP32 -> Q8_0 input quantization shared across shared_expert + top_k routed experts.
//   - Interleaved `RoutedMoePair` Q4_0 gate+up 8-row panels (`VPSIGNB` + `VPMADDUBSW` + `VPMADDWD` + F16C).
//   - `< 1.06 ULP` Remez `exp2` stable SwiGLU (`z < -126` gradual underflow, NaN-propagating).
//   - Inline Q8_0 hidden packing + Q4_0 down-projection output mixing (never materializes [H] FP32).
//   - Load/export-time B3 Coupled Gate/Up Scale Optimizer minimizing route-weighted SwiGLU product MSE.
//   - Bit-exact portable scalar fallback + runtime CPUID/OSXSAVE/XGETBV/AVX2/FMA/F16C dispatch.
//   - Persistent thread-pool execution hook (`RoutedMoeTeam`) with 1T == NT bit-exact outputs.
#pragma once

#include <barrier>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "routed_moe_swiglu_avx2_internal.hpp"

namespace sonder::backends::llamacpp {

// RAII test hook: forces baseline scalar execution across all routed MoE SwiGLU kernels
// on the calling thread.
class ScopedForceRoutedMoeScalarForTest {
public:
    explicit ScopedForceRoutedMoeScalarForTest(bool force = true) noexcept;
    ~ScopedForceRoutedMoeScalarForTest() noexcept;
    ScopedForceRoutedMoeScalarForTest(const ScopedForceRoutedMoeScalarForTest&) = delete;
    ScopedForceRoutedMoeScalarForTest& operator=(const ScopedForceRoutedMoeScalarForTest&) = delete;

private:
    bool prev_ = false;
};

[[nodiscard]] bool HasRoutedMoeAvx2Support() noexcept;

// Runtime-dispatched primitives: bit-exact between AVX2 and scalar fallback for quantized
// INT4xINT8 accumulation, FWHT32, Remez exp2/SwiGLU, and Q8 packing; bounded FP32 FMA
// reduction tolerance for `RoutedMoeDenseFp32Mix` (4-accumulator SIMD reduction tree vs serial).
void RoutedMoeFwht32(float* x, bool allow_avx2 = true) noexcept;
void RoutedMoeExp2Neg8(const float* x, float* y, bool allow_avx2 = true) noexcept;
void RoutedMoeQuantizeQ8(const float* x, RoutedMoeQ8* y, bool allow_avx2 = true) noexcept;
void RoutedMoeSwiGluProduct8(const float* g, const float* u, float* h, bool allow_avx2 = true) noexcept;
void RoutedMoeProjectPanel(const RoutedMoePanel* w, const RoutedMoeQ8* x, int blocks, float* y,
                           bool allow_avx2 = true) noexcept;
void RoutedMoeFusedPairToQ8(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, RoutedMoeQ8* h,
                            bool allow_avx2 = true) noexcept;
void RoutedMoeFusedPairToQ8Had32(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, RoutedMoeQ8* h,
                                 bool allow_avx2 = true) noexcept;
void RoutedMoeFusedPairProbe(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, float* h,
                             bool allow_avx2 = true) noexcept;
void RoutedMoeDownProjectMix(const RoutedMoePanel* w, const RoutedMoeQ8* x, int blocks, float* y,
                             float route, bool add, bool allow_avx2 = true) noexcept;
void RoutedMoeDenseFp32Mix(const float* w, const float* x, int k, float* y,
                           float route, bool add, bool allow_avx2 = true) noexcept;
void RoutedMoePackPanelRtn(const float* w, int k, RoutedMoePanel* out, bool allow_avx2 = true) noexcept;
void RoutedMoePackPairRtn(const float* gate, const float* up, int k, RoutedMoePair* out,
                          bool allow_avx2 = true);
RoutedMoeFitResult RoutedMoeFitCoupledRow(const float* gate, const float* up, int k,
                                          RoutedMoePair* w, int row,
                                          const float* design, const float* route2,
                                          float* scratch, bool allow_avx2 = true) noexcept;
RoutedMoeFitResult RoutedMoeFitDownScaleRow(const float* rot_down_row, RoutedMoePanel* panel, int row,
                                            const float* design_h32, bool allow_avx2 = true) noexcept;

// Persistent worker team (caller + `num_threads - 1` workers) with phase barriers.
class RoutedMoeTeam {
public:
    explicit RoutedMoeTeam(int num_threads);
    ~RoutedMoeTeam();
    RoutedMoeTeam(const RoutedMoeTeam&) = delete;
    RoutedMoeTeam& operator=(const RoutedMoeTeam&) = delete;

    [[nodiscard]] int num_threads() const noexcept { return num_threads_; }

    void Run(int active_threads, const std::function<void(int, int)>& fn);

private:
    void Execute(int tid) noexcept;

    int num_threads_ = 1;
    int active_threads_ = 1;
    std::barrier<> sync_;
    const std::function<void(int, int)>* job_ = nullptr;
    std::vector<std::thread> workers_;
    std::vector<std::exception_ptr> errors_;
    bool stop_ = false;
};

struct RoutedMoeExpertPacked {
    std::vector<RoutedMoePair> gate_up;  // [(H / 8) * (D / 32)]
    std::vector<RoutedMoePanel> down;    // [(D / 8) * (H / 32)]
};

struct RoutedMoeLayerPacked {
    int dim = 0;          // D, multiple of 32
    int ffn_dim = 0;      // H, multiple of 32
    int num_experts = 0;  // E, expert 0 is shared_expert
    bool down_had32 = false;  // Wave-15B lane07 B4/B5: down_proj pre-rotated by Had32
    std::vector<RoutedMoeExpertPacked> experts;
};

// Token routing entry: expert 0 is evaluated first with weight `shared_weight`, followed by
// `routed_ids[0..top_k-1]` with `routed_weights[0..top_k-1]`.
struct RoutedMoeTokenRoute {
    float shared_weight = 1.0F;
    std::vector<int> routed_ids;
    std::vector<float> routed_weights;
};

struct RoutedMoeWorkspace {
    std::vector<RoutedMoeQ8> x_q8;  // [M * (D / 32)]
    std::vector<RoutedMoeQ8> h_q8;  // [M * active_per_tok * (H / 32)]

    void Ensure(std::size_t num_tokens, std::size_t max_active_per_tok, int dim, int ffn_dim);
};

// Packs a full MoE layer (`E` experts, each with row-major `gate[H,D]`, `up[H,D]`, `down[D,H]`)
// into interleaved `RoutedMoePair` + `RoutedMoePanel` RTN buffers.
bool PackRoutedMoeLayerRtn(int dim, int ffn_dim, int num_experts,
                           const std::vector<const float*>& gate_ptrs,
                           const std::vector<const float*>& up_ptrs,
                           const std::vector<const float*>& down_ptrs,
                           RoutedMoeLayerPacked& out,
                           std::string* err_out = nullptr,
                           bool allow_avx2 = true);

// Applies offline/load-time B3 Coupled Gate/Up Scale Optimization across all experts and rows
// of `layer`. `calib_inputs` is row-major `[kRoutedMoeCal, dim]` (`64 x D`).
// `expert_route_sq[e * kRoutedMoeCal + t]` holds `r_{e,t}^2` for expert `e`, calibration token `t`.
bool FitRoutedMoeLayerCoupledScales(RoutedMoeLayerPacked& layer,
                                    const std::vector<const float*>& gate_ptrs,
                                    const std::vector<const float*>& up_ptrs,
                                    const float* calib_inputs,
                                    const float* expert_route_sq,
                                    RoutedMoeFitResult& aggregate_out,
                                    std::string* err_out = nullptr,
                                    bool allow_avx2 = true);

// Wave-15B lane07 B5 packer: packs gate/up with B3 coupled-scale optimization, rotates down_proj
// rows by normalized Had32, packs Q4_0 panels, and optionally fits per-block closed-form least-squares
// binary16 down scales against the 64 rotated dequantized B3 hidden vectors (`fit_down_scales = true`).
bool PackRoutedMoeLayerB5Had32(int dim, int ffn_dim, int num_experts,
                               const std::vector<const float*>& gate_ptrs,
                               const std::vector<const float*>& up_ptrs,
                               const std::vector<const float*>& down_ptrs,
                               const float* calib_inputs,
                               const float* expert_route_sq,
                               RoutedMoeLayerPacked& out,
                               RoutedMoeFitResult& gate_up_fit_out,
                               RoutedMoeFitResult& down_fit_out,
                               bool fit_down_scales = true,
                               std::string* err_out = nullptr,
                               bool allow_avx2 = true);

namespace predispatch {
struct Router;
struct Route;
}  // namespace predispatch

// Evaluates a batch of `M` tokens (`x_fp32` is `[M, D]`, `y_fp32` is `[M, D]`) through the
// fused single-pass Q8_0 -> Pair SwiGLU Q8_0 -> Down mix pipeline.
bool EvaluateRoutedMoeLayerFused(const RoutedMoeLayerPacked& layer,
                                 const float* x_fp32,
                                 const std::vector<RoutedMoeTokenRoute>& routes,
                                 RoutedMoeWorkspace& ws,
                                 float* y_fp32,
                                 RoutedMoeTeam* team = nullptr,
                                 int num_threads = 1,
                                 std::string* err_out = nullptr,
                                 bool allow_avx2 = true);

// Single-token fused K1 predispatch (`RMSNorm + Router GEMV + Top-k + Q8_0 Pack + L2 Prefetch`)
// directly into `ws.x_q8` followed by Phase 2/3 MoE evaluation WITHOUT double-quantizing `ws.x_q8`.
// Handles the shared-expert-0 layout (`router` candidate `i` maps to `layer.experts[i + 1]`).
bool EvaluateRoutedMoeLayerWithPredispatch(const RoutedMoeLayerPacked& layer,
                                           const predispatch::Router& router,
                                           const float* x_fp32,
                                           const float* rms_gamma,
                                           float rms_eps,
                                           int top_k,
                                           float shared_weight,
                                           RoutedMoeWorkspace& ws,
                                           float* y_fp32,
                                           predispatch::Route* route_out = nullptr,
                                           RoutedMoeTeam* team = nullptr,
                                           int num_threads = 1,
                                           std::string* err_out = nullptr,
                                           bool allow_avx2 = true);

}  // namespace sonder::backends::llamacpp
