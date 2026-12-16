// Deterministic unit and numeric parity tests for SI patches 0006
// (third_party/ggml-patches/0006-rdna4-vulkan-perf.patch) and 0007
// (third_party/ggml-patches/0007-rdna4-hip-perf.patch).
//
// Exercises the exact GGML ops and shapes tuned for AMD RDNA4 (gfx1200) on
// Vulkan and HIP (and runs identically on CUDA/CPU):
//   - GGML_OP_ARGMAX across small, 32K, and 152K vocabularies (edges, negatives,
//     multi-row batches, tie-breaking);
//   - F16 GGML_OP_MUL_MAT decode GEMV (ncols=1, 4; odd row counts; unfused,
//     bias-fused, and fused SwiGLU via ggml_swiglu_split);
//   - Quantized GGML_OP_MUL_MAT GEMV (Q8_0, Q4_K, IQ4_XS; ncols=1, 4; K=1024
//     small-K and K=2048 regular paths);
//   - Prefill GGML_OP_MUL_MAT (F16 and Q8_0, ncols=128, exercising coopmat1
//     cache_a hoisting and Q8_0 row-multiplicity);
//   - Causal GGML_OP_FLASH_ATTN_EXT (D=128, N_kv=512, GQA, N_q=1 and N_q=128).
//
// No external GGUF files are required: every input is deterministically
// synthesized and every discrete GPU backend present in the build is checked
// against the CPU GGML backend (and scalar reference where applicable).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace {

struct GgmlCtxDeleter {
    void operator()(ggml_context* ctx) const noexcept {
        if (ctx != nullptr) ggml_free(ctx);
    }
};
using GgmlCtxPtr = std::unique_ptr<ggml_context, GgmlCtxDeleter>;

struct BackendDeleter {
    void operator()(ggml_backend_t b) const noexcept {
        if (b != nullptr) ggml_backend_free(b);
    }
};
using BackendPtr = std::unique_ptr<ggml_backend, BackendDeleter>;

struct BufferDeleter {
    void operator()(ggml_backend_buffer_t buf) const noexcept {
        if (buf != nullptr) ggml_backend_buffer_free(buf);
    }
};
using BufferPtr = std::unique_ptr<ggml_backend_buffer, BufferDeleter>;

struct TestBackend {
    std::string name;
    BackendPtr backend;
};

// Enumerate the CPU reference backend and all discrete GPU backends registered
// in this build. Integrated GPUs are intentionally excluded so dual-GPU hosts
// only exercise discrete accelerators.
std::vector<TestBackend> MakeDiscreteGpuBackends() {
    std::vector<TestBackend> out;
    const std::size_t count = ggml_backend_dev_count();
    for (std::size_t i = 0; i < count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr) continue;
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        if (b == nullptr) continue;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        out.push_back(TestBackend{props.name != nullptr ? props.name : "gpu", BackendPtr(b)});
    }
    return out;
}

BackendPtr MakeCpuBackend() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    REQUIRE(cpu != nullptr);
    return BackendPtr(cpu);
}

// Deterministic xorshift32 PRNG producing values in [-scale, +scale].
class DetRng {
public:
    explicit DetRng(std::uint32_t seed) : state_(seed == 0u ? 0x9e3779b9u : seed) {}

    std::uint32_t next_u32() noexcept {
        std::uint32_t x = state_;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state_ = x;
        return x;
    }

    float uniform(float scale) noexcept {
        const float u = static_cast<float>(next_u32() & 0x00ffffffu) / static_cast<float>(0x00800000u) - 1.0f;
        return u * scale;
    }

private:
    std::uint32_t state_;
};

std::vector<float> FillRandomF32(std::size_t n, std::uint32_t seed, float scale) {
    DetRng rng(seed);
    std::vector<float> v(n);
    for (float& x : v) x = rng.uniform(scale);
    return v;
}

std::vector<ggml_fp16_t> ToFp16(const std::vector<float>& src) {
    std::vector<ggml_fp16_t> dst(src.size());
    ggml_fp32_to_fp16_row(src.data(), dst.data(), static_cast<std::int64_t>(src.size()));
    return dst;
}

std::vector<std::uint8_t> QuantizeMatrix(ggml_type type, const std::vector<float>& src, std::int64_t nrows,
                                         std::int64_t k) {
    const std::size_t row_bytes = ggml_row_size(type, k);
    std::vector<std::uint8_t> out(row_bytes * static_cast<std::size_t>(nrows), 0u);
    std::vector<float> imatrix;
    const float* imatrix_ptr = nullptr;
    if (ggml_quantize_requires_imatrix(type)) {
        imatrix.assign(static_cast<std::size_t>(k), 1.0f);
        imatrix_ptr = imatrix.data();
    }
    const std::size_t written = ggml_quantize_chunk(type, src.data(), out.data(), 0, nrows, k, imatrix_ptr);
    REQUIRE(written == out.size());
    return out;
}

struct MaxDiff {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    std::size_t worst_idx = 0;
};

MaxDiff CompareF32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    MaxDiff d;
    for (std::size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        REQUIRE(std::isfinite(ref[i]));
        const float abs_err = std::fabs(got[i] - ref[i]);
        const float denom = std::max(1.0f, std::fabs(ref[i]));
        const float rel_err = abs_err / denom;
        if (abs_err > d.max_abs) {
            d.max_abs = abs_err;
            d.worst_idx = i;
        }
        if (rel_err > d.max_rel) {
            d.max_rel = rel_err;
        }
    }
    return d;
}

std::vector<std::int32_t> RunArgmax(ggml_backend_t backend, const std::vector<float>& input, std::int64_t ne0,
                                    std::int64_t ne1) {
    const std::size_t meta_bytes = ggml_tensor_overhead() * 8u + ggml_graph_overhead();
    ggml_init_params params{meta_bytes, nullptr, true};
    GgmlCtxPtr ctx(ggml_init(params));
    REQUIRE(ctx != nullptr);

    ggml_tensor* a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
    ggml_tensor* out = ggml_argmax(ctx.get(), a);
    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    REQUIRE(buf != nullptr);
    ggml_backend_tensor_set(a, input.data(), 0, input.size() * sizeof(float));

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    REQUIRE(st == GGML_STATUS_SUCCESS);

    std::vector<std::int32_t> result(static_cast<std::size_t>(ne1), -1);
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(std::int32_t));
    return result;
}

std::vector<float> RunMulMat(ggml_backend_t backend, ggml_type w_type, const void* w_bytes, std::size_t w_nbytes,
                             const std::vector<float>& x, std::int64_t k, std::int64_t m, std::int64_t n,
                             const std::vector<float>* bias = nullptr) {
    const std::size_t meta_bytes = ggml_tensor_overhead() * 16u + ggml_graph_overhead();
    ggml_init_params params{meta_bytes, nullptr, true};
    GgmlCtxPtr ctx(ggml_init(params));
    REQUIRE(ctx != nullptr);

    ggml_tensor* tw = ggml_new_tensor_2d(ctx.get(), w_type, k, m);
    ggml_tensor* tx = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_tensor* mm = ggml_mul_mat(ctx.get(), tw, tx);
    ggml_tensor* tb = nullptr;
    ggml_tensor* out = mm;
    if (bias != nullptr) {
        tb = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, m);
        out = ggml_add(ctx.get(), mm, tb);
    }

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    REQUIRE(buf != nullptr);
    REQUIRE(ggml_nbytes(tw) == w_nbytes);
    ggml_backend_tensor_set(tw, w_bytes, 0, w_nbytes);
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    if (tb != nullptr) {
        ggml_backend_tensor_set(tb, bias->data(), 0, bias->size() * sizeof(float));
    }

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    REQUIRE(st == GGML_STATUS_SUCCESS);

    std::vector<float> result(static_cast<std::size_t>(m * n), 0.0f);
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    return result;
}

std::vector<float> RunFusedSwiGluF16(ggml_backend_t backend, const std::vector<ggml_fp16_t>& w_gate,
                                     const std::vector<ggml_fp16_t>& w_up, const std::vector<float>& x, std::int64_t k,
                                     std::int64_t m, std::int64_t n, const std::vector<float>* b_gate = nullptr,
                                     const std::vector<float>* b_up = nullptr) {
    const std::size_t meta_bytes = ggml_tensor_overhead() * 24u + ggml_graph_overhead();
    ggml_init_params params{meta_bytes, nullptr, true};
    GgmlCtxPtr ctx(ggml_init(params));
    REQUIRE(ctx != nullptr);

    ggml_tensor* tw_gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, k, m);
    ggml_tensor* tw_up = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, k, m);
    ggml_tensor* tx = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_tensor* gate = ggml_mul_mat(ctx.get(), tw_gate, tx);
    ggml_tensor* up = ggml_mul_mat(ctx.get(), tw_up, tx);

    ggml_tensor* tb_gate = nullptr;
    ggml_tensor* tb_up = nullptr;
    if (b_gate != nullptr) {
        tb_gate = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, m);
        gate = ggml_add(ctx.get(), gate, tb_gate);
    }
    if (b_up != nullptr) {
        tb_up = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, m);
        up = ggml_add(ctx.get(), up, tb_up);
    }
    ggml_tensor* out = ggml_swiglu_split(ctx.get(), gate, up);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    REQUIRE(buf != nullptr);
    ggml_backend_tensor_set(tw_gate, w_gate.data(), 0, w_gate.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(tw_up, w_up.data(), 0, w_up.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    if (tb_gate != nullptr) {
        ggml_backend_tensor_set(tb_gate, b_gate->data(), 0, b_gate->size() * sizeof(float));
    }
    if (tb_up != nullptr) {
        ggml_backend_tensor_set(tb_up, b_up->data(), 0, b_up->size() * sizeof(float));
    }

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    REQUIRE(st == GGML_STATUS_SUCCESS);

    std::vector<float> result(static_cast<std::size_t>(m * n), 0.0f);
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    return result;
}

std::vector<float> RunCausalFlashAttn(ggml_backend_t backend, const std::vector<float>& q_data,
                                      const std::vector<ggml_fp16_t>& k_data, const std::vector<ggml_fp16_t>& v_data,
                                      const std::vector<ggml_fp16_t>& mask_data, std::int64_t d, std::int64_t n_q,
                                      std::int64_t n_kv, std::int64_t h_q, std::int64_t h_kv, std::int64_t mask_rows) {
    const std::size_t meta_bytes = ggml_tensor_overhead() * 16u + ggml_graph_overhead();
    ggml_init_params params{meta_bytes, nullptr, true};
    GgmlCtxPtr ctx(ggml_init(params));
    REQUIRE(ctx != nullptr);

    ggml_tensor* q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, n_q, h_q, 1);
    ggml_tensor* k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, d, n_kv, h_kv, 1);
    ggml_tensor* v = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, d, n_kv, h_kv, 1);
    ggml_tensor* mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, mask_rows, 1, 1);

    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    ggml_tensor* out = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    BufferPtr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    REQUIRE(buf != nullptr);
    ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(k, k_data.data(), 0, k_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v, v_data.data(), 0, v_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    REQUIRE(st == GGML_STATUS_SUCCESS);

    std::vector<float> result(static_cast<std::size_t>(d * h_q * n_q), 0.0f);
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    return result;
}

}  // namespace

TEST_SUITE("ggml_rdna4_ops") {

TEST_CASE("argmax: small, 32K, and 152K vocab parity, negative values, unaligned tails, and ties") {
    BackendPtr cpu = MakeCpuBackend();
    std::vector<TestBackend> gpus = MakeDiscreteGpuBackends();

    const std::int64_t sizes[] = {13, 1024, 32768, 151936};
    for (const std::int64_t ne0 : sizes) {
        constexpr std::int64_t kRows = 5;
        std::vector<float> input(static_cast<std::size_t>(ne0 * kRows), -50.0f);
        DetRng rng(static_cast<std::uint32_t>(ne0 * 31 + 7));
        for (float& x : input) {
            x = -25.0f + rng.uniform(10.0f);
        }

        // Row 0: unique max at index 0.
        // Row 1: unique max at last element (ne0 - 1, tests odd/unaligned tail).
        // Row 2: all-negative row with unique max in the middle.
        // Row 3: two tied maxima inside warp 0 (indices 3 and 11).
        // Row 4: cross-warp tied maxima (indices 131 in warp 1 and 259 in warp 2
        //        for ne0 >= 1024); both Vulkan and HIP/CUDA must return 131.
        const std::int64_t expected_idx[kRows] = {0, ne0 - 1, ne0 / 2, 3, (ne0 >= 1024 ? 131 : 2)};
        input[static_cast<std::size_t>(0 * ne0 + expected_idx[0])] = 42.25f;
        input[static_cast<std::size_t>(1 * ne0 + expected_idx[1])] = 19.75f;
        input[static_cast<std::size_t>(2 * ne0 + expected_idx[2])] = -0.125f;
        input[static_cast<std::size_t>(3 * ne0 + expected_idx[3])] = 7.5f;
        if (ne0 > 11) {
            input[static_cast<std::size_t>(3 * ne0 + 11)] = 7.5f;
        }
        input[static_cast<std::size_t>(4 * ne0 + expected_idx[4])] = 7.5f;
        if (ne0 >= 1024) {
            input[static_cast<std::size_t>(4 * ne0 + 259)] = 7.5f;
        }

        const std::vector<std::int32_t> cpu_out = RunArgmax(cpu.get(), input, ne0, kRows);
        for (std::int64_t r = 0; r < 3; ++r) {
            CHECK(cpu_out[static_cast<std::size_t>(r)] == static_cast<std::int32_t>(expected_idx[r]));
        }
        CHECK((cpu_out[3] == 3 || cpu_out[3] == 11));
        CHECK(input[static_cast<std::size_t>(3 * ne0 + cpu_out[3])] == 7.5f);
        if (ne0 >= 1024) {
            CHECK((cpu_out[4] == 131 || cpu_out[4] == 259));
        } else {
            CHECK(cpu_out[4] == 2);
        }
        CHECK(input[static_cast<std::size_t>(4 * ne0 + cpu_out[4])] == 7.5f);

        for (const auto& gpu : gpus) {
            CAPTURE(gpu.name);
            CAPTURE(ne0);
            const std::vector<std::int32_t> gpu_out = RunArgmax(gpu.backend.get(), input, ne0, kRows);
            for (std::int64_t r = 0; r < 3; ++r) {
                CHECK(gpu_out[static_cast<std::size_t>(r)] == cpu_out[static_cast<std::size_t>(r)]);
            }
            CHECK(gpu_out[3] == 3);
            CHECK(input[static_cast<std::size_t>(3 * ne0 + gpu_out[3])] == 7.5f);
            CHECK(gpu_out[4] == static_cast<std::int32_t>(expected_idx[4]));
            CHECK(input[static_cast<std::size_t>(4 * ne0 + gpu_out[4])] == 7.5f);
        }
    }
}

TEST_CASE("f16 mul_mat_vec: unfused, bias-fused, and fused SwiGLU parity for ncols=1 and ncols=4") {
    BackendPtr cpu = MakeCpuBackend();
    std::vector<TestBackend> gpus = MakeDiscreteGpuBackends();

    struct Shape {
        std::int64_t k;
        std::int64_t m;
        std::int64_t n;
    };
    // M=257 tests odd row count (partial warp tail in 4-row / 2-row RDNA4 MMVF kernels).
    const Shape shapes[] = {
        {1024, 257, 1},
        {1024, 257, 4},
        {2048, 512, 1},
        {2048, 512, 4},
    };

    for (const Shape& s : shapes) {
        const auto w_gate_f32 = FillRandomF32(static_cast<std::size_t>(s.k * s.m), static_cast<std::uint32_t>(s.k + s.m), 0.12f);
        const auto w_up_f32 = FillRandomF32(static_cast<std::size_t>(s.k * s.m), static_cast<std::uint32_t>(s.k * 3 + s.m), 0.12f);
        const auto w_gate = ToFp16(w_gate_f32);
        const auto w_up = ToFp16(w_up_f32);
        const auto x = FillRandomF32(static_cast<std::size_t>(s.k * s.n), static_cast<std::uint32_t>(s.n * 97 + 13), 0.25f);
        const auto b_gate = FillRandomF32(static_cast<std::size_t>(s.m), 701u, 0.2f);
        const auto b_up = FillRandomF32(static_cast<std::size_t>(s.m), 709u, 0.2f);

        const auto ref_unfused =
            RunMulMat(cpu.get(), GGML_TYPE_F16, w_up.data(), w_up.size() * sizeof(ggml_fp16_t), x, s.k, s.m, s.n);
        const auto ref_biased = RunMulMat(cpu.get(), GGML_TYPE_F16, w_up.data(), w_up.size() * sizeof(ggml_fp16_t), x,
                                          s.k, s.m, s.n, &b_up);
        const auto ref_swiglu = RunFusedSwiGluF16(cpu.get(), w_gate, w_up, x, s.k, s.m, s.n);
        const auto ref_swiglu_bias = RunFusedSwiGluF16(cpu.get(), w_gate, w_up, x, s.k, s.m, s.n, &b_gate, &b_up);

        for (const auto& gpu : gpus) {
            CAPTURE(gpu.name);
            CAPTURE(s.k);
            CAPTURE(s.m);
            CAPTURE(s.n);

            const auto got_unfused = RunMulMat(gpu.backend.get(), GGML_TYPE_F16, w_up.data(),
                                               w_up.size() * sizeof(ggml_fp16_t), x, s.k, s.m, s.n);
            const MaxDiff d_unfused = CompareF32(got_unfused, ref_unfused);
            CHECK(d_unfused.max_abs < 2e-2f);
            CHECK(d_unfused.max_rel < 5e-3f);

            const auto got_biased = RunMulMat(gpu.backend.get(), GGML_TYPE_F16, w_up.data(),
                                              w_up.size() * sizeof(ggml_fp16_t), x, s.k, s.m, s.n, &b_up);
            const MaxDiff d_biased = CompareF32(got_biased, ref_biased);
            CHECK(d_biased.max_abs < 2e-2f);
            CHECK(d_biased.max_rel < 5e-3f);

            const auto got_swiglu = RunFusedSwiGluF16(gpu.backend.get(), w_gate, w_up, x, s.k, s.m, s.n);
            const MaxDiff d_swiglu = CompareF32(got_swiglu, ref_swiglu);
            CHECK(d_swiglu.max_abs < 2e-2f);
            CHECK(d_swiglu.max_rel < 5e-3f);

            const auto got_swiglu_bias =
                RunFusedSwiGluF16(gpu.backend.get(), w_gate, w_up, x, s.k, s.m, s.n, &b_gate, &b_up);
            const MaxDiff d_swiglu_bias = CompareF32(got_swiglu_bias, ref_swiglu_bias);
            CHECK(d_swiglu_bias.max_abs < 2e-2f);
            CHECK(d_swiglu_bias.max_rel < 5e-3f);
        }
    }
}

TEST_CASE("quantized mul_mat_vec: Q8_0, Q4_K, IQ4_XS parity for small-K and regular decode/batch4") {
    BackendPtr cpu = MakeCpuBackend();
    std::vector<TestBackend> gpus = MakeDiscreteGpuBackends();

    const ggml_type qtypes[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS};
    const std::int64_t ks[] = {1024, 2048};
    const std::int64_t ns[] = {1, 4};
    constexpr std::int64_t kRows = 256;

    for (const ggml_type qt : qtypes) {
        for (const std::int64_t k : ks) {
            const auto w_f32 = FillRandomF32(static_cast<std::size_t>(k * kRows),
                                             static_cast<std::uint32_t>(k + static_cast<int>(qt) * 53), 0.15f);
            const auto w_q = QuantizeMatrix(qt, w_f32, kRows, k);

            for (const std::int64_t n : ns) {
                const auto x = FillRandomF32(static_cast<std::size_t>(k * n), static_cast<std::uint32_t>(n * 19 + k), 0.25f);
                const auto ref = RunMulMat(cpu.get(), qt, w_q.data(), w_q.size(), x, k, kRows, n);

                for (const auto& gpu : gpus) {
                    CAPTURE(gpu.name);
                    CAPTURE(ggml_type_name(qt));
                    CAPTURE(k);
                    CAPTURE(n);

                    const auto got = RunMulMat(gpu.backend.get(), qt, w_q.data(), w_q.size(), x, k, kRows, n);
                    const MaxDiff d = CompareF32(got, ref);
                    CHECK(d.max_abs < 6e-2f);
                    CHECK(d.max_rel < 2e-2f);
                }
            }
        }
    }
}

TEST_CASE("prefill mul_mat: F16 and Q8_0 parity at batch 128 (coopmat1 cache_a hoist and rm_q8)") {
    BackendPtr cpu = MakeCpuBackend();
    std::vector<TestBackend> gpus = MakeDiscreteGpuBackends();

    constexpr std::int64_t kK = 256;
    constexpr std::int64_t kM = 256;
    constexpr std::int64_t kN = 128;

    const auto w_f32 = FillRandomF32(static_cast<std::size_t>(kK * kM), 2026u, 0.12f);
    const auto w_f16 = ToFp16(w_f32);
    const auto w_q8 = QuantizeMatrix(GGML_TYPE_Q8_0, w_f32, kM, kK);
    const auto x = FillRandomF32(static_cast<std::size_t>(kK * kN), 2027u, 0.25f);

    const auto ref_f16 = RunMulMat(cpu.get(), GGML_TYPE_F16, w_f16.data(), w_f16.size() * sizeof(ggml_fp16_t), x, kK, kM, kN);
    const auto ref_q8 = RunMulMat(cpu.get(), GGML_TYPE_Q8_0, w_q8.data(), w_q8.size(), x, kK, kM, kN);

    for (const auto& gpu : gpus) {
        CAPTURE(gpu.name);

        const auto got_f16 =
            RunMulMat(gpu.backend.get(), GGML_TYPE_F16, w_f16.data(), w_f16.size() * sizeof(ggml_fp16_t), x, kK, kM, kN);
        const MaxDiff d_f16 = CompareF32(got_f16, ref_f16);
        CHECK(d_f16.max_abs < 3e-2f);
        CHECK(d_f16.max_rel < 1e-2f);

        const auto got_q8 = RunMulMat(gpu.backend.get(), GGML_TYPE_Q8_0, w_q8.data(), w_q8.size(), x, kK, kM, kN);
        const MaxDiff d_q8 = CompareF32(got_q8, ref_q8);
        CHECK(d_q8.max_abs < 5e-2f);
        CHECK(d_q8.max_rel < 2e-2f);
    }
}

TEST_CASE("flash_attn_ext: causal GQA parity for decode (N_q=1) and prefill (N_q=128)") {
    BackendPtr cpu = MakeCpuBackend();
    std::vector<TestBackend> gpus = MakeDiscreteGpuBackends();

    constexpr std::int64_t kD = 128;
    constexpr std::int64_t kNkv = 512;
    constexpr std::int64_t kHq = 4;
    constexpr std::int64_t kHkv = 2;

    const auto k_f16 = ToFp16(FillRandomF32(static_cast<std::size_t>(kD * kNkv * kHkv), 4001u, 0.25f));
    const auto v_f16 = ToFp16(FillRandomF32(static_cast<std::size_t>(kD * kNkv * kHkv), 4002u, 0.25f));

    const std::int64_t nqs[] = {1, 128};
    for (const std::int64_t n_q : nqs) {
        const std::int64_t mask_rows = GGML_PAD(n_q, 64);
        const auto q = FillRandomF32(static_cast<std::size_t>(kD * n_q * kHq), static_cast<std::uint32_t>(4100 + n_q), 0.25f);
        std::vector<float> mask_f32(static_cast<std::size_t>(kNkv * mask_rows), -std::numeric_limits<float>::infinity());
        for (std::int64_t iq = 0; iq < n_q; ++iq) {
            const std::int64_t max_ik = iq + (kNkv - n_q);
            for (std::int64_t ik = 0; ik <= max_ik && ik < kNkv; ++ik) {
                mask_f32[static_cast<std::size_t>(iq * kNkv + ik)] = 0.0f;
            }
        }
        const auto mask_f16 = ToFp16(mask_f32);

        const auto ref = RunCausalFlashAttn(cpu.get(), q, k_f16, v_f16, mask_f16, kD, n_q, kNkv, kHq, kHkv, mask_rows);
        for (const auto& gpu : gpus) {
            CAPTURE(gpu.name);
            CAPTURE(n_q);
            const auto got =
                RunCausalFlashAttn(gpu.backend.get(), q, k_f16, v_f16, mask_f16, kD, n_q, kNkv, kHq, kHkv, mask_rows);
            const MaxDiff d = CompareF32(got, ref);
            CHECK(d.max_abs < 2e-2f);
            CHECK(d.max_rel < 1e-2f);
        }
    }
}

}  // TEST_SUITE("ggml_rdna4_ops")
