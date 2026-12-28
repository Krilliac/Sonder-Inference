// Baseline x64 implementation for Wave-14 lane04 B3 Coupled-Scale INT4 Fused Routed SwiGLU.
// Hosts `g_routed_moe_constants`, CPUID/OSXSAVE/XGETBV dispatch, bit-exact scalar fallbacks,
// persistent worker team, RTN packer, B3 coupled scale fitter, and layer evaluator.
#include "routed_moe_swiglu.hpp"
#include "routed_predispatch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#include <intrin.h>
#define SONDER_RMOE_X86_MSVC 1
#else
#define SONDER_RMOE_X86_MSVC 0
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#include <immintrin.h>
#define SONDER_RMOE_X86_GCC 1
#else
#define SONDER_RMOE_X86_GCC 0
#endif

extern "C" {
const sonder::backends::llamacpp::RoutedMoeConstants g_routed_moe_constants = {
    {0, 4, 1, 5, 2, 6, 3, 7},
    127,
    0x00010001,
    0x0f0f0f0f,
    0x08080808,
    static_cast<int>(0x81818181u),
    0x7F800000,
    -0.0F,
    -126.0F,
    126.0F,
    0x1p-126F,
    -150.0F,
    -0x1.715476p0F,
    1.0F,
    {0x1.62e430p-1F, 0x1.ebfbep-3F, 0x1.c6af6cp-5F,
     0x1.3b29e4p-7F, 0x1.5f0896p-10F, 0x1.446c82p-13F},
    127.0F,
    -0.125F,
    8.5F,
    0x1.6a09e6p-3F,
    {1.0F, 0.94F, 1.06F},
    {},
};
}  // extern "C"

namespace sonder::backends::llamacpp {

namespace {

thread_local bool t_force_routed_moe_scalar = false;

[[nodiscard]] bool ProbeAvx2FmaF16c() noexcept {
#if SONDER_RMOE_X86_MSVC
    int r[4]{};
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    constexpr int kReq1 = (1 << 12) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29);
    if ((r[2] & kReq1) != kReq1) return false;
    if ((_xgetbv(0) & 6ULL) != 6ULL) return false;
    __cpuidex(r, 7, 0);
    if ((r[1] & (1 << 5)) == 0) return false;
    if ((_mm_getcsr() & 0xE040u) != 0u) return false;
    return true;
#elif SONDER_RMOE_X86_GCC
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    constexpr unsigned int kReq1 = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    if ((ecx & kReq1) != kReq1) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 6u) != 6u) return false;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    if ((ebx & (1u << 5)) == 0u) return false;
    if ((_mm_getcsr() & 0xE040u) != 0u) return false;
    return true;
#else
    return false;
#endif
}

[[nodiscard]] bool UseRoutedMoeAvx2(bool allow_avx2) noexcept {
    static const bool kSupported = ProbeAvx2FmaF16c();
    return allow_avx2 && !t_force_routed_moe_scalar && kSupported;
}

// IEEE-754 binary16 -> float32 (exact match to F16C VCVTPH2PS).
[[nodiscard]] float ScalarF16Decode(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15) << 31;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            --exp;
        }
        ++exp;
        mant &= ~0x400u;
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// IEEE-754 float32 -> binary16 RNE (exact match to F16C VCVTPS2PH imm=0).
[[nodiscard]] std::uint16_t ScalarF16Encode(float f) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
    const std::uint32_t exp = (u >> 23) & 0xFFu;
    std::uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant != 0u) return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) return sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        const std::uint32_t round_bit = 1u << (shift - 1);
        const std::uint32_t sticky = mant & (round_bit - 1u);
        std::uint32_t sub = mant >> shift;
        if ((mant & round_bit) != 0u && (sticky != 0u || (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    const std::uint32_t round_bit = 0x1000u;
    const std::uint32_t sticky = mant & 0x0FFFu;
    std::uint32_t out_mant = mant >> 13;
    std::uint32_t out_exp = static_cast<std::uint32_t>(e);
    if ((mant & round_bit) != 0u && (sticky != 0u || (out_mant & 1u) != 0u)) {
        ++out_mant;
        if (out_mant == 0x400u) {
            out_mant = 0u;
            ++out_exp;
            if (out_exp >= 31u) return static_cast<std::uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (out_exp << 10) | out_mant);
}

// Bit-exact scalar Remez exp2neg matching `rmoe_exp2neg` in `routed_moe_swiglu_avx2.cpp`.
[[nodiscard]] float ScalarExp2Neg(float x) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const bool low = (x < lut.low);
    const float a = low ? (x + lut.shift) : x;
    const float n = std::nearbyint(a);
    const float f = a - n;
    const float f2 = f * f;
    const float p0 = std::fmaf(f, lut.c[1], lut.c[0]);
    const float p1 = std::fmaf(f, lut.c[3], lut.c[2]);
    const float p2 = std::fmaf(f, lut.c[5], lut.c[4]);
    const float poly = std::fmaf(f2, std::fmaf(f2, p2, p1), p0);
    const float p = std::fmaf(f, poly, lut.one);
    const int ni = (std::isfinite(n) && n >= -126.0F && n <= 127.0F) ? static_cast<int>(n) : 0;
    const std::uint32_t eb = static_cast<std::uint32_t>(ni + lut.bias) << 23;
    const float r = p * std::bit_cast<float>(eb);
    return r * (low ? lut.tiny : lut.one);
}

[[nodiscard]] float ScalarSwiGluProduct(float g, float u) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const float abs_g = std::bit_cast<float>(std::bit_cast<std::uint32_t>(g) & 0x7FFFFFFFu);
    const float neg_abs_log2e = abs_g * lut.neg_log2e;
    // Match x86 maxps(floor_val, b): returns b if either operand is NaN.
    const float z = std::isnan(neg_abs_log2e) ? neg_abs_log2e : std::max(lut.floor_val, neg_abs_log2e);
    const float e = ScalarExp2Neg(z);
    // Match AVX2 blendv(1.0, e, g): selects e when sign bit of g is 1.
    const bool g_neg = (std::bit_cast<std::uint32_t>(g) & 0x80000000u) != 0u;
    const float s = (g_neg ? e : lut.one) / (lut.one + e);
    return (g * s) * u;
}

void ScalarFwht32(float* x) noexcept {
    constexpr int kStrides[5] = {8, 16, 1, 2, 4};
    for (int s : kStrides) {
        for (int i = 0; i < 32; i += 2 * s) {
            for (int j = i; j < i + s; ++j) {
                const float a = x[j];
                const float b = x[j + s];
                x[j] = a + b;
                x[j + s] = a - b;
            }
        }
    }
    const float invroot = g_routed_moe_constants.invroot;
    for (int i = 0; i < 32; ++i) {
        x[i] *= invroot;
    }
}

void ScalarQuantize32(const float* x, RoutedMoeQ8* y) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    // Use sign-stripped int32 max matching rmoe_absmax_bits for bit-exact NaN/Inf parity.
    std::int32_t max_bits = 0;
    for (int i = 0; i < 32; ++i) {
        const std::int32_t ab = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(x[i]) & 0x7FFFFFFFu);
        if (ab > max_bits) max_bits = ab;
    }
    const float amax = std::bit_cast<float>(static_cast<std::uint32_t>(max_bits));
    const float scale = amax / lut.qmax;
    y->d = scale;
    const bool tiny = (scale > 0.0F && scale < lut.tiny);
    const float inv = (scale == 0.0F) ? 0.0F : (tiny ? lut.one : (lut.one / scale));
    for (int i = 0; i < 32; ++i) {
        const float v = tiny ? (x[i] / scale) : x[i];
        const float scaled = v * inv;
        int q = 0;
        if (std::isfinite(scaled)) {
            const float r = std::nearbyint(scaled);
            if (r >= 127.0F) {
                q = 127;
            } else if (r <= -127.0F) {
                q = -127;
            } else {
                q = static_cast<int>(r);
            }
        }
        y->code[i] = static_cast<std::int8_t>(q);
    }
}

void ScalarProjectPanel(const RoutedMoePanel* w, const RoutedMoeQ8* x, int blocks, float* y) noexcept {
    for (int r = 0; r < 8; ++r) {
        float acc = 0.0F;
        for (int b = 0; b < blocks; ++b) {
            int dot = 0;
            for (int j = 0; j < 16; ++j) {
                const std::uint8_t byte = w[b].row[r].byte[j];
                const int w_lo = static_cast<int>(byte & 0x0Fu) - 8;
                const int w_hi = static_cast<int>(byte >> 4) - 8;
                dot += w_lo * static_cast<int>(x[b].code[j]);
                dot += w_hi * static_cast<int>(x[b].code[j + 16]);
            }
            const float s = x[b].d * ScalarF16Decode(w[b].d[r]);
            acc += s * static_cast<float>(dot);
        }
        y[r] = acc;
    }
}

void ScalarCoupled8(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, float* h8) noexcept {
    for (int r = 0; r < 8; ++r) {
        float g = 0.0F;
        float u = 0.0F;
        for (int b = 0; b < blocks; ++b) {
            int dg = 0;
            int du = 0;
            for (int j = 0; j < 4; ++j) {
                for (int c = 0; c < 4; ++c) {
                    const int col = 4 * j + c;
                    const std::uint8_t bg = w[b].stripe[j].g[r][c];
                    const std::uint8_t bu = w[b].stripe[j].u[r][c];
                    const int xl = static_cast<int>(x[b].code[col]);
                    const int xh = static_cast<int>(x[b].code[col + 16]);
                    dg += (static_cast<int>(bg & 0x0Fu) - 8) * xl + (static_cast<int>(bg >> 4) - 8) * xh;
                    du += (static_cast<int>(bu & 0x0Fu) - 8) * xl + (static_cast<int>(bu >> 4) - 8) * xh;
                }
            }
            g += (x[b].d * ScalarF16Decode(w[b].gd[r])) * static_cast<float>(dg);
            u += (x[b].d * ScalarF16Decode(w[b].ud[r])) * static_cast<float>(du);
        }
        h8[r] = ScalarSwiGluProduct(g, u);
    }
}

void ScalarPackPanelRtn(const float* w, int k, RoutedMoePanel* out) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    for (int b = 0; b < k / 32; ++b) {
        for (int r = 0; r < 8; ++r) {
            const float* v = w + r * k + b * 32;
            float m = 0.0F;
            float largest = 0.0F;
            for (int j = 0; j < 32; ++j) {
                const float a = std::bit_cast<float>(std::bit_cast<std::uint32_t>(v[j]) & 0x7FFFFFFFu);
                if (a > largest) {
                    largest = a;
                    m = v[j];
                }
            }
            const float d = m * lut.q4scale;
            const float inv = (d == 0.0F) ? 0.0F : (lut.one / d);
            out[b].d[r] = ScalarF16Encode(d);
            auto clamp_q4 = [](float val) noexcept -> int {
                if (!std::isfinite(val) || val <= 0.0F) return 0;
                if (val >= 15.0F) return 15;
                return static_cast<int>(val);
            };
            for (int j = 0; j < 16; ++j) {
                const int cl = clamp_q4(v[j] * inv + lut.round_bias);
                const int ch = clamp_q4(v[j + 16] * inv + lut.round_bias);
                out[b].row[r].byte[j] = static_cast<std::uint8_t>(cl | (ch << 4));
            }
        }
    }
}

RoutedMoeFitResult ScalarFitCoupledRow(const float* gate, const float* up, int k,
                                       RoutedMoePair* w, int row,
                                       const float* design, const float* route2,
                                       float* scratch) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const int nb = k / 32;
    float* const g = scratch;
    float* const u = g + kRoutedMoeCal;
    float* const target = u + kRoutedMoeCal;
    float* const exact_g = target + kRoutedMoeCal;
    float* const exact_u = exact_g + kRoutedMoeCal;
    float* const basis = exact_u + kRoutedMoeCal;
    std::fill_n(g, kRoutedMoeCal, 0.0F);
    std::fill_n(u, kRoutedMoeCal, 0.0F);
    std::fill_n(exact_g, kRoutedMoeCal, 0.0F);
    std::fill_n(exact_u, kRoutedMoeCal, 0.0F);

    for (int b = 0; b < nb; ++b) {
        const RoutedMoePair& p = w[b];
        float* const gc = basis + 2 * b * kRoutedMoeCal;
        float* const uc = gc + kRoutedMoeCal;
        const float gs = ScalarF16Decode(p.gd[row]);
        const float us = ScalarF16Decode(p.ud[row]);
        for (int t = 0; t < kRoutedMoeCal; ++t) {
            float ga = 0.0F;
            float ua = 0.0F;
            float ge = exact_g[t];
            float ue = exact_u[t];
            for (int j = 0; j < 32; ++j) {
                const int i = b * 32 + j;
                const int shift = (j < 16) ? 0 : 4;
                const float x = design[static_cast<std::size_t>(i) * static_cast<std::size_t>(kRoutedMoeCal) +
                                       static_cast<std::size_t>(t)];
                const auto& s = p.stripe[(j % 16) / 4];
                const int qg = ((s.g[row][j % 4] >> shift) & 15) - 8;
                const int qu = ((s.u[row][j % 4] >> shift) & 15) - 8;
                ga = std::fmaf(x, static_cast<float>(qg), ga);
                ua = std::fmaf(x, static_cast<float>(qu), ua);
                ge = std::fmaf(x, gate[i], ge);
                ue = std::fmaf(x, up[i], ue);
            }
            gc[t] = ga;
            uc[t] = ua;
            exact_g[t] = ge;
            exact_u[t] = ue;
            g[t] = std::fmaf(ga, gs, g[t]);
            u[t] = std::fmaf(ua, us, u[t]);
        }
    }
    for (int t = 0; t < kRoutedMoeCal; ++t) {
        target[t] = ScalarSwiGluProduct(exact_g[t], exact_u[t]);
    }
    RoutedMoeFitResult result{};
    for (int b = 0; b < nb; ++b) {
        const float* const gc = basis + 2 * b * kRoutedMoeCal;
        const float* const uc = gc + kRoutedMoeCal;
        const float gd = ScalarF16Decode(w[b].gd[row]);
        const float ud = ScalarF16Decode(w[b].ud[row]);
        std::uint16_t bestg = w[b].gd[row];
        std::uint16_t bestu = w[b].ud[row];
        float best = 0.0F;
        for (int i = 0; i < 3; ++i) {
            const std::uint16_t sg = ScalarF16Encode(gd * lut.alpha[i]);
            const float dg = ScalarF16Decode(sg) - gd;
            float phi[kRoutedMoeCal];
            for (int t = 0; t < kRoutedMoeCal; ++t) {
                const float z = std::fmaf(dg, gc[t], g[t]);
                phi[t] = ScalarSwiGluProduct(z, lut.one);
            }
            for (int j = 0; j < 3; ++j) {
                const std::uint16_t su = ScalarF16Encode(ud * lut.alpha[j]);
                const float du = ScalarF16Decode(su) - ud;
                float loss = 0.0F;
                for (int t = 0; t < kRoutedMoeCal; ++t) {
                    const float v = std::fmaf(du, uc[t], u[t]);
                    const float err = phi[t] * v - target[t];
                    loss = std::fmaf(err * err, route2[t], loss);
                }
                if ((i == 0 && j == 0) || loss < best) {
                    best = loss;
                    bestg = sg;
                    bestu = su;
                }
                if (b == 0 && i == 0 && j == 0) {
                    result.before = static_cast<double>(loss);
                }
            }
        }
        result.after = static_cast<double>(best);
        if (bestg != w[b].gd[row] || bestu != w[b].ud[row]) {
            ++result.changed;
            w[b].gd[row] = bestg;
            w[b].ud[row] = bestu;
            const float dg = ScalarF16Decode(bestg) - gd;
            const float du = ScalarF16Decode(bestu) - ud;
            for (int t = 0; t < kRoutedMoeCal; ++t) {
                g[t] = std::fmaf(dg, gc[t], g[t]);
                u[t] = std::fmaf(du, uc[t], u[t]);
            }
        }
    }
    return result;
}

RoutedMoeFitResult ScalarFitDownScaleRow(const float* rot, RoutedMoePanel* panel, int row,
                                          const float* design) noexcept {
    float target[kRoutedMoeCal];
    float basis[kRoutedMoeCal];
    float xx = 0.0F;
    float xy = 0.0F;
    for (int t = 0; t < kRoutedMoeCal; ++t) {
        float y = 0.0F;
        float x = 0.0F;
        for (int j = 0; j < 32; ++j) {
            const float h = design[static_cast<std::size_t>(j) * static_cast<std::size_t>(kRoutedMoeCal) +
                                   static_cast<std::size_t>(t)];
            const int code = ((panel->row[row].byte[j % 16] >> (j < 16 ? 0 : 4)) & 15) - 8;
            x = std::fmaf(static_cast<float>(code), h, x);
            y = std::fmaf(rot[j], h, y);
        }
        target[t] = y;
        basis[t] = x;
        xx = std::fmaf(x, x, xx);
        xy = std::fmaf(x, y, xy);
    }
    const std::uint16_t old_s = panel->d[row];
    const std::uint16_t opt_s = (xx > 0.0F) ? ScalarF16Encode(xy / xx) : old_s;
    const float d0 = ScalarF16Decode(old_s);
    const float d1 = ScalarF16Decode(opt_s);
    float before = 0.0F;
    float after = 0.0F;
    for (int t = 0; t < kRoutedMoeCal; ++t) {
        const float u = std::fmaf(basis[t], d0, -target[t]);
        const float v = std::fmaf(basis[t], d1, -target[t]);
        before = std::fmaf(u, u, before);
        after = std::fmaf(v, v, after);
    }
    if ((opt_s & 0x7C00u) != 0x7C00u && after < before) {
        panel->d[row] = opt_s;
        return {static_cast<double>(before), static_cast<double>(after), 1};
    }
    return {static_cast<double>(before), static_cast<double>(before), 0};
}

}  // namespace

ScopedForceRoutedMoeScalarForTest::ScopedForceRoutedMoeScalarForTest(bool force) noexcept
    : prev_(t_force_routed_moe_scalar) {
    t_force_routed_moe_scalar = force;
}

ScopedForceRoutedMoeScalarForTest::~ScopedForceRoutedMoeScalarForTest() noexcept {
    t_force_routed_moe_scalar = prev_;
}

bool HasRoutedMoeAvx2Support() noexcept {
    return UseRoutedMoeAvx2(true);
}

void RoutedMoeFwht32(float* x, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_fwht32_avx2(x);
        return;
    }
    ScalarFwht32(x);
}

void RoutedMoeExp2Neg8(const float* x, float* y, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_exp2_avx2(x, y);
        return;
    }
    for (int i = 0; i < 8; ++i) {
        y[i] = ScalarExp2Neg(x[i]);
    }
}

void RoutedMoeQuantizeQ8(const float* x, RoutedMoeQ8* y, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_quantize_avx2(x, y);
        return;
    }
    ScalarQuantize32(x, y);
}

void RoutedMoeSwiGluProduct8(const float* g, const float* u, float* h, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_product_avx2(g, u, h);
        return;
    }
    for (int i = 0; i < 8; ++i) {
        h[i] = ScalarSwiGluProduct(g[i], u[i]);
    }
}

void RoutedMoeProjectPanel(const RoutedMoePanel* w, const RoutedMoeQ8* x, int blocks, float* y,
                           bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_project_avx2(w, x, blocks, y);
        return;
    }
    ScalarProjectPanel(w, x, blocks, y);
}

void RoutedMoeFusedPairToQ8(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, RoutedMoeQ8* h,
                            bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_pair_avx2(w, x, blocks, h);
        return;
    }
    float tmp[32];
    for (int r = 0; r < 4; ++r) {
        ScalarCoupled8(w + r * blocks, x, blocks, tmp + r * 8);
    }
    ScalarQuantize32(tmp, h);
}

void RoutedMoeFusedPairToQ8Had32(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, RoutedMoeQ8* h,
                                 bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_pair_had32_avx2(w, x, blocks, h);
        return;
    }
    float tmp[32];
    for (int r = 0; r < 4; ++r) {
        ScalarCoupled8(w + r * blocks, x, blocks, tmp + r * 8);
    }
    ScalarFwht32(tmp);
    ScalarQuantize32(tmp, h);
}

void RoutedMoeFusedPairProbe(const RoutedMoePair* w, const RoutedMoeQ8* x, int blocks, float* h,
                             bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_probe_avx2(w, x, blocks, h);
        return;
    }
    for (int r = 0; r < 4; ++r) {
        ScalarCoupled8(w + r * blocks, x, blocks, h + r * 8);
    }
}

void RoutedMoeDownProjectMix(const RoutedMoePanel* w, const RoutedMoeQ8* x, int blocks, float* y,
                             float route, bool add, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_down_avx2(w, x, blocks, y, route, add);
        return;
    }
    float tmp[8];
    ScalarProjectPanel(w, x, blocks, tmp);
    for (int i = 0; i < 8; ++i) {
        const float v = route * tmp[i];
        y[i] = add ? (y[i] + v) : v;
    }
}

[[nodiscard]] bool CheckedMulSize(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool ValidatePackedLayerGeometry(const RoutedMoeLayerPacked& layer,
                                               std::size_t& expected_gu_out,
                                               std::size_t& expected_dn_out,
                                               std::string* err_out,
                                               const char* caller) {
    if (layer.dim <= 0 || layer.ffn_dim <= 0 || layer.num_experts <= 0 ||
        (layer.dim % 32) != 0 || (layer.ffn_dim % 32) != 0 ||
        layer.experts.size() != static_cast<std::size_t>(layer.num_experts)) {
        if (err_out) *err_out = std::string(caller) + ": invalid layer geometry (must be positive multiples of 32)";
        return false;
    }
    if (!CheckedMulSize(static_cast<std::size_t>(layer.ffn_dim / 8),
                        static_cast<std::size_t>(layer.dim / 32), expected_gu_out) ||
        !CheckedMulSize(static_cast<std::size_t>(layer.dim / 8),
                        static_cast<std::size_t>(layer.ffn_dim / 32), expected_dn_out)) {
        if (err_out) *err_out = std::string(caller) + ": packed buffer size overflow";
        return false;
    }
    for (int e = 0; e < layer.num_experts; ++e) {
        const auto& ex = layer.experts[static_cast<std::size_t>(e)];
        if (ex.gate_up.size() != expected_gu_out || ex.down.size() != expected_dn_out) {
            if (err_out) *err_out = std::string(caller) + ": packed expert buffer size mismatch";
            return false;
        }
    }
    return true;
}

void ScalarPredispatch(const predispatch::Router& router, const float* x, const float* gamma,
                       float eps, int k, RoutedMoeQ8* dst, predispatch::Route& route) noexcept {
    constexpr int w = predispatch::width;
    double energy = 0.0;
    for (int i = 0; i < w; ++i) {
        const double u = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
        energy += u * u;
    }
    const double mean = energy / static_cast<double>(w) + static_cast<double>(eps);
    const double inv_d = (mean == 0.0) ? 0.0 : (1.0 / std::sqrt(mean));
    route = {};
    route.inv_rms = static_cast<float>(
        inv_d < static_cast<double>(std::numeric_limits<float>::max())
            ? inv_d
            : static_cast<double>(std::numeric_limits<float>::max()));
    float y[w];
    for (int i = 0; i < w; ++i) {
        const double u = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
        const double g = std::isfinite(gamma[i]) ? static_cast<double>(gamma[i]) : 0.0;
        const double v = u * inv_d * g;
        y[i] = std::isfinite(v) && std::abs(v) <= static_cast<double>(std::numeric_limits<float>::max())
                   ? static_cast<float>(v)
                   : 0.0F;
    }
    for (int b = 0; b < predispatch::blocks; ++b) {
        ScalarQuantize32(y + static_cast<std::size_t>(b) * 32u, dst + b);
    }
    const int stride = (router.experts + 3) & ~3;
    for (int e = 0; e < router.experts; ++e) {
        double v = 0.0;
        for (int i = 0; i < w; ++i) {
            const int j = (i & ~1) * stride + e * 2 + (i & 1);
            v += static_cast<double>(router.packed[j]) * static_cast<double>(y[i]);
        }
        route.logits[e] = std::isfinite(v) && std::abs(v) <= static_cast<double>(std::numeric_limits<float>::max())
                              ? static_cast<float>(v)
                              : 0.0F;
    }
    int best0 = 0;
    for (int e = 1; e < router.experts; ++e) {
        if (route.logits[e] > route.logits[best0]) best0 = e;
    }
    route.ids[0] = best0;
    if (k == 2) {
        int best1 = (best0 == 0) ? 1 : 0;
        for (int e = 0; e < router.experts; ++e) {
            if (e == best0) continue;
            if (route.logits[e] > route.logits[best1] ||
                (route.logits[e] == route.logits[best1] && e < best1)) {
                best1 = e;
            }
        }
        route.ids[1] = best1;
        const float p = std::exp(route.logits[best1] - route.logits[best0]);
        route.weights[0] = 1.0F / (1.0F + p);
        route.weights[1] = p * route.weights[0];
    } else {
        route.ids[1] = -1;
        route.weights[0] = 1.0F;
        route.weights[1] = 0.0F;
    }
}

void RoutedMoeDenseFp32Mix(const float* w, const float* x, int k, float* y,
                           float route, bool add, bool allow_avx2) noexcept {
    if (!w || !x || !y || k < 0) {
        return;
    }
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_dense_avx2(w, x, k, y, route, add);
        return;
    }
    for (int r = 0; r < 8; ++r) {
        const float* row = w + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
        float acc = 0.0F;
        for (int j = 0; j < k; ++j) {
            acc = std::fmaf(row[j], x[j], acc);
        }
        const float v = route * acc;
        y[r] = add ? (y[r] + v) : v;
    }
}

void RoutedMoePackPanelRtn(const float* w, int k, RoutedMoePanel* out, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        sonder_routed_moe_pack_avx2(w, k, out);
        return;
    }
    ScalarPackPanelRtn(w, k, out);
}

void RoutedMoePackPairRtn(const float* gate, const float* up, int k, RoutedMoePair* out,
                          bool allow_avx2) {
    const int nb = k / 32;
    std::vector<RoutedMoePanel> gp(static_cast<std::size_t>(nb));
    std::vector<RoutedMoePanel> up_p(static_cast<std::size_t>(nb));
    RoutedMoePackPanelRtn(gate, k, gp.data(), allow_avx2);
    RoutedMoePackPanelRtn(up, k, up_p.data(), allow_avx2);
    for (int b = 0; b < nb; ++b) {
        RoutedMoePair& dst = out[b];
        for (int r = 0; r < 8; ++r) {
            dst.gd[r] = gp[static_cast<std::size_t>(b)].d[r];
            dst.ud[r] = up_p[static_cast<std::size_t>(b)].d[r];
            for (int j = 0; j < 4; ++j) {
                for (int c = 0; c < 4; ++c) {
                    dst.stripe[j].g[r][c] = gp[static_cast<std::size_t>(b)].row[r].byte[4 * j + c];
                    dst.stripe[j].u[r][c] = up_p[static_cast<std::size_t>(b)].row[r].byte[4 * j + c];
                }
            }
        }
    }
}

RoutedMoeFitResult RoutedMoeFitCoupledRow(const float* gate, const float* up, int k,
                                          RoutedMoePair* w, int row,
                                          const float* design, const float* route2,
                                          float* scratch, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        return sonder_routed_moe_fit_avx2(gate, up, k, w, row, design, route2, scratch);
    }
    return ScalarFitCoupledRow(gate, up, k, w, row, design, route2, scratch);
}

RoutedMoeFitResult RoutedMoeFitDownScaleRow(const float* rot_down_row, RoutedMoePanel* panel, int row,
                                            const float* design_h32, bool allow_avx2) noexcept {
    if (UseRoutedMoeAvx2(allow_avx2)) {
        return sonder_routed_moe_down_fit_avx2(rot_down_row, panel, row, design_h32);
    }
    return ScalarFitDownScaleRow(rot_down_row, panel, row, design_h32);
}

RoutedMoeTeam::RoutedMoeTeam(int num_threads)
    : num_threads_(std::max(1, num_threads)),
      sync_(static_cast<std::ptrdiff_t>(std::max(1, num_threads))),
      errors_(static_cast<std::size_t>(std::max(1, num_threads))) {
    workers_.reserve(static_cast<std::size_t>(num_threads_ - 1));
    try {
        for (int i = 1; i < num_threads_; ++i) {
            workers_.emplace_back([this, i] {
                for (;;) {
                    sync_.arrive_and_wait();
                    if (stop_) return;
                    if (i < active_threads_) {
                        Execute(i);
                    }
                    sync_.arrive_and_wait();
                }
            });
        }
    } catch (...) {
        stop_ = true;
        // Drop remaining unlaunched worker slots from the barrier before joining started ones.
        const int missing = (num_threads_ - 1) - static_cast<int>(workers_.size());
        for (int m = 0; m < missing; ++m) {
            sync_.arrive_and_drop();
        }
        if (!workers_.empty()) {
            sync_.arrive_and_wait();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
        }
        throw;
    }
}

RoutedMoeTeam::~RoutedMoeTeam() {
    if (!workers_.empty()) {
        stop_ = true;
        sync_.arrive_and_wait();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }
}

void RoutedMoeTeam::Execute(int tid) noexcept {
    try {
        (*job_)(tid, active_threads_);
    } catch (...) {
        errors_[static_cast<std::size_t>(tid)] = std::current_exception();
    }
}

void RoutedMoeTeam::Run(int active_threads, const std::function<void(int, int)>& fn) {
    const int use_active = std::clamp(active_threads, 1, num_threads_);
    if (use_active <= 1 || num_threads_ <= 1) {
        fn(0, 1);
        return;
    }
    for (auto& e : errors_) e = nullptr;
    active_threads_ = use_active;
    job_ = &fn;
    sync_.arrive_and_wait();
    Execute(0);
    sync_.arrive_and_wait();
    job_ = nullptr;
    for (auto& e : errors_) {
        if (e) std::rethrow_exception(e);
    }
}

void RoutedMoeWorkspace::Ensure(std::size_t num_tokens, std::size_t max_active_per_tok, int dim, int ffn_dim) {
    if (dim <= 0 || ffn_dim <= 0 || (dim % 32) != 0 || (ffn_dim % 32) != 0) {
        throw std::invalid_argument("RoutedMoeWorkspace::Ensure: dim and ffn_dim must be positive multiples of 32");
    }
    const std::size_t blocks_d = static_cast<std::size_t>(dim / 32);
    const std::size_t blocks_h = static_cast<std::size_t>(ffn_dim / 32);
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    if (blocks_d > 0u && num_tokens > max_sz / blocks_d) {
        throw std::overflow_error("RoutedMoeWorkspace::Ensure: x_q8 size overflow");
    }
    const std::size_t need_x = num_tokens * blocks_d;
    if (max_active_per_tok > 0u && num_tokens > max_sz / max_active_per_tok) {
        throw std::overflow_error("RoutedMoeWorkspace::Ensure: h_q8 slot count overflow");
    }
    const std::size_t total_slots = num_tokens * max_active_per_tok;
    if (blocks_h > 0u && total_slots > max_sz / blocks_h) {
        throw std::overflow_error("RoutedMoeWorkspace::Ensure: h_q8 size overflow");
    }
    const std::size_t need_h = total_slots * blocks_h;
    if (x_q8.size() < need_x) x_q8.resize(need_x);
    if (h_q8.size() < need_h) h_q8.resize(need_h);
}

bool PackRoutedMoeLayerRtn(int dim, int ffn_dim, int num_experts,
                           const std::vector<const float*>& gate_ptrs,
                           const std::vector<const float*>& up_ptrs,
                           const std::vector<const float*>& down_ptrs,
                           RoutedMoeLayerPacked& out,
                           std::string* err_out,
                           bool allow_avx2) {
    if (dim <= 0 || ffn_dim <= 0 || num_experts <= 0 ||
        (dim % 32) != 0 || (ffn_dim % 32) != 0 ||
        gate_ptrs.size() != static_cast<std::size_t>(num_experts) ||
        up_ptrs.size() != static_cast<std::size_t>(num_experts) ||
        down_ptrs.size() != static_cast<std::size_t>(num_experts)) {
        if (err_out) *err_out = "PackRoutedMoeLayerRtn: invalid dimensions or pointer counts (must be multiples of 32)";
        return false;
    }
    const std::size_t nb_d = static_cast<std::size_t>(dim / 32);
    const std::size_t nb_h = static_cast<std::size_t>(ffn_dim / 32);
    const std::size_t h_panels = static_cast<std::size_t>(ffn_dim / 8);
    const std::size_t d_panels = static_cast<std::size_t>(dim / 8);
    std::size_t gu_sz = 0u;
    std::size_t dn_sz = 0u;
    if (!CheckedMulSize(h_panels, nb_d, gu_sz) || !CheckedMulSize(d_panels, nb_h, dn_sz) ||
        gu_sz > std::numeric_limits<std::size_t>::max() / sizeof(RoutedMoePair) ||
        dn_sz > std::numeric_limits<std::size_t>::max() / sizeof(RoutedMoePanel)) {
        if (err_out) *err_out = "PackRoutedMoeLayerRtn: packed buffer size overflow";
        return false;
    }
    out.dim = dim;
    out.ffn_dim = ffn_dim;
    out.num_experts = num_experts;
    out.down_had32 = false;
    try {
        out.experts.resize(static_cast<std::size_t>(num_experts));

        for (int e = 0; e < num_experts; ++e) {
            const auto ei = static_cast<std::size_t>(e);
            if (!gate_ptrs[ei] || !up_ptrs[ei] || !down_ptrs[ei]) {
                if (err_out) *err_out = "PackRoutedMoeLayerRtn: null weight pointer";
                return false;
            }
            auto& dst = out.experts[ei];
            dst.gate_up.resize(gu_sz);
            dst.down.resize(dn_sz);
            for (std::size_t p = 0u; p < h_panels; ++p) {
                RoutedMoePackPairRtn(gate_ptrs[ei] + (p * 8u) * static_cast<std::size_t>(dim),
                                     up_ptrs[ei] + (p * 8u) * static_cast<std::size_t>(dim),
                                     dim,
                                     dst.gate_up.data() + p * nb_d,
                                     allow_avx2);
            }
            for (std::size_t p = 0u; p < d_panels; ++p) {
                RoutedMoePackPanelRtn(down_ptrs[ei] + (p * 8u) * static_cast<std::size_t>(ffn_dim),
                                      ffn_dim,
                                      dst.down.data() + p * nb_h,
                                      allow_avx2);
            }
        }
    } catch (const std::bad_alloc&) {
        out.experts.clear();
        if (err_out) *err_out = "PackRoutedMoeLayerRtn: allocation failed for packed expert buffers";
        return false;
    }
    return true;
}

bool FitRoutedMoeLayerCoupledScales(RoutedMoeLayerPacked& layer,
                                    const std::vector<const float*>& gate_ptrs,
                                    const std::vector<const float*>& up_ptrs,
                                    const float* calib_inputs,
                                    const float* expert_route_sq,
                                    RoutedMoeFitResult& aggregate_out,
                                    std::string* err_out,
                                    bool allow_avx2) {
    aggregate_out = {};
    std::size_t expected_gu = 0u;
    std::size_t expected_dn = 0u;
    if (!ValidatePackedLayerGeometry(layer, expected_gu, expected_dn, err_out,
                                     "FitRoutedMoeLayerCoupledScales")) {
        return false;
    }
    if (!calib_inputs || !expert_route_sq ||
        gate_ptrs.size() != static_cast<std::size_t>(layer.num_experts) ||
        up_ptrs.size() != static_cast<std::size_t>(layer.num_experts)) {
        if (err_out) *err_out = "FitRoutedMoeLayerCoupledScales: invalid inputs";
        return false;
    }
    for (int e = 0; e < layer.num_experts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        if (!gate_ptrs[ei] || !up_ptrs[ei]) {
            if (err_out) *err_out = "FitRoutedMoeLayerCoupledScales: null expert weight pointer";
            return false;
        }
    }
    const int d = layer.dim;
    const int h = layer.ffn_dim;
    const std::size_t nb_d = static_cast<std::size_t>(d / 32);
    const std::size_t cal = static_cast<std::size_t>(kRoutedMoeCal);
    std::size_t design_sz = 0u;
    std::size_t scratch_mul = 0u;
    std::size_t scratch_sz = 0u;
    if (!CheckedMulSize(static_cast<std::size_t>(d), cal, design_sz) ||
        nb_d > (std::numeric_limits<std::size_t>::max() - 5u) / 2u ||
        !CheckedMulSize(2u * nb_d + 5u, cal, scratch_sz)) {
        if (err_out) *err_out = "FitRoutedMoeLayerCoupledScales: scratch size overflow";
        return false;
    }
    (void)scratch_mul;

    // Transpose calibration inputs [Cal, D] -> [D, Cal].
    std::vector<float> design(design_sz);
    for (std::size_t t = 0u; t < cal; ++t) {
        for (std::size_t i = 0u; i < static_cast<std::size_t>(d); ++i) {
            design[i * cal + t] = calib_inputs[t * static_cast<std::size_t>(d) + i];
        }
    }
    std::vector<float> scratch(scratch_sz);

    for (int e = 0; e < layer.num_experts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        const float* route2 = expert_route_sq + ei * cal;
        double active_sum = 0.0;
        for (std::size_t t = 0u; t < cal; ++t) active_sum += static_cast<double>(route2[t]);
        if (active_sum <= 0.0) continue;

        auto& pairs = layer.experts[ei].gate_up;
        for (int r = 0; r < h; ++r) {
            const std::size_t panel = static_cast<std::size_t>(r / 8);
            const int lane = r % 8;
            const RoutedMoeFitResult res = RoutedMoeFitCoupledRow(
                gate_ptrs[ei] + static_cast<std::size_t>(r) * static_cast<std::size_t>(d),
                up_ptrs[ei] + static_cast<std::size_t>(r) * static_cast<std::size_t>(d),
                d,
                pairs.data() + panel * nb_d,
                lane,
                design.data(),
                route2,
                scratch.data(),
                allow_avx2);
            aggregate_out.before += res.before;
            aggregate_out.after += res.after;
            aggregate_out.changed += res.changed;
        }
    }
    return true;
}

bool PackRoutedMoeLayerB5Had32(int dim, int ffn_dim, int num_experts,
                               const std::vector<const float*>& gate_ptrs,
                               const std::vector<const float*>& up_ptrs,
                               const std::vector<const float*>& down_ptrs,
                               const float* calib_inputs,
                               const float* expert_route_sq,
                               RoutedMoeLayerPacked& out,
                               RoutedMoeFitResult& gate_up_fit_out,
                               RoutedMoeFitResult& down_fit_out,
                               bool fit_down_scales,
                               std::string* err_out,
                               bool allow_avx2) {
    gate_up_fit_out = {};
    down_fit_out = {};
    if (!PackRoutedMoeLayerRtn(dim, ffn_dim, num_experts, gate_ptrs, up_ptrs, down_ptrs, out, err_out, allow_avx2)) {
        return false;
    }
    if (calib_inputs != nullptr && expert_route_sq != nullptr) {
        if (!FitRoutedMoeLayerCoupledScales(out, gate_ptrs, up_ptrs, calib_inputs, expert_route_sq,
                                            gate_up_fit_out, err_out, allow_avx2)) {
            return false;
        }
    }
    out.down_had32 = true;

    const std::size_t d_sz = static_cast<std::size_t>(dim);
    const std::size_t h_sz = static_cast<std::size_t>(ffn_dim);
    const std::size_t nb_d = d_sz / 32u;
    const std::size_t nb_h = h_sz / 32u;
    const std::size_t d_panels = d_sz / 8u;
    const std::size_t cal = static_cast<std::size_t>(kRoutedMoeCal);

    // Quantize calibration inputs once for B5 closed-form down-scale fitting.
    std::vector<RoutedMoeQ8> cal_xq;
    std::vector<float> design_h32;
    if (fit_down_scales && calib_inputs != nullptr) {
        std::size_t cal_xq_sz = 0u;
        std::size_t design_sz = 0u;
        if (!CheckedMulSize(cal, nb_d, cal_xq_sz) || !CheckedMulSize(32u, cal, design_sz)) {
            if (err_out) *err_out = "PackRoutedMoeLayerB5Had32: calibration buffer size overflow";
            return false;
        }
        cal_xq.resize(cal_xq_sz);
        for (std::size_t t = 0u; t < cal; ++t) {
            for (std::size_t b = 0u; b < nb_d; ++b) {
                RoutedMoeQuantizeQ8(calib_inputs + (t * d_sz + b * 32u),
                                    &cal_xq[t * nb_d + b], allow_avx2);
            }
        }
        design_h32.resize(design_sz);
    }

    std::size_t rot_tile_sz = 0u;
    if (!CheckedMulSize(8u, h_sz, rot_tile_sz)) {
        if (err_out) *err_out = "PackRoutedMoeLayerB5Had32: rotation tile size overflow";
        return false;
    }
    std::vector<float> rot_tile(rot_tile_sz);
    for (int e = 0; e < num_experts; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        const float* dptr = down_ptrs[ei];
        auto& down_panels = out.experts[ei].down;
        for (std::size_t p = 0u; p < d_panels; ++p) {
            const float* src_tile = dptr + (p * 8u) * h_sz;
            std::memcpy(rot_tile.data(), src_tile, rot_tile.size() * sizeof(float));
            for (std::size_t r = 0u; r < 8u; ++r) {
                float* row = rot_tile.data() + r * h_sz;
                for (std::size_t b = 0u; b < nb_h; ++b) {
                    RoutedMoeFwht32(row + b * 32u, allow_avx2);
                }
            }
            RoutedMoePackPanelRtn(rot_tile.data(), ffn_dim,
                                  down_panels.data() + p * nb_h, allow_avx2);
        }

        if (fit_down_scales && calib_inputs != nullptr) {
            const auto& pairs = out.experts[ei].gate_up;
            for (std::size_t b = 0u; b < nb_h; ++b) {
                // Compute dequantized Had32-rotated B3 hidden design [32, Cal] for block b.
                const RoutedMoePair* tile_w = pairs.data() + b * 4u * nb_d;
                for (std::size_t t = 0u; t < cal; ++t) {
                    RoutedMoeQ8 hq{};
                    RoutedMoeFusedPairToQ8Had32(tile_w,
                                                cal_xq.data() + t * nb_d,
                                                static_cast<int>(nb_d), &hq, allow_avx2);
                    for (std::size_t j = 0u; j < 32u; ++j) {
                        design_h32[j * cal + t] = hq.d * static_cast<float>(hq.code[j]);
                    }
                }
                for (std::size_t p = 0u; p < d_panels; ++p) {
                    RoutedMoePanel* panel = &down_panels[p * nb_h + b];
                    for (std::size_t r = 0u; r < 8u; ++r) {
                        float rot_blk[32];
                        std::memcpy(rot_blk,
                                    dptr + (p * 8u + r) * h_sz + b * 32u,
                                    sizeof(rot_blk));
                        RoutedMoeFwht32(rot_blk, allow_avx2);
                        const RoutedMoeFitResult res =
                            RoutedMoeFitDownScaleRow(rot_blk, panel, static_cast<int>(r),
                                                     design_h32.data(), allow_avx2);
                        down_fit_out.before += res.before;
                        down_fit_out.after += res.after;
                        down_fit_out.changed += res.changed;
                    }
                }
            }
        }
    }
    return true;
}

static bool EvaluateRoutedMoeLayerFromQuantized(const RoutedMoeLayerPacked& layer,
                                                const std::vector<RoutedMoeTokenRoute>& routes,
                                                const std::vector<std::size_t>& tok_offsets,
                                                RoutedMoeWorkspace& ws,
                                                float* y_fp32,
                                                RoutedMoeTeam* team,
                                                int num_threads,
                                                std::string* err_out,
                                                bool allow_avx2) {
    const std::size_t m = routes.size();
    const int d = layer.dim;
    const int h = layer.ffn_dim;
    const std::size_t nb_d = static_cast<std::size_t>(d / 32);
    const std::size_t nb_h = static_cast<std::size_t>(h / 32);
    const std::size_t d_panels = static_cast<std::size_t>(d / 8);
    const std::size_t h_tiles = nb_h;  // 32 hidden rows per tile
    const std::size_t total_assignments = tok_offsets[m];

    std::size_t total_pair_tasks = 0u;
    std::size_t total_down_tasks = 0u;
    if (!CheckedMulSize(total_assignments, h_tiles, total_pair_tasks) ||
        !CheckedMulSize(m, d_panels, total_down_tasks)) {
        if (err_out) *err_out = "EvaluateRoutedMoeLayerFused: task count overflow";
        return false;
    }

    struct Assignment {
        std::size_t tok = 0u;
        int expert = 0;
        float weight = 0.0F;
        std::size_t h_slot = 0u;
    };
    std::vector<Assignment> jobs;
    jobs.reserve(total_assignments);
    for (std::size_t t = 0u; t < m; ++t) {
        const std::size_t base = tok_offsets[t];
        jobs.push_back({t, 0, routes[t].shared_weight, base});
        for (std::size_t k = 0u; k < routes[t].routed_ids.size(); ++k) {
            jobs.push_back({t, routes[t].routed_ids[k], routes[t].routed_weights[k], base + 1u + k});
        }
    }

    const int use_threads = (team != nullptr && num_threads > 1) ? std::min(num_threads, team->num_threads()) : 1;

    // Phase 2: Fused gate+up -> SwiGLU -> inline Q8_0 hidden pack (disjoint 32-row tiles).
    auto run_pairs = [&](int tid, int nt) {
        for (std::size_t task = static_cast<std::size_t>(tid); task < total_pair_tasks;
             task += static_cast<std::size_t>(nt)) {
            const std::size_t ai = task / h_tiles;
            const std::size_t tile = task % h_tiles;
            const Assignment& a = jobs[ai];
            const RoutedMoePair* w = layer.experts[static_cast<std::size_t>(a.expert)].gate_up.data() +
                                     tile * 4u * nb_d;
            const RoutedMoeQ8* xq = ws.x_q8.data() + a.tok * nb_d;
            RoutedMoeQ8* hq = ws.h_q8.data() + a.h_slot * nb_h + tile;
            if (layer.down_had32) {
                RoutedMoeFusedPairToQ8Had32(w, xq, static_cast<int>(nb_d), hq, allow_avx2);
            } else {
                RoutedMoeFusedPairToQ8(w, xq, static_cast<int>(nb_d), hq, allow_avx2);
            }
        }
    };
    if (use_threads > 1) {
        team->Run(use_threads, run_pairs);
    } else {
        run_pairs(0, 1);
    }

    // Phase 3: Down projection + weighted mixing (each output 8-row panel has exactly one writer).
    auto run_down = [&](int tid, int nt) {
        for (std::size_t task = static_cast<std::size_t>(tid); task < total_down_tasks;
             task += static_cast<std::size_t>(nt)) {
            const std::size_t tok = task / d_panels;
            const std::size_t panel = task % d_panels;
            float* y_out = y_fp32 + tok * static_cast<std::size_t>(d) + panel * 8u;
            const std::size_t begin = tok_offsets[tok];
            const std::size_t end = tok_offsets[tok + 1u];
            for (std::size_t idx = begin; idx < end; ++idx) {
                const Assignment& a = jobs[idx];
                const RoutedMoePanel* w = layer.experts[static_cast<std::size_t>(a.expert)].down.data() +
                                          panel * nb_h;
                const RoutedMoeQ8* hq = ws.h_q8.data() + a.h_slot * nb_h;
                RoutedMoeDownProjectMix(w, hq, static_cast<int>(nb_h), y_out, a.weight, idx != begin, allow_avx2);
            }
        }
    };
    if (use_threads > 1) {
        team->Run(use_threads, run_down);
    } else {
        run_down(0, 1);
    }
    return true;
}

bool EvaluateRoutedMoeLayerFused(const RoutedMoeLayerPacked& layer,
                                 const float* x_fp32,
                                 const std::vector<RoutedMoeTokenRoute>& routes,
                                 RoutedMoeWorkspace& ws,
                                 float* y_fp32,
                                 RoutedMoeTeam* team,
                                 int num_threads,
                                 std::string* err_out,
                                 bool allow_avx2) {
    if (!x_fp32 || !y_fp32) {
        if (err_out) *err_out = "EvaluateRoutedMoeLayerFused: invalid layer geometry or null buffers";
        return false;
    }
    std::size_t expected_gu = 0u;
    std::size_t expected_dn = 0u;
    if (!ValidatePackedLayerGeometry(layer, expected_gu, expected_dn, err_out,
                                     "EvaluateRoutedMoeLayerFused")) {
        return false;
    }
    const std::size_t m = routes.size();
    if (m == 0u) return true;

    std::size_t max_active = 1u;
    std::vector<std::size_t> tok_offsets(m + 1u, 0u);
    for (std::size_t t = 0u; t < m; ++t) {
        if (routes[t].routed_ids.size() != routes[t].routed_weights.size()) {
            if (err_out) *err_out = "EvaluateRoutedMoeLayerFused: routed_ids/weights size mismatch";
            return false;
        }
        for (int eid : routes[t].routed_ids) {
            if (eid < 0 || eid >= layer.num_experts) {
                if (err_out) *err_out = "EvaluateRoutedMoeLayerFused: routed expert id out of range";
                return false;
            }
        }
        if (routes[t].routed_ids.size() == std::numeric_limits<std::size_t>::max()) {
            if (err_out) *err_out = "EvaluateRoutedMoeLayerFused: active expert count overflow";
            return false;
        }
        const std::size_t active = 1u + routes[t].routed_ids.size();
        if (active > std::numeric_limits<std::size_t>::max() - tok_offsets[t]) {
            if (err_out) *err_out = "EvaluateRoutedMoeLayerFused: total assignments overflow";
            return false;
        }
        max_active = std::max(max_active, active);
        tok_offsets[t + 1u] = tok_offsets[t] + active;
    }

    const int d = layer.dim;
    const int h = layer.ffn_dim;
    const std::size_t nb_d = static_cast<std::size_t>(d / 32);

    ws.Ensure(m, max_active, d, h);

    // Phase 1: Single-pass FP32 -> Q8_0 input quantization shared across all experts per token.
    for (std::size_t t = 0u; t < m; ++t) {
        const float* x_tok = x_fp32 + t * static_cast<std::size_t>(d);
        RoutedMoeQ8* xq = ws.x_q8.data() + t * nb_d;
        for (std::size_t b = 0u; b < nb_d; ++b) {
            RoutedMoeQuantizeQ8(x_tok + b * 32u, xq + b, allow_avx2);
        }
    }

    return EvaluateRoutedMoeLayerFromQuantized(layer, routes, tok_offsets, ws, y_fp32,
                                               team, num_threads, err_out, allow_avx2);
}

bool EvaluateRoutedMoeLayerWithPredispatch(const RoutedMoeLayerPacked& layer,
                                           const predispatch::Router& router,
                                           const float* x_fp32,
                                           const float* rms_gamma,
                                           float rms_eps,
                                           int top_k,
                                           float shared_weight,
                                           RoutedMoeWorkspace& ws,
                                           float* y_fp32,
                                           predispatch::Route* route_out,
                                           RoutedMoeTeam* team,
                                           int num_threads,
                                           std::string* err_out,
                                           bool allow_avx2) {
    if (!x_fp32 || !rms_gamma || !y_fp32 ||
        !std::isfinite(rms_eps) || rms_eps < 0.0F ||
        (top_k != 1 && top_k != 2) ||
        router.experts < 3 || router.experts > 16) {
        if (err_out) *err_out = "EvaluateRoutedMoeLayerWithPredispatch: invalid arguments";
        return false;
    }
    std::size_t expected_gu = 0u;
    std::size_t expected_dn = 0u;
    if (!ValidatePackedLayerGeometry(layer, expected_gu, expected_dn, err_out,
                                     "EvaluateRoutedMoeLayerWithPredispatch")) {
        return false;
    }
    if (layer.dim != predispatch::width) {
        if (err_out) *err_out = "EvaluateRoutedMoeLayerWithPredispatch: K1 requires layer.dim == 2048";
        return false;
    }
    if (layer.num_experts < 1 + router.experts) {
        if (err_out) {
            *err_out = "EvaluateRoutedMoeLayerWithPredispatch: layer.num_experts must cover shared expert 0 plus routed candidates";
        }
        return false;
    }

    const std::size_t active = 1u + static_cast<std::size_t>(top_k);
    ws.Ensure(1u, active, layer.dim, layer.ffn_dim);

    // Execute K1 directly into ws.x_q8 (single pass; no double quantization in Phase 2/3).
    // Wave-16 lane04 measured 1T fastest for single-token predispatch; only pass a team of 2/4
    // when explicitly requested and compatible with predispatch::Fused.
    predispatch::Route route{};
    const bool use_avx2 = UseRoutedMoeAvx2(allow_avx2);
    if (use_avx2 && predispatch::HasRoutedPredispatchAvx2()) {
        RoutedMoeTeam* pd_team = nullptr;
        if (team != nullptr && num_threads > 1 &&
            (team->num_threads() == 2 || team->num_threads() == 4)) {
            pd_team = team;
        }
        if (!predispatch::Fused(router, x_fp32, rms_gamma, rms_eps, top_k,
                                ws.x_q8.data(), route, pd_team)) {
            if (err_out) *err_out = "EvaluateRoutedMoeLayerWithPredispatch: predispatch::Fused failed";
            return false;
        }
    } else {
        ScalarPredispatch(router, x_fp32, rms_gamma, rms_eps, top_k, ws.x_q8.data(), route);
    }

    // Zero-allocation single-token Phase 2/3 dispatch (1 shared + up to 2 routed experts on stack).
    struct SingleAssignment {
        int expert = 0;
        float weight = 0.0F;
        std::size_t h_slot = 0u;
    };
    SingleAssignment jobs[3]{};
    jobs[0] = {0, shared_weight, 0u};
    for (int j = 0; j < top_k; ++j) {
        const int layer_eid = route.ids[j] + 1;  // offset past shared expert 0
        if (layer_eid < 1 || layer_eid >= layer.num_experts) {
            if (err_out) *err_out = "EvaluateRoutedMoeLayerWithPredispatch: routed expert id out of range";
            return false;
        }
        jobs[1 + j] = {layer_eid, route.weights[j], static_cast<std::size_t>(1 + j)};
    }

    const int d = layer.dim;
    const int h = layer.ffn_dim;
    const std::size_t nb_d = static_cast<std::size_t>(d / 32);
    const std::size_t nb_h = static_cast<std::size_t>(h / 32);
    const std::size_t d_panels = static_cast<std::size_t>(d / 8);
    const std::size_t h_tiles = nb_h;
    std::size_t total_pair_tasks = 0u;
    if (!CheckedMulSize(active, h_tiles, total_pair_tasks)) {
        if (err_out) *err_out = "EvaluateRoutedMoeLayerWithPredispatch: task count overflow";
        return false;
    }

    const int use_threads = (team != nullptr && num_threads > 1) ? std::min(num_threads, team->num_threads()) : 1;
    const RoutedMoeQ8* xq = ws.x_q8.data();

    auto run_pairs = [&](int tid, int nt) {
        for (std::size_t task = static_cast<std::size_t>(tid); task < total_pair_tasks;
             task += static_cast<std::size_t>(nt)) {
            const std::size_t ai = task / h_tiles;
            const std::size_t tile = task % h_tiles;
            const SingleAssignment& a = jobs[ai];
            const RoutedMoePair* w = layer.experts[static_cast<std::size_t>(a.expert)].gate_up.data() +
                                     tile * 4u * nb_d;
            RoutedMoeQ8* hq = ws.h_q8.data() + a.h_slot * nb_h + tile;
            if (layer.down_had32) {
                RoutedMoeFusedPairToQ8Had32(w, xq, static_cast<int>(nb_d), hq, allow_avx2);
            } else {
                RoutedMoeFusedPairToQ8(w, xq, static_cast<int>(nb_d), hq, allow_avx2);
            }
        }
    };
    if (use_threads > 1) {
        team->Run(use_threads, run_pairs);
    } else {
        run_pairs(0, 1);
    }

    auto run_down = [&](int tid, int nt) {
        for (std::size_t panel = static_cast<std::size_t>(tid); panel < d_panels;
             panel += static_cast<std::size_t>(nt)) {
            float* y_out = y_fp32 + panel * 8u;
            for (std::size_t idx = 0u; idx < active; ++idx) {
                const SingleAssignment& a = jobs[idx];
                const RoutedMoePanel* w = layer.experts[static_cast<std::size_t>(a.expert)].down.data() +
                                          panel * nb_h;
                const RoutedMoeQ8* hq = ws.h_q8.data() + a.h_slot * nb_h;
                RoutedMoeDownProjectMix(w, hq, static_cast<int>(nb_h), y_out, a.weight, idx != 0u, allow_avx2);
            }
        }
    };
    if (use_threads > 1) {
        team->Run(use_threads, run_down);
    } else {
        run_down(0, 1);
    }
    if (route_out != nullptr) {
        *route_out = route;
    }
    return true;
}

}  // namespace sonder::backends::llamacpp
