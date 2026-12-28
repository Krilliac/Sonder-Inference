#pragma once
#include <math.h>

// FP32 expf-based sigmoid, with a nonpositive argument on both branches.
// Evaluate (gate * sigmoid) * up, preserving both binary32 rounding points.
LEAF __m256 rmoe_product_fp32(__m256 g, __m256 u) {
    float t[8];
    _mm256_storeu_ps(t, _mm256_or_ps(g, rmoe_splat(g_routed_moe_constants.sign)));
    for (int j = 0; j < 8; ++j) t[j] = expf(t[j]);
    const __m256 e = _mm256_loadu_ps(t);
    const __m256 one = rmoe_splat(g_routed_moe_constants.one);
    const __m256 sigmoid = _mm256_div_ps(_mm256_blendv_ps(one, e, g), _mm256_add_ps(one, e));
    return _mm256_mul_ps(_mm256_mul_ps(g, sigmoid), u);
}
