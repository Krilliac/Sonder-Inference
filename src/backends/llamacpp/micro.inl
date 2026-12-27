// Included by the isolated AVX2 TU after the lane ABI and immintrin.h.
// Borrowed immutable weights and inputs, disjoint caller-owned outputs.
// Each caller owns its row/panel interval. No allocation or thread-affinity changes.
// AVX2, FMA and F16C are caller preconditions. Inputs may be unaligned.
// B5 inputs and packed weights must already be in the same Had32 basis.
#if defined(_MSC_VER)
#define W21_MICRO_INLINE static __forceinline
#else
#define W21_MICRO_INLINE static inline __attribute__((always_inline))
#endif

W21_MICRO_INLINE __m256i w21_micro_unpack(const unsigned char* q) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
    return _mm256_sub_epi8(
        _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p),
                         _mm256_set1_epi32(math21.mask)),
        _mm256_set1_epi32(math21.offset));
}

W21_MICRO_INLINE __m256i w21_micro_dot(__m256i w, __m256i x,
                                      __m256i ax) noexcept {
    return _mm256_madd_epi16(
        _mm256_maddubs_epi16(ax, _mm256_sign_epi8(w, x)),
        _mm256_set1_epi32(math21.ones));
}

W21_MICRO_INLINE float w21_micro_hsum(__m256 v) noexcept {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

W21_MICRO_INLINE __m256i w21_micro_partial(__m256i a, __m256i b,
                                         __m256i c, __m256i d) noexcept {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}

W21_MICRO_INLINE __m256 w21_micro_dots8(
    __m256i w0, __m256i w1, __m256i w2, __m256i w3,
    __m256i w4, __m256i w5, __m256i w6, __m256i w7,
    __m256i x) noexcept {
    const __m256i ax = _mm256_abs_epi8(x);
    const __m256i a = w21_micro_partial(w21_micro_dot(w0, x, ax),
        w21_micro_dot(w1, x, ax), w21_micro_dot(w2, x, ax), w21_micro_dot(w3, x, ax));
    const __m256i b = w21_micro_partial(w21_micro_dot(w4, x, ax),
        w21_micro_dot(w5, x, ax), w21_micro_dot(w6, x, ax), w21_micro_dot(w7, x, ax));
    const __m256i lo = _mm256_permute2x128_si256(a, b, 0x20);
    const __m256i hi = _mm256_permute2x128_si256(a, b, 0x31);
    return _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi));
}

// Constant B at each call site removes the inactive arms and their registers.
// Each packed Q4 block is unpacked once and reused across all B inputs.
W21_MICRO_INLINE void w21_micro_q4_rows(int b, const Q4* w,
    const Act* const* x, float* const* y, int blocks, int rows) noexcept {
    for (int r = 0; r < rows; ++r) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = a0;
        __m256 a2 = a0;
        __m256 a3 = a0;
        const Q4* row = w + static_cast<size_t>(r) * static_cast<size_t>(blocks);
        for (int k = 0; k < blocks; ++k) {
            const __m256i weight = w21_micro_unpack(row[k].q);
            const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(row[k].d)));
#define W21_Q4_STEP(N) do { \
    const Act& v = x[N][k]; \
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v.code)); \
    const __m256 dot = _mm256_cvtepi32_ps(w21_micro_dot(weight, q, _mm256_abs_epi8(q))); \
    a##N = _mm256_fmadd_ps(dot, _mm256_set1_ps(dw * v.d), a##N); \
} while (0)
            W21_Q4_STEP(0);
            if (b >= 2) { W21_Q4_STEP(1); }
            if (b >= 3) { W21_Q4_STEP(2); }
            if (b >= 4) { W21_Q4_STEP(3); }
#undef W21_Q4_STEP
        }
        y[0][r] = w21_micro_hsum(a0);
        if (b >= 2) y[1][r] = w21_micro_hsum(a1);
        if (b >= 3) y[2][r] = w21_micro_hsum(a2);
        if (b >= 4) y[3][r] = w21_micro_hsum(a3);
    }
}

extern "C" void w21_q4(int batch, const Q4* w, const Act* const* x,
    float* const* y, int blocks, int rows) noexcept {
    if (!w || !x || !y || blocks < 0 || rows < 0) return;
    switch (batch) {
    case 1: w21_micro_q4_rows(1, w, x, y, blocks, rows); break;
    case 2: w21_micro_q4_rows(2, w, x, y, blocks, rows); break;
    case 3: w21_micro_q4_rows(3, w, x, y, blocks, rows); break;
    case 4: w21_micro_q4_rows(4, w, x, y, blocks, rows); break;
    default: break;
    }
}

// Match rmoe_project's integer reductions and separate mul/add rounding.
// Scale vectors and unpacked panel rows are shared across the B tree nodes.
W21_MICRO_INLINE void w21_micro_b5_panels(int b, const Panel* w,
    const Act* const* x, float* const* y, int blocks, int panels,
    const float* routes, int add) noexcept {
    for (int p = 0; p < panels; ++p) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = a0;
        __m256 a2 = a0;
        __m256 a3 = a0;
        const Panel* panel = w + static_cast<size_t>(p) * static_cast<size_t>(blocks);
        for (int k = 0; k < blocks; ++k) {
            const Panel& v = panel[k];
            const __m256 ds = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.d)));
            const __m256i w0 = w21_micro_unpack(v.row[0].byte);
            const __m256i w1 = w21_micro_unpack(v.row[1].byte);
            const __m256i w2 = w21_micro_unpack(v.row[2].byte);
            const __m256i w3 = w21_micro_unpack(v.row[3].byte);
            const __m256i w4 = w21_micro_unpack(v.row[4].byte);
            const __m256i w5 = w21_micro_unpack(v.row[5].byte);
            const __m256i w6 = w21_micro_unpack(v.row[6].byte);
            const __m256i w7 = w21_micro_unpack(v.row[7].byte);
#define W21_B5_STEP(N) do { \
    const Act& activation = x[N][k]; \
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activation.code)); \
    const __m256 dots = w21_micro_dots8(w0, w1, w2, w3, w4, w5, w6, w7, q); \
    const __m256 scales = _mm256_mul_ps(_mm256_set1_ps(activation.d), ds); \
    a##N = _mm256_add_ps(a##N, _mm256_mul_ps(scales, dots)); \
} while (0)
            W21_B5_STEP(0);
            if (b >= 2) { W21_B5_STEP(1); }
            if (b >= 3) { W21_B5_STEP(2); }
            if (b >= 4) { W21_B5_STEP(3); }
#undef W21_B5_STEP
        }
#define W21_B5_STORE(N) do { \
    float* dst = y[N] + static_cast<size_t>(p) * 8; \
    const __m256 result = _mm256_mul_ps(_mm256_set1_ps(routes[N]), a##N); \
    _mm256_storeu_ps(dst, add ? _mm256_add_ps(_mm256_loadu_ps(dst), result) : result); \
} while (0)
        W21_B5_STORE(0);
        if (b >= 2) { W21_B5_STORE(1); }
        if (b >= 3) { W21_B5_STORE(2); }
        if (b >= 4) { W21_B5_STORE(3); }
#undef W21_B5_STORE
    }
}

extern "C" void w21_b5(int batch, const Panel* w, const Act* const* x,
    float* const* y, int blocks, int panels, const float* routes, int add) noexcept {
    if (!w || !x || !y || !routes || blocks < 0 || panels < 0) return;
    switch (batch) {
    case 1: w21_micro_b5_panels(1, w, x, y, blocks, panels, routes, add); break;
    case 2: w21_micro_b5_panels(2, w, x, y, blocks, panels, routes, add); break;
    case 3: w21_micro_b5_panels(3, w, x, y, blocks, panels, routes, add); break;
    case 4: w21_micro_b5_panels(4, w, x, y, blocks, panels, routes, add); break;
    default: break;
    }
}

#undef W21_MICRO_INLINE
