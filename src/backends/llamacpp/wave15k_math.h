#pragma once
// Keep vector constants outside the AVX2 translation unit. MSVC otherwise
// packages even scalar broadcasts in pick-any COMDATs.
typedef struct {
    int ones, delta, bias, mant, base, exp;
    float one, half, inv, c7, c5, c3, c1, ln2;
} W15KMath;
extern const W15KMath w15k_math;
