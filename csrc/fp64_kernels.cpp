#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>

// AVX2/FMA (x86)
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define FP64_HAS_AVX2_FMA 1
#else
#define FP64_HAS_AVX2_FMA 0
#endif

// NEON (ARM)
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define FP64_HAS_NEON 1
#else
#define FP64_HAS_NEON 0
#endif

// Accelerate / cblas (macOS arm64 and x86_64)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define FP64_HAS_ACCELERATE 1
#else
#define FP64_HAS_ACCELERATE 0
#endif

extern "C" {

int fp64_has_avx2_fma() {
    return FP64_HAS_AVX2_FMA;
}

int fp64_has_neon() {
    return FP64_HAS_NEON;
}

int fp64_has_accelerate() {
    return FP64_HAS_ACCELERATE;
}

namespace {

inline int signed_nibble(uint8_t nibble) {
    return static_cast<int>(nibble ^ 8) - 8;
}

int32_t int4_dot_1x1(const uint8_t* a_row, const uint8_t* b_row, int64_t row_bytes) {
    int32_t dot = 0;
    int64_t k = 0;
#if FP64_HAS_AVX2_FMA
    if (k + 32 <= row_bytes) {
        const __m256i vmask = _mm256_set1_epi8(0x0F);
        const __m256i vbias = _mm256_set1_epi8(8);
        const __m256i vones = _mm256_set1_epi16(1);
        __m256i vacc = _mm256_setzero_si256();
        for (; k + 32 <= row_bytes; k += 32) {
            __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_row + k));
            __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_row + k));

            __m256i ahi = _mm256_sub_epi8(
                _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(va, 4), vmask), vbias),
                vbias
            );
            __m256i bhi = _mm256_sub_epi8(
                _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(vb, 4), vmask), vbias),
                vbias
            );
            __m256i alo = _mm256_sub_epi8(
                _mm256_xor_si256(_mm256_and_si256(va, vmask), vbias),
                vbias
            );
            __m256i blo = _mm256_sub_epi8(
                _mm256_xor_si256(_mm256_and_si256(vb, vmask), vbias),
                vbias
            );

            // abs(a) is in [0, 8]; sign(b, a) preserves exact a * b without overflow.
            __m256i prod_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(ahi), _mm256_sign_epi8(bhi, ahi));
            __m256i prod_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(alo), _mm256_sign_epi8(blo, alo));
            vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(prod_hi, vones));
            vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(prod_lo, vones));
        }
        __m128i vsum128 = _mm_add_epi32(
            _mm256_castsi256_si128(vacc),
            _mm256_extracti128_si256(vacc, 1)
        );
        vsum128 = _mm_hadd_epi32(vsum128, vsum128);
        vsum128 = _mm_hadd_epi32(vsum128, vsum128);
        dot += _mm_cvtsi128_si32(vsum128);
    }
#elif FP64_HAS_NEON
    if (k + 16 <= row_bytes) {
        const uint8x16_t vmask = vdupq_n_u8(0x0F);
        const uint8x16_t vbias = vdupq_n_u8(8);
        int32x4_t vacc = vdupq_n_s32(0);
        for (; k + 16 <= row_bytes; k += 16) {
            uint8x16_t va = vld1q_u8(a_row + k);
            uint8x16_t vb = vld1q_u8(b_row + k);

            int8x16_t ahi = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vshrq_n_u8(va, 4), vbias), vbias));
            int8x16_t bhi = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vshrq_n_u8(vb, 4), vbias), vbias));
            int8x16_t alo = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vandq_u8(va, vmask), vbias), vbias));
            int8x16_t blo = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vandq_u8(vb, vmask), vbias), vbias));

#ifdef __ARM_FEATURE_DOTPROD
            vacc = vdotq_s32(vacc, ahi, bhi);
            vacc = vdotq_s32(vacc, alo, blo);
#else
            int16x8_t p0 = vmull_s8(vget_low_s8(ahi), vget_low_s8(bhi));
            p0 = vmlal_s8(p0, vget_low_s8(alo), vget_low_s8(blo));
            int16x8_t p1 = vmull_high_s8(ahi, bhi);
            p1 = vmlal_high_s8(p1, alo, blo);

            // Widen every step to int32x4 so long rows cannot overflow int16.
            vacc = vpadalq_s16(vacc, p0);
            vacc = vpadalq_s16(vacc, p1);
#endif
        }
        dot += vaddvq_s32(vacc);
    }
#endif
    for (; k < row_bytes; ++k) {
        dot += signed_nibble(a_row[k] >> 4) * signed_nibble(b_row[k] >> 4);
        dot += signed_nibble(a_row[k] & 15) * signed_nibble(b_row[k] & 15);
    }
    return dot;
}

// 2x2 register-blocked INT4 dot product: reuses each a_row and b_row load across 4 outputs.
void int4_dot_2x2(
    const uint8_t* a0,
    const uint8_t* a1,
    const uint8_t* b0,
    const uint8_t* b1,
    int64_t row_bytes,
    int32_t& out00,
    int32_t& out01,
    int32_t& out10,
    int32_t& out11
) {
    int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
    int64_t k = 0;
#if FP64_HAS_AVX2_FMA
    if (k + 32 <= row_bytes) {
        const __m256i vmask = _mm256_set1_epi8(0x0F);
        const __m256i vbias = _mm256_set1_epi8(8);
        const __m256i vones = _mm256_set1_epi16(1);
        __m256i vacc00 = _mm256_setzero_si256();
        __m256i vacc01 = _mm256_setzero_si256();
        __m256i vacc10 = _mm256_setzero_si256();
        __m256i vacc11 = _mm256_setzero_si256();
        for (; k + 32 <= row_bytes; k += 32) {
            __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + k));
            __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + k));
            __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + k));
            __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + k));

            auto decode_hi = [&](__m256i v) {
                return _mm256_sub_epi8(
                    _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), vmask), vbias),
                    vbias
                );
            };
            auto decode_lo = [&](__m256i v) {
                return _mm256_sub_epi8(
                    _mm256_xor_si256(_mm256_and_si256(v, vmask), vbias),
                    vbias
                );
            };

            __m256i ahi0 = decode_hi(va0), alo0 = decode_lo(va0);
            __m256i ahi1 = decode_hi(va1), alo1 = decode_lo(va1);
            __m256i bhi0 = decode_hi(vb0), blo0 = decode_lo(vb0);
            __m256i bhi1 = decode_hi(vb1), blo1 = decode_lo(vb1);

            __m256i abs_ahi0 = _mm256_abs_epi8(ahi0), abs_alo0 = _mm256_abs_epi8(alo0);
            __m256i abs_ahi1 = _mm256_abs_epi8(ahi1), abs_alo1 = _mm256_abs_epi8(alo1);

            auto accum_pair = [&](__m256i& acc, __m256i abs_ahi, __m256i abs_alo, __m256i ahi, __m256i alo, __m256i bhi, __m256i blo) {
                __m256i p_hi = _mm256_maddubs_epi16(abs_ahi, _mm256_sign_epi8(bhi, ahi));
                __m256i p_lo = _mm256_maddubs_epi16(abs_alo, _mm256_sign_epi8(blo, alo));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_hi, vones));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_lo, vones));
            };
            accum_pair(vacc00, abs_ahi0, abs_alo0, ahi0, alo0, bhi0, blo0);
            accum_pair(vacc01, abs_ahi0, abs_alo0, ahi0, alo0, bhi1, blo1);
            accum_pair(vacc10, abs_ahi1, abs_alo1, ahi1, alo1, bhi0, blo0);
            accum_pair(vacc11, abs_ahi1, abs_alo1, ahi1, alo1, bhi1, blo1);
        }
        auto hsum_i32 = [](__m256i v) -> int32_t {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            return _mm_cvtsi128_si32(s);
        };
        d00 += hsum_i32(vacc00);
        d01 += hsum_i32(vacc01);
        d10 += hsum_i32(vacc10);
        d11 += hsum_i32(vacc11);
    }
#elif FP64_HAS_NEON
    if (k + 16 <= row_bytes) {
        const uint8x16_t vmask = vdupq_n_u8(0x0F);
        const uint8x16_t vbias = vdupq_n_u8(8);
        int32x4_t vacc00 = vdupq_n_s32(0);
        int32x4_t vacc01 = vdupq_n_s32(0);
        int32x4_t vacc10 = vdupq_n_s32(0);
        int32x4_t vacc11 = vdupq_n_s32(0);
        for (; k + 16 <= row_bytes; k += 16) {
            uint8x16_t va0 = vld1q_u8(a0 + k);
            uint8x16_t va1 = vld1q_u8(a1 + k);
            uint8x16_t vb0 = vld1q_u8(b0 + k);
            uint8x16_t vb1 = vld1q_u8(b1 + k);

            auto decode_hi = [&](uint8x16_t v) {
                return vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vshrq_n_u8(v, 4), vbias), vbias));
            };
            auto decode_lo = [&](uint8x16_t v) {
                return vreinterpretq_s8_u8(vsubq_u8(veorq_u8(vandq_u8(v, vmask), vbias), vbias));
            };

            int8x16_t ahi0 = decode_hi(va0), alo0 = decode_lo(va0);
            int8x16_t ahi1 = decode_hi(va1), alo1 = decode_lo(va1);
            int8x16_t bhi0 = decode_hi(vb0), blo0 = decode_lo(vb0);
            int8x16_t bhi1 = decode_hi(vb1), blo1 = decode_lo(vb1);

            auto accum_pair = [](int32x4_t& acc, int8x16_t ahi, int8x16_t alo, int8x16_t bhi, int8x16_t blo) {
#ifdef __ARM_FEATURE_DOTPROD
                acc = vdotq_s32(acc, ahi, bhi);
                acc = vdotq_s32(acc, alo, blo);
#else
                int16x8_t p0 = vmull_s8(vget_low_s8(ahi), vget_low_s8(bhi));
                p0 = vmlal_s8(p0, vget_low_s8(alo), vget_low_s8(blo));
                int16x8_t p1 = vmull_high_s8(ahi, bhi);
                p1 = vmlal_high_s8(p1, alo, blo);
                acc = vpadalq_s16(acc, p0);
                acc = vpadalq_s16(acc, p1);
#endif
            };
            accum_pair(vacc00, ahi0, alo0, bhi0, blo0);
            accum_pair(vacc01, ahi0, alo0, bhi1, blo1);
            accum_pair(vacc10, ahi1, alo1, bhi0, blo0);
            accum_pair(vacc11, ahi1, alo1, bhi1, blo1);
        }
        d00 += vaddvq_s32(vacc00);
        d01 += vaddvq_s32(vacc01);
        d10 += vaddvq_s32(vacc10);
        d11 += vaddvq_s32(vacc11);
    }
#endif
    for (; k < row_bytes; ++k) {
        int a0h = signed_nibble(a0[k] >> 4), a0l = signed_nibble(a0[k] & 15);
        int a1h = signed_nibble(a1[k] >> 4), a1l = signed_nibble(a1[k] & 15);
        int b0h = signed_nibble(b0[k] >> 4), b0l = signed_nibble(b0[k] & 15);
        int b1h = signed_nibble(b1[k] >> 4), b1l = signed_nibble(b1[k] & 15);
        d00 += a0h * b0h + a0l * b0l;
        d01 += a0h * b1h + a0l * b1l;
        d10 += a1h * b0h + a1l * b0l;
        d11 += a1h * b1h + a1l * b1l;
    }
    out00 = d00;
    out01 = d01;
    out10 = d10;
    out11 = d11;
}

}  // namespace

// Exact dot products of signed nibbles. Rows are high-nibble first with
// a zero low nibble at odd widths. Scales are applied outside the integer kernel.
void int4_dot_nt(
    int64_t batches,
    int64_t m,
    int64_t n,
    int64_t row_bytes,
    const uint8_t* a,
    const uint8_t* b,
    int32_t* out
) {
    if (batches <= 0 || m <= 0 || n <= 0) {
        return;
    }
    const int64_t m2 = (m / 2) * 2;
    const int64_t n2 = (n / 2) * 2;
    const int64_t m_pairs = m2 / 2;
    const int64_t n_pairs = n2 / 2;

    if (m_pairs > 0 && n_pairs > 0) {
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) if (static_cast<double>(batches) * static_cast<double>(m2) * static_cast<double>(n2) * static_cast<double>(row_bytes) >= 16384.0)
#endif
        for (int64_t batch = 0; batch < batches; ++batch) {
            for (int64_t ip = 0; ip < m_pairs; ++ip) {
                for (int64_t jp = 0; jp < n_pairs; ++jp) {
                    int64_t i = ip * 2;
                    int64_t j = jp * 2;
                    const uint8_t* a0 = a + (batch * m + i) * row_bytes;
                    const uint8_t* a1 = a0 + row_bytes;
                    const uint8_t* b0 = b + (batch * n + j) * row_bytes;
                    const uint8_t* b1 = b0 + row_bytes;
                    int32_t* out0 = out + (batch * m + i) * n + j;
                    int32_t* out1 = out0 + n;
                    int4_dot_2x2(a0, a1, b0, b1, row_bytes, out0[0], out0[1], out1[0], out1[1]);
                }
            }
        }
    }

    // Remainder column when n is odd.
    if (n > n2) {
        int64_t j = n2;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(batches) * static_cast<double>(m) * static_cast<double>(row_bytes) >= 16384.0)
#endif
        for (int64_t batch = 0; batch < batches; ++batch) {
            for (int64_t i = 0; i < m; ++i) {
                const uint8_t* a_row = a + (batch * m + i) * row_bytes;
                const uint8_t* b_row = b + (batch * n + j) * row_bytes;
                out[(batch * m + i) * n + j] = int4_dot_1x1(a_row, b_row, row_bytes);
            }
        }
    }

    // Remainder row when m is odd (also handles m == 1 single-token decode).
    if (m > m2 && n2 > 0) {
        int64_t i = m2;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(batches) * static_cast<double>(n2) * static_cast<double>(row_bytes) >= 16384.0)
#endif
        for (int64_t batch = 0; batch < batches; ++batch) {
            for (int64_t j = 0; j < n2; ++j) {
                const uint8_t* a_row = a + (batch * m + i) * row_bytes;
                const uint8_t* b_row = b + (batch * n + j) * row_bytes;
                out[(batch * m + i) * n + j] = int4_dot_1x1(a_row, b_row, row_bytes);
            }
        }
    }
}

namespace {

inline void neumaier_step(double val, double& sum, double& c) {
    double t = sum + val;
    // Guard non-finite sums so [inf, 1.0] does not produce inf - inf = NaN in c.
    if (std::isfinite(t)) {
        if (std::abs(sum) >= std::abs(val)) {
            c += (sum - t) + val;
        } else {
            c += (val - t) + sum;
        }
    }
    sum = t;
}

}  // namespace

// Neumaier compensated summation (improved Kahan-Babuska).
double fp64_neumaier_sum(const double* x, int64_t n) {
    double sum = 0.0;
    double c = 0.0;
    int64_t i = 0;
#if FP64_HAS_AVX2_FMA
    if (n >= 4) {
        __m256d vsum = _mm256_setzero_pd();
        __m256d vc = _mm256_setzero_pd();
        const __m256d vsign = _mm256_set1_pd(-0.0);
        const __m256d vinf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
        for (; i + 4 <= n; i += 4) {
            __m256d val = _mm256_loadu_pd(x + i);
            __m256d t = _mm256_add_pd(vsum, val);
            __m256d abs_sum = _mm256_andnot_pd(vsign, vsum);
            __m256d abs_val = _mm256_andnot_pd(vsign, val);
            __m256d abs_t = _mm256_andnot_pd(vsign, t);
            __m256d ge = _mm256_cmp_pd(abs_sum, abs_val, _CMP_GE_OQ);
            __m256d fin = _mm256_cmp_pd(abs_t, vinf, _CMP_LT_OQ);
            __m256d hi = _mm256_blendv_pd(val, vsum, ge);
            __m256d lo = _mm256_blendv_pd(vsum, val, ge);
            __m256d delta = _mm256_and_pd(_mm256_add_pd(_mm256_sub_pd(hi, t), lo), fin);
            vc = _mm256_add_pd(vc, delta);
            vsum = t;
        }
        alignas(32) double s_lanes[4];
        alignas(32) double c_lanes[4];
        _mm256_store_pd(s_lanes, vsum);
        _mm256_store_pd(c_lanes, vc);
        for (int lane = 0; lane < 4; ++lane) {
            neumaier_step(s_lanes[lane], sum, c);
        }
        for (int lane = 0; lane < 4; ++lane) {
            neumaier_step(c_lanes[lane], sum, c);
        }
    }
#elif FP64_HAS_NEON
    if (n >= 2) {
        float64x2_t vsum = vdupq_n_f64(0.0);
        float64x2_t vc = vdupq_n_f64(0.0);
        const float64x2_t vinf = vdupq_n_f64(std::numeric_limits<double>::infinity());
        for (; i + 2 <= n; i += 2) {
            float64x2_t val = vld1q_f64(x + i);
            float64x2_t t = vaddq_f64(vsum, val);
            uint64x2_t ge = vcgeq_f64(vabsq_f64(vsum), vabsq_f64(val));
            uint64x2_t fin = vcltq_f64(vabsq_f64(t), vinf);
            float64x2_t hi = vbslq_f64(ge, vsum, val);
            float64x2_t lo = vbslq_f64(ge, val, vsum);
            float64x2_t delta = vaddq_f64(vsubq_f64(hi, t), lo);
            delta = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(delta), fin));
            vc = vaddq_f64(vc, delta);
            vsum = t;
        }
        double s_lanes[2];
        double c_lanes[2];
        vst1q_f64(s_lanes, vsum);
        vst1q_f64(c_lanes, vc);
        for (int lane = 0; lane < 2; ++lane) {
            neumaier_step(s_lanes[lane], sum, c);
        }
        for (int lane = 0; lane < 2; ++lane) {
            neumaier_step(c_lanes[lane], sum, c);
        }
    }
#endif
    for (; i < n; ++i) {
        neumaier_step(x[i], sum, c);
    }
    return sum + c;
}

// Row-wise Neumaier compensated summation for [rows, cols] row-major matrices.
void fp64_neumaier_sum_rows(int64_t rows, int64_t cols, const double* x, double* out) {
    if (rows <= 0) {
        return;
    }
    if (cols <= 0) {
        std::memset(out, 0, static_cast<size_t>(rows) * sizeof(double));
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<double>(rows) * static_cast<double>(cols) >= 16384.0)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        out[r] = fp64_neumaier_sum(x + r * cols, cols);
    }
}

// Ogita-Rump-Oishi Dot2.
double fp64_dot_compensated(const double* a, const double* b, int64_t n) {
    double sum = 0.0;
    double err = 0.0;
    int64_t i = 0;
#if FP64_HAS_AVX2_FMA
    if (n >= 4) {
        __m256d vsum = _mm256_setzero_pd();
        __m256d verr = _mm256_setzero_pd();
        const __m256d vsign = _mm256_set1_pd(-0.0);
        const __m256d vinf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
        for (; i + 4 <= n; i += 4) {
            __m256d va = _mm256_loadu_pd(a + i);
            __m256d vb = _mm256_loadu_pd(b + i);
            __m256d p = _mm256_mul_pd(va, vb);
            __m256d pi = _mm256_fmsub_pd(va, vb, p);
            __m256d t = _mm256_add_pd(vsum, p);
            __m256d abs_sum = _mm256_andnot_pd(vsign, vsum);
            __m256d abs_p = _mm256_andnot_pd(vsign, p);
            __m256d abs_t = _mm256_andnot_pd(vsign, t);
            __m256d ge = _mm256_cmp_pd(abs_sum, abs_p, _CMP_GE_OQ);
            __m256d fin = _mm256_cmp_pd(abs_t, vinf, _CMP_LT_OQ);
            __m256d hi = _mm256_blendv_pd(p, vsum, ge);
            __m256d lo = _mm256_blendv_pd(vsum, p, ge);
            __m256d s_err = _mm256_add_pd(_mm256_sub_pd(hi, t), lo);
            __m256d delta = _mm256_and_pd(_mm256_add_pd(pi, s_err), fin);
            verr = _mm256_add_pd(verr, delta);
            vsum = t;
        }
        alignas(32) double s_lanes[4];
        alignas(32) double e_lanes[4];
        _mm256_store_pd(s_lanes, vsum);
        _mm256_store_pd(e_lanes, verr);
        for (int lane = 0; lane < 4; ++lane) {
            neumaier_step(s_lanes[lane], sum, err);
        }
        for (int lane = 0; lane < 4; ++lane) {
            neumaier_step(e_lanes[lane], sum, err);
        }
    }
#elif FP64_HAS_NEON
    if (n >= 2) {
        float64x2_t vsum = vdupq_n_f64(0.0);
        float64x2_t verr = vdupq_n_f64(0.0);
        const float64x2_t vinf = vdupq_n_f64(std::numeric_limits<double>::infinity());
        for (; i + 2 <= n; i += 2) {
            float64x2_t va = vld1q_f64(a + i);
            float64x2_t vb = vld1q_f64(b + i);
            float64x2_t p = vmulq_f64(va, vb);
            // vfmaq_f64(-p, va, vb) = va * vb - p (exact TwoProd error term)
            float64x2_t pi = vfmaq_f64(vnegq_f64(p), va, vb);
            float64x2_t t = vaddq_f64(vsum, p);
            uint64x2_t ge = vcgeq_f64(vabsq_f64(vsum), vabsq_f64(p));
            uint64x2_t fin = vcltq_f64(vabsq_f64(t), vinf);
            float64x2_t hi = vbslq_f64(ge, vsum, p);
            float64x2_t lo = vbslq_f64(ge, p, vsum);
            float64x2_t s_err = vaddq_f64(vsubq_f64(hi, t), lo);
            float64x2_t delta = vaddq_f64(pi, s_err);
            delta = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(delta), fin));
            verr = vaddq_f64(verr, delta);
            vsum = t;
        }
        double s_lanes[2];
        double e_lanes[2];
        vst1q_f64(s_lanes, vsum);
        vst1q_f64(e_lanes, verr);
        for (int lane = 0; lane < 2; ++lane) {
            neumaier_step(s_lanes[lane], sum, err);
        }
        for (int lane = 0; lane < 2; ++lane) {
            neumaier_step(e_lanes[lane], sum, err);
        }
    }
#endif
    for (; i < n; ++i) {
        double p = a[i] * b[i];
        double pi = std::fma(a[i], b[i], -p);
        double t = sum + p;
        // Skip error updates once t becomes non-finite to preserve +/-inf instead of NaN.
        if (std::isfinite(t)) {
            double s_err;
            if (std::abs(sum) >= std::abs(p)) {
                s_err = (sum - t) + p;
            } else {
                s_err = (p - t) + sum;
            }
            err += pi + s_err;
        }
        sum = t;
    }
    return sum + err;
}

// Row-major GEMM: C[M, N] = (accumulate ? C : 0) + A[M, K] * B[K, N]
void fp64_gemm(
    int64_t M,
    int64_t N,
    int64_t K,
    const double* A,
    const double* B,
    double* C,
    int accumulate
) {
    if (M <= 0 || N <= 0 || K <= 0) {
        if (!accumulate && M > 0 && N > 0) {
            std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double));
        }
        return;
    }
#if FP64_HAS_ACCELERATE
    if (M <= INT_MAX && N <= INT_MAX && K <= INT_MAX) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0, A, static_cast<int>(K), B, static_cast<int>(N),
                    accumulate ? 1.0 : 0.0, C, static_cast<int>(N));
        return;
    }
#endif
    // cblas_dgemm with beta=0.0 overwrites C without reading it, so only
    // non-Accelerate paths (or INT_MAX overflow fallback) need upfront zero fill.
    if (!accumulate) {
        std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double));
    }

#if FP64_HAS_AVX2_FMA
    constexpr int64_t MC = 64;
    constexpr int64_t NC = 64;
    constexpr int64_t KC = 128;
    // Shrink tile step along the large axis when the opposite axis is small so OpenMP gets more tiles.
    const int64_t mc_step = (N <= 16 && M > 16) ? 16 : MC;
    const int64_t nc_step = (M <= 16 && N > 16) ? 16 : NC;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t ic = 0; ic < M; ic += mc_step) {
        for (int64_t jc = 0; jc < N; jc += nc_step) {
            int64_t m_end = std::min(ic + mc_step, M);
            int64_t n_end = std::min(jc + nc_step, N);
            for (int64_t kc = 0; kc < K; kc += KC) {
                int64_t k_end = std::min(kc + KC, K);

                int64_t i = ic;
                for (; i + 4 <= m_end; i += 4) {
                    const double* a0 = A + (i + 0) * K;
                    const double* a1 = A + (i + 1) * K;
                    const double* a2 = A + (i + 2) * K;
                    const double* a3 = A + (i + 3) * K;
                    double* c0 = C + (i + 0) * N;
                    double* c1 = C + (i + 1) * N;
                    double* c2 = C + (i + 2) * N;
                    double* c3 = C + (i + 3) * N;

                    int64_t j = jc;
                    for (; j + 4 <= n_end; j += 4) {
                        __m256d v0 = _mm256_loadu_pd(c0 + j);
                        __m256d v1 = _mm256_loadu_pd(c1 + j);
                        __m256d v2 = _mm256_loadu_pd(c2 + j);
                        __m256d v3 = _mm256_loadu_pd(c3 + j);

                        for (int64_t k = kc; k < k_end; ++k) {
                            __m256d vb = _mm256_loadu_pd(B + k * N + j);
                            v0 = _mm256_fmadd_pd(_mm256_broadcast_sd(a0 + k), vb, v0);
                            v1 = _mm256_fmadd_pd(_mm256_broadcast_sd(a1 + k), vb, v1);
                            v2 = _mm256_fmadd_pd(_mm256_broadcast_sd(a2 + k), vb, v2);
                            v3 = _mm256_fmadd_pd(_mm256_broadcast_sd(a3 + k), vb, v3);
                        }

                        _mm256_storeu_pd(c0 + j, v0);
                        _mm256_storeu_pd(c1 + j, v1);
                        _mm256_storeu_pd(c2 + j, v2);
                        _mm256_storeu_pd(c3 + j, v3);
                    }
                    for (; j < n_end; ++j) {
                        double s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                        for (int64_t k = kc; k < k_end; ++k) {
                            double b_kj = B[k * N + j];
                            s0 = std::fma(a0[k], b_kj, s0);
                            s1 = std::fma(a1[k], b_kj, s1);
                            s2 = std::fma(a2[k], b_kj, s2);
                            s3 = std::fma(a3[k], b_kj, s3);
                        }
                        c0[j] = s0;
                        c1[j] = s1;
                        c2[j] = s2;
                        c3[j] = s3;
                    }
                }
                for (; i < m_end; ++i) {
                    const double* ai = A + i * K;
                    double* ci = C + i * N;
                    int64_t j = jc;
                    for (; j + 4 <= n_end; j += 4) {
                        __m256d vc = _mm256_loadu_pd(ci + j);
                        for (int64_t k = kc; k < k_end; ++k) {
                            __m256d vb = _mm256_loadu_pd(B + k * N + j);
                            vc = _mm256_fmadd_pd(_mm256_broadcast_sd(ai + k), vb, vc);
                        }
                        _mm256_storeu_pd(ci + j, vc);
                    }
                    for (; j < n_end; ++j) {
                        double s = ci[j];
                        for (int64_t k = kc; k < k_end; ++k) {
                            s = std::fma(ai[k], B[k * N + j], s);
                        }
                        ci[j] = s;
                    }
                }
            }
        }
    }
#elif FP64_HAS_NEON
    // Cache-blocked NEON FMA 4x4 microkernel for non-Apple aarch64 targets.
    constexpr int64_t MC = 64;
    constexpr int64_t NC = 64;
    constexpr int64_t KC = 128;
    const int64_t mc_step = (N <= 16 && M > 16) ? 16 : MC;
    const int64_t nc_step = (M <= 16 && N > 16) ? 16 : NC;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t ic = 0; ic < M; ic += mc_step) {
        for (int64_t jc = 0; jc < N; jc += nc_step) {
            int64_t m_end = std::min(ic + mc_step, M);
            int64_t n_end = std::min(jc + nc_step, N);
            for (int64_t kc = 0; kc < K; kc += KC) {
                int64_t k_end = std::min(kc + KC, K);

                int64_t i = ic;
                for (; i + 4 <= m_end; i += 4) {
                    const double* a0 = A + (i + 0) * K;
                    const double* a1 = A + (i + 1) * K;
                    const double* a2 = A + (i + 2) * K;
                    const double* a3 = A + (i + 3) * K;
                    double* c0 = C + (i + 0) * N;
                    double* c1 = C + (i + 1) * N;
                    double* c2 = C + (i + 2) * N;
                    double* c3 = C + (i + 3) * N;

                    int64_t j = jc;
                    for (; j + 4 <= n_end; j += 4) {
                        float64x2_t v00 = vld1q_f64(c0 + j);
                        float64x2_t v01 = vld1q_f64(c0 + j + 2);
                        float64x2_t v10 = vld1q_f64(c1 + j);
                        float64x2_t v11 = vld1q_f64(c1 + j + 2);
                        float64x2_t v20 = vld1q_f64(c2 + j);
                        float64x2_t v21 = vld1q_f64(c2 + j + 2);
                        float64x2_t v30 = vld1q_f64(c3 + j);
                        float64x2_t v31 = vld1q_f64(c3 + j + 2);

                        for (int64_t k = kc; k < k_end; ++k) {
                            float64x2_t vb0 = vld1q_f64(B + k * N + j);
                            float64x2_t vb1 = vld1q_f64(B + k * N + j + 2);
                            float64x2_t va0 = vdupq_n_f64(a0[k]);
                            float64x2_t va1 = vdupq_n_f64(a1[k]);
                            float64x2_t va2 = vdupq_n_f64(a2[k]);
                            float64x2_t va3 = vdupq_n_f64(a3[k]);
                            v00 = vfmaq_f64(v00, va0, vb0);
                            v01 = vfmaq_f64(v01, va0, vb1);
                            v10 = vfmaq_f64(v10, va1, vb0);
                            v11 = vfmaq_f64(v11, va1, vb1);
                            v20 = vfmaq_f64(v20, va2, vb0);
                            v21 = vfmaq_f64(v21, va2, vb1);
                            v30 = vfmaq_f64(v30, va3, vb0);
                            v31 = vfmaq_f64(v31, va3, vb1);
                        }

                        vst1q_f64(c0 + j, v00);
                        vst1q_f64(c0 + j + 2, v01);
                        vst1q_f64(c1 + j, v10);
                        vst1q_f64(c1 + j + 2, v11);
                        vst1q_f64(c2 + j, v20);
                        vst1q_f64(c2 + j + 2, v21);
                        vst1q_f64(c3 + j, v30);
                        vst1q_f64(c3 + j + 2, v31);
                    }
                    for (; j + 2 <= n_end; j += 2) {
                        float64x2_t v0 = vld1q_f64(c0 + j);
                        float64x2_t v1 = vld1q_f64(c1 + j);
                        float64x2_t v2 = vld1q_f64(c2 + j);
                        float64x2_t v3 = vld1q_f64(c3 + j);
                        for (int64_t k = kc; k < k_end; ++k) {
                            float64x2_t vb = vld1q_f64(B + k * N + j);
                            v0 = vfmaq_f64(v0, vdupq_n_f64(a0[k]), vb);
                            v1 = vfmaq_f64(v1, vdupq_n_f64(a1[k]), vb);
                            v2 = vfmaq_f64(v2, vdupq_n_f64(a2[k]), vb);
                            v3 = vfmaq_f64(v3, vdupq_n_f64(a3[k]), vb);
                        }
                        vst1q_f64(c0 + j, v0);
                        vst1q_f64(c1 + j, v1);
                        vst1q_f64(c2 + j, v2);
                        vst1q_f64(c3 + j, v3);
                    }
                    for (; j < n_end; ++j) {
                        double s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                        for (int64_t k = kc; k < k_end; ++k) {
                            double b_kj = B[k * N + j];
                            s0 = std::fma(a0[k], b_kj, s0);
                            s1 = std::fma(a1[k], b_kj, s1);
                            s2 = std::fma(a2[k], b_kj, s2);
                            s3 = std::fma(a3[k], b_kj, s3);
                        }
                        c0[j] = s0;
                        c1[j] = s1;
                        c2[j] = s2;
                        c3[j] = s3;
                    }
                }
                for (; i < m_end; ++i) {
                    const double* ai = A + i * K;
                    double* ci = C + i * N;
                    int64_t j = jc;
                    for (; j + 2 <= n_end; j += 2) {
                        float64x2_t vc = vld1q_f64(ci + j);
                        for (int64_t k = kc; k < k_end; ++k) {
                            float64x2_t vb = vld1q_f64(B + k * N + j);
                            vc = vfmaq_f64(vc, vdupq_n_f64(ai[k]), vb);
                        }
                        vst1q_f64(ci + j, vc);
                    }
                    for (; j < n_end; ++j) {
                        double s = ci[j];
                        for (int64_t k = kc; k < k_end; ++k) {
                            s = std::fma(ai[k], B[k * N + j], s);
                        }
                        ci[j] = s;
                    }
                }
            }
        }
    }
#else
    // Scalar fallback
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            const double* ai = A + i * K;
            double* ci = C + i * N;
            double s = ci[j];
            for (int64_t k = 0; k < K; ++k) {
                s = std::fma(ai[k], B[k * N + j], s);
            }
            ci[j] = s;
        }
    }
#endif
}

// Row-major GEMM with transposed B: C[M, N] = (accumulate ? C : 0) + A[M, K] * B[N, K]^T
void fp64_gemm_nt(
    int64_t M,
    int64_t N,
    int64_t K,
    const double* A,
    const double* B,
    double* C,
    int accumulate
) {
    if (M <= 0 || N <= 0 || K <= 0) {
        if (!accumulate && M > 0 && N > 0) {
            std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double));
        }
        return;
    }
#if FP64_HAS_ACCELERATE
    if (M <= INT_MAX && N <= INT_MAX && K <= INT_MAX) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0, A, static_cast<int>(K), B, static_cast<int>(K),
                    accumulate ? 1.0 : 0.0, C, static_cast<int>(N));
        return;
    }
#endif
    // cblas_dgemm with beta=0.0 overwrites C without reading it, so only
    // non-Accelerate paths (or INT_MAX overflow fallback) need upfront zero fill.
    if (!accumulate) {
        std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double));
    }

#if FP64_HAS_AVX2_FMA
    auto hsum256 = [](__m256d v) -> double {
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        lo = _mm_add_pd(lo, hi);
        __m128d swapped = _mm_unpackhi_pd(lo, lo);
        return _mm_cvtsd_f64(_mm_add_sd(lo, swapped));
    };

    // Dedicated M == 1 1x4 GEMV fast path for single-token decode:
    // share each A[k:k+4] vector load across 4 rows of B instead of re-reading A N times.
    if (M == 1) {
        const double* a0 = A;
        const int64_t n4 = (N / 4) * 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
        for (int64_t j = 0; j < n4; j += 4) {
            const double* b0 = B + (j + 0) * K;
            const double* b1 = B + (j + 1) * K;
            const double* b2 = B + (j + 2) * K;
            const double* b3 = B + (j + 3) * K;
            __m256d v0 = _mm256_setzero_pd();
            __m256d v1 = _mm256_setzero_pd();
            __m256d v2 = _mm256_setzero_pd();
            __m256d v3 = _mm256_setzero_pd();
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) {
                __m256d va = _mm256_loadu_pd(a0 + k);
                v0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b0 + k), v0);
                v1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b1 + k), v1);
                v2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b2 + k), v2);
                v3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b3 + k), v3);
            }
            double s0 = hsum256(v0);
            double s1 = hsum256(v1);
            double s2 = hsum256(v2);
            double s3 = hsum256(v3);
            for (; k < K; ++k) {
                double av = a0[k];
                s0 = std::fma(av, b0[k], s0);
                s1 = std::fma(av, b1[k], s1);
                s2 = std::fma(av, b2[k], s2);
                s3 = std::fma(av, b3[k], s3);
            }
            C[j + 0] += s0;
            C[j + 1] += s1;
            C[j + 2] += s2;
            C[j + 3] += s3;
        }
        for (int64_t j = n4; j < N; ++j) {
            const double* bj = B + j * K;
            __m256d vsum = _mm256_setzero_pd();
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) {
                vsum = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + k), _mm256_loadu_pd(bj + k), vsum);
            }
            double acc = hsum256(vsum);
            for (; k < K; ++k) {
                acc = std::fma(a0[k], bj[k], acc);
            }
            C[j] += acc;
        }
        return;
    }

    // Parallelize across (jc, ic) output tiles while looping kc inside so each C tile is race-free
    // and both small-M (decode) and small-N (router/attention) shapes utilize multiple threads.
    constexpr int64_t MC = 64;
    constexpr int64_t NC = 64;
    constexpr int64_t KC = 128;
    const int64_t mc_step = (N <= 16 && M > 16) ? 16 : MC;
    const int64_t nc_step = (M <= 16 && N > 16) ? 16 : NC;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t jc = 0; jc < N; jc += nc_step) {
        for (int64_t ic = 0; ic < M; ic += mc_step) {
            int64_t n_end = std::min(jc + nc_step, N);
            int64_t m_end = std::min(ic + mc_step, M);
            for (int64_t kc = 0; kc < K; kc += KC) {
                int64_t k_end = std::min(kc + KC, K);

                int64_t i = ic;
                for (; i + 2 <= m_end; i += 2) {
                    const double* a0 = A + (i + 0) * K;
                    const double* a1 = A + (i + 1) * K;
                    double* c0 = C + (i + 0) * N;
                    double* c1 = C + (i + 1) * N;

                    int64_t j = jc;
                    for (; j + 2 <= n_end; j += 2) {
                        const double* b0 = B + (j + 0) * K;
                        const double* b1 = B + (j + 1) * K;
                        __m256d v00 = _mm256_setzero_pd();
                        __m256d v01 = _mm256_setzero_pd();
                        __m256d v10 = _mm256_setzero_pd();
                        __m256d v11 = _mm256_setzero_pd();
                        int64_t k = kc;
                        for (; k + 4 <= k_end; k += 4) {
                            __m256d va0 = _mm256_loadu_pd(a0 + k);
                            __m256d va1 = _mm256_loadu_pd(a1 + k);
                            __m256d vb0 = _mm256_loadu_pd(b0 + k);
                            __m256d vb1 = _mm256_loadu_pd(b1 + k);
                            v00 = _mm256_fmadd_pd(va0, vb0, v00);
                            v01 = _mm256_fmadd_pd(va0, vb1, v01);
                            v10 = _mm256_fmadd_pd(va1, vb0, v10);
                            v11 = _mm256_fmadd_pd(va1, vb1, v11);
                        }
                        double s00 = hsum256(v00);
                        double s01 = hsum256(v01);
                        double s10 = hsum256(v10);
                        double s11 = hsum256(v11);
                        for (; k < k_end; ++k) {
                            double av0 = a0[k], av1 = a1[k];
                            double bv0 = b0[k], bv1 = b1[k];
                            s00 = std::fma(av0, bv0, s00);
                            s01 = std::fma(av0, bv1, s01);
                            s10 = std::fma(av1, bv0, s10);
                            s11 = std::fma(av1, bv1, s11);
                        }
                        c0[j + 0] += s00;
                        c0[j + 1] += s01;
                        c1[j + 0] += s10;
                        c1[j + 1] += s11;
                    }
                    for (; j < n_end; ++j) {
                        const double* bj = B + j * K;
                        __m256d v0 = _mm256_setzero_pd();
                        __m256d v1 = _mm256_setzero_pd();
                        int64_t k = kc;
                        for (; k + 4 <= k_end; k += 4) {
                            __m256d vb = _mm256_loadu_pd(bj + k);
                            v0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + k), vb, v0);
                            v1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + k), vb, v1);
                        }
                        double s0 = hsum256(v0);
                        double s1 = hsum256(v1);
                        for (; k < k_end; ++k) {
                            double bv = bj[k];
                            s0 = std::fma(a0[k], bv, s0);
                            s1 = std::fma(a1[k], bv, s1);
                        }
                        c0[j] += s0;
                        c1[j] += s1;
                    }
                }
                for (; i < m_end; ++i) {
                    const double* ai = A + i * K;
                    double* ci = C + i * N;
                    for (int64_t j = jc; j < n_end; ++j) {
                        const double* bj = B + j * K;
                        __m256d vsum0 = _mm256_setzero_pd();
                        __m256d vsum1 = _mm256_setzero_pd();
                        int64_t k = kc;
                        for (; k + 8 <= k_end; k += 8) {
                            __m256d va0 = _mm256_loadu_pd(ai + k);
                            __m256d vb0 = _mm256_loadu_pd(bj + k);
                            __m256d va1 = _mm256_loadu_pd(ai + k + 4);
                            __m256d vb1 = _mm256_loadu_pd(bj + k + 4);
                            vsum0 = _mm256_fmadd_pd(va0, vb0, vsum0);
                            vsum1 = _mm256_fmadd_pd(va1, vb1, vsum1);
                        }
                        vsum0 = _mm256_add_pd(vsum0, vsum1);
                        for (; k + 4 <= k_end; k += 4) {
                            __m256d va = _mm256_loadu_pd(ai + k);
                            __m256d vb = _mm256_loadu_pd(bj + k);
                            vsum0 = _mm256_fmadd_pd(va, vb, vsum0);
                        }
                        double acc = hsum256(vsum0);
                        for (; k < k_end; ++k) {
                            acc = std::fma(ai[k], bj[k], acc);
                        }
                        ci[j] += acc;
                    }
                }
            }
        }
    }
#elif FP64_HAS_NEON
    // Dedicated M == 1 1x4 GEMV fast path for single-token decode.
    if (M == 1) {
        const double* a0 = A;
        const int64_t n4 = (N / 4) * 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
        for (int64_t j = 0; j < n4; j += 4) {
            const double* b0 = B + (j + 0) * K;
            const double* b1 = B + (j + 1) * K;
            const double* b2 = B + (j + 2) * K;
            const double* b3 = B + (j + 3) * K;
            float64x2_t v0 = vdupq_n_f64(0.0);
            float64x2_t v1 = vdupq_n_f64(0.0);
            float64x2_t v2 = vdupq_n_f64(0.0);
            float64x2_t v3 = vdupq_n_f64(0.0);
            int64_t k = 0;
            for (; k + 2 <= K; k += 2) {
                float64x2_t va = vld1q_f64(a0 + k);
                v0 = vfmaq_f64(v0, va, vld1q_f64(b0 + k));
                v1 = vfmaq_f64(v1, va, vld1q_f64(b1 + k));
                v2 = vfmaq_f64(v2, va, vld1q_f64(b2 + k));
                v3 = vfmaq_f64(v3, va, vld1q_f64(b3 + k));
            }
            double s0 = vaddvq_f64(v0);
            double s1 = vaddvq_f64(v1);
            double s2 = vaddvq_f64(v2);
            double s3 = vaddvq_f64(v3);
            for (; k < K; ++k) {
                double av = a0[k];
                s0 = std::fma(av, b0[k], s0);
                s1 = std::fma(av, b1[k], s1);
                s2 = std::fma(av, b2[k], s2);
                s3 = std::fma(av, b3[k], s3);
            }
            C[j + 0] += s0;
            C[j + 1] += s1;
            C[j + 2] += s2;
            C[j + 3] += s3;
        }
        for (int64_t j = n4; j < N; ++j) {
            const double* bj = B + j * K;
            float64x2_t vsum = vdupq_n_f64(0.0);
            int64_t k = 0;
            for (; k + 2 <= K; k += 2) {
                vsum = vfmaq_f64(vsum, vld1q_f64(a0 + k), vld1q_f64(bj + k));
            }
            double acc = vaddvq_f64(vsum);
            for (; k < K; ++k) {
                acc = std::fma(a0[k], bj[k], acc);
            }
            C[j] += acc;
        }
        return;
    }

    constexpr int64_t MC = 64;
    constexpr int64_t NC = 64;
    constexpr int64_t KC = 128;
    const int64_t mc_step = (N <= 16 && M > 16) ? 16 : MC;
    const int64_t nc_step = (M <= 16 && N > 16) ? 16 : NC;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t jc = 0; jc < N; jc += nc_step) {
        for (int64_t ic = 0; ic < M; ic += mc_step) {
            int64_t n_end = std::min(jc + nc_step, N);
            int64_t m_end = std::min(ic + mc_step, M);
            for (int64_t kc = 0; kc < K; kc += KC) {
                int64_t k_end = std::min(kc + KC, K);

                int64_t i = ic;
                for (; i + 2 <= m_end; i += 2) {
                    const double* a0 = A + (i + 0) * K;
                    const double* a1 = A + (i + 1) * K;
                    double* c0 = C + (i + 0) * N;
                    double* c1 = C + (i + 1) * N;

                    int64_t j = jc;
                    for (; j + 2 <= n_end; j += 2) {
                        const double* b0 = B + (j + 0) * K;
                        const double* b1 = B + (j + 1) * K;
                        float64x2_t v00 = vdupq_n_f64(0.0);
                        float64x2_t v01 = vdupq_n_f64(0.0);
                        float64x2_t v10 = vdupq_n_f64(0.0);
                        float64x2_t v11 = vdupq_n_f64(0.0);
                        int64_t k = kc;
                        for (; k + 2 <= k_end; k += 2) {
                            float64x2_t va0 = vld1q_f64(a0 + k);
                            float64x2_t va1 = vld1q_f64(a1 + k);
                            float64x2_t vb0 = vld1q_f64(b0 + k);
                            float64x2_t vb1 = vld1q_f64(b1 + k);
                            v00 = vfmaq_f64(v00, va0, vb0);
                            v01 = vfmaq_f64(v01, va0, vb1);
                            v10 = vfmaq_f64(v10, va1, vb0);
                            v11 = vfmaq_f64(v11, va1, vb1);
                        }
                        double s00 = vaddvq_f64(v00);
                        double s01 = vaddvq_f64(v01);
                        double s10 = vaddvq_f64(v10);
                        double s11 = vaddvq_f64(v11);
                        for (; k < k_end; ++k) {
                            double av0 = a0[k], av1 = a1[k];
                            double bv0 = b0[k], bv1 = b1[k];
                            s00 = std::fma(av0, bv0, s00);
                            s01 = std::fma(av0, bv1, s01);
                            s10 = std::fma(av1, bv0, s10);
                            s11 = std::fma(av1, bv1, s11);
                        }
                        c0[j + 0] += s00;
                        c0[j + 1] += s01;
                        c1[j + 0] += s10;
                        c1[j + 1] += s11;
                    }
                    for (; j < n_end; ++j) {
                        const double* bj = B + j * K;
                        float64x2_t v0 = vdupq_n_f64(0.0);
                        float64x2_t v1 = vdupq_n_f64(0.0);
                        int64_t k = kc;
                        for (; k + 2 <= k_end; k += 2) {
                            float64x2_t vb = vld1q_f64(bj + k);
                            v0 = vfmaq_f64(v0, vld1q_f64(a0 + k), vb);
                            v1 = vfmaq_f64(v1, vld1q_f64(a1 + k), vb);
                        }
                        double s0 = vaddvq_f64(v0);
                        double s1 = vaddvq_f64(v1);
                        for (; k < k_end; ++k) {
                            double bv = bj[k];
                            s0 = std::fma(a0[k], bv, s0);
                            s1 = std::fma(a1[k], bv, s1);
                        }
                        c0[j] += s0;
                        c1[j] += s1;
                    }
                }
                for (; i < m_end; ++i) {
                    const double* ai = A + i * K;
                    double* ci = C + i * N;
                    for (int64_t j = jc; j < n_end; ++j) {
                        const double* bj = B + j * K;
                        float64x2_t vsum = vdupq_n_f64(0.0);
                        int64_t k = kc;
                        for (; k + 2 <= k_end; k += 2) {
                            float64x2_t va = vld1q_f64(ai + k);
                            float64x2_t vb = vld1q_f64(bj + k);
                            vsum = vfmaq_f64(vsum, va, vb);
                        }
                        double acc = vaddvq_f64(vsum);
                        for (; k < k_end; ++k) {
                            acc = std::fma(ai[k], bj[k], acc);
                        }
                        ci[j] += acc;
                    }
                }
            }
        }
    }
#else
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            const double* ai = A + i * K;
            double* ci = C + i * N;
            const double* bj = B + j * K;
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc = std::fma(ai[k], bj[k], acc);
            }
            ci[j] += acc;
        }
    }
#endif
}

// Transpose-aware row-major GEMM: C[M, N] = (accumulate ? C : 0) + op(A) * op(B).
// When trans_a != 0, A is stored as [K, M] row-major (e.g. an F-contiguous [M, K] view).
// When trans_b != 0, B is stored as [N, K] row-major (or an F-contiguous [K, N] view).
void fp64_gemm_ex(
    int64_t M,
    int64_t N,
    int64_t K,
    const double* A,
    const double* B,
    double* C,
    int trans_a,
    int trans_b,
    int accumulate
) {
    if (M <= 0 || N <= 0 || K <= 0) {
        if (!accumulate && M > 0 && N > 0) {
            std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double));
        }
        return;
    }
#if FP64_HAS_ACCELERATE
    if (M <= INT_MAX && N <= INT_MAX && K <= INT_MAX) {
        CBLAS_TRANSPOSE ta = trans_a ? CblasTrans : CblasNoTrans;
        CBLAS_TRANSPOSE tb = trans_b ? CblasTrans : CblasNoTrans;
        int lda = static_cast<int>(trans_a ? M : K);
        int ldb = static_cast<int>(trans_b ? K : N);
        cblas_dgemm(CblasRowMajor, ta, tb,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0, A, lda, B, ldb,
                    accumulate ? 1.0 : 0.0, C, static_cast<int>(N));
        return;
    }
#endif
    if (!trans_a) {
        if (trans_b) {
            fp64_gemm_nt(M, N, K, A, B, C, accumulate);
        } else {
            fp64_gemm(M, N, K, A, B, C, accumulate);
        }
        return;
    }
    if (!accumulate) {
        std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double));
    }
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K) >= 32768.0)
#endif
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            double acc = 0.0;
            if (!trans_b) {
                for (int64_t k = 0; k < K; ++k) {
                    acc = std::fma(A[k * M + i], B[k * N + j], acc);
                }
            } else {
                const double* bj = B + j * K;
                for (int64_t k = 0; k < K; ++k) {
                    acc = std::fma(A[k * M + i], bj[k], acc);
                }
            }
            C[i * N + j] += acc;
        }
    }
}

// Compensated RMSNorm forward
void fp64_rmsnorm_forward(
    int64_t rows,
    int64_t dim,
    const double* x,
    const double* weight,
    double eps,
    double* out,
    double* inv_rms_out
) {
    if (rows <= 0 || dim <= 0) {
        if (rows > 0 && dim == 0 && inv_rms_out != nullptr) {
            std::memset(inv_rms_out, 0, static_cast<size_t>(rows) * sizeof(double));
        }
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows > 1 && static_cast<double>(rows) * static_cast<double>(dim) >= 16384.0)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * dim;
        double* orow = out + r * dim;

        double sq_sum = 0.0;
        double sq_c = 0.0;
        int64_t sc = 0;
#if FP64_HAS_AVX2_FMA
        if (dim >= 4) {
            __m256d vsum = _mm256_setzero_pd();
            __m256d vc = _mm256_setzero_pd();
            const __m256d vsign = _mm256_set1_pd(-0.0);
            const __m256d vinf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
            for (; sc + 4 <= dim; sc += 4) {
                __m256d vx = _mm256_loadu_pd(xr + sc);
                __m256d sq = _mm256_mul_pd(vx, vx);
                __m256d t = _mm256_add_pd(vsum, sq);
                __m256d abs_sum = _mm256_andnot_pd(vsign, vsum);
                __m256d abs_sq = _mm256_andnot_pd(vsign, sq);
                __m256d abs_t = _mm256_andnot_pd(vsign, t);
                __m256d ge = _mm256_cmp_pd(abs_sum, abs_sq, _CMP_GE_OQ);
                __m256d fin = _mm256_cmp_pd(abs_t, vinf, _CMP_LT_OQ);
                __m256d hi = _mm256_blendv_pd(sq, vsum, ge);
                __m256d lo = _mm256_blendv_pd(vsum, sq, ge);
                __m256d delta = _mm256_and_pd(_mm256_add_pd(_mm256_sub_pd(hi, t), lo), fin);
                vc = _mm256_add_pd(vc, delta);
                vsum = t;
            }
            alignas(32) double s_lanes[4];
            alignas(32) double c_lanes[4];
            _mm256_store_pd(s_lanes, vsum);
            _mm256_store_pd(c_lanes, vc);
            for (int lane = 0; lane < 4; ++lane) {
                neumaier_step(s_lanes[lane], sq_sum, sq_c);
            }
            for (int lane = 0; lane < 4; ++lane) {
                neumaier_step(c_lanes[lane], sq_sum, sq_c);
            }
        }
#elif FP64_HAS_NEON
        if (dim >= 2) {
            float64x2_t vsum = vdupq_n_f64(0.0);
            float64x2_t vc = vdupq_n_f64(0.0);
            const float64x2_t vinf = vdupq_n_f64(std::numeric_limits<double>::infinity());
            for (; sc + 2 <= dim; sc += 2) {
                float64x2_t vx = vld1q_f64(xr + sc);
                float64x2_t sq = vmulq_f64(vx, vx);
                float64x2_t t = vaddq_f64(vsum, sq);
                uint64x2_t ge = vcgeq_f64(vabsq_f64(vsum), vabsq_f64(sq));
                uint64x2_t fin = vcltq_f64(vabsq_f64(t), vinf);
                float64x2_t hi = vbslq_f64(ge, vsum, sq);
                float64x2_t lo = vbslq_f64(ge, sq, vsum);
                float64x2_t delta = vaddq_f64(vsubq_f64(hi, t), lo);
                delta = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(delta), fin));
                vc = vaddq_f64(vc, delta);
                vsum = t;
            }
            double s_lanes[2];
            double c_lanes[2];
            vst1q_f64(s_lanes, vsum);
            vst1q_f64(c_lanes, vc);
            for (int lane = 0; lane < 2; ++lane) {
                neumaier_step(s_lanes[lane], sq_sum, sq_c);
            }
            for (int lane = 0; lane < 2; ++lane) {
                neumaier_step(c_lanes[lane], sq_sum, sq_c);
            }
        }
#endif
        for (; sc < dim; ++sc) {
            double v = xr[sc];
            neumaier_step(v * v, sq_sum, sq_c);
        }
        double mean_sq = (sq_sum + sq_c) / static_cast<double>(dim);
        double inv_rms = 1.0 / std::sqrt(mean_sq + eps);
        if (inv_rms_out != nullptr) {
            inv_rms_out[r] = inv_rms;
        }

        int64_t c = 0;
#if FP64_HAS_AVX2_FMA
        __m256d vinv = _mm256_set1_pd(inv_rms);
        for (; c + 4 <= dim; c += 4) {
            __m256d vx = _mm256_loadu_pd(xr + c);
            __m256d vw = _mm256_loadu_pd(weight + c);
            __m256d vy = _mm256_mul_pd(_mm256_mul_pd(vx, vinv), vw);
            _mm256_storeu_pd(orow + c, vy);
        }
#elif FP64_HAS_NEON
        float64x2_t vinv = vdupq_n_f64(inv_rms);
        for (; c + 2 <= dim; c += 2) {
            float64x2_t vx = vld1q_f64(xr + c);
            float64x2_t vw = vld1q_f64(weight + c);
            float64x2_t vy = vmulq_f64(vmulq_f64(vx, vinv), vw);
            vst1q_f64(orow + c, vy);
        }
#endif
        for (; c < dim; ++c) {
            orow[c] = xr[c] * inv_rms * weight[c];
        }
    }
}

// Numerically exact FP64 softmax with Neumaier compensated denominator.
void fp64_softmax_forward(
    int64_t rows,
    int64_t cols,
    const double* x,
    double* out
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows > 1 && static_cast<double>(rows) * static_cast<double>(cols) >= 16384.0)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * cols;
        double* orow = out + r * cols;

        double max_val = -std::numeric_limits<double>::infinity();
        int64_t mc = 0;
#if FP64_HAS_AVX2_FMA
        __m256d vmax = _mm256_set1_pd(max_val);
        __m256d has_nan = _mm256_setzero_pd();
        for (; mc + 4 <= cols; mc += 4) {
            __m256d vx = _mm256_loadu_pd(xr + mc);
            has_nan = _mm256_or_pd(has_nan, _mm256_cmp_pd(vx, vx, _CMP_UNORD_Q));
            vmax = _mm256_max_pd(vmax, vx);
        }
        if (_mm256_movemask_pd(has_nan) != 0) {
            max_val = std::numeric_limits<double>::quiet_NaN();
        } else {
            alignas(32) double buf[4];
            _mm256_store_pd(buf, vmax);
            max_val = std::max(std::max(buf[0], buf[1]), std::max(buf[2], buf[3]));
        }
#elif FP64_HAS_NEON
        float64x2_t vmax = vdupq_n_f64(max_val);
        for (; mc + 2 <= cols; mc += 2) {
            float64x2_t vx = vld1q_f64(xr + mc);
            // ARM64 FMAX/vmaxq_f64 propagates NaN when either lane is NaN.
            vmax = vmaxq_f64(vmax, vx);
        }
        max_val = vmaxvq_f64(vmax);
#endif
        if (!std::isnan(max_val)) {
            for (; mc < cols; ++mc) {
                double v = xr[mc];
                if (std::isnan(v)) {
                    max_val = v;
                    break;
                }
                if (v > max_val) {
                    max_val = v;
                }
            }
        }

        // Compute exp(xr - max_val) and Neumaier-compensated denominator.
#if FP64_HAS_ACCELERATE
        for (int64_t c = 0; c < cols; ++c) {
            orow[c] = xr[c] - max_val;
        }
        // vvexp takes an int element count, so process in INT_MAX-bounded chunks.
        for (int64_t offset = 0; offset < cols; ) {
            int chunk = static_cast<int>(std::min<int64_t>(cols - offset, INT_MAX));
            vvexp(orow + offset, orow + offset, &chunk);
            offset += chunk;
        }
        double denom = fp64_neumaier_sum(orow, cols);
#else
        double sum = 0.0;
        double comp = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            double e = std::exp(xr[c] - max_val);
            orow[c] = e;
            double t = sum + e;
            if (std::isfinite(t)) {
                if (std::abs(sum) >= std::abs(e)) {
                    comp += (sum - t) + e;
                } else {
                    comp += (e - t) + sum;
                }
            }
            sum = t;
        }
        double denom = sum + comp;
#endif
        // Divide without clamping denom<=0 to 0 so NaN, +inf, and all -inf rows yield NaN like NumPy.
        double inv_denom = 1.0 / denom;

        int64_t c = 0;
#if FP64_HAS_AVX2_FMA
        __m256d vinv = _mm256_set1_pd(inv_denom);
        for (; c + 4 <= cols; c += 4) {
            __m256d ve = _mm256_loadu_pd(orow + c);
            _mm256_storeu_pd(orow + c, _mm256_mul_pd(ve, vinv));
        }
#elif FP64_HAS_NEON
        float64x2_t vinv = vdupq_n_f64(inv_denom);
        for (; c + 2 <= cols; c += 2) {
            float64x2_t ve = vld1q_f64(orow + c);
            vst1q_f64(orow + c, vmulq_f64(ve, vinv));
        }
#endif
        for (; c < cols; ++c) {
            orow[c] *= inv_denom;
        }
    }
}

// SwiGLU activation: out[i] = silu(gate[i]) * up[i]
void fp64_swiglu_forward(
    int64_t n,
    const double* gate,
    const double* up,
    double* out
) {
    auto sigmoid = [](double g) -> double {
        if (g >= 0.0) {
            return 1.0 / (1.0 + std::exp(-g));
        }
        double eg = std::exp(g);
        return eg / (1.0 + eg);
    };
    int64_t tail_start = 0;
#if FP64_HAS_AVX2_FMA
    const int64_t simd_end = (n / 4) * 4;
    const __m256d vneg_inf = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < simd_end; i += 4) {
        // Compute scalar exp in registers and pack directly via _mm256_set_pd
        // to avoid a 4-store -> 256-bit-load store-to-load forwarding stall.
        double s0 = sigmoid(gate[i + 0]);
        double s1 = sigmoid(gate[i + 1]);
        double s2 = sigmoid(gate[i + 2]);
        double s3 = sigmoid(gate[i + 3]);
        __m256d vsig = _mm256_set_pd(s3, s2, s1, s0);
        __m256d vg = _mm256_loadu_pd(gate + i);
        __m256d vu = _mm256_loadu_pd(up + i);
        __m256d vsilu = _mm256_mul_pd(vg, vsig);
        // Preserve silu(-inf) = 0.0 rather than (-inf) * 0.0 = NaN.
        __m256d is_ninf = _mm256_cmp_pd(vg, vneg_inf, _CMP_EQ_OQ);
        vsilu = _mm256_andnot_pd(is_ninf, vsilu);
        __m256d vo = _mm256_mul_pd(vsilu, vu);
        _mm256_storeu_pd(out + i, vo);
    }
    tail_start = simd_end;
#elif FP64_HAS_NEON
    const int64_t simd_end = (n / 2) * 2;
    const float64x2_t vneg_inf = vdupq_n_f64(-std::numeric_limits<double>::infinity());
    const float64x2_t vzero = vdupq_n_f64(0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < simd_end; i += 2) {
        double sig0 = sigmoid(gate[i]);
        double sig1 = sigmoid(gate[i + 1]);
        float64x2_t vsig = vdupq_n_f64(sig0);
        vsig = vsetq_lane_f64(sig1, vsig, 1);
        float64x2_t vg = vld1q_f64(gate + i);
        float64x2_t vu = vld1q_f64(up + i);
        float64x2_t vsilu = vmulq_f64(vg, vsig);
        // Preserve silu(-inf) = 0.0 rather than (-inf) * 0.0 = NaN.
        uint64x2_t is_ninf = vceqq_f64(vg, vneg_inf);
        vsilu = vbslq_f64(is_ninf, vzero, vsilu);
        float64x2_t vo = vmulq_f64(vsilu, vu);
        vst1q_f64(out + i, vo);
    }
    tail_start = simd_end;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tail_start == 0 && n >= 16384)
#endif
    for (int64_t i = tail_start; i < n; ++i) {
        double g = gate[i];
        double silu = (g == -std::numeric_limits<double>::infinity()) ? 0.0 : (g * sigmoid(g));
        out[i] = silu * up[i];
    }
}

// Half-split RoPE application with strided batch tables (cos_batch_stride=0 shares [T, half] across batch).
void fp64_rope_apply(
    int64_t batch,
    int64_t seq_len,
    int64_t n_heads,
    int64_t head_dim,
    int64_t cos_batch_stride,
    const double* x,
    const double* cos_tab,
    const double* sin_tab,
    double* out
) {
    if (batch <= 0 || seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        return;
    }
    int64_t half = head_dim / 2;
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) if (static_cast<double>(batch) * static_cast<double>(seq_len) * static_cast<double>(n_heads) * static_cast<double>(head_dim) >= 16384.0)
#endif
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t t = 0; t < seq_len; ++t) {
            for (int64_t h = 0; h < n_heads; ++h) {
                const double* c_row = cos_tab + b * cos_batch_stride + t * half;
                const double* s_row = sin_tab + b * cos_batch_stride + t * half;
                int64_t bs = b * seq_len + t;
                const double* xh = x + (bs * n_heads + h) * head_dim;
                double* oh = out + (bs * n_heads + h) * head_dim;
                int64_t d = 0;
#if FP64_HAS_AVX2_FMA
                for (; d + 4 <= half; d += 4) {
                    __m256d x0 = _mm256_loadu_pd(xh + d);
                    __m256d x1 = _mm256_loadu_pd(xh + half + d);
                    __m256d vc = _mm256_loadu_pd(c_row + d);
                    __m256d vs = _mm256_loadu_pd(s_row + d);
                    __m256d o0 = _mm256_fmsub_pd(x0, vc, _mm256_mul_pd(x1, vs));
                    __m256d o1 = _mm256_fmadd_pd(x0, vs, _mm256_mul_pd(x1, vc));
                    _mm256_storeu_pd(oh + d, o0);
                    _mm256_storeu_pd(oh + half + d, o1);
                }
#elif FP64_HAS_NEON
                for (; d + 2 <= half; d += 2) {
                    float64x2_t x0 = vld1q_f64(xh + d);
                    float64x2_t x1 = vld1q_f64(xh + half + d);
                    float64x2_t vc = vld1q_f64(c_row + d);
                    float64x2_t vs = vld1q_f64(s_row + d);
                    // vfmsq_f64(a, b, c) = a - b * c; vfmaq_f64(a, b, c) = a + b * c
                    float64x2_t o0 = vfmsq_f64(vmulq_f64(x0, vc), x1, vs);
                    float64x2_t o1 = vfmaq_f64(vmulq_f64(x1, vc), x0, vs);
                    vst1q_f64(oh + d, o0);
                    vst1q_f64(oh + half + d, o1);
                }
#endif
                for (; d < half; ++d) {
                    double x0 = xh[d];
                    double x1 = xh[half + d];
                    double c = c_row[d];
                    double s = s_row[d];
                    oh[d] = x0 * c - x1 * s;
                    oh[half + d] = x0 * s + x1 * c;
                }
            }
        }
    }
}

}  // extern "C"
