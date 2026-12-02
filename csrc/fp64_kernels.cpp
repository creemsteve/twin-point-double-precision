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

// Accelerate / cblas (macOS Apple Silicon)
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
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
    auto signed_nibble = [](uint8_t nibble) { return static_cast<int>(nibble ^ 8) - 8; };
    for (int64_t batch = 0; batch < batches; ++batch) {
        for (int64_t i = 0; i < m; ++i) {
            const uint8_t* a_row = a + (batch * m + i) * row_bytes;
            for (int64_t j = 0; j < n; ++j) {
                const uint8_t* b_row = b + (batch * n + j) * row_bytes;
                int32_t dot = 0;
                for (int64_t k = 0; k < row_bytes; ++k) {
                    dot += signed_nibble(a_row[k] >> 4) * signed_nibble(b_row[k] >> 4);
                    dot += signed_nibble(a_row[k] & 15) * signed_nibble(b_row[k] & 15);
                }
                out[(batch * m + i) * n + j] = dot;
            }
        }
    }
}

// Neumaier compensated summation (improved Kahan-Babuska).
double fp64_neumaier_sum(const double* x, int64_t n) {
    double sum = 0.0;
    double c = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double val = x[i];
        double t = sum + val;
        if (std::abs(sum) >= std::abs(val)) {
            c += (sum - t) + val;
        } else {
            c += (val - t) + sum;
        }
        sum = t;
    }
    return sum + c;
}

// Ogita-Rump-Oishi Dot2.
double fp64_dot_compensated(const double* a, const double* b, int64_t n) {
    double sum = 0.0;
    double err = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double p = a[i] * b[i];
        double pi = std::fma(a[i], b[i], -p);
        double t = sum + p;
        double s_err;
        if (std::abs(sum) >= std::abs(p)) {
            s_err = (sum - t) + p;
        } else {
            s_err = (p - t) + sum;
        }
        sum = t;
        err += pi + s_err;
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
            std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(double));
        }
        return;
    }
    if (!accumulate) {
        std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(double));
    }

#if FP64_HAS_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K,
                1.0, A, (int)K, B, (int)N,
                accumulate ? 1.0 : 0.0, C, (int)N);
#elif FP64_HAS_AVX2_FMA
    constexpr int64_t MC = 64;
    constexpr int64_t NC = 64;
    constexpr int64_t KC = 128;

    for (int64_t ic = 0; ic < M; ic += MC) {
        int64_t m_end = std::min(ic + MC, M);
        for (int64_t kc = 0; kc < K; kc += KC) {
            int64_t k_end = std::min(kc + KC, K);
            for (int64_t jc = 0; jc < N; jc += NC) {
                int64_t n_end = std::min(jc + NC, N);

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
#else
    // Scalar fallback
    for (int64_t i = 0; i < M; ++i) {
        const double* ai = A + i * K;
        double* ci = C + i * N;
        for (int64_t j = 0; j < N; ++j) {
            double s = accumulate ? ci[j] : 0.0;
            // if not accumulate, C already zeroed; but keep correctness
            if (!accumulate) s = 0.0;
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
            std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(double));
        }
        return;
    }
    if (!accumulate) {
        std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(double));
    }

#if FP64_HAS_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)M, (int)N, (int)K,
                1.0, A, (int)K, B, (int)K,
                accumulate ? 1.0 : 0.0, C, (int)N);
#elif FP64_HAS_AVX2_FMA
    for (int64_t i = 0; i < M; ++i) {
        const double* ai = A + i * K;
        double* ci = C + i * N;
        for (int64_t j = 0; j < N; ++j) {
            const double* bj = B + j * K;
            __m256d vsum0 = _mm256_setzero_pd();
            __m256d vsum1 = _mm256_setzero_pd();
            int64_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256d va0 = _mm256_loadu_pd(ai + k);
                __m256d vb0 = _mm256_loadu_pd(bj + k);
                __m256d va1 = _mm256_loadu_pd(ai + k + 4);
                __m256d vb1 = _mm256_loadu_pd(bj + k + 4);
                vsum0 = _mm256_fmadd_pd(va0, vb0, vsum0);
                vsum1 = _mm256_fmadd_pd(va1, vb1, vsum1);
            }
            vsum0 = _mm256_add_pd(vsum0, vsum1);
            for (; k + 4 <= K; k += 4) {
                __m256d va = _mm256_loadu_pd(ai + k);
                __m256d vb = _mm256_loadu_pd(bj + k);
                vsum0 = _mm256_fmadd_pd(va, vb, vsum0);
            }
            alignas(32) double tmp[4];
            _mm256_store_pd(tmp, vsum0);
            double acc = tmp[0] + tmp[1] + tmp[2] + tmp[3];
            for (; k < K; ++k) {
                acc = std::fma(ai[k], bj[k], acc);
            }
            ci[j] += acc;
        }
    }
#else
    // NEON path (if available) for dot accumulation
#if FP64_HAS_NEON
    for (int64_t i = 0; i < M; ++i) {
        const double* ai = A + i * K;
        double* ci = C + i * N;
        for (int64_t j = 0; j < N; ++j) {
            const double* bj = B + j * K;
            float64x2_t vsum = vdupq_n_f64(0.0);
            int64_t k = 0;
            for (; k + 2 <= K; k += 2) {
                float64x2_t va = vld1q_f64(ai + k);
                float64x2_t vb = vld1q_f64(bj + k);
                vsum = vfmaq_f64(vsum, va, vb);
            }
            double acc = vgetq_lane_f64(vsum, 0) + vgetq_lane_f64(vsum, 1);
            for (; k < K; ++k) {
                acc = std::fma(ai[k], bj[k], acc);
            }
            ci[j] += acc;
        }
    }
#else
    for (int64_t i = 0; i < M; ++i) {
        const double* ai = A + i * K;
        double* ci = C + i * N;
        for (int64_t j = 0; j < N; ++j) {
            const double* bj = B + j * K;
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc = std::fma(ai[k], bj[k], acc);
            }
            ci[j] += acc;
        }
    }
#endif
#endif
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
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * dim;
        double* orow = out + r * dim;

        double sq_sum = 0.0;
        double sq_c = 0.0;
        for (int64_t c = 0; c < dim; ++c) {
            double v = xr[c];
            double sq = v * v;
            double t = sq_sum + sq;
            if (std::abs(sq_sum) >= std::abs(sq)) {
                sq_c += (sq_sum - t) + sq;
            } else {
                sq_c += (sq - t) + sq_sum;
            }
            sq_sum = t;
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
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * cols;
        double* orow = out + r * cols;

        double max_val = -std::numeric_limits<double>::infinity();
        for (int64_t c = 0; c < cols; ++c) {
            if (xr[c] > max_val) {
                max_val = xr[c];
            }
        }
        if (!std::isfinite(max_val)) {
            max_val = 0.0;
        }

        double sum = 0.0;
        double comp = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            double e = std::exp(xr[c] - max_val);
            orow[c] = e;
            double t = sum + e;
            if (std::abs(sum) >= std::abs(e)) {
                comp += (sum - t) + e;
            } else {
                comp += (e - t) + sum;
            }
            sum = t;
        }
        double denom = sum + comp;
        double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;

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
    int64_t i = 0;
#if FP64_HAS_AVX2_FMA
    for (; i + 4 <= n; i += 4) {
        // scalar exp per lane for accuracy, NEON/AVX not for exp
        for (int64_t t = 0; t < 4; ++t) {
            double g = gate[i + t];
            double sig;
            if (g >= 0.0) {
                sig = 1.0 / (1.0 + std::exp(-g));
            } else {
                double eg = std::exp(g);
                sig = eg / (1.0 + eg);
            }
            out[i + t] = (g * sig) * up[i + t];
        }
    }
#elif FP64_HAS_NEON
    for (; i + 2 <= n; i += 2) {
        double g0 = gate[i];
        double g1 = gate[i + 1];
        double sig0, sig1;
        if (g0 >= 0.0) sig0 = 1.0 / (1.0 + std::exp(-g0));
        else { double eg = std::exp(g0); sig0 = eg / (1.0 + eg); }
        if (g1 >= 0.0) sig1 = 1.0 / (1.0 + std::exp(-g1));
        else { double eg = std::exp(g1); sig1 = eg / (1.0 + eg); }
        float64x2_t vsig = vdupq_n_f64(sig0);
        vsig = vsetq_lane_f64(sig1, vsig, 1);
        float64x2_t vg = vld1q_f64(gate + i);
        float64x2_t vu = vld1q_f64(up + i);
        float64x2_t vo = vmulq_f64(vmulq_f64(vg, vsig), vu);
        vst1q_f64(out + i, vo);
    }
#endif
    for (; i < n; ++i) {
        double g = gate[i];
        double sig;
        if (g >= 0.0) {
            sig = 1.0 / (1.0 + std::exp(-g));
        } else {
            double eg = std::exp(g);
            sig = eg / (1.0 + eg);
        }
        out[i] = (g * sig) * up[i];
    }
}

// Half-split RoPE application
void fp64_rope_apply(
    int64_t batch_seq,
    int64_t n_heads,
    int64_t head_dim,
    const double* x,
    const double* cos_tab,
    const double* sin_tab,
    double* out
) {
    int64_t half = head_dim / 2;
    for (int64_t bs = 0; bs < batch_seq; ++bs) {
        const double* c_row = cos_tab + bs * half;
        const double* s_row = sin_tab + bs * half;
        for (int64_t h = 0; h < n_heads; ++h) {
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
                float64x2_t o0 = vsubq_f64(vmulq_f64(x0, vc), vmulq_f64(x1, vs));
                float64x2_t o1 = vaddq_f64(vmulq_f64(x0, vs), vmulq_f64(x1, vc));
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

}  // extern "C"
