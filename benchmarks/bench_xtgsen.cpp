#include "benchmark/benchmark.h"
#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>

extern "C" {
    void stgsen_(const int *ijob, const int *wantq, const int *wantz, const int *select, const int *n, float *a, const int *lda, float *b, const int *ldb, float *alphar, float *alphai, float *beta, float *q, const int *ldq, float *z, const int *ldz, int *m, float *pl, float *pr, float *dif, float *work, const int *lwork, int *iwork, const int *liwork, int *info);
    void dtgsen_(const int *ijob, const int *wantq, const int *wantz, const int *select, const int *n, double *a, const int *lda, double *b, const int *ldb, double *alphar, double *alphai, double *beta, double *q, const int *ldq, double *z, const int *ldz, int *m, double *pl, double *pr, double *dif, double *work, const int *lwork, int *iwork, const int *liwork, int *info);
    void ctgsen_(const int *ijob, const int *wantq, const int *wantz, const int *select, const int *n, std::complex<float> *a, const int *lda, std::complex<float> *b, const int *ldb, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *q, const int *ldq, std::complex<float> *z, const int *ldz, int *m, float *pl, float *pr, float *dif, std::complex<float> *work, const int *lwork, int *iwork, const int *liwork, int *info);
    void ztgsen_(const int *ijob, const int *wantq, const int *wantz, const int *select, const int *n, std::complex<double> *a, const int *lda, std::complex<double> *b, const int *ldb, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *q, const int *ldq, std::complex<double> *z, const int *ldz, int *m, double *pl, double *pr, double *dif, std::complex<double> *work, const int *lwork, int *iwork, const int *liwork, int *info);
}

enum BenchSelectPattern
{
    BENCH_PAT_ALTERNATING = 0,
    BENCH_PAT_BOTTOM_HALF = 1,
    BENCH_PAT_RANDOM_25 = 2
};

static double next_rand(unsigned int *state)
{
    *state = (*state) * 1664525u + 1013904223u;
    return ((double)((*state) >> 8) / (double)(1u << 24)) * 2.0 - 1.0;
}

static void init_real_schur_d(const int n, double *S, double *T, double *Q, double *Z, unsigned int seed)
{
    memset(S, 0, (size_t)n * n * sizeof(double));
    memset(T, 0, (size_t)n * n * sizeof(double));
    memset(Q, 0, (size_t)n * n * sizeof(double));
    memset(Z, 0, (size_t)n * n * sizeof(double));

    for (int i = 0; i < n; i++) {
        Q[i + i * n] = 1.0;
        Z[i + i * n] = 1.0;
    }

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < j; i++) {
            S[i + j * n] = 0.25 * next_rand(&seed);
            T[i + j * n] = 0.25 * next_rand(&seed);
        }
    }

    // Mix of 2x2 complex conjugate blocks (~50%) and 1x1 real blocks (~50%)
    for (int k = 0; k < n;) {
        if (k + 1 < n && (k % 4 == 0)) {
            const double re = 1.0 + 0.01 * (double)(k + 1);
            const double im = 0.5 + 0.007 * (double)(k + 1);
            S[k + k * n] = re;
            S[k + (k + 1) * n] = im;
            S[(k + 1) + k * n] = -im;
            S[(k + 1) + (k + 1) * n] = re;
            T[k + k * n] = 1.5 + 0.003 * (double)k;
            T[k + (k + 1) * n] = 0.0;
            T[(k + 1) + (k + 1) * n] = 1.5 + 0.003 * (double)k;
            k += 2;
        }
        else {
            S[k + k * n] = -2.0 + 4.0 * ((double)k / (double)std::max(1, n));
            T[k + k * n] = 1.2 + 0.002 * (double)k;
            k += 1;
        }
    }
}

static void init_real_schur_s(const int n, float *S, float *T, float *Q, float *Z, unsigned int seed)
{
    memset(S, 0, (size_t)n * n * sizeof(float));
    memset(T, 0, (size_t)n * n * sizeof(float));
    memset(Q, 0, (size_t)n * n * sizeof(float));
    memset(Z, 0, (size_t)n * n * sizeof(float));

    for (int i = 0; i < n; i++) {
        Q[i + i * n] = 1.0f;
        Z[i + i * n] = 1.0f;
    }

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < j; i++) {
            S[i + j * n] = (float)(0.25 * next_rand(&seed));
            T[i + j * n] = (float)(0.25 * next_rand(&seed));
        }
    }

    for (int k = 0; k < n;) {
        if (k + 1 < n && (k % 4 == 0)) {
            const float re = 1.0f + 0.01f * (float)(k + 1);
            const float im = 0.5f + 0.007f * (float)(k + 1);
            S[k + k * n] = re;
            S[k + (k + 1) * n] = im;
            S[(k + 1) + k * n] = -im;
            S[(k + 1) + (k + 1) * n] = re;
            T[k + k * n] = 1.5f + 0.003f * (float)k;
            T[k + (k + 1) * n] = 0.0f;
            T[(k + 1) + (k + 1) * n] = 1.5f + 0.003f * (float)k;
            k += 2;
        }
        else {
            S[k + k * n] = -2.0f + 4.0f * ((float)k / (float)std::max(1, n));
            T[k + k * n] = 1.2f + 0.002f * (float)k;
            k += 1;
        }
    }
}

static void init_complex_schur_z(const int n, std::complex<double> *S, std::complex<double> *T, std::complex<double> *Q, std::complex<double> *Z, unsigned int seed)
{
    memset(S, 0, (size_t)n * n * sizeof(std::complex<double>));
    memset(T, 0, (size_t)n * n * sizeof(std::complex<double>));
    memset(Q, 0, (size_t)n * n * sizeof(std::complex<double>));
    memset(Z, 0, (size_t)n * n * sizeof(std::complex<double>));

    for (int i = 0; i < n; i++) {
        Q[i + i * n] = std::complex<double>(1.0, 0.0);
        Z[i + i * n] = std::complex<double>(1.0, 0.0);
    }

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < j; i++) {
            S[i + j * n] = std::complex<double>(0.2 * next_rand(&seed), 0.2 * next_rand(&seed));
            T[i + j * n] = std::complex<double>(0.2 * next_rand(&seed), 0.2 * next_rand(&seed));
        }
        S[j + j * n] = std::complex<double>(-2.0 + 4.0 * ((double)j / (double)std::max(1, n)), 0.5 * next_rand(&seed));
        T[j + j * n] = std::complex<double>(1.5 + 0.002 * (double)j, 0.0);
    }
}

static void init_complex_schur_c(const int n, std::complex<float> *S, std::complex<float> *T, std::complex<float> *Q, std::complex<float> *Z, unsigned int seed)
{
    memset(S, 0, (size_t)n * n * sizeof(std::complex<float>));
    memset(T, 0, (size_t)n * n * sizeof(std::complex<float>));
    memset(Q, 0, (size_t)n * n * sizeof(std::complex<float>));
    memset(Z, 0, (size_t)n * n * sizeof(std::complex<float>));

    for (int i = 0; i < n; i++) {
        Q[i + i * n] = std::complex<float>(1.0f, 0.0f);
        Z[i + i * n] = std::complex<float>(1.0f, 0.0f);
    }

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < j; i++) {
            S[i + j * n] = std::complex<float>((float)(0.2 * next_rand(&seed)), (float)(0.2 * next_rand(&seed)));
            T[i + j * n] = std::complex<float>((float)(0.2 * next_rand(&seed)), (float)(0.2 * next_rand(&seed)));
        }
        S[j + j * n] = std::complex<float>(-2.0f + 4.0f * ((float)j / (float)std::max(1, n)), (float)(0.5 * next_rand(&seed)));
        T[j + j * n] = std::complex<float>(1.5f + 0.002f * (float)j, 0.0f);
    }
}

static void fill_select(const int pat, const int n, int *sel, unsigned int seed)
{
    for (int i = 0; i < n; i++) {
        if (pat == BENCH_PAT_ALTERNATING) {
            sel[i] = ((i / 2) % 2 == 1) ? 1 : 0;
        }
        else if (pat == BENCH_PAT_BOTTOM_HALF) {
            sel[i] = (i >= n / 2) ? 1 : 0;
        }
        else {
            sel[i] = (next_rand(&seed) > 0.5) ? 1 : 0;
        }
    }
}

static void BM_dtgsen_openblas(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    double *S0 = (double *)malloc(nn * sizeof(double));
    double *T0 = (double *)malloc(nn * sizeof(double));
    double *Q0 = (double *)malloc(nn * sizeof(double));
    double *Z0 = (double *)malloc(nn * sizeof(double));
    double *S = (double *)malloc(nn * sizeof(double));
    double *T = (double *)malloc(nn * sizeof(double));
    double *Q = (double *)malloc(nn * sizeof(double));
    double *Z = (double *)malloc(nn * sizeof(double));
    double *ar = (double *)malloc((size_t)n * sizeof(double));
    double *ai = (double *)malloc((size_t)n * sizeof(double));
    double *be = (double *)malloc((size_t)n * sizeof(double));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_real_schur_d(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    const int ijob = TGSEN_REORDER_ONLY;
    const int want = 1;
    const int q_lwork = -1;
    double wopt = 0.0;
    int iwopt = 0, m = 0, info = 0;
    double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
    dtgsen_(&ijob, &want, &want, sel, &n, S0, &n, T0, &n, ar, ai, be, Q0, &n, Z0, &n, &m, &pl, &pr, dif, &wopt, &q_lwork, &iwopt, &q_lwork, &info);
    const int lwork = std::max(4 * n + 16, (int)wopt);
    const int liwork = std::max(1, iwopt);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(double));
        memcpy(T, T0, nn * sizeof(double));
        memcpy(Q, Q0, nn * sizeof(double));
        memcpy(Z, Z0, nn * sizeof(double));
        state.ResumeTiming();

        dtgsen_(&ijob, &want, &want, sel, &n, S, &n, T, &n, ar, ai, be, Q, &n, Z, &n, &m, &pl, &pr, dif, work, &lwork, iwork, &liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(ar);
    free(ai);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_dtgsen3(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    double *S0 = (double *)malloc(nn * sizeof(double));
    double *T0 = (double *)malloc(nn * sizeof(double));
    double *Q0 = (double *)malloc(nn * sizeof(double));
    double *Z0 = (double *)malloc(nn * sizeof(double));
    double *S = (double *)malloc(nn * sizeof(double));
    double *T = (double *)malloc(nn * sizeof(double));
    double *Q = (double *)malloc(nn * sizeof(double));
    double *Z = (double *)malloc(nn * sizeof(double));
    double *ar = (double *)malloc((size_t)n * sizeof(double));
    double *ai = (double *)malloc((size_t)n * sizeof(double));
    double *be = (double *)malloc((size_t)n * sizeof(double));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_real_schur_d(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    double wopt = 0.0;
    int iwopt = 0, m = 0, info = 0;
    double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
    dtgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S0, n, T0, n, ar, ai, be, Q0, n, Z0, n, &m, &pl, &pr, dif, &wopt, -1, &iwopt, -1, &info);
    const int lwork = std::max(4 * n + 16, (int)wopt);
    const int liwork = std::max(1, iwopt);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(double));
        memcpy(T, T0, nn * sizeof(double));
        memcpy(Q, Q0, nn * sizeof(double));
        memcpy(Z, Z0, nn * sizeof(double));
        state.ResumeTiming();

        dtgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, n, T, n, ar, ai, be, Q, n, Z, n, &m, &pl, &pr, dif, work, lwork, iwork, liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(ar);
    free(ai);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_stgsen_openblas(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    float *S0 = (float *)malloc(nn * sizeof(float));
    float *T0 = (float *)malloc(nn * sizeof(float));
    float *Q0 = (float *)malloc(nn * sizeof(float));
    float *Z0 = (float *)malloc(nn * sizeof(float));
    float *S = (float *)malloc(nn * sizeof(float));
    float *T = (float *)malloc(nn * sizeof(float));
    float *Q = (float *)malloc(nn * sizeof(float));
    float *Z = (float *)malloc(nn * sizeof(float));
    float *ar = (float *)malloc((size_t)n * sizeof(float));
    float *ai = (float *)malloc((size_t)n * sizeof(float));
    float *be = (float *)malloc((size_t)n * sizeof(float));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_real_schur_s(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    const int ijob = TGSEN_REORDER_ONLY;
    const int want = 1;
    const int q_lwork = -1;
    float wopt = 0.0f;
    int iwopt = 0, m = 0, info = 0;
    float pl = 0.0f, pr = 0.0f, dif[2] = { 0.0f, 0.0f };
    stgsen_(&ijob, &want, &want, sel, &n, S0, &n, T0, &n, ar, ai, be, Q0, &n, Z0, &n, &m, &pl, &pr, dif, &wopt, &q_lwork, &iwopt, &q_lwork, &info);
    const int lwork = std::max(4 * n + 16, (int)wopt);
    const int liwork = std::max(1, iwopt);
    float *work = (float *)malloc((size_t)lwork * sizeof(float));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(float));
        memcpy(T, T0, nn * sizeof(float));
        memcpy(Q, Q0, nn * sizeof(float));
        memcpy(Z, Z0, nn * sizeof(float));
        state.ResumeTiming();

        stgsen_(&ijob, &want, &want, sel, &n, S, &n, T, &n, ar, ai, be, Q, &n, Z, &n, &m, &pl, &pr, dif, work, &lwork, iwork, &liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(ar);
    free(ai);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_stgsen3(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    float *S0 = (float *)malloc(nn * sizeof(float));
    float *T0 = (float *)malloc(nn * sizeof(float));
    float *Q0 = (float *)malloc(nn * sizeof(float));
    float *Z0 = (float *)malloc(nn * sizeof(float));
    float *S = (float *)malloc(nn * sizeof(float));
    float *T = (float *)malloc(nn * sizeof(float));
    float *Q = (float *)malloc(nn * sizeof(float));
    float *Z = (float *)malloc(nn * sizeof(float));
    float *ar = (float *)malloc((size_t)n * sizeof(float));
    float *ai = (float *)malloc((size_t)n * sizeof(float));
    float *be = (float *)malloc((size_t)n * sizeof(float));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_real_schur_s(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    float wopt = 0.0f;
    int iwopt = 0, m = 0, info = 0;
    float pl = 0.0f, pr = 0.0f, dif[2] = { 0.0f, 0.0f };
    stgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S0, n, T0, n, ar, ai, be, Q0, n, Z0, n, &m, &pl, &pr, dif, &wopt, -1, &iwopt, -1, &info);
    const int lwork = std::max(4 * n + 16, (int)wopt);
    const int liwork = std::max(1, iwopt);
    float *work = (float *)malloc((size_t)lwork * sizeof(float));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(float));
        memcpy(T, T0, nn * sizeof(float));
        memcpy(Q, Q0, nn * sizeof(float));
        memcpy(Z, Z0, nn * sizeof(float));
        state.ResumeTiming();

        stgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, n, T, n, ar, ai, be, Q, n, Z, n, &m, &pl, &pr, dif, work, lwork, iwork, liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(ar);
    free(ai);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_ztgsen_openblas(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<double> *S0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *T0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Q0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Z0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *S = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *T = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Q = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Z = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *al = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    std::complex<double> *be = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_complex_schur_z(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    const int ijob = TGSEN_REORDER_ONLY;
    const int want = 1;
    const int q_lwork = -1;
    std::complex<double> wopt(0.0, 0.0);
    int iwopt = 0, m = 0, info = 0;
    double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
    ztgsen_(&ijob, &want, &want, sel, &n, S0, &n, T0, &n, al, be, Q0, &n, Z0, &n, &m, &pl, &pr, dif, &wopt, &q_lwork, &iwopt, &q_lwork, &info);
    const int lwork = std::max(1, (int)wopt.real());
    const int liwork = std::max(1, iwopt);
    std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(std::complex<double>));
        memcpy(T, T0, nn * sizeof(std::complex<double>));
        memcpy(Q, Q0, nn * sizeof(std::complex<double>));
        memcpy(Z, Z0, nn * sizeof(std::complex<double>));
        state.ResumeTiming();

        ztgsen_(&ijob, &want, &want, sel, &n, S, &n, T, &n, al, be, Q, &n, Z, &n, &m, &pl, &pr, dif, work, &lwork, iwork, &liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(al);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_ztgsen3(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<double> *S0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *T0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Q0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Z0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *S = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *T = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Q = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *Z = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *al = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    std::complex<double> *be = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_complex_schur_z(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    std::complex<double> wopt(0.0, 0.0);
    int iwopt = 0, m = 0, info = 0;
    double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
    ztgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S0, n, T0, n, al, be, Q0, n, Z0, n, &m, &pl, &pr, dif, &wopt, -1, &iwopt, -1, &info);
    const int lwork = std::max(1, (int)wopt.real());
    const int liwork = std::max(1, iwopt);
    std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(std::complex<double>));
        memcpy(T, T0, nn * sizeof(std::complex<double>));
        memcpy(Q, Q0, nn * sizeof(std::complex<double>));
        memcpy(Z, Z0, nn * sizeof(std::complex<double>));
        state.ResumeTiming();

        ztgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, n, T, n, al, be, Q, n, Z, n, &m, &pl, &pr, dif, work, lwork, iwork, liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(al);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_ctgsen_openblas(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<float> *S0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *T0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Q0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Z0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *S = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *T = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Q = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Z = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *al = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    std::complex<float> *be = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_complex_schur_c(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    const int ijob = TGSEN_REORDER_ONLY;
    const int want = 1;
    const int q_lwork = -1;
    std::complex<float> wopt(0.0f, 0.0f);
    int iwopt = 0, m = 0, info = 0;
    float pl = 0.0f, pr = 0.0f, dif[2] = { 0.0f, 0.0f };
    ctgsen_(&ijob, &want, &want, sel, &n, S0, &n, T0, &n, al, be, Q0, &n, Z0, &n, &m, &pl, &pr, dif, &wopt, &q_lwork, &iwopt, &q_lwork, &info);
    const int lwork = std::max(1, (int)wopt.real());
    const int liwork = std::max(1, iwopt);
    std::complex<float> *work = (std::complex<float> *)malloc((size_t)lwork * sizeof(std::complex<float>));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(std::complex<float>));
        memcpy(T, T0, nn * sizeof(std::complex<float>));
        memcpy(Q, Q0, nn * sizeof(std::complex<float>));
        memcpy(Z, Z0, nn * sizeof(std::complex<float>));
        state.ResumeTiming();

        ctgsen_(&ijob, &want, &want, sel, &n, S, &n, T, &n, al, be, Q, &n, Z, &n, &m, &pl, &pr, dif, work, &lwork, iwork, &liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(al);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void BM_ctgsen3(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int pat = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<float> *S0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *T0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Q0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Z0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *S = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *T = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Q = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *Z = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *al = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    std::complex<float> *be = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    int *sel = (int *)malloc((size_t)n * sizeof(int));

    init_complex_schur_c(n, S0, T0, Q0, Z0, 42u);
    fill_select(pat, n, sel, 101u);

    std::complex<float> wopt(0.0f, 0.0f);
    int iwopt = 0, m = 0, info = 0;
    float pl = 0.0f, pr = 0.0f, dif[2] = { 0.0f, 0.0f };
    ctgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S0, n, T0, n, al, be, Q0, n, Z0, n, &m, &pl, &pr, dif, &wopt, -1, &iwopt, -1, &info);
    const int lwork = std::max(1, (int)wopt.real());
    const int liwork = std::max(1, iwopt);
    std::complex<float> *work = (std::complex<float> *)malloc((size_t)lwork * sizeof(std::complex<float>));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(S, S0, nn * sizeof(std::complex<float>));
        memcpy(T, T0, nn * sizeof(std::complex<float>));
        memcpy(Q, Q0, nn * sizeof(std::complex<float>));
        memcpy(Z, Z0, nn * sizeof(std::complex<float>));
        state.ResumeTiming();

        ctgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, n, T, n, al, be, Q, n, Z, n, &m, &pl, &pr, dif, work, lwork, iwork, liwork, &info);
    }

    free(S0);
    free(T0);
    free(Q0);
    free(Z0);
    free(S);
    free(T);
    free(Q);
    free(Z);
    free(al);
    free(be);
    free(sel);
    free(work);
    free(iwork);
}

static void apply_tgsen_args(benchmark::internal::Benchmark *b)
{
    const int sizes[] = { 256, 512, 1024 };
    const int pats[] = { BENCH_PAT_ALTERNATING, BENCH_PAT_BOTTOM_HALF, BENCH_PAT_RANDOM_25 };
    for (int p = 0; p < 3; p++) {
        for (int s = 0; s < 3; s++) {
            b->Args({ sizes[s], pats[p] });
        }
    }
    b->Unit(benchmark::kMillisecond);
    b->MinTime(0.5);
}

BENCHMARK(BM_dtgsen_openblas)->Apply(apply_tgsen_args);
BENCHMARK(BM_dtgsen3)->Apply(apply_tgsen_args);
BENCHMARK(BM_stgsen_openblas)->Apply(apply_tgsen_args);
BENCHMARK(BM_stgsen3)->Apply(apply_tgsen_args);
BENCHMARK(BM_ztgsen_openblas)->Apply(apply_tgsen_args);
BENCHMARK(BM_ztgsen3)->Apply(apply_tgsen_args);
BENCHMARK(BM_ctgsen_openblas)->Apply(apply_tgsen_args);
BENCHMARK(BM_ctgsen3)->Apply(apply_tgsen_args);

BENCHMARK_MAIN();
