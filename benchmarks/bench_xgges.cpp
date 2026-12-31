#include "benchmark/benchmark.h"
#include "xggev4.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>

extern "C" {
    void sgges3_(const char *jobvsl, const char *jobvsr, const char *sort, sselctg_t selctg, const int *n, float *a, const int *lda, float *b, const int *ldb, int *sdim, float *alphar, float *alphai, float *beta, float *vsl, const int *ldvsl, float *vsr, const int *ldvsr, float *work, const int *lwork, int *bwork, int *info);
    void dgges3_(const char *jobvsl, const char *jobvsr, const char *sort, dselctg_t selctg, const int *n, double *a, const int *lda, double *b, const int *ldb, int *sdim, double *alphar, double *alphai, double *beta, double *vsl, const int *ldvsl, double *vsr, const int *ldvsr, double *work, const int *lwork, int *bwork, int *info);
    void cgges3_(const char *jobvsl, const char *jobvsr, const char *sort, cselctg_t selctg, const int *n, std::complex<float> *a, const int *lda, std::complex<float> *b, const int *ldb, int *sdim, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *vsl, const int *ldvsl, std::complex<float> *vsr, const int *ldvsr, std::complex<float> *work, const int *lwork, float *rwork, int *bwork, int *info);
    void zgges3_(const char *jobvsl, const char *jobvsr, const char *sort, zselctg_t selctg, const int *n, std::complex<double> *a, const int *lda, std::complex<double> *b, const int *ldb, int *sdim, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *vsl, const int *ldvsl, std::complex<double> *vsr, const int *ldvsr, std::complex<double> *work, const int *lwork, double *rwork, int *bwork, int *info);
}

static int sel_lhp_d(const double *ar, const double *ai, const double *b)
{
    (void)ai;
    return (*b != 0.0 && (*ar) * (*b) < 0.0) ? 1 : 0;
}

static int sel_lhp_s(const float *ar, const float *ai, const float *b)
{
    (void)ai;
    return (*b != 0.0f && (*ar) * (*b) < 0.0f) ? 1 : 0;
}

static int sel_lhp_z(const std::complex<double> *a, const std::complex<double> *b)
{
    const double absb = std::abs(*b);
    if (absb == 0.0) {
        return 0;
    }
    const std::complex<double> ratio = (*a) / (*b);
    return (ratio.real() < 0.0) ? 1 : 0;
}

static int sel_lhp_c(const std::complex<float> *a, const std::complex<float> *b)
{
    const float absb = std::abs(*b);
    if (absb == 0.0f) {
        return 0;
    }
    const std::complex<float> ratio = (*a) / (*b);
    return (ratio.real() < 0.0f) ? 1 : 0;
}

static double next_rand(unsigned int *state)
{
    *state = (*state) * 1664525u + 1013904223u;
    return ((double)((*state) >> 8) / (double)(1u << 24)) * 2.0 - 1.0;
}

static void fill_real_d(const int n, double *A, unsigned int seed)
{
    for (size_t i = 0; i < (size_t)n * n; i++) {
        A[i] = next_rand(&seed);
    }
}

static void fill_real_s(const int n, float *A, unsigned int seed)
{
    for (size_t i = 0; i < (size_t)n * n; i++) {
        A[i] = (float)next_rand(&seed);
    }
}

static void fill_complex_z(const int n, std::complex<double> *A, unsigned int seed)
{
    for (size_t i = 0; i < (size_t)n * n; i++) {
        A[i] = std::complex<double>(next_rand(&seed), next_rand(&seed));
    }
}

static void fill_complex_c(const int n, std::complex<float> *A, unsigned int seed)
{
    for (size_t i = 0; i < (size_t)n * n; i++) {
        A[i] = std::complex<float>((float)next_rand(&seed), (float)next_rand(&seed));
    }
}

static void BM_dgges3_nosort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    double *A0 = (double *)malloc(nn * sizeof(double));
    double *B0 = (double *)malloc(nn * sizeof(double));
    double *A = (double *)malloc(nn * sizeof(double));
    double *B = (double *)malloc(nn * sizeof(double));
    double *VSL = (double *)malloc(nn * sizeof(double));
    double *VSR = (double *)malloc(nn * sizeof(double));
    double *ar = (double *)malloc((size_t)n * sizeof(double));
    double *ai = (double *)malloc((size_t)n * sizeof(double));
    double *be = (double *)malloc((size_t)n * sizeof(double));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));

    fill_real_d(n, A0, 11u);
    fill_real_d(n, B0, 29u);

    double wopt = 0.0;
    const int q_lwork = -1;
    int sdim = 0, info = 0;
    dgges3_("V", "V", "N", NULL, &n, A, &n, B, &n, &sdim, ar, ai, be, VSL, &n, VSR, &n, &wopt, &q_lwork, bwork, &info);
    const int lwork = std::max(1, (int)wopt);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(double));
        memcpy(B, B0, nn * sizeof(double));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(double));
        }
        state.ResumeTiming();

        dgges3_("V", "V", "N", NULL, &n, A, &n, B, &n, &sdim, ar, ai, be, VSL, &n, VSR, &n, work, &lwork, bwork, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(ar);
    free(ai);
    free(be);
    free(bwork);
    free(work);
}

static void BM_dgges4_nosort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    double *A0 = (double *)malloc(nn * sizeof(double));
    double *B0 = (double *)malloc(nn * sizeof(double));
    double *A = (double *)malloc(nn * sizeof(double));
    double *B = (double *)malloc(nn * sizeof(double));
    double *VSL = (double *)malloc(nn * sizeof(double));
    double *VSR = (double *)malloc(nn * sizeof(double));
    double *ar = (double *)malloc((size_t)n * sizeof(double));
    double *ai = (double *)malloc((size_t)n * sizeof(double));
    double *be = (double *)malloc((size_t)n * sizeof(double));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));
    int *jpvt = (int *)malloc((size_t)n * sizeof(int));

    fill_real_d(n, A0, 11u);
    fill_real_d(n, B0, 29u);

    double wopt = 0.0;
    int sdim = 0, info = 0;
    dgges4("V", "V", "N", NULL, n, A, n, B, n, &sdim, ar, ai, be, VSL, n, VSR, n, &wopt, -1, bwork, jpvt, &info);
    const int lwork = std::max(1, (int)wopt);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(double));
        memcpy(B, B0, nn * sizeof(double));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(double));
        }
        memset(jpvt, 0, (size_t)n * sizeof(int));
        state.ResumeTiming();

        dgges4("V", "V", "N", NULL, n, A, n, B, n, &sdim, ar, ai, be, VSL, n, VSR, n, work, lwork, bwork, jpvt, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(ar);
    free(ai);
    free(be);
    free(bwork);
    free(jpvt);
    free(work);
}

static void BM_dgges3_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    double *A0 = (double *)malloc(nn * sizeof(double));
    double *B0 = (double *)malloc(nn * sizeof(double));
    double *A = (double *)malloc(nn * sizeof(double));
    double *B = (double *)malloc(nn * sizeof(double));
    double *VSL = (double *)malloc(nn * sizeof(double));
    double *VSR = (double *)malloc(nn * sizeof(double));
    double *ar = (double *)malloc((size_t)n * sizeof(double));
    double *ai = (double *)malloc((size_t)n * sizeof(double));
    double *be = (double *)malloc((size_t)n * sizeof(double));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));

    fill_real_d(n, A0, 11u);
    fill_real_d(n, B0, 29u);

    double wopt = 0.0;
    const int q_lwork = -1;
    int sdim = 0, info = 0;
    dgges3_("V", "V", "S", sel_lhp_d, &n, A, &n, B, &n, &sdim, ar, ai, be, VSL, &n, VSR, &n, &wopt, &q_lwork, bwork, &info);
    const int lwork = std::max(1, (int)wopt);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(double));
        memcpy(B, B0, nn * sizeof(double));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(double));
        }
        state.ResumeTiming();

        dgges3_("V", "V", "S", sel_lhp_d, &n, A, &n, B, &n, &sdim, ar, ai, be, VSL, &n, VSR, &n, work, &lwork, bwork, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(ar);
    free(ai);
    free(be);
    free(bwork);
    free(work);
}

static void BM_dgges4_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    double *A0 = (double *)malloc(nn * sizeof(double));
    double *B0 = (double *)malloc(nn * sizeof(double));
    double *A = (double *)malloc(nn * sizeof(double));
    double *B = (double *)malloc(nn * sizeof(double));
    double *VSL = (double *)malloc(nn * sizeof(double));
    double *VSR = (double *)malloc(nn * sizeof(double));
    double *ar = (double *)malloc((size_t)n * sizeof(double));
    double *ai = (double *)malloc((size_t)n * sizeof(double));
    double *be = (double *)malloc((size_t)n * sizeof(double));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));
    int *jpvt = (int *)malloc((size_t)n * sizeof(int));

    fill_real_d(n, A0, 11u);
    fill_real_d(n, B0, 29u);

    double wopt = 0.0;
    int sdim = 0, info = 0;
    dgges4("V", "V", "S", sel_lhp_d, n, A, n, B, n, &sdim, ar, ai, be, VSL, n, VSR, n, &wopt, -1, bwork, jpvt, &info);
    const int lwork = std::max(1, (int)wopt);
    double *work = (double *)malloc((size_t)lwork * sizeof(double));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(double));
        memcpy(B, B0, nn * sizeof(double));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(double));
        }
        memset(jpvt, 0, (size_t)n * sizeof(int));
        state.ResumeTiming();

        dgges4("V", "V", "S", sel_lhp_d, n, A, n, B, n, &sdim, ar, ai, be, VSL, n, VSR, n, work, lwork, bwork, jpvt, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(ar);
    free(ai);
    free(be);
    free(bwork);
    free(jpvt);
    free(work);
}

static void BM_sgges3_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    float *A0 = (float *)malloc(nn * sizeof(float));
    float *B0 = (float *)malloc(nn * sizeof(float));
    float *A = (float *)malloc(nn * sizeof(float));
    float *B = (float *)malloc(nn * sizeof(float));
    float *VSL = (float *)malloc(nn * sizeof(float));
    float *VSR = (float *)malloc(nn * sizeof(float));
    float *ar = (float *)malloc((size_t)n * sizeof(float));
    float *ai = (float *)malloc((size_t)n * sizeof(float));
    float *be = (float *)malloc((size_t)n * sizeof(float));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));

    fill_real_s(n, A0, 11u);
    fill_real_s(n, B0, 29u);

    float wopt = 0.0f;
    const int q_lwork = -1;
    int sdim = 0, info = 0;
    sgges3_("V", "V", "S", sel_lhp_s, &n, A, &n, B, &n, &sdim, ar, ai, be, VSL, &n, VSR, &n, &wopt, &q_lwork, bwork, &info);
    const int lwork = std::max(1, (int)wopt);
    float *work = (float *)malloc((size_t)lwork * sizeof(float));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(float));
        memcpy(B, B0, nn * sizeof(float));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(float));
        }
        state.ResumeTiming();

        sgges3_("V", "V", "S", sel_lhp_s, &n, A, &n, B, &n, &sdim, ar, ai, be, VSL, &n, VSR, &n, work, &lwork, bwork, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(ar);
    free(ai);
    free(be);
    free(bwork);
    free(work);
}

static void BM_sgges4_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    float *A0 = (float *)malloc(nn * sizeof(float));
    float *B0 = (float *)malloc(nn * sizeof(float));
    float *A = (float *)malloc(nn * sizeof(float));
    float *B = (float *)malloc(nn * sizeof(float));
    float *VSL = (float *)malloc(nn * sizeof(float));
    float *VSR = (float *)malloc(nn * sizeof(float));
    float *ar = (float *)malloc((size_t)n * sizeof(float));
    float *ai = (float *)malloc((size_t)n * sizeof(float));
    float *be = (float *)malloc((size_t)n * sizeof(float));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));
    int *jpvt = (int *)malloc((size_t)n * sizeof(int));

    fill_real_s(n, A0, 11u);
    fill_real_s(n, B0, 29u);

    float wopt = 0.0f;
    int sdim = 0, info = 0;
    sgges4("V", "V", "S", sel_lhp_s, n, A, n, B, n, &sdim, ar, ai, be, VSL, n, VSR, n, &wopt, -1, bwork, jpvt, &info);
    const int lwork = std::max(1, (int)wopt);
    float *work = (float *)malloc((size_t)lwork * sizeof(float));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(float));
        memcpy(B, B0, nn * sizeof(float));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(float));
        }
        memset(jpvt, 0, (size_t)n * sizeof(int));
        state.ResumeTiming();

        sgges4("V", "V", "S", sel_lhp_s, n, A, n, B, n, &sdim, ar, ai, be, VSL, n, VSR, n, work, lwork, bwork, jpvt, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(ar);
    free(ai);
    free(be);
    free(bwork);
    free(jpvt);
    free(work);
}

static void BM_zgges3_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<double> *A0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *B0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *A = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *B = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *VSL = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *VSR = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *al = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    std::complex<double> *be = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    double *rwork = (double *)malloc((size_t)(8 * n) * sizeof(double));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));

    fill_complex_z(n, A0, 11u);
    fill_complex_z(n, B0, 29u);

    std::complex<double> wopt(0.0, 0.0);
    const int q_lwork = -1;
    int sdim = 0, info = 0;
    zgges3_("V", "V", "S", sel_lhp_z, &n, A, &n, B, &n, &sdim, al, be, VSL, &n, VSR, &n, &wopt, &q_lwork, rwork, bwork, &info);
    const int lwork = std::max(1, (int)wopt.real());
    std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(std::complex<double>));
        memcpy(B, B0, nn * sizeof(std::complex<double>));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(std::complex<double>));
        }
        state.ResumeTiming();

        zgges3_("V", "V", "S", sel_lhp_z, &n, A, &n, B, &n, &sdim, al, be, VSL, &n, VSR, &n, work, &lwork, rwork, bwork, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(al);
    free(be);
    free(rwork);
    free(bwork);
    free(work);
}

static void BM_zgges4_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<double> *A0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *B0 = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *A = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *B = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *VSL = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *VSR = (std::complex<double> *)malloc(nn * sizeof(std::complex<double>));
    std::complex<double> *al = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    std::complex<double> *be = (std::complex<double> *)malloc((size_t)n * sizeof(std::complex<double>));
    double *rwork = (double *)malloc((size_t)(8 * n) * sizeof(double));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));
    int *jpvt = (int *)malloc((size_t)n * sizeof(int));

    fill_complex_z(n, A0, 11u);
    fill_complex_z(n, B0, 29u);

    std::complex<double> wopt(0.0, 0.0);
    int sdim = 0, info = 0;
    zgges4("V", "V", "S", sel_lhp_z, n, A, n, B, n, &sdim, al, be, VSL, n, VSR, n, &wopt, -1, rwork, bwork, jpvt, &info);
    const int lwork = std::max(1, (int)wopt.real());
    std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(std::complex<double>));
        memcpy(B, B0, nn * sizeof(std::complex<double>));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(std::complex<double>));
        }
        memset(jpvt, 0, (size_t)n * sizeof(int));
        state.ResumeTiming();

        zgges4("V", "V", "S", sel_lhp_z, n, A, n, B, n, &sdim, al, be, VSL, n, VSR, n, work, lwork, rwork, bwork, jpvt, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(al);
    free(be);
    free(rwork);
    free(bwork);
    free(jpvt);
    free(work);
}

static void BM_cgges3_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<float> *A0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *B0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *A = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *B = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *VSL = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *VSR = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *al = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    std::complex<float> *be = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    float *rwork = (float *)malloc((size_t)(8 * n) * sizeof(float));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));

    fill_complex_c(n, A0, 11u);
    fill_complex_c(n, B0, 29u);

    std::complex<float> wopt(0.0f, 0.0f);
    const int q_lwork = -1;
    int sdim = 0, info = 0;
    cgges3_("V", "V", "S", sel_lhp_c, &n, A, &n, B, &n, &sdim, al, be, VSL, &n, VSR, &n, &wopt, &q_lwork, rwork, bwork, &info);
    const int lwork = std::max(1, (int)wopt.real());
    std::complex<float> *work = (std::complex<float> *)malloc((size_t)lwork * sizeof(std::complex<float>));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(std::complex<float>));
        memcpy(B, B0, nn * sizeof(std::complex<float>));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(std::complex<float>));
        }
        state.ResumeTiming();

        cgges3_("V", "V", "S", sel_lhp_c, &n, A, &n, B, &n, &sdim, al, be, VSL, &n, VSR, &n, work, &lwork, rwork, bwork, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(al);
    free(be);
    free(rwork);
    free(bwork);
    free(work);
}

static void BM_cgges4_sort(benchmark::State &state)
{
    const int n = (int)state.range(0);
    const int r = (int)state.range(1);
    const size_t nn = (size_t)n * n;

    std::complex<float> *A0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *B0 = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *A = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *B = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *VSL = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *VSR = (std::complex<float> *)malloc(nn * sizeof(std::complex<float>));
    std::complex<float> *al = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    std::complex<float> *be = (std::complex<float> *)malloc((size_t)n * sizeof(std::complex<float>));
    float *rwork = (float *)malloc((size_t)(8 * n) * sizeof(float));
    int *bwork = (int *)malloc((size_t)n * sizeof(int));
    int *jpvt = (int *)malloc((size_t)n * sizeof(int));

    fill_complex_c(n, A0, 11u);
    fill_complex_c(n, B0, 29u);

    std::complex<float> wopt(0.0f, 0.0f);
    int sdim = 0, info = 0;
    cgges4("V", "V", "S", sel_lhp_c, n, A, n, B, n, &sdim, al, be, VSL, n, VSR, n, &wopt, -1, rwork, bwork, jpvt, &info);
    const int lwork = std::max(1, (int)wopt.real());
    std::complex<float> *work = (std::complex<float> *)malloc((size_t)lwork * sizeof(std::complex<float>));

    for (auto _ : state) {
        state.PauseTiming();
        memcpy(A, A0, nn * sizeof(std::complex<float>));
        memcpy(B, B0, nn * sizeof(std::complex<float>));
        if (r > 0) {
            memset(B, 0, (size_t)r * n * sizeof(std::complex<float>));
        }
        memset(jpvt, 0, (size_t)n * sizeof(int));
        state.ResumeTiming();

        cgges4("V", "V", "S", sel_lhp_c, n, A, n, B, n, &sdim, al, be, VSL, n, VSR, n, work, lwork, rwork, bwork, jpvt, &info);
    }

    free(A0);
    free(B0);
    free(A);
    free(B);
    free(VSL);
    free(VSR);
    free(al);
    free(be);
    free(rwork);
    free(bwork);
    free(jpvt);
    free(work);
}

static void apply_gges_args(benchmark::internal::Benchmark *b)
{
    const double inf_fracs[] = { 0.0, 0.25, 0.5, 0.75 };
    const int sizes[] = { 250, 500, 1000 };
    for (int f = 0; f < 4; f++) {
        for (int s = 0; s < 3; s++) {
            b->Args({ sizes[s], (int)(inf_fracs[f] * sizes[s]) });
        }
    }
    b->Unit(benchmark::kMillisecond);
    b->MinTime(0.5);
}

BENCHMARK(BM_dgges3_nosort)->Apply(apply_gges_args);
BENCHMARK(BM_dgges4_nosort)->Apply(apply_gges_args);
BENCHMARK(BM_dgges3_sort)->Apply(apply_gges_args);
BENCHMARK(BM_dgges4_sort)->Apply(apply_gges_args);
BENCHMARK(BM_sgges3_sort)->Apply(apply_gges_args);
BENCHMARK(BM_sgges4_sort)->Apply(apply_gges_args);
BENCHMARK(BM_zgges3_sort)->Apply(apply_gges_args);
BENCHMARK(BM_zgges4_sort)->Apply(apply_gges_args);
BENCHMARK(BM_cgges3_sort)->Apply(apply_gges_args);
BENCHMARK(BM_cgges4_sort)->Apply(apply_gges_args);

BENCHMARK_MAIN();
