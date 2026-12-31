#include "xggev4.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_total_fails = 0;
static int g_total_runs = 0;
static int g_total_errs = 0;

extern "C" {

    void sdrgev3_(const int *nsizes, const int *nn, const int *ntypes, const int *dotype, int *iseed, const float *thresh, const int *nounit, float *a, const int *lda, float *b, float *s, float *t, float *q, const int *ldq, float *z, float *qe, const int *ldqe, float *alphar, float *alphai, float *beta, float *alphr1, float *alphi1, float *beta1, float *work, const int *lwork, float *result, int *info);
    void sget52_(const int *left, const int *n, const float *a, const int *lda, const float *b, const int *ldb, const float *e, const int *lde, const float *alphar, const float *alphai, const float *beta, float *work, float *result);

    void alasvm_(const char *type, const int *nout, const int *nfail, const int *nrun, const int *nerrs)
    {
        (void)nout;
        g_total_fails += *nfail;
        g_total_runs += *nrun;
        g_total_errs += *nerrs;
        if (*nfail > 0) {
            printf(" %.3s drivers: %6d out of %6d tests failed to pass the threshold\n", type, *nfail, *nrun);
        }
        else {
            printf("\n All tests for %.3s drivers passed the threshold ( %6d tests run)\n", type, *nrun);
        }
        if (*nerrs > 0) {
            printf("              %6d error messages recorded\n", *nerrs);
        }
        fflush(stdout);
    }

    void sgv4ft_(const char *jobvl, const char *jobvr, const int *n, float *A, const int *ldA, float *B, const int *ldB, float *alphar, float *alphai, float *beta, float *vl, const int *ldvl, float *vr, const int *ldvr, float *work, const int *lwork, int *info)
    {
        float work_opt = 0.0f;
        int lwork_opt = 0;
        int *jpvt = NULL;
        float *tmp_work = NULL;

        if (*n > 0) {
            jpvt = (int *)malloc((size_t)(*n) * sizeof(int));
            memset(jpvt, 0, (size_t)(*n) * sizeof(int));
        }

        sggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alphar, alphai, beta, vl, *ldvl, vr, *ldvr, &work_opt, -1, jpvt, info);
        if (*info != 0) {
            free(jpvt);
            return;
        }

        if (*lwork == -1) {
            work[0] = work_opt;
            free(jpvt);
            return;
        }

        lwork_opt = (int)work_opt;
        if (*lwork >= lwork_opt) {
            sggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alphar, alphai, beta, vl, *ldvl, vr, *ldvr, work, *lwork, jpvt, info);
        }
        else {
            tmp_work = (float *)malloc((size_t)std::max(1, lwork_opt) * sizeof(float));
            sggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alphar, alphai, beta, vl, *ldvl, vr, *ldvr, tmp_work, lwork_opt, jpvt, info);
            free(tmp_work);
        }

        free(jpvt);
    }

} // extern "C"

static int run_suite(const int *sizes, const int nsizes, const float thresh)
{
    constexpr int ntypes = 26;
    int dotype[ntypes];
    int iseed[4] = { 0, 0, 0, 1 };
    int nounit = 6;
    int info = 0;
    int nmax = 1;

    for (int i = 0; i < nsizes; i++) {
        nmax = std::max(nmax, sizes[i]);
    }
    for (int i = 0; i < ntypes; i++) {
        dotype[i] = 1;
    }

    int lda = std::max(2, nmax);
    int ldq = std::max(2, nmax);
    int ldqe = std::max(2, nmax);
    int lwork = std::max(1, 132 * nmax * nmax);

    float *a = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *b = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *s = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *t = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *q = (float *)malloc((size_t)ldq * nmax * sizeof(float));
    float *z = (float *)malloc((size_t)ldq * nmax * sizeof(float));
    float *qe = (float *)malloc((size_t)ldqe * nmax * sizeof(float));
    float *alphar = (float *)malloc((size_t)nmax * sizeof(float));
    float *alphai = (float *)malloc((size_t)nmax * sizeof(float));
    float *beta = (float *)malloc((size_t)nmax * sizeof(float));
    float *alphr1 = (float *)malloc((size_t)nmax * sizeof(float));
    float *alphi1 = (float *)malloc((size_t)nmax * sizeof(float));
    float *beta1 = (float *)malloc((size_t)nmax * sizeof(float));
    float *work = (float *)malloc((size_t)lwork * sizeof(float));
    float result[7];

    sdrgev3_(&nsizes, sizes, &ntypes, dotype, iseed, &thresh, &nounit, a, &lda, b, s, t, q, &ldq, z, qe, &ldqe, alphar, alphai, beta, alphr1, alphi1, beta1, work, &lwork, result, &info);

    free(a);
    free(b);
    free(s);
    free(t);
    free(q);
    free(z);
    free(qe);
    free(alphar);
    free(alphai);
    free(beta);
    free(alphr1);
    free(alphi1);
    free(beta1);
    free(work);

    return info;
}

static int run_regression_tests()
{
    int failures = 0;

    // 1. Workspace query with NULL pointers and ldvl = ldvr = 1
    {
        float wopt = -1.0f;
        int info = -999;
        int jpvt[8];
        sggev4("N", "N", 8, NULL, 8, NULL, 8, NULL, NULL, NULL, NULL, 1, NULL, 1, &wopt, -1, jpvt, &info);
        if (info != 0 || wopt < 1.0f) {
            printf("FAIL: workspace query with NULL pointers (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
        sggev4("V", "V", 8, NULL, 8, NULL, 8, NULL, NULL, NULL, NULL, 8, NULL, 8, &wopt, -1, jpvt, &info);
        if (info != 0 || wopt < 1.0f) {
            printf("FAIL: workspace query V/V with NULL alphai (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
    }

    // 2. Distinct leading dimensions
    {
        const int n = 10;
        const int ldA = 13, ldB = 17, ldvl = 19, ldvr = 23;
        float *A0 = (float *)calloc((size_t)ldA * n, sizeof(float));
        float *B0 = (float *)calloc((size_t)ldB * n, sizeof(float));
        float *A = (float *)calloc((size_t)ldA * n, sizeof(float));
        float *B = (float *)calloc((size_t)ldB * n, sizeof(float));
        float *VL = (float *)calloc((size_t)ldvl * n, sizeof(float));
        float *VR = (float *)calloc((size_t)ldvr * n, sizeof(float));
        float ar[10], ai[10], be[10];
        int jpvt[10];
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                A0[c * ldA + r] = (float)(((r + 1) * (c + 3) % 11) - 5);
                B0[c * ldB + r] = (float)(((r * 3 + c + 1) % 7) - 3);
            }
            B0[c * ldB + c] += 10.0f;
        }
        memcpy(A, A0, (size_t)ldA * n * sizeof(float));
        memcpy(B, B0, (size_t)ldB * n * sizeof(float));

        float wopt = 0.0f;
        int info = 0;
        sggev4("V", "V", n, A, ldA, B, ldB, ar, ai, be, VL, ldvl, VR, ldvr, &wopt, -1, jpvt, &info);
        int lwork = std::max(100, (int)wopt);
        float *work = (float *)malloc((size_t)lwork * sizeof(float));
        sggev4("V", "V", n, A, ldA, B, ldB, ar, ai, be, VL, ldvl, VR, ldvr, work, lwork, jpvt, &info);

        float resL[2], resR[2];
        int tr = 1, fa = 0;
        sget52_(&tr, &n, A0, &ldA, B0, &ldB, VL, &ldvl, ar, ai, be, work, resL);
        sget52_(&fa, &n, A0, &ldA, B0, &ldB, VR, &ldvr, ar, ai, be, work, resR);
        if (info != 0 || resL[0] > 20.0f || resL[1] > 20.0f || resR[0] > 20.0f || resR[1] > 20.0f) {
            printf("FAIL: distinct leading dimensions (info=%d, resL=(%.2f,%.2f), resR=(%.2f,%.2f))\n", info, resL[0], resL[1], resR[0], resR[1]);
            failures++;
        }
        free(A0);
        free(B0);
        free(A);
        free(B);
        free(VL);
        free(VR);
        free(work);
    }

    // 3. Small-norm nonsingular B
    {
        const int n = 8;
        float A[64], B[64], ar[8], ai[8], be[8];
        int jpvt[8];
        memset(A, 0, sizeof(A));
        memset(B, 0, sizeof(B));
        for (int i = 0; i < n; i++) {
            A[i * n + i] = (float)(i + 1);
            B[i * n + i] = 1.0e-10f;
        }
        float wopt = 0.0f;
        int info = 0;
        sggev4("N", "N", n, A, n, B, n, ar, ai, be, NULL, 1, NULL, 1, &wopt, -1, jpvt, &info);
        int lwork = (int)wopt;
        float *work = (float *)malloc((size_t)lwork * sizeof(float));
        sggev4("N", "N", n, A, n, B, n, ar, ai, be, NULL, 1, NULL, 1, work, lwork, jpvt, &info);
        if (info != 0 || work[0] != 0.0f) {
            printf("FAIL: small-norm B falsely deflated (info=%d, ninfinite=%.0f)\n", info, work[0]);
            failures++;
        }
        for (int i = 0; i < n; i++) {
            if (be[i] == 0.0f) {
                printf("FAIL: small-norm B produced zero beta[%d]\n", i);
                failures++;
                break;
            }
        }
        free(work);
    }

    if (failures == 0) {
        printf("\n All regression tests passed.\n");
    }
    return failures;
}

int main()
{
    const int sgg_sizes[] = { 0, 1, 2, 3, 5, 10, 16 };
    printf("=== Running Reference-LAPACK SDRGEV3 (sgg.in sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20) ===\n");
    fflush(stdout);
    int info1 = run_suite(sgg_sizes, 7, 20.0f);

    const int med_sizes[] = { 32 };
    printf("=== Running Reference-LAPACK SDRGEV3 (size: 32, thresh=40) ===\n");
    fflush(stdout);
    int info2 = run_suite(med_sizes, 1, 40.0f);

    const int large_sizes[] = { 64 };
    printf("=== Running Reference-LAPACK SDRGEV3 (size: 64, thresh=80) ===\n");
    fflush(stdout);
    int info3 = run_suite(large_sizes, 1, 80.0f);

    int reg_fails = run_regression_tests();

    printf("\nSummary: %d LAPACK failures, %d LAPACK errors across %d tests, %d regression failures\n", g_total_fails, g_total_errs, g_total_runs, reg_fails);
    return (g_total_fails == 0 && g_total_errs == 0 && reg_fails == 0 && info1 == 0 && info2 == 0 && info3 == 0) ? 0 : 1;
}
