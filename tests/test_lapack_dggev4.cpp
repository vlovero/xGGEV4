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

    void ddrgev3_(const int *nsizes, const int *nn, const int *ntypes, const int *dotype, int *iseed, const double *thresh, const int *nounit, double *a, const int *lda, double *b, double *s, double *t, double *q, const int *ldq, double *z, double *qe, const int *ldqe, double *alphar, double *alphai, double *beta, double *alphr1, double *alphi1, double *beta1, double *work, const int *lwork, double *result, int *info);
    void dget52_(const int *left, const int *n, const double *a, const int *lda, const double *b, const int *ldb, const double *e, const int *lde, const double *alphar, const double *alphai, const double *beta, double *work, double *result);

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

    void dggev4f_(const char *jobvl, const char *jobvr, const int *n, double *A, const int *ldA, double *B, const int *ldB, double *alphar, double *alphai, double *beta, double *vl, const int *ldvl, double *vr, const int *ldvr, double *work, const int *lwork, int *info)
    {
        double work_opt = 0.0;
        int lwork_opt = 0;
        int *jpvt = NULL;
        double *tmp_work = NULL;

        if (*n > 0) {
            jpvt = (int *)malloc((size_t)(*n) * sizeof(int));
            memset(jpvt, 0, (size_t)(*n) * sizeof(int));
        }

        dggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alphar, alphai, beta, vl, *ldvl, vr, *ldvr, &work_opt, -1, jpvt, info);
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
            dggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alphar, alphai, beta, vl, *ldvl, vr, *ldvr, work, *lwork, jpvt, info);
        }
        else {
            tmp_work = (double *)malloc((size_t)std::max(1, lwork_opt) * sizeof(double));
            dggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alphar, alphai, beta, vl, *ldvl, vr, *ldvr, tmp_work, lwork_opt, jpvt, info);
            free(tmp_work);
        }

        free(jpvt);
    }

} // extern "C"

static int run_suite(const int *sizes, const int nsizes, const double thresh)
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

    double *a = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *b = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *s = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *t = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *q = (double *)malloc((size_t)ldq * nmax * sizeof(double));
    double *z = (double *)malloc((size_t)ldq * nmax * sizeof(double));
    double *qe = (double *)malloc((size_t)ldqe * nmax * sizeof(double));
    double *alphar = (double *)malloc((size_t)nmax * sizeof(double));
    double *alphai = (double *)malloc((size_t)nmax * sizeof(double));
    double *beta = (double *)malloc((size_t)nmax * sizeof(double));
    double *alphr1 = (double *)malloc((size_t)nmax * sizeof(double));
    double *alphi1 = (double *)malloc((size_t)nmax * sizeof(double));
    double *beta1 = (double *)malloc((size_t)nmax * sizeof(double));
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    double result[7];

    ddrgev3_(&nsizes, sizes, &ntypes, dotype, iseed, &thresh, &nounit, a, &lda, b, s, t, q, &ldq, z, qe, &ldqe, alphar, alphai, beta, alphr1, alphi1, beta1, work, &lwork, result, &info);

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
        double wopt = -1.0;
        int info = -999;
        int jpvt[8];
        dggev4("N", "N", 8, NULL, 8, NULL, 8, NULL, NULL, NULL, NULL, 1, NULL, 1, &wopt, -1, jpvt, &info);
        if (info != 0 || wopt < 1.0) {
            printf("FAIL: workspace query with NULL pointers (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
        dggev4("V", "V", 8, NULL, 8, NULL, 8, NULL, NULL, NULL, NULL, 8, NULL, 8, &wopt, -1, jpvt, &info);
        if (info != 0 || wopt < 1.0) {
            printf("FAIL: workspace query V/V with NULL alphai (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
    }

    // 2. Distinct leading dimensions (ldA != ldB != ldvl != ldvr)
    {
        const int n = 10;
        const int ldA = 13, ldB = 17, ldvl = 19, ldvr = 23;
        double *A0 = (double *)calloc((size_t)ldA * n, sizeof(double));
        double *B0 = (double *)calloc((size_t)ldB * n, sizeof(double));
        double *A = (double *)calloc((size_t)ldA * n, sizeof(double));
        double *B = (double *)calloc((size_t)ldB * n, sizeof(double));
        double *VL = (double *)calloc((size_t)ldvl * n, sizeof(double));
        double *VR = (double *)calloc((size_t)ldvr * n, sizeof(double));
        double ar[10], ai[10], be[10];
        int jpvt[10];
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                A0[c * ldA + r] = ((r + 1) * (c + 3) % 11) - 5.0;
                B0[c * ldB + r] = ((r * 3 + c + 1) % 7) - 3.0;
            }
            B0[c * ldB + c] += 10.0;
        }
        memcpy(A, A0, (size_t)ldA * n * sizeof(double));
        memcpy(B, B0, (size_t)ldB * n * sizeof(double));

        double wopt = 0.0;
        int info = 0;
        dggev4("V", "V", n, A, ldA, B, ldB, ar, ai, be, VL, ldvl, VR, ldvr, &wopt, -1, jpvt, &info);
        int lwork = std::max(100, (int)wopt);
        double *work = (double *)malloc((size_t)lwork * sizeof(double));
        dggev4("V", "V", n, A, ldA, B, ldB, ar, ai, be, VL, ldvl, VR, ldvr, work, lwork, jpvt, &info);

        double resL[2], resR[2];
        int tr = 1, fa = 0;
        dget52_(&tr, &n, A0, &ldA, B0, &ldB, VL, &ldvl, ar, ai, be, work, resL);
        dget52_(&fa, &n, A0, &ldA, B0, &ldB, VR, &ldvr, ar, ai, be, work, resR);
        if (info != 0 || resL[0] > 20.0 || resL[1] > 20.0 || resR[0] > 20.0 || resR[1] > 20.0) {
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

    // 3. Small-norm nonsingular B (scale-invariance of tol in dggprp)
    {
        const int n = 8;
        double A[64], B[64], ar[8], ai[8], be[8];
        int jpvt[8];
        memset(A, 0, sizeof(A));
        memset(B, 0, sizeof(B));
        for (int i = 0; i < n; i++) {
            A[i * n + i] = (double)(i + 1);
            B[i * n + i] = 1.0e-20;
        }
        double wopt = 0.0;
        int info = 0;
        dggev4("N", "N", n, A, n, B, n, ar, ai, be, NULL, 1, NULL, 1, &wopt, -1, jpvt, &info);
        int lwork = (int)wopt;
        double *work = (double *)malloc((size_t)lwork * sizeof(double));
        dggev4("N", "N", n, A, n, B, n, ar, ai, be, NULL, 1, NULL, 1, work, lwork, jpvt, &info);
        if (info != 0 || work[0] != 0.0) {
            printf("FAIL: small-norm B falsely deflated (info=%d, ninfinite=%.0f)\n", info, work[0]);
            failures++;
        }
        for (int i = 0; i < n; i++) {
            if (be[i] == 0.0) {
                printf("FAIL: small-norm B produced zero beta[%d]\n", i);
                failures++;
                break;
            }
        }
        free(work);
    }

    // 4. Argument validation checks
    {
        double a = 1.0, b = 1.0, ar = 0.0, ai = 0.0, be = 0.0, w = 0.0;
        int jpvt = 0, info = 0;
        dggev4("X", "N", 1, &a, 1, &b, 1, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &jpvt, &info);
        if (info != -1) {
            printf("FAIL: invalid jobvl info=%d\n", info);
            failures++;
        }
        dggev4("N", "X", 1, &a, 1, &b, 1, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &jpvt, &info);
        if (info != -2) {
            printf("FAIL: invalid jobvr info=%d\n", info);
            failures++;
        }
        dggev4("N", "N", -1, &a, 1, &b, 1, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &jpvt, &info);
        if (info != -3) {
            printf("FAIL: invalid n info=%d\n", info);
            failures++;
        }
        dggev4("N", "N", 2, &a, 1, &b, 2, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &jpvt, &info);
        if (info != -5) {
            printf("FAIL: invalid ldA info=%d\n", info);
            failures++;
        }
        dggev4("V", "N", 2, &a, 2, &b, 2, &ar, &ai, &be, &a, 1, NULL, 1, &w, -1, &jpvt, &info);
        if (info != -12) {
            printf("FAIL: invalid ldvl info=%d\n", info);
            failures++;
        }
    }

    if (failures == 0) {
        printf("\n All regression tests passed.\n");
    }
    return failures;
}

int main()
{
    // Exact sizes and threshold from Reference-LAPACK TESTING/dgg.in
    const int dgg_sizes[] = { 0, 1, 2, 3, 5, 10, 16 };
    printf("=== Running Reference-LAPACK DDRGEV3 (dgg.in sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20) ===\n");
    fflush(stdout);
    int info1 = run_suite(dgg_sizes, 7, 20.0);

    // Additional larger size (32) with standard threshold 20.0
    const int med_sizes[] = { 32 };
    printf("=== Running Reference-LAPACK DDRGEV3 (size: 32, thresh=20) ===\n");
    fflush(stdout);
    int info2 = run_suite(med_sizes, 1, 20.0);

    // Additional larger size (64) with threshold scaled proportionally to N (1.25 * N, matching 20.0 at N=16)
    const int large_sizes[] = { 64 };
    printf("=== Running Reference-LAPACK DDRGEV3 (size: 64, thresh=80) ===\n");
    fflush(stdout);
    int info3 = run_suite(large_sizes, 1, 80.0);

    int reg_fails = run_regression_tests();

    printf("\nSummary: %d LAPACK failures, %d LAPACK errors across %d tests, %d regression failures\n", g_total_fails, g_total_errs, g_total_runs, reg_fails);
    return (g_total_fails == 0 && g_total_errs == 0 && reg_fails == 0 && info1 == 0 && info2 == 0 && info3 == 0) ? 0 : 1;
}
