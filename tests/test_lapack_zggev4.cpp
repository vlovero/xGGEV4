#include "xggev4.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_total_fails = 0;
static int g_total_runs = 0;
static int g_total_errs = 0;

extern "C" {

    void zdrgev3_(const int *nsizes, const int *nn, const int *ntypes, const int *dotype, int *iseed, const double *thresh, const int *nounit, std::complex<double> *a, const int *lda, std::complex<double> *b, std::complex<double> *s, std::complex<double> *t, std::complex<double> *q, const int *ldq, std::complex<double> *z, std::complex<double> *qe, const int *ldqe, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *alpha1, std::complex<double> *beta1, std::complex<double> *work, const int *lwork, double *rwork, double *result, int *info);
    void zget52_(const int *left, const int *n, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, const std::complex<double> *e, const int *lde, const std::complex<double> *alpha, const std::complex<double> *beta, std::complex<double> *work, double *rwork, double *result);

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

    void zgv4ft_(const char *jobvl, const char *jobvr, const int *n, std::complex<double> *A, const int *ldA, std::complex<double> *B, const int *ldB, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *vl, const int *ldvl, std::complex<double> *vr, const int *ldvr, std::complex<double> *work, const int *lwork, double *rwork, int *info)
    {
        std::complex<double> work_opt(0.0, 0.0);
        int lwork_opt = 0;
        int *jpvt = NULL;
        std::complex<double> *tmp_work = NULL;

        if (*n > 0) {
            jpvt = (int *)malloc((size_t)(*n) * sizeof(int));
            memset(jpvt, 0, (size_t)(*n) * sizeof(int));
        }

        zggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alpha, beta, vl, *ldvl, vr, *ldvr, &work_opt, -1, rwork, jpvt, info);
        if (*info != 0) {
            free(jpvt);
            return;
        }

        if (*lwork == -1) {
            work[0] = work_opt;
            free(jpvt);
            return;
        }

        lwork_opt = (int)work_opt.real();
        if (*lwork >= lwork_opt) {
            zggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alpha, beta, vl, *ldvl, vr, *ldvr, work, *lwork, rwork, jpvt, info);
        }
        else {
            tmp_work = (std::complex<double> *)malloc((size_t)std::max(1, lwork_opt) * sizeof(std::complex<double>));
            zggev4(jobvl, jobvr, *n, A, *ldA, B, *ldB, alpha, beta, vl, *ldvl, vr, *ldvr, tmp_work, lwork_opt, rwork, jpvt, info);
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

    std::complex<double> *a = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *b = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *s = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *t = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *q = (std::complex<double> *)malloc((size_t)ldq * nmax * sizeof(std::complex<double>));
    std::complex<double> *z = (std::complex<double> *)malloc((size_t)ldq * nmax * sizeof(std::complex<double>));
    std::complex<double> *qe = (std::complex<double> *)malloc((size_t)ldqe * nmax * sizeof(std::complex<double>));
    std::complex<double> *alpha = (std::complex<double> *)malloc((size_t)nmax * sizeof(std::complex<double>));
    std::complex<double> *beta = (std::complex<double> *)malloc((size_t)nmax * sizeof(std::complex<double>));
    std::complex<double> *alpha1 = (std::complex<double> *)malloc((size_t)nmax * sizeof(std::complex<double>));
    std::complex<double> *beta1 = (std::complex<double> *)malloc((size_t)nmax * sizeof(std::complex<double>));
    std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
    double *rwork = (double *)malloc((size_t)(8 * nmax) * sizeof(double));
    double result[7];

    zdrgev3_(&nsizes, sizes, &ntypes, dotype, iseed, &thresh, &nounit, a, &lda, b, s, t, q, &ldq, z, qe, &ldqe, alpha, beta, alpha1, beta1, work, &lwork, rwork, result, &info);

    free(a);
    free(b);
    free(s);
    free(t);
    free(q);
    free(z);
    free(qe);
    free(alpha);
    free(beta);
    free(alpha1);
    free(beta1);
    free(work);
    free(rwork);

    return info;
}

static int run_regression_tests()
{
    int failures = 0;

    // 1. Workspace query with NULL pointers and ldvl = ldvr = 1
    {
        std::complex<double> wopt(-1.0, 0.0);
        double rwork[16];
        int info = -999;
        int jpvt[8];
        zggev4("N", "N", 8, NULL, 8, NULL, 8, NULL, NULL, NULL, 1, NULL, 1, &wopt, -1, rwork, jpvt, &info);
        if (info != 0 || wopt.real() < 1.0) {
            printf("FAIL: workspace query with NULL pointers (info=%d, wopt=%.1f)\n", info, wopt.real());
            failures++;
        }
        zggev4("V", "V", 8, NULL, 8, NULL, 8, NULL, NULL, NULL, 8, NULL, 8, &wopt, -1, rwork, jpvt, &info);
        if (info != 0 || wopt.real() < 1.0) {
            printf("FAIL: workspace query V/V with NULL alpha/beta (info=%d, wopt=%.1f)\n", info, wopt.real());
            failures++;
        }
    }

    // 2. Distinct leading dimensions
    {
        const int n = 10;
        const int ldA = 13, ldB = 17, ldvl = 19, ldvr = 23;
        std::complex<double> *A0 = (std::complex<double> *)calloc((size_t)ldA * n, sizeof(std::complex<double>));
        std::complex<double> *B0 = (std::complex<double> *)calloc((size_t)ldB * n, sizeof(std::complex<double>));
        std::complex<double> *A = (std::complex<double> *)calloc((size_t)ldA * n, sizeof(std::complex<double>));
        std::complex<double> *B = (std::complex<double> *)calloc((size_t)ldB * n, sizeof(std::complex<double>));
        std::complex<double> *VL = (std::complex<double> *)calloc((size_t)ldvl * n, sizeof(std::complex<double>));
        std::complex<double> *VR = (std::complex<double> *)calloc((size_t)ldvr * n, sizeof(std::complex<double>));
        std::complex<double> alpha[10], beta[10];
        double rwork[80];
        int jpvt[10];
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                A0[c * ldA + r] = std::complex<double>((double)(((r + 1) * (c + 3) % 11) - 5), (double)(((r + c) % 5) - 2));
                B0[c * ldB + r] = std::complex<double>((double)(((r * 3 + c + 1) % 7) - 3), (double)(((r * 2 + c) % 5) - 2));
            }
            B0[c * ldB + c] += std::complex<double>(10.0, 1.0);
        }
        memcpy(A, A0, (size_t)ldA * n * sizeof(std::complex<double>));
        memcpy(B, B0, (size_t)ldB * n * sizeof(std::complex<double>));

        std::complex<double> wopt(0.0, 0.0);
        int info = 0;
        zggev4("V", "V", n, A, ldA, B, ldB, alpha, beta, VL, ldvl, VR, ldvr, &wopt, -1, rwork, jpvt, &info);
        int lwork = std::max(100, (int)wopt.real());
        std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
        zggev4("V", "V", n, A, ldA, B, ldB, alpha, beta, VL, ldvl, VR, ldvr, work, lwork, rwork, jpvt, &info);

        double resL[2], resR[2];
        int tr = 1, fa = 0;
        zget52_(&tr, &n, A0, &ldA, B0, &ldB, VL, &ldvl, alpha, beta, work, rwork, resL);
        zget52_(&fa, &n, A0, &ldA, B0, &ldB, VR, &ldvr, alpha, beta, work, rwork, resR);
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

    // 3. Small-norm nonsingular B
    {
        const int n = 8;
        std::complex<double> A[64], B[64], alpha[8], beta[8];
        double rwork[64];
        int jpvt[8];
        memset(A, 0, sizeof(A));
        memset(B, 0, sizeof(B));
        for (int i = 0; i < n; i++) {
            A[i * n + i] = std::complex<double>((double)(i + 1), 0.5);
            B[i * n + i] = std::complex<double>(1.0e-20, 0.0);
        }
        std::complex<double> wopt(0.0, 0.0);
        int info = 0;
        zggev4("N", "N", n, A, n, B, n, alpha, beta, NULL, 1, NULL, 1, &wopt, -1, rwork, jpvt, &info);
        int lwork = (int)wopt.real();
        std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
        zggev4("N", "N", n, A, n, B, n, alpha, beta, NULL, 1, NULL, 1, work, lwork, rwork, jpvt, &info);
        if (info != 0 || work[0].real() != 0.0) {
            printf("FAIL: small-norm B falsely deflated (info=%d, ninfinite=%.0f)\n", info, work[0].real());
            failures++;
        }
        for (int i = 0; i < n; i++) {
            if (std::abs(beta[i]) == 0.0) {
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
    const int zgg_sizes[] = { 0, 1, 2, 3, 5, 10, 16 };
    printf("=== Running Reference-LAPACK ZDRGEV3 (zgg.in sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20) ===\n");
    fflush(stdout);
    int info1 = run_suite(zgg_sizes, 7, 20.0);

    const int med_sizes[] = { 32 };
    printf("=== Running Reference-LAPACK ZDRGEV3 (size: 32, thresh=40) ===\n");
    fflush(stdout);
    int info2 = run_suite(med_sizes, 1, 40.0);

    const int large_sizes[] = { 64 };
    printf("=== Running Reference-LAPACK ZDRGEV3 (size: 64, thresh=100) ===\n");
    fflush(stdout);
    int info3 = run_suite(large_sizes, 1, 100.0);

    int reg_fails = run_regression_tests();

    printf("\nSummary: %d LAPACK failures, %d LAPACK errors across %d tests, %d regression failures\n", g_total_fails, g_total_errs, g_total_runs, reg_fails);
    return (g_total_fails == 0 && g_total_errs == 0 && reg_fails == 0 && info1 == 0 && info2 == 0 && info3 == 0) ? 0 : 1;
}
