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

    void ddrges3_(const int *nsizes, const int *nn, const int *ntypes, const int *dotype, int *iseed, const double *thresh, const int *nounit, double *a, const int *lda, double *b, double *s, double *t, double *q, const int *ldq, double *z, double *alphar, double *alphai, double *beta, double *work, const int *lwork, double *result, int *bwork, int *info);
    void dget51_(const int *itype, const int *n, const double *a, const int *lda, const double *b, const int *ldb, const double *u, const int *ldu, const double *v, const int *ldv, double *work, double *result);
    int dlctes_(const double *ar, const double *ai, const double *b);
    void xlaenv_(const int *ispec, const int *nvalue);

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

    void dgges4f_(const char *jobvsl, const char *jobvsr, const char *sort, dselctg_t selctg, const int *n, double *A, const int *ldA, double *B, const int *ldB, int *sdim, double *alphar, double *alphai, double *beta, double *vsl, const int *ldvsl, double *vsr, const int *ldvsr, double *work, const int *lwork, int *bwork, int *info)
    {
        double work_opt = 0.0;
        int lwork_opt = 0;
        int *jpvt = NULL;
        double *tmp_work = NULL;

        if (*n > 0) {
            jpvt = (int *)malloc((size_t)(*n) * sizeof(int));
            memset(jpvt, 0, (size_t)(*n) * sizeof(int));
        }

        dgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alphar, alphai, beta, vsl, *ldvsl, vsr, *ldvsr, &work_opt, -1, bwork, jpvt, info);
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
            dgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alphar, alphai, beta, vsl, *ldvsl, vsr, *ldvsr, work, *lwork, bwork, jpvt, info);
        }
        else {
            tmp_work = (double *)malloc((size_t)std::max(1, lwork_opt) * sizeof(double));
            dgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alphar, alphai, beta, vsl, *ldvsl, vsr, *ldvsr, tmp_work, lwork_opt, bwork, jpvt, info);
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
    int lwork = std::max(1, 132 * nmax * nmax);

    double *a = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *b = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *s = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *t = (double *)malloc((size_t)lda * nmax * sizeof(double));
    double *q = (double *)malloc((size_t)ldq * nmax * sizeof(double));
    double *z = (double *)malloc((size_t)ldq * nmax * sizeof(double));
    double *alphar = (double *)malloc((size_t)nmax * sizeof(double));
    double *alphai = (double *)malloc((size_t)nmax * sizeof(double));
    double *beta = (double *)malloc((size_t)nmax * sizeof(double));
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *bwork = (int *)malloc((size_t)nmax * sizeof(int));
    double result[13];

    ddrges3_(&nsizes, sizes, &ntypes, dotype, iseed, &thresh, &nounit, a, &lda, b, s, t, q, &ldq, z, alphar, alphai, beta, work, &lwork, result, bwork, &info);

    free(a);
    free(b);
    free(s);
    free(t);
    free(q);
    free(z);
    free(alphar);
    free(alphai);
    free(beta);
    free(work);
    free(bwork);

    return info;
}

static int run_regression_tests()
{
    int failures = 0;

    // 1. Workspace query with NULL pointers
    {
        double wopt = -1.0;
        int info = -999, sdim = -1;
        int jpvt[8];
        dgges4("N", "N", "N", NULL, 8, NULL, 8, NULL, 8, &sdim, NULL, NULL, NULL, NULL, 1, NULL, 1, &wopt, -1, NULL, jpvt, &info);
        if (info != 0 || wopt < 1.0) {
            printf("FAIL: workspace query N/N/N (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
        dgges4("V", "V", "S", dlctes_, 8, NULL, 8, NULL, 8, &sdim, NULL, NULL, NULL, NULL, 8, NULL, 8, &wopt, -1, NULL, jpvt, &info);
        if (info != 0 || wopt < 1.0) {
            printf("FAIL: workspace query V/V/S (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
    }

    // 2. Distinct leading dimensions + SORT='S' verified via dget51_
    {
        const int n = 12;
        const int ldA = 15, ldB = 17, ldvsl = 19, ldvsr = 23;
        double *A0 = (double *)calloc((size_t)ldA * n, sizeof(double));
        double *B0 = (double *)calloc((size_t)ldB * n, sizeof(double));
        double *A = (double *)calloc((size_t)ldA * n, sizeof(double));
        double *B = (double *)calloc((size_t)ldB * n, sizeof(double));
        double *VSL = (double *)calloc((size_t)ldvsl * n, sizeof(double));
        double *VSR = (double *)calloc((size_t)ldvsr * n, sizeof(double));
        double ar[12], ai[12], be[12];
        int bwork[12] = { 0 };
        int jpvt[12] = { 0 };
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                A0[c * ldA + r] = ((r + 1) * (c + 3) % 17) - 8.0;
                B0[c * ldB + r] = ((r * 3 + c + 1) % 13) - 6.0;
            }
            A0[c * ldA + c] += 1.5;
            B0[c * ldB + c] += 10.0;
        }
        memcpy(A, A0, (size_t)ldA * n * sizeof(double));
        memcpy(B, B0, (size_t)ldB * n * sizeof(double));

        double wopt = 0.0;
        int info = 0, sdim = 0;
        dgges4("V", "V", "S", dlctes_, n, A, ldA, B, ldB, &sdim, ar, ai, be, VSL, ldvsl, VSR, ldvsr, &wopt, -1, bwork, jpvt, &info);
        int lwork = std::max(2 * n * n, (int)wopt);
        double *work = (double *)malloc((size_t)lwork * sizeof(double));
        dgges4("V", "V", "S", dlctes_, n, A, ldA, B, ldB, &sdim, ar, ai, be, VSL, ldvsl, VSR, ldvsr, work, lwork, bwork, jpvt, &info);

        double res1 = 0.0, res2 = 0.0, res3 = 0.0, res4 = 0.0;
        int itype1 = 1, itype3 = 3;
        dget51_(&itype1, &n, A0, &ldA, A, &ldA, VSL, &ldvsl, VSR, &ldvsr, work, &res1);
        dget51_(&itype1, &n, B0, &ldB, B, &ldB, VSL, &ldvsl, VSR, &ldvsr, work, &res2);
        dget51_(&itype3, &n, A0, &ldA, A, &ldA, VSL, &ldvsl, VSL, &ldvsl, work, &res3);
        dget51_(&itype3, &n, B0, &ldB, B, &ldB, VSR, &ldvsr, VSR, &ldvsr, work, &res4);
        if (info != 0 || res1 > 20.0 || res2 > 20.0 || res3 > 20.0 || res4 > 20.0) {
            printf("FAIL: distinct leading dims (info=%d, res=(%.2f,%.2f,%.2f,%.2f))\n", info, res1, res2, res3, res4);
            failures++;
        }
        free(A0);
        free(B0);
        free(A);
        free(B);
        free(VSL);
        free(VSR);
        free(work);
    }

    // 3. Argument validation
    {
        double a = 1.0, b = 1.0, ar = 0.0, ai = 0.0, be = 0.0, w = 0.0;
        int bw = 0, jpvt = 0, sdim = 0, info = 0;
        dgges4("X", "N", "N", NULL, 1, &a, 1, &b, 1, &sdim, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &bw, &jpvt, &info);
        if (info != -1) {
            printf("FAIL: invalid jobvsl info=%d\n", info);
            failures++;
        }
        dgges4("N", "X", "N", NULL, 1, &a, 1, &b, 1, &sdim, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &bw, &jpvt, &info);
        if (info != -2) {
            printf("FAIL: invalid jobvsr info=%d\n", info);
            failures++;
        }
        dgges4("N", "N", "X", NULL, 1, &a, 1, &b, 1, &sdim, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &bw, &jpvt, &info);
        if (info != -3) {
            printf("FAIL: invalid sort info=%d\n", info);
            failures++;
        }
        dgges4("N", "N", "N", NULL, -1, &a, 1, &b, 1, &sdim, &ar, &ai, &be, NULL, 1, NULL, 1, &w, -1, &bw, &jpvt, &info);
        if (info != -5) {
            printf("FAIL: invalid n info=%d\n", info);
            failures++;
        }
        dgges4("V", "N", "N", NULL, 2, &a, 2, &b, 2, &sdim, &ar, &ai, &be, &a, 1, NULL, 1, &w, -1, &bw, &jpvt, &info);
        if (info != -15) {
            printf("FAIL: invalid ldvsl info=%d\n", info);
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
    const int xla_specs[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 17 };
    const int xla_vals[] = { 32, 2, 2, 1, 2, 2, 1, 2, 25, 10, 12, 13, 2, 10 };
    for (int i = 0; i < 14; i++) {
        xlaenv_(&xla_specs[i], &xla_vals[i]);
    }
    const int dgg_sizes[] = { 0, 1, 2, 3, 5, 10, 16 };
    printf("=== Running Reference-LAPACK DDRGES3 (dgg.in sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20) ===\n");
    fflush(stdout);
    int info1 = run_suite(dgg_sizes, 7, 20.0);

    const int med_sizes[] = { 32 };
    printf("=== Running Reference-LAPACK DDRGES3 (size: 32, thresh=20) ===\n");
    fflush(stdout);
    int info2 = run_suite(med_sizes, 1, 20.0);

    const int large_sizes[] = { 64 };
    printf("=== Running Reference-LAPACK DDRGES3 (size: 64, thresh=80) ===\n");
    fflush(stdout);
    int info3 = run_suite(large_sizes, 1, 80.0);

    // Restore standard LAPACK NMIN=75 before regression tests (ddrges3_ sets NMIN=10, NW=12)
    const int ispec_nmin = 12;
    const int nmin_default = 75;
    xlaenv_(&ispec_nmin, &nmin_default);

    int reg_fails = run_regression_tests();

    printf("\nSummary: %d LAPACK failures, %d LAPACK errors across %d tests, %d regression failures\n", g_total_fails, g_total_errs, g_total_runs, reg_fails);
    return (g_total_fails == 0 && g_total_errs == 0 && reg_fails == 0 && info1 == 0 && info2 == 0 && info3 == 0) ? 0 : 1;
}
