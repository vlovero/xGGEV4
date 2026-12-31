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

    void zdrges3_(const int *nsizes, const int *nn, const int *ntypes, const int *dotype, int *iseed, const double *thresh, const int *nounit, std::complex<double> *a, const int *lda, std::complex<double> *b, std::complex<double> *s, std::complex<double> *t, std::complex<double> *q, const int *ldq, std::complex<double> *z, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *work, const int *lwork, double *rwork, double *result, int *bwork, int *info);
    void zget51_(const int *itype, const int *n, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, const std::complex<double> *u, const int *ldu, const std::complex<double> *v, const int *ldv, std::complex<double> *work, double *rwork, double *result);
    int zlctes_(const std::complex<double> *z, const std::complex<double> *d);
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

    void zgs4ft_(const char *jobvsl, const char *jobvsr, const char *sort, zselctg_t selctg, const int *n, std::complex<double> *A, const int *ldA, std::complex<double> *B, const int *ldB, int *sdim, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *vsl, const int *ldvsl, std::complex<double> *vsr, const int *ldvsr, std::complex<double> *work, const int *lwork, double *rwork, int *bwork, int *info)
    {
        std::complex<double> work_opt(0.0, 0.0);
        int lwork_opt = 0;
        int *jpvt = NULL;
        std::complex<double> *tmp_work = NULL;

        if (*n > 0) {
            jpvt = (int *)malloc((size_t)(*n) * sizeof(int));
            memset(jpvt, 0, (size_t)(*n) * sizeof(int));
        }

        zgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alpha, beta, vsl, *ldvsl, vsr, *ldvsr, &work_opt, -1, rwork, bwork, jpvt, info);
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
            zgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alpha, beta, vsl, *ldvsl, vsr, *ldvsr, work, *lwork, rwork, bwork, jpvt, info);
        }
        else {
            tmp_work = (std::complex<double> *)malloc((size_t)std::max(1, lwork_opt) * sizeof(std::complex<double>));
            zgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alpha, beta, vsl, *ldvsl, vsr, *ldvsr, tmp_work, lwork_opt, rwork, bwork, jpvt, info);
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

    std::complex<double> *a = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *b = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *s = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *t = (std::complex<double> *)malloc((size_t)lda * nmax * sizeof(std::complex<double>));
    std::complex<double> *q = (std::complex<double> *)malloc((size_t)ldq * nmax * sizeof(std::complex<double>));
    std::complex<double> *z = (std::complex<double> *)malloc((size_t)ldq * nmax * sizeof(std::complex<double>));
    std::complex<double> *alpha = (std::complex<double> *)malloc((size_t)nmax * sizeof(std::complex<double>));
    std::complex<double> *beta = (std::complex<double> *)malloc((size_t)nmax * sizeof(std::complex<double>));
    std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
    double *rwork = (double *)malloc((size_t)std::max(1, 8 * nmax) * sizeof(double));
    int *bwork = (int *)malloc((size_t)nmax * sizeof(int));
    double result[13];

    zdrges3_(&nsizes, sizes, &ntypes, dotype, iseed, &thresh, &nounit, a, &lda, b, s, t, q, &ldq, z, alpha, beta, work, &lwork, rwork, result, bwork, &info);

    free(a);
    free(b);
    free(s);
    free(t);
    free(q);
    free(z);
    free(alpha);
    free(beta);
    free(work);
    free(rwork);
    free(bwork);

    return info;
}

static int run_regression_tests()
{
    int failures = 0;

    {
        std::complex<double> wopt(-1.0, 0.0);
        int info = -999, sdim = -1;
        zgges4("V", "V", "S", zlctes_, 8, NULL, 8, NULL, 8, &sdim, NULL, NULL, NULL, 8, NULL, 8, &wopt, -1, NULL, NULL, NULL, &info);
        if (info != 0 || wopt.real() < 1.0) {
            printf("FAIL: workspace query V/V/S (info=%d, wopt=%.1f)\n", info, wopt.real());
            failures++;
        }
    }

    {
        const int n = 12;
        const int ldA = 15, ldB = 17, ldvsl = 19, ldvsr = 23;
        std::complex<double> *A0 = (std::complex<double> *)calloc((size_t)ldA * n, sizeof(std::complex<double>));
        std::complex<double> *B0 = (std::complex<double> *)calloc((size_t)ldB * n, sizeof(std::complex<double>));
        std::complex<double> *A = (std::complex<double> *)calloc((size_t)ldA * n, sizeof(std::complex<double>));
        std::complex<double> *B = (std::complex<double> *)calloc((size_t)ldB * n, sizeof(std::complex<double>));
        std::complex<double> *VSL = (std::complex<double> *)calloc((size_t)ldvsl * n, sizeof(std::complex<double>));
        std::complex<double> *VSR = (std::complex<double> *)calloc((size_t)ldvsr * n, sizeof(std::complex<double>));
        std::complex<double> al[12], be[12];
        double rwork[96];
        int bwork[12], jpvt[12];
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                A0[c * ldA + r] = std::complex<double>(((r + 1) * (c + 3) % 11) - 5.0, ((r * 2 + c) % 7) - 3.0);
                B0[c * ldB + r] = std::complex<double>(((r * 3 + c + 1) % 7) - 3.0, ((r + c * 2) % 5) - 2.0);
            }
            B0[c * ldB + c] += std::complex<double>(10.0, 0.0);
        }
        memcpy(A, A0, (size_t)ldA * n * sizeof(std::complex<double>));
        memcpy(B, B0, (size_t)ldB * n * sizeof(std::complex<double>));

        std::complex<double> wopt(0.0, 0.0);
        int info = 0, sdim = 0;
        zgges4("V", "V", "S", zlctes_, n, A, ldA, B, ldB, &sdim, al, be, VSL, ldvsl, VSR, ldvsr, &wopt, -1, rwork, bwork, jpvt, &info);
        int lwork = std::max(2 * n * n, (int)wopt.real());
        std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
        zgges4("V", "V", "S", zlctes_, n, A, ldA, B, ldB, &sdim, al, be, VSL, ldvsl, VSR, ldvsr, work, lwork, rwork, bwork, jpvt, &info);

        double res1 = 0.0, res2 = 0.0, res3 = 0.0, res4 = 0.0;
        int itype1 = 1, itype3 = 3;
        zget51_(&itype1, &n, A0, &ldA, A, &ldA, VSL, &ldvsl, VSR, &ldvsr, work, rwork, &res1);
        zget51_(&itype1, &n, B0, &ldB, B, &ldB, VSL, &ldvsl, VSR, &ldvsr, work, rwork, &res2);
        zget51_(&itype3, &n, A0, &ldA, A, &ldA, VSL, &ldvsl, VSL, &ldvsl, work, rwork, &res3);
        zget51_(&itype3, &n, B0, &ldB, B, &ldB, VSR, &ldvsr, VSR, &ldvsr, work, rwork, &res4);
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
    const int zgg_sizes[] = { 0, 1, 2, 3, 5, 10, 16 };
    printf("=== Running Reference-LAPACK ZDRGES3 (zgg.in sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20) ===\n");
    fflush(stdout);
    int info1 = run_suite(zgg_sizes, 7, 20.0);

    const int med_sizes[] = { 32 };
    printf("=== Running Reference-LAPACK ZDRGES3 (size: 32, thresh=20) ===\n");
    fflush(stdout);
    int info2 = run_suite(med_sizes, 1, 20.0);

    const int large_sizes[] = { 64 };
    printf("=== Running Reference-LAPACK ZDRGES3 (size: 64, thresh=80) ===\n");
    fflush(stdout);
    int info3 = run_suite(large_sizes, 1, 80.0);

    int reg_fails = run_regression_tests();

    printf("\nSummary: %d LAPACK failures, %d LAPACK errors across %d tests, %d regression failures\n", g_total_fails, g_total_errs, g_total_runs, reg_fails);
    return (g_total_fails == 0 && g_total_errs == 0 && reg_fails == 0 && info1 == 0 && info2 == 0 && info3 == 0) ? 0 : 1;
}
