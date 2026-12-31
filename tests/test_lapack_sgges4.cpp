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

    void sdrges3_(const int *nsizes, const int *nn, const int *ntypes, const int *dotype, int *iseed, const float *thresh, const int *nounit, float *a, const int *lda, float *b, float *s, float *t, float *q, const int *ldq, float *z, float *alphar, float *alphai, float *beta, float *work, const int *lwork, float *result, int *bwork, int *info);
    void sget51_(const int *itype, const int *n, const float *a, const int *lda, const float *b, const int *ldb, const float *u, const int *ldu, const float *v, const int *ldv, float *work, float *result);
    int slctes_(const float *ar, const float *ai, const float *b);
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

    void sgges4f_(const char *jobvsl, const char *jobvsr, const char *sort, sselctg_t selctg, const int *n, float *A, const int *ldA, float *B, const int *ldB, int *sdim, float *alphar, float *alphai, float *beta, float *vsl, const int *ldvsl, float *vsr, const int *ldvsr, float *work, const int *lwork, int *bwork, int *info)
    {
        float work_opt = 0.0f;
        int lwork_opt = 0;
        int *jpvt = NULL;
        float *tmp_work = NULL;

        if (*n > 0) {
            jpvt = (int *)malloc((size_t)(*n) * sizeof(int));
            memset(jpvt, 0, (size_t)(*n) * sizeof(int));
        }

        sgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alphar, alphai, beta, vsl, *ldvsl, vsr, *ldvsr, &work_opt, -1, bwork, jpvt, info);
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
            sgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alphar, alphai, beta, vsl, *ldvsl, vsr, *ldvsr, work, *lwork, bwork, jpvt, info);
        }
        else {
            tmp_work = (float *)malloc((size_t)std::max(1, lwork_opt) * sizeof(float));
            sgges4(jobvsl, jobvsr, sort, selctg, *n, A, *ldA, B, *ldB, sdim, alphar, alphai, beta, vsl, *ldvsl, vsr, *ldvsr, tmp_work, lwork_opt, bwork, jpvt, info);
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
    int lwork = std::max(1, 132 * nmax * nmax);

    float *a = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *b = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *s = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *t = (float *)malloc((size_t)lda * nmax * sizeof(float));
    float *q = (float *)malloc((size_t)ldq * nmax * sizeof(float));
    float *z = (float *)malloc((size_t)ldq * nmax * sizeof(float));
    float *alphar = (float *)malloc((size_t)nmax * sizeof(float));
    float *alphai = (float *)malloc((size_t)nmax * sizeof(float));
    float *beta = (float *)malloc((size_t)nmax * sizeof(float));
    float *work = (float *)malloc((size_t)lwork * sizeof(float));
    int *bwork = (int *)malloc((size_t)nmax * sizeof(int));
    float result[13];

    sdrges3_(&nsizes, sizes, &ntypes, dotype, iseed, &thresh, &nounit, a, &lda, b, s, t, q, &ldq, z, alphar, alphai, beta, work, &lwork, result, bwork, &info);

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

    {
        float wopt = -1.0f;
        int info = -999, sdim = -1;
        int jpvt[8];
        sgges4("V", "V", "S", slctes_, 8, NULL, 8, NULL, 8, &sdim, NULL, NULL, NULL, NULL, 8, NULL, 8, &wopt, -1, NULL, jpvt, &info);
        if (info != 0 || wopt < 1.0f) {
            printf("FAIL: workspace query V/V/S (info=%d, wopt=%.1f)\n", info, wopt);
            failures++;
        }
    }

    {
        const int n = 12;
        const int ldA = 15, ldB = 17, ldvsl = 19, ldvsr = 23;
        float *A0 = (float *)calloc((size_t)ldA * n, sizeof(float));
        float *B0 = (float *)calloc((size_t)ldB * n, sizeof(float));
        float *A = (float *)calloc((size_t)ldA * n, sizeof(float));
        float *B = (float *)calloc((size_t)ldB * n, sizeof(float));
        float *VSL = (float *)calloc((size_t)ldvsl * n, sizeof(float));
        float *VSR = (float *)calloc((size_t)ldvsr * n, sizeof(float));
        float ar[12], ai[12], be[12];
        int bwork[12], jpvt[12];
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
        int info = 0, sdim = 0;
        sgges4("V", "V", "S", slctes_, n, A, ldA, B, ldB, &sdim, ar, ai, be, VSL, ldvsl, VSR, ldvsr, &wopt, -1, bwork, jpvt, &info);
        int lwork = std::max(2 * n * n, (int)wopt);
        float *work = (float *)malloc((size_t)lwork * sizeof(float));
        sgges4("V", "V", "S", slctes_, n, A, ldA, B, ldB, &sdim, ar, ai, be, VSL, ldvsl, VSR, ldvsr, work, lwork, bwork, jpvt, &info);

        float res1 = 0.0f, res2 = 0.0f, res3 = 0.0f, res4 = 0.0f;
        int itype1 = 1, itype3 = 3;
        sget51_(&itype1, &n, A0, &ldA, A, &ldA, VSL, &ldvsl, VSR, &ldvsr, work, &res1);
        sget51_(&itype1, &n, B0, &ldB, B, &ldB, VSL, &ldvsl, VSR, &ldvsr, work, &res2);
        sget51_(&itype3, &n, A0, &ldA, A, &ldA, VSL, &ldvsl, VSL, &ldvsl, work, &res3);
        sget51_(&itype3, &n, B0, &ldB, B, &ldB, VSR, &ldvsr, VSR, &ldvsr, work, &res4);
        if (info != 0 || res1 > 20.0f || res2 > 20.0f || res3 > 20.0f || res4 > 20.0f) {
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
    const int sgg_sizes[] = { 0, 1, 2, 3, 5, 10, 16 };
    printf("=== Running Reference-LAPACK SDRGES3 (sgg.in sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20) ===\n");
    fflush(stdout);
    int info1 = run_suite(sgg_sizes, 7, 20.0f);

    const int med_sizes[] = { 32 };
    printf("=== Running Reference-LAPACK SDRGES3 (size: 32, thresh=20) ===\n");
    fflush(stdout);
    int info2 = run_suite(med_sizes, 1, 20.0f);

    const int large_sizes[] = { 64 };
    printf("=== Running Reference-LAPACK SDRGES3 (size: 64, thresh=80) ===\n");
    fflush(stdout);
    int info3 = run_suite(large_sizes, 1, 80.0f);

    // Restore standard LAPACK NMIN=75 before regression tests (sdrges3_ sets NMIN=10, NW=12)
    const int ispec_nmin = 12;
    const int nmin_default = 75;
    xlaenv_(&ispec_nmin, &nmin_default);

    int reg_fails = run_regression_tests();

    printf("\nSummary: %d LAPACK failures, %d LAPACK errors across %d tests, %d regression failures\n", g_total_fails, g_total_errs, g_total_runs, reg_fails);
    return (g_total_fails == 0 && g_total_errs == 0 && reg_fails == 0 && info1 == 0 && info2 == 0 && info3 == 0) ? 0 : 1;
}
