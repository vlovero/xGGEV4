#include "xggev4.h"
#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
    void dget51_(const int *itype, const int *n, const double *a, const int *lda, const double *b, const int *ldb, const double *u, const int *ldu, const double *v, const int *ldv, double *work, double *result);
    void sget51_(const int *itype, const int *n, const float *a, const int *lda, const float *b, const int *ldb, const float *u, const int *ldu, const float *v, const int *ldv, float *work, float *result);
    void zget51_(const int *itype, const int *n, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, const std::complex<double> *u, const int *ldu, const std::complex<double> *v, const int *ldv, std::complex<double> *work, double *rwork, double *result);
    void cget51_(const int *itype, const int *n, const std::complex<float> *a, const int *lda, const std::complex<float> *b, const int *ldb, const std::complex<float> *u, const int *ldu, const std::complex<float> *v, const int *ldv, std::complex<float> *work, float *rwork, float *result);

    void dtgsen_(const int *ijob, const int *wantq, const int *wantz, const int *select, const int *n, double *a, const int *lda, double *b, const int *ldb, double *alphar, double *alphai, double *beta, double *q, const int *ldq, double *z, const int *ldz, int *m, double *pl, double *pr, double *dif, double *work, const int *lwork, int *iwork, const int *liwork, int *info);
    void ztgsen_(const int *ijob, const int *wantq, const int *wantz, const int *select, const int *n, std::complex<double> *a, const int *lda, std::complex<double> *b, const int *ldb, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *q, const int *ldq, std::complex<double> *z, const int *ldz, int *m, double *pl, double *pr, double *dif, std::complex<double> *work, const int *lwork, int *iwork, const int *liwork, int *info);
    void xlaenv_(const int *ispec, const int *nvalue);
}

enum SelectPattern
{
    PAT_EMPTY = 0,
    PAT_FULL = 1,
    PAT_PREFIX = 2,
    PAT_SUFFIX = 3,
    PAT_ALTERNATING = 4,
    PAT_SPARSE = 5,
    PAT_RANDOM_HALF = 6,
    PAT_COUNT = 7
};

static unsigned int next_lcg(unsigned int *state)
{
    *state = (*state) * 1664525u + 1013904223u;
    return *state;
}

static double rand_unit_d(unsigned int *state)
{
    return ((double)(next_lcg(state) & 0x00FFFFFFu) / (double)0x01000000u) * 2.0 - 1.0;
}

static void fill_pattern(const int pattern, const int n, int *select, unsigned int *rng)
{
    memset(select, 0, (size_t)n * sizeof(int));
    if (pattern == PAT_FULL) {
        for (int i = 0; i < n; i++) {
            select[i] = 1;
        }
    }
    else if (pattern == PAT_PREFIX) {
        for (int i = 0; i < n / 2; i++) {
            select[i] = 1;
        }
    }
    else if (pattern == PAT_SUFFIX) {
        for (int i = n / 2; i < n; i++) {
            select[i] = 1;
        }
    }
    else if (pattern == PAT_ALTERNATING) {
        for (int i = 0; i < n; i++) {
            select[i] = (i % 2 == 1) ? 1 : 0;
        }
    }
    else if (pattern == PAT_SPARSE) {
        for (int i = 0; i < n; i += std::max(1, n / 7)) {
            select[i] = 1;
        }
    }
    else if (pattern == PAT_RANDOM_HALF) {
        for (int i = 0; i < n; i++) {
            select[i] = (next_lcg(rng) & 1u) ? 1 : 0;
        }
    }
}

static int test_dtgsen3_cases()
{
    int failures = 0;
    unsigned int rng = 42u;
    const int sizes[] = { 0, 1, 5, 16, 64, 150, 220 };
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    for (int si = 0; si < nsizes; si++) {
        const int n = sizes[si];
        const int ldA = std::max(1, n + 3);
        const int ldB = std::max(1, n + 5);
        const int ldQ = std::max(1, n + 2);
        const int ldZ = std::max(1, n + 4);

        double *A0 = (double *)calloc((size_t)ldA * std::max(1, n), sizeof(double));
        double *B0 = (double *)calloc((size_t)ldB * std::max(1, n), sizeof(double));
        double *S0 = (double *)calloc((size_t)ldA * std::max(1, n), sizeof(double));
        double *T0 = (double *)calloc((size_t)ldB * std::max(1, n), sizeof(double));
        double *Q0 = (double *)calloc((size_t)ldQ * std::max(1, n), sizeof(double));
        double *Z0 = (double *)calloc((size_t)ldZ * std::max(1, n), sizeof(double));
        double *ar = (double *)calloc((size_t)std::max(1, n), sizeof(double));
        double *ai = (double *)calloc((size_t)std::max(1, n), sizeof(double));
        double *be = (double *)calloc((size_t)std::max(1, n), sizeof(double));
        int *jpvt = (int *)calloc((size_t)std::max(1, n), sizeof(int));
        int *bwork = (int *)calloc((size_t)std::max(1, n), sizeof(int));

        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                A0[i + j * ldA] = rand_unit_d(&rng);
                B0[i + j * ldB] = rand_unit_d(&rng);
            }
            B0[j + j * ldB] += 2.0;
        }
        memcpy(S0, A0, (size_t)ldA * std::max(1, n) * sizeof(double));
        memcpy(T0, B0, (size_t)ldB * std::max(1, n) * sizeof(double));

        double wopt = 0.0;
        int info = 0, sdim = 0;
        dgges4("V", "V", "N", NULL, n, S0, ldA, T0, ldB, &sdim, ar, ai, be, Q0, ldQ, Z0, ldZ, &wopt, -1, bwork, jpvt, &info);
        int lwork_ges = std::max(1, (int)wopt);
        double *work_ges = (double *)malloc((size_t)lwork_ges * sizeof(double));
        dgges4("V", "V", "N", NULL, n, S0, ldA, T0, ldB, &sdim, ar, ai, be, Q0, ldQ, Z0, ldZ, work_ges, lwork_ges, bwork, jpvt, &info);
        free(work_ges);

        if (info != 0) {
            printf("FAIL: dtgsen3 setup dgges4 failed for n=%d (info=%d)\n", n, info);
            failures++;
        }

        double *S = (double *)malloc((size_t)ldA * std::max(1, n) * sizeof(double));
        double *T = (double *)malloc((size_t)ldB * std::max(1, n) * sizeof(double));
        double *Q = (double *)malloc((size_t)ldQ * std::max(1, n) * sizeof(double));
        double *Z = (double *)malloc((size_t)ldZ * std::max(1, n) * sizeof(double));
        int *sel = (int *)calloc((size_t)std::max(1, n), sizeof(int));

        for (int pat = 0; pat < PAT_COUNT; pat++) {
            fill_pattern(pat, n, sel, &rng);
            memcpy(S, S0, (size_t)ldA * std::max(1, n) * sizeof(double));
            memcpy(T, T0, (size_t)ldB * std::max(1, n) * sizeof(double));
            memcpy(Q, Q0, (size_t)ldQ * std::max(1, n) * sizeof(double));
            memcpy(Z, Z0, (size_t)ldZ * std::max(1, n) * sizeof(double));

            int m = 0, iwork_opt = 0;
            double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
            dtgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, ldA, T, ldB, ar, ai, be, Q, ldQ, Z, ldZ, &m, &pl, &pr, dif, &wopt, -1, &iwork_opt, -1, &info);
            int lwork = std::max(2 * n * n + 1, (int)wopt);
            int liwork = std::max(1, iwork_opt);
            double *work = (double *)malloc((size_t)lwork * sizeof(double));
            int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

            dtgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, ldA, T, ldB, ar, ai, be, Q, ldQ, Z, ldZ, &m, &pl, &pr, dif, work, lwork, iwork, liwork, &info);

            if (info != 0) {
                printf("FAIL: dtgsen3 n=%d pat=%d info=%d\n", n, pat, info);
                failures++;
            }
            else if (n > 0) {
                double res1 = 0.0, res2 = 0.0, res3 = 0.0, res4 = 0.0;
                int itype1 = 1, itype3 = 3;
                dget51_(&itype1, &n, A0, &ldA, S, &ldA, Q, &ldQ, Z, &ldZ, work, &res1);
                dget51_(&itype1, &n, B0, &ldB, T, &ldB, Q, &ldQ, Z, &ldZ, work, &res2);
                dget51_(&itype3, &n, A0, &ldA, S, &ldA, Q, &ldQ, Q, &ldQ, work, &res3);
                dget51_(&itype3, &n, B0, &ldB, T, &ldB, Z, &ldZ, Z, &ldZ, work, &res4);
                const double thresh = (n >= 128) ? 80.0 : 30.0;
                if (res1 > thresh || res2 > thresh || res3 > thresh || res4 > thresh) {
                    printf("FAIL: dtgsen3 n=%d pat=%d res=(%.2f,%.2f,%.2f,%.2f)\n", n, pat, res1, res2, res3, res4);
                    failures++;
                }
                // Check strict upper quasi-triangular S and upper triangular T
                for (int j = 0; j < n; j++) {
                    for (int i = j + 2; i < n; i++) {
                        if (S[i + j * ldA] != 0.0) {
                            printf("FAIL: dtgsen3 n=%d pat=%d S(%d,%d)=%.3e != 0\n", n, pat, i, j, S[i + j * ldA]);
                            failures++;
                            break;
                        }
                    }
                    for (int i = j + 1; i < n; i++) {
                        if (T[i + j * ldB] != 0.0) {
                            printf("FAIL: dtgsen3 n=%d pat=%d T(%d,%d)=%.3e != 0\n", n, pat, i, j, T[i + j * ldB]);
                            failures++;
                            break;
                        }
                    }
                }
            }
            free(work);
            free(iwork);
        }

        // Cross-check IJOB = 0..5 against OpenBLAS dtgsen_ on n = 16
        if (n == 16) {
            fill_pattern(PAT_ALTERNATING, n, sel, &rng);
            for (int ijob = TGSEN_REORDER_ONLY; ijob <= TGSEN_COND_AND_DIF_ONE; ijob++) {
                double *S1 = (double *)malloc((size_t)ldA * n * sizeof(double));
                double *T1 = (double *)malloc((size_t)ldB * n * sizeof(double));
                double *Q1 = (double *)malloc((size_t)ldQ * n * sizeof(double));
                double *Z1 = (double *)malloc((size_t)ldZ * n * sizeof(double));
                memcpy(S, S0, (size_t)ldA * n * sizeof(double));
                memcpy(T, T0, (size_t)ldB * n * sizeof(double));
                memcpy(Q, Q0, (size_t)ldQ * n * sizeof(double));
                memcpy(Z, Z0, (size_t)ldZ * n * sizeof(double));
                memcpy(S1, S0, (size_t)ldA * n * sizeof(double));
                memcpy(T1, T0, (size_t)ldB * n * sizeof(double));
                memcpy(Q1, Q0, (size_t)ldQ * n * sizeof(double));
                memcpy(Z1, Z0, (size_t)ldZ * n * sizeof(double));

                int m3 = 0, m_ref = 0, iw_opt = 0, info3 = 0, info_ref = 0;
                double pl3 = 0.0, pr3 = 0.0, dif3[2] = { 0.0, 0.0 };
                double pl_ref = 0.0, pr_ref = 0.0, dif_ref[2] = { 0.0, 0.0 };
                dtgsen3(ijob, true, true, sel, n, S, ldA, T, ldB, ar, ai, be, Q, ldQ, Z, ldZ, &m3, &pl3, &pr3, dif3, &wopt, -1, &iw_opt, -1, &info3);
                int lw = std::max(4 * n * n + 100, (int)wopt);
                int liw = std::max(4 * n * n + 100, iw_opt);
                double *wk = (double *)malloc((size_t)lw * sizeof(double));
                int *iwk = (int *)malloc((size_t)liw * sizeof(int));

                dtgsen3(ijob, true, true, sel, n, S, ldA, T, ldB, ar, ai, be, Q, ldQ, Z, ldZ, &m3, &pl3, &pr3, dif3, wk, lw, iwk, liw, &info3);
                int iwant = 1;
                dtgsen_(&ijob, &iwant, &iwant, sel, &n, S1, &ldA, T1, &ldB, ar, ai, be, Q1, &ldQ, Z1, &ldZ, &m_ref, &pl_ref, &pr_ref, dif_ref, wk, &lw, iwk, &liw, &info_ref);

                if (info3 != info_ref || m3 != m_ref) {
                    printf("FAIL: dtgsen3 ijob=%d mismatch info=(%d,%d) m=(%d,%d)\n", ijob, info3, info_ref, m3, m_ref);
                    failures++;
                }
                if (ijob == TGSEN_COND_EIG || ijob == TGSEN_COND_AND_DIF_FROB || ijob == TGSEN_COND_AND_DIF_ONE) {
                    if (std::abs(pl3 - pl_ref) > 1e-10 || std::abs(pr3 - pr_ref) > 1e-10) {
                        printf("FAIL: dtgsen3 ijob=%d pl=(%.6e,%.6e) pr=(%.6e,%.6e)\n", ijob, pl3, pl_ref, pr3, pr_ref);
                        failures++;
                    }
                }
                if (ijob == TGSEN_DIF_FROB || ijob == TGSEN_COND_AND_DIF_FROB || ijob == TGSEN_DIF_ONE || ijob == TGSEN_COND_AND_DIF_ONE) {
                    if (std::abs(dif3[0] - dif_ref[0]) > 1e-8 * std::max(1.0, dif_ref[0]) || std::abs(dif3[1] - dif_ref[1]) > 1e-8 * std::max(1.0, dif_ref[1])) {
                        printf("FAIL: dtgsen3 ijob=%d dif0=(%.6e,%.6e) dif1=(%.6e,%.6e)\n", ijob, dif3[0], dif_ref[0], dif3[1], dif_ref[1]);
                        failures++;
                    }
                }

                free(S1);
                free(T1);
                free(Q1);
                free(Z1);
                free(wk);
                free(iwk);
            }
        }

        // Dynamic lwork fallback test on n = 150 (minimal lwork -> unblocked fallback)
        if (n == 150) {
            fill_pattern(PAT_RANDOM_HALF, n, sel, &rng);
            memcpy(S, S0, (size_t)ldA * n * sizeof(double));
            memcpy(T, T0, (size_t)ldB * n * sizeof(double));
            memcpy(Q, Q0, (size_t)ldQ * n * sizeof(double));
            memcpy(Z, Z0, (size_t)ldZ * n * sizeof(double));
            int lw_min = 4 * n + 16;
            double *wk = (double *)malloc((size_t)std::max(lw_min, 2 * n * n) * sizeof(double));
            int iwk[1] = { 0 };
            int m = 0;
            double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
            dtgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, ldA, T, ldB, ar, ai, be, Q, ldQ, Z, ldZ, &m, &pl, &pr, dif, wk, lw_min, iwk, 1, &info);
            double res1 = 0.0, res2 = 0.0;
            int itype1 = 1;
            dget51_(&itype1, &n, A0, &ldA, S, &ldA, Q, &ldQ, Z, &ldZ, wk, &res1);
            dget51_(&itype1, &n, B0, &ldB, T, &ldB, Q, &ldQ, Z, &ldZ, wk, &res2);
            if (info != 0 || res1 > 80.0 || res2 > 80.0) {
                printf("FAIL: dtgsen3 minimal-lwork fallback n=%d info=%d res=(%.2f,%.2f)\n", n, info, res1, res2);
                failures++;
            }
            free(wk);
        }

        free(A0);
        free(B0);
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
        free(jpvt);
        free(bwork);
        free(sel);
    }

    return failures;
}

static int test_ztgsen3_cases()
{
    int failures = 0;
    unsigned int rng = 123u;
    const int sizes[] = { 0, 1, 5, 16, 150 };
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    for (int si = 0; si < nsizes; si++) {
        const int n = sizes[si];
        const int ldA = std::max(1, n + 2);
        const int ldB = std::max(1, n + 3);
        const int ldQ = std::max(1, n + 1);
        const int ldZ = std::max(1, n + 4);

        std::complex<double> *A0 = (std::complex<double> *)calloc((size_t)ldA * std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *B0 = (std::complex<double> *)calloc((size_t)ldB * std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *S0 = (std::complex<double> *)calloc((size_t)ldA * std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *T0 = (std::complex<double> *)calloc((size_t)ldB * std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *Q0 = (std::complex<double> *)calloc((size_t)ldQ * std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *Z0 = (std::complex<double> *)calloc((size_t)ldZ * std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *al = (std::complex<double> *)calloc((size_t)std::max(1, n), sizeof(std::complex<double>));
        std::complex<double> *be = (std::complex<double> *)calloc((size_t)std::max(1, n), sizeof(std::complex<double>));
        double *rwork = (double *)calloc((size_t)std::max(1, 8 * n), sizeof(double));
        int *jpvt = (int *)calloc((size_t)std::max(1, n), sizeof(int));
        int *bwork = (int *)calloc((size_t)std::max(1, n), sizeof(int));

        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                A0[i + j * ldA] = std::complex<double>(rand_unit_d(&rng), rand_unit_d(&rng));
                B0[i + j * ldB] = std::complex<double>(rand_unit_d(&rng), rand_unit_d(&rng));
            }
            B0[j + j * ldB] += std::complex<double>(2.0, 0.0);
        }
        memcpy(S0, A0, (size_t)ldA * std::max(1, n) * sizeof(std::complex<double>));
        memcpy(T0, B0, (size_t)ldB * std::max(1, n) * sizeof(std::complex<double>));

        std::complex<double> wopt(0.0, 0.0);
        int info = 0, sdim = 0;
        zgges4("V", "V", "N", NULL, n, S0, ldA, T0, ldB, &sdim, al, be, Q0, ldQ, Z0, ldZ, &wopt, -1, rwork, bwork, jpvt, &info);
        int lwork_ges = std::max(1, (int)wopt.real());
        std::complex<double> *work_ges = (std::complex<double> *)malloc((size_t)lwork_ges * sizeof(std::complex<double>));
        zgges4("V", "V", "N", NULL, n, S0, ldA, T0, ldB, &sdim, al, be, Q0, ldQ, Z0, ldZ, work_ges, lwork_ges, rwork, bwork, jpvt, &info);
        free(work_ges);

        std::complex<double> *S = (std::complex<double> *)malloc((size_t)ldA * std::max(1, n) * sizeof(std::complex<double>));
        std::complex<double> *T = (std::complex<double> *)malloc((size_t)ldB * std::max(1, n) * sizeof(std::complex<double>));
        std::complex<double> *Q = (std::complex<double> *)malloc((size_t)ldQ * std::max(1, n) * sizeof(std::complex<double>));
        std::complex<double> *Z = (std::complex<double> *)malloc((size_t)ldZ * std::max(1, n) * sizeof(std::complex<double>));
        int *sel = (int *)calloc((size_t)std::max(1, n), sizeof(int));

        for (int pat = 0; pat < PAT_COUNT; pat++) {
            fill_pattern(pat, n, sel, &rng);
            memcpy(S, S0, (size_t)ldA * std::max(1, n) * sizeof(std::complex<double>));
            memcpy(T, T0, (size_t)ldB * std::max(1, n) * sizeof(std::complex<double>));
            memcpy(Q, Q0, (size_t)ldQ * std::max(1, n) * sizeof(std::complex<double>));
            memcpy(Z, Z0, (size_t)ldZ * std::max(1, n) * sizeof(std::complex<double>));

            int m = 0, iwork_opt = 0;
            double pl = 0.0, pr = 0.0, dif[2] = { 0.0, 0.0 };
            ztgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, ldA, T, ldB, al, be, Q, ldQ, Z, ldZ, &m, &pl, &pr, dif, &wopt, -1, &iwork_opt, -1, &info);
            int lwork = std::max(2 * n * n + 1, (int)wopt.real());
            int liwork = std::max(1, iwork_opt);
            std::complex<double> *work = (std::complex<double> *)malloc((size_t)lwork * sizeof(std::complex<double>));
            int *iwork = (int *)malloc((size_t)liwork * sizeof(int));

            ztgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, ldA, T, ldB, al, be, Q, ldQ, Z, ldZ, &m, &pl, &pr, dif, work, lwork, iwork, liwork, &info);

            if (info != 0) {
                printf("FAIL: ztgsen3 n=%d pat=%d info=%d\n", n, pat, info);
                failures++;
            }
            else if (n > 0) {
                double res1 = 0.0, res2 = 0.0, res3 = 0.0, res4 = 0.0;
                int itype1 = 1, itype3 = 3;
                zget51_(&itype1, &n, A0, &ldA, S, &ldA, Q, &ldQ, Z, &ldZ, work, rwork, &res1);
                zget51_(&itype1, &n, B0, &ldB, T, &ldB, Q, &ldQ, Z, &ldZ, work, rwork, &res2);
                zget51_(&itype3, &n, A0, &ldA, S, &ldA, Q, &ldQ, Q, &ldQ, work, rwork, &res3);
                zget51_(&itype3, &n, B0, &ldB, T, &ldB, Z, &ldZ, Z, &ldZ, work, rwork, &res4);
                const double thresh = (n >= 128) ? 80.0 : 30.0;
                if (res1 > thresh || res2 > thresh || res3 > thresh || res4 > thresh) {
                    printf("FAIL: ztgsen3 n=%d pat=%d res=(%.2f,%.2f,%.2f,%.2f)\n", n, pat, res1, res2, res3, res4);
                    failures++;
                }
            }
            free(work);
            free(iwork);
        }

        // Cross-check IJOB = 0..5 against OpenBLAS ztgsen_ on n = 16
        if (n == 16) {
            fill_pattern(PAT_ALTERNATING, n, sel, &rng);
            for (int ijob = TGSEN_REORDER_ONLY; ijob <= TGSEN_COND_AND_DIF_ONE; ijob++) {
                std::complex<double> *S1 = (std::complex<double> *)malloc((size_t)ldA * n * sizeof(std::complex<double>));
                std::complex<double> *T1 = (std::complex<double> *)malloc((size_t)ldB * n * sizeof(std::complex<double>));
                std::complex<double> *Q1 = (std::complex<double> *)malloc((size_t)ldQ * n * sizeof(std::complex<double>));
                std::complex<double> *Z1 = (std::complex<double> *)malloc((size_t)ldZ * n * sizeof(std::complex<double>));
                memcpy(S, S0, (size_t)ldA * n * sizeof(std::complex<double>));
                memcpy(T, T0, (size_t)ldB * n * sizeof(std::complex<double>));
                memcpy(Q, Q0, (size_t)ldQ * n * sizeof(std::complex<double>));
                memcpy(Z, Z0, (size_t)ldZ * n * sizeof(std::complex<double>));
                memcpy(S1, S0, (size_t)ldA * n * sizeof(std::complex<double>));
                memcpy(T1, T0, (size_t)ldB * n * sizeof(std::complex<double>));
                memcpy(Q1, Q0, (size_t)ldQ * n * sizeof(std::complex<double>));
                memcpy(Z1, Z0, (size_t)ldZ * n * sizeof(std::complex<double>));

                int m3 = 0, m_ref = 0, iw_opt = 0, info3 = 0, info_ref = 0;
                double pl3 = 0.0, pr3 = 0.0, dif3[2] = { 0.0, 0.0 };
                double pl_ref = 0.0, pr_ref = 0.0, dif_ref[2] = { 0.0, 0.0 };
                ztgsen3(ijob, true, true, sel, n, S, ldA, T, ldB, al, be, Q, ldQ, Z, ldZ, &m3, &pl3, &pr3, dif3, &wopt, -1, &iw_opt, -1, &info3);
                int lw = std::max(4 * n * n + 100, (int)wopt.real());
                int liw = std::max(4 * n * n + 100, iw_opt);
                std::complex<double> *wk = (std::complex<double> *)malloc((size_t)lw * sizeof(std::complex<double>));
                int *iwk = (int *)malloc((size_t)liw * sizeof(int));

                ztgsen3(ijob, true, true, sel, n, S, ldA, T, ldB, al, be, Q, ldQ, Z, ldZ, &m3, &pl3, &pr3, dif3, wk, lw, iwk, liw, &info3);
                int iwant = 1;
                ztgsen_(&ijob, &iwant, &iwant, sel, &n, S1, &ldA, T1, &ldB, al, be, Q1, &ldQ, Z1, &ldZ, &m_ref, &pl_ref, &pr_ref, dif_ref, wk, &lw, iwk, &liw, &info_ref);

                if (info3 != info_ref || m3 != m_ref) {
                    printf("FAIL: ztgsen3 ijob=%d mismatch info=(%d,%d) m=(%d,%d)\n", ijob, info3, info_ref, m3, m_ref);
                    failures++;
                }
                if (ijob == TGSEN_COND_EIG || ijob == TGSEN_COND_AND_DIF_FROB || ijob == TGSEN_COND_AND_DIF_ONE) {
                    if (std::abs(pl3 - pl_ref) > 1e-10 || std::abs(pr3 - pr_ref) > 1e-10) {
                        printf("FAIL: ztgsen3 ijob=%d pl=(%.6e,%.6e) pr=(%.6e,%.6e)\n", ijob, pl3, pl_ref, pr3, pr_ref);
                        failures++;
                    }
                }
                if (ijob == TGSEN_DIF_FROB || ijob == TGSEN_COND_AND_DIF_FROB) {
                    if (std::abs(dif3[0] - dif_ref[0]) > 1e-8 * std::max(1.0, dif_ref[0]) || std::abs(dif3[1] - dif_ref[1]) > 1e-8 * std::max(1.0, dif_ref[1])) {
                        printf("FAIL: ztgsen3 ijob=%d dif0=(%.6e,%.6e) dif1=(%.6e,%.6e)\n", ijob, dif3[0], dif_ref[0], dif3[1], dif_ref[1]);
                        failures++;
                    }
                }
                if (ijob == TGSEN_DIF_ONE || ijob == TGSEN_COND_AND_DIF_ONE) {
                    // Note: Reference-LAPACK ztgsen.f has a known bug in KASE=2 of Difl (swapped B, B(I,I)),
                    // so compare dif0 tightly against ztgsen_ and verify dif1 is positive and comparable to dif_ref[1].
                    if (std::abs(dif3[0] - dif_ref[0]) > 1e-8 * std::max(1.0, dif_ref[0]) || !(dif3[1] > 0.0) || dif3[1] > 10.0 * dif_ref[1] || dif_ref[1] > 10.0 * dif3[1]) {
                        printf("FAIL: ztgsen3 ijob=%d dif0=(%.6e,%.6e) dif1=(%.6e,%.6e)\n", ijob, dif3[0], dif_ref[0], dif3[1], dif_ref[1]);
                        failures++;
                    }
                }

                free(S1);
                free(T1);
                free(Q1);
                free(Z1);
                free(wk);
                free(iwk);
            }
        }

        free(A0);
        free(B0);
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
        free(rwork);
        free(jpvt);
        free(bwork);
        free(sel);
    }

    return failures;
}

static int test_stgsen3_and_ctgsen3_multiwindow()
{
    int failures = 0;
    unsigned int rng = 999u;
    const int n = 150;

    // Single real stgsen3
    {
        float *A0 = (float *)calloc((size_t)n * n, sizeof(float));
        float *B0 = (float *)calloc((size_t)n * n, sizeof(float));
        float *S = (float *)calloc((size_t)n * n, sizeof(float));
        float *T = (float *)calloc((size_t)n * n, sizeof(float));
        float *Q = (float *)calloc((size_t)n * n, sizeof(float));
        float *Z = (float *)calloc((size_t)n * n, sizeof(float));
        float *ar = (float *)calloc((size_t)n, sizeof(float));
        float *ai = (float *)calloc((size_t)n, sizeof(float));
        float *be = (float *)calloc((size_t)n, sizeof(float));
        int *sel = (int *)calloc((size_t)n, sizeof(int));
        int *jpvt = (int *)calloc((size_t)n, sizeof(int));
        int *bwork = (int *)calloc((size_t)n, sizeof(int));

        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                A0[i + j * n] = (float)rand_unit_d(&rng);
                B0[i + j * n] = (float)rand_unit_d(&rng);
            }
            B0[j + j * n] += 2.0f;
        }
        memcpy(S, A0, (size_t)n * n * sizeof(float));
        memcpy(T, B0, (size_t)n * n * sizeof(float));

        float wopt = 0.0f;
        int info = 0, sdim = 0;
        sgges4("V", "V", "N", NULL, n, S, n, T, n, &sdim, ar, ai, be, Q, n, Z, n, &wopt, -1, bwork, jpvt, &info);
        int lwork = std::max(2 * n * n, (int)wopt);
        float *work = (float *)malloc((size_t)lwork * sizeof(float));
        sgges4("V", "V", "N", NULL, n, S, n, T, n, &sdim, ar, ai, be, Q, n, Z, n, work, lwork, bwork, jpvt, &info);

        fill_pattern(PAT_RANDOM_HALF, n, sel, &rng);
        int m = 0, iwk[1] = { 0 };
        float pl = 0.0f, pr = 0.0f, dif[2] = { 0.0f, 0.0f };
        stgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, n, T, n, ar, ai, be, Q, n, Z, n, &m, &pl, &pr, dif, work, lwork, iwk, 1, &info);

        float res1 = 0.0f, res2 = 0.0f, res3 = 0.0f, res4 = 0.0f;
        int itype1 = 1, itype3 = 3;
        sget51_(&itype1, &n, A0, &n, S, &n, Q, &n, Z, &n, work, &res1);
        sget51_(&itype1, &n, B0, &n, T, &n, Q, &n, Z, &n, work, &res2);
        sget51_(&itype3, &n, A0, &n, S, &n, Q, &n, Q, &n, work, &res3);
        sget51_(&itype3, &n, B0, &n, T, &n, Z, &n, Z, &n, work, &res4);
        if (info != 0 || res1 > 80.0f || res2 > 80.0f || res3 > 80.0f || res4 > 80.0f) {
            printf("FAIL: stgsen3 multi-window n=%d info=%d res=(%.2f,%.2f,%.2f,%.2f)\n", n, info, res1, res2, res3, res4);
            failures++;
        }

        free(A0);
        free(B0);
        free(S);
        free(T);
        free(Q);
        free(Z);
        free(ar);
        free(ai);
        free(be);
        free(sel);
        free(jpvt);
        free(bwork);
        free(work);
    }

    // Single complex ctgsen3
    {
        std::complex<float> *A0 = (std::complex<float> *)calloc((size_t)n * n, sizeof(std::complex<float>));
        std::complex<float> *B0 = (std::complex<float> *)calloc((size_t)n * n, sizeof(std::complex<float>));
        std::complex<float> *S = (std::complex<float> *)calloc((size_t)n * n, sizeof(std::complex<float>));
        std::complex<float> *T = (std::complex<float> *)calloc((size_t)n * n, sizeof(std::complex<float>));
        std::complex<float> *Q = (std::complex<float> *)calloc((size_t)n * n, sizeof(std::complex<float>));
        std::complex<float> *Z = (std::complex<float> *)calloc((size_t)n * n, sizeof(std::complex<float>));
        std::complex<float> *al = (std::complex<float> *)calloc((size_t)n, sizeof(std::complex<float>));
        std::complex<float> *be = (std::complex<float> *)calloc((size_t)n, sizeof(std::complex<float>));
        float *rwork = (float *)calloc((size_t)(8 * n), sizeof(float));
        int *sel = (int *)calloc((size_t)n, sizeof(int));
        int *jpvt = (int *)calloc((size_t)n, sizeof(int));
        int *bwork = (int *)calloc((size_t)n, sizeof(int));

        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                A0[i + j * n] = std::complex<float>((float)rand_unit_d(&rng), (float)rand_unit_d(&rng));
                B0[i + j * n] = std::complex<float>((float)rand_unit_d(&rng), (float)rand_unit_d(&rng));
            }
            B0[j + j * n] += std::complex<float>(2.0f, 0.0f);
        }
        memcpy(S, A0, (size_t)n * n * sizeof(std::complex<float>));
        memcpy(T, B0, (size_t)n * n * sizeof(std::complex<float>));

        std::complex<float> wopt(0.0f, 0.0f);
        int info = 0, sdim = 0;
        cgges4("V", "V", "N", NULL, n, S, n, T, n, &sdim, al, be, Q, n, Z, n, &wopt, -1, rwork, bwork, jpvt, &info);
        int lwork = std::max(2 * n * n, (int)wopt.real());
        std::complex<float> *work = (std::complex<float> *)malloc((size_t)lwork * sizeof(std::complex<float>));
        cgges4("V", "V", "N", NULL, n, S, n, T, n, &sdim, al, be, Q, n, Z, n, work, lwork, rwork, bwork, jpvt, &info);

        fill_pattern(PAT_RANDOM_HALF, n, sel, &rng);
        int m = 0, iwk[1] = { 0 };
        float pl = 0.0f, pr = 0.0f, dif[2] = { 0.0f, 0.0f };
        ctgsen3(TGSEN_REORDER_ONLY, true, true, sel, n, S, n, T, n, al, be, Q, n, Z, n, &m, &pl, &pr, dif, work, lwork, iwk, 1, &info);

        float res1 = 0.0f, res2 = 0.0f, res3 = 0.0f, res4 = 0.0f;
        int itype1 = 1, itype3 = 3;
        cget51_(&itype1, &n, A0, &n, S, &n, Q, &n, Z, &n, work, rwork, &res1);
        cget51_(&itype1, &n, B0, &n, T, &n, Q, &n, Z, &n, work, rwork, &res2);
        cget51_(&itype3, &n, A0, &n, S, &n, Q, &n, Q, &n, work, rwork, &res3);
        cget51_(&itype3, &n, B0, &n, T, &n, Z, &n, Z, &n, work, rwork, &res4);
        if (info != 0 || res1 > 80.0f || res2 > 80.0f || res3 > 80.0f || res4 > 80.0f) {
            printf("FAIL: ctgsen3 multi-window n=%d info=%d res=(%.2f,%.2f,%.2f,%.2f)\n", n, info, res1, res2, res3, res4);
            failures++;
        }

        free(A0);
        free(B0);
        free(S);
        free(T);
        free(Q);
        free(Z);
        free(al);
        free(be);
        free(rwork);
        free(sel);
        free(jpvt);
        free(bwork);
        free(work);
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
    int failures = 0;
    printf("=== Running dtgsen3 unit tests ===\n");
    failures += test_dtgsen3_cases();
    printf("=== Running ztgsen3 unit tests ===\n");
    failures += test_ztgsen3_cases();
    printf("=== Running stgsen3 & ctgsen3 multi-window unit tests ===\n");
    failures += test_stgsen3_and_ctgsen3_multiwindow();

    if (failures == 0) {
        printf("\nAll xtgsen3 unit tests PASSED.\n");
    }
    else {
        printf("\nxtgsen3 unit tests FAILED with %d failures.\n", failures);
    }
    return (failures == 0) ? 0 : 1;
}
