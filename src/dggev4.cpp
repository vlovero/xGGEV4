#include "tgevc3.h"
#include "xggev4.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

// void dtgevc3(char side, char howmny, const int *select, int n, const double *S, int lds, const double *P, int ldp, const double *alphar, const double *alphai, const double *beta, double *VL, int ldvl, double *VR, int ldvr, int mm, int *m, double *work, int lwork, int *info);
// void stgevc3(char side, char howmny, const int *select, int n, const float *S, int lds, const float *P, int ldp, const float *alphar, const float *alphai, const float *beta, RP(float) VL, int ldvl, RP(float) VR, int ldvr, int mm, int *m, RP(float) work, int lwork, int *info);
// void ztgevc3(char side, char howmny, const int *select, int n, const std::complex<double> *S, int lds, const std::complex<double> *P, int ldp, const std::complex<double> *alpha, const std::complex<double> *beta, RP(std::complex<double>) VL, int ldvl, RP(std::complex<double>) VR, int ldvr, int mm, int *m, RP(std::complex<double>) work, int lwork, int *info);
// void ctgevc3(char side, char howmny, const int *select, int n, const std::complex<float> *S, int lds, const std::complex<float> *P, int ldp, const std::complex<float> *alpha, const std::complex<float> *beta, RP(std::complex<float>) VL, int ldvl, RP(std::complex<float>) VR, int ldvr, int mm, int *m, RP(std::complex<float>) work, int lwork, int *info);

extern "C" {
    double dlange_(const char *norm, const int *m, const int *n, const double *A, const int *ldA, double *work);
    void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *, const double *, const int *, const double *, double *, const int *);
    void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag, const int *m, const int *n, const double *alpha, const double *A, const int *lda, double *B, const int *ldb);
    void dgehrd_(const int *n, const int *ilo, const int *ihi, double *A, const int *lda, double *tau, double *work, const int *lwork, int *info);
    void dormhr_(const char *side, const char *trans, const int *m, const int *n, const int *ilo, const int *ihi, const double *A, const int *lda, const double *tau, double *C, const int *ldc, double *work, const int *lwork, int *info);
    void dorghr_(const int *n, const int *ilo, const int *ihi, double *A, const int *lda, const double *tau, double *work, const int *lwork, int *info);
    void dgerqf_(const int *m, const int *n, double *A, const int *lda, double *tau, double *work, const int *lwork, int *info);
    void dormrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const double *A, const int *lda, const double *tau, double *C, const int *ldc, double *work, const int *lwork, int *info);
    void dgeqrf_(const int *m, const int *n, double *A, const int *lda, double *tau, double *work, const int *lwork, int *info);
    void dormqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const double *A, const int *lda, const double *tau, double *C, const int *ldc, double *work, const int *lwork, int *info);
    void dorgqr_(const int *m, const int *n, const int *k, double *A, const int *lda, const double *tau, double *work, const int *lwork, int *info);
    void dgeqp3_(const int32_t *m, const int32_t *n, double *A, const int32_t *lda, int32_t *JPVT, double *tau, double *work, const int32_t *lwork, int32_t *info);
    void dlapmr_(const int32_t *forwrd, const int32_t *m, const int32_t *n, double *X, const int32_t *ldx, int32_t *K);
    void dggbal_(const char *job, const int *n, double *A, const int *ldA, double *B, const int *ldB, int *ilo, int *ihi, double *lscale, double *rscale, double *work, int *info);
    void dlascl_(const char *type, const int *kl, const int *ku, const double *cfrom, const double *cto, const int *m, const int *n, double *A, const int *lda, int *info);
    void dlaqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, double *A, const int *lda, double *B, const int *ldb, double *alphar, double *alphai, double *beta, double *Q, const int *ldq, double *Z, const int *ldz, double *work, const int *lwork, const int *rec, int *info);
}

void dgemm(const char *transa, const char *transb, const int nrow_op_a, const int ncol_op_b, const int nrow_op_b, const double alpha, const double *a, const int lda, const double *b, const int ldb, const double beta, double *c, const int ldc)
{
    dgemm_(transa, transb, &nrow_op_a, &ncol_op_b, &nrow_op_b, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}


double dlange(const char *norm, const int m, const int n, const double *A, const int ldA, double *work)
{
    return dlange_(norm, &m, &n, A, &ldA, work);
}

void dlapmr(const int32_t forwrd, const int32_t m, const int32_t n, double *X, const int32_t ldx, int32_t *K)
{
    dlapmr_(&forwrd, &m, &n, X, &ldx, K);
}

void dlaqz0(const char *job, const char *compq, const char *compz, const int n, const int ilo, const int ihi, double *A, const int lda, double *B, const int ldb, double *alphar, double *alphai, double *beta, double *Q, const int ldq, double *Z, const int ldz, double *work, const int lwork, const int rec, int *info)
{
    dlaqz0_(job, compq, compz, &n, &ilo, &ihi, A, &lda, B, &ldb, alphar, alphai, beta, Q, &ldq, Z, &ldz, work, &lwork, &rec, info);
}

void dggbal(const char *job, const int n, double *A, const int ldA, double *B, const int ldB, int *ilo, int *ihi, double *lscale, double *rscale, double *work, int *info)
{
    dggbal_(job, &n, A, &ldA, B, &ldB, ilo, ihi, lscale, rscale, work, info);
}

void dlascl(const char *type, const int kl, const int ku, const double cfrom, const double cto, const int m, const int n, double *A, const int lda, int *info)
{
    dlascl_(type, &kl, &ku, &cfrom, &cto, &m, &n, A, &lda, info);
}

void dorgqr(const int m, const int n, const int k, double *A, const int lda, const double *tau, double *work, const int lwork, int *info)
{
    dorgqr_(&m, &n, &k, A, &lda, tau, work, &lwork, info);
}

void dorghr(const int n, const int ilo, const int ihi, double *A, const int lda, const double *tau, double *work, const int lwork, int *info)
{
    dorghr_(&n, &ilo, &ihi, A, &lda, tau, work, &lwork, info);
}

void dgeqp3(const int32_t m, const int32_t n, double *A, const int32_t lda, int32_t *JPVT, double *tau, double *work, const int32_t lwork, int32_t *info)
{
    dgeqp3_(&m, &n, A, &lda, JPVT, tau, work, &lwork, info);
}

void dgehrd(const int n, const int ilo, const int ihi, double *A, const int lda, double *tau, double *work, const int lwork, int *info)
{
    dgehrd_(&n, &ilo, &ihi, A, &lda, tau, work, &lwork, info);
}

void dormhr(const char *side, const char *trans, const int m, const int n, const int ilo, const int ihi, const double *A, const int lda, const double *tau, double *C, const int ldc, double *work, const int lwork, int *info)
{
    dormhr_(side, trans, &m, &n, &ilo, &ihi, A, &lda, tau, C, &ldc, work, &lwork, info);
}

void dgeqrf(const int m, const int n, double *A, const int lda, double *tau, double *work, const int lwork, int *info)
{
    dgeqrf_(&m, &n, A, &lda, tau, work, &lwork, info);
}

void dormqr(const char *side, const char *trans, const int m, const int n, const int k, const double *A, const int lda, const double *tau, double *C, const int ldc, double *work, const int lwork, int *info)
{
    dormqr_(side, trans, &m, &n, &k, A, &lda, tau, C, &ldc, work, &lwork, info);
}

void dgerqf(const int m, const int n, double *A, const int lda, double *tau, double *work, const int lwork, int *info)
{
    dgerqf_(&m, &n, A, &lda, tau, work, &lwork, info);
}

void dormrq(const char *side, const char *trans, const int m, const int n, const int k, const double *A, const int lda, const double *tau, double *C, const int ldc, double *work, const int lwork, int *info)
{
    dormrq_(side, trans, &m, &n, &k, A, &lda, tau, C, &ldc, work, &lwork, info);
}

void dtrsm(const char *side, const char *uplo, const char *transa, const char *diag, const int m, const int n, const double alpha, const double *A, const int lda, double *B, const int ldb)
{
    dtrsm_(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb);
}


// not perfect but more cache optimized inplace transpose for square martices
void dlatrn(const ptrdiff_t n, double *A, const ptrdiff_t ldA)
{
    constexpr ptrdiff_t block_size = 8;
    double buff1[block_size * block_size];
    double temp;
    ptrdiff_t i, j, ii, jj, nn, r, m1, m2, k, kk;

    if (n <= 1) {
        return;
    }
    else if (n <= block_size) {
        for (i = 0; i < n; i++) {
            for (j = i + 1; j < n; j++) {
                temp = A[i * ldA + j];
                A[i * ldA + j] = A[j * ldA + i];
                A[j * ldA + i] = temp;
            }
        }
        return;
    }
    // num_threads = 1;

    r = n % block_size;
    nn = n - r;

    // size of matrix is divisible by block size
    if (r == 0) {
        for (i = 0; i < nn; i += block_size) {
            // transpose along main diagonal
            for (ii = i, k = 0; ii < i + block_size; ii++, k++) {
                for (jj = i + k + 1; jj < i + block_size; jj++) {
                    temp = A[ii * ldA + jj];
                    A[ii * ldA + jj] = A[jj * ldA + ii];
                    A[jj * ldA + ii] = temp;
                }
            }
            // do out of place transposes on non-overlapping blocks
            for (j = i + block_size; j < nn; j += block_size) {
                for (ii = i, k = 0; ii < i + block_size; ii++, k++) {
                    for (jj = j, kk = 0; jj < j + block_size; jj++, kk++) {
                        buff1[kk * block_size + k] = A[ii * ldA + jj];
                    }
                }
                for (ii = i; ii < i + block_size; ii++) {
                    for (jj = j; jj < j + block_size; jj++) {
                        A[ii * ldA + jj] = A[jj * ldA + ii];
                    }
                }
                for (jj = j, kk = 0; jj < j + block_size; jj++, kk++) {
                    for (ii = i, k = 0; ii < i + block_size; ii++, k++) {
                        A[jj * ldA + ii] = buff1[kk * block_size + k];
                    }
                }
            }
        }
        return;
    }

    // when size is not aligned with block size
    // combine remainder with block size, then
    // split that larger block into two smaller
    // blocks that are less optimal but still more
    // cache efficient than unblocked code

    m1 = (r + block_size) / 2;
    m2 = block_size - m1 + r;

    // transpose first diagonal
    for (i = 0; i < m1; i++) {
        for (j = i + 1; j < m1; j++) {
            temp = A[i * ldA + j];
            A[i * ldA + j] = A[j * ldA + i];
            A[j * ldA + i] = temp;
        }
    }

    // transpose corners
    for (i = 0; i < m1; i++) {
        for (j = 0; j < m2; j++) {
            buff1[j * m1 + i] = A[i * ldA + j + m1];
        }
    }
    for (i = 0; i < m2; i++) {
        for (j = 0; j < m1; j++) {
            A[j * ldA + i + m1] = A[(m1 + i) * ldA + j];
        }
    }
    for (j = 0; j < m2; j++) {
        for (i = 0; i < m1; i++) {
            A[(j + m1) * ldA + i] = buff1[j * m1 + i];
        }
    }

    // transpose second diagonal
    for (i = m1; i < m1 + m2; i++) {
        for (j = i + 1; j < m1 + m2; j++) {
            temp = A[i * ldA + j];
            A[i * ldA + j] = A[j * ldA + i];
            A[j * ldA + i] = temp;
        }
    }

    for (j = m1 + m2; j < n; j += block_size) {
        // top blocks
        for (i = 0; i < m1; i++) {
            for (jj = 0; jj < block_size; jj++) {
                buff1[jj * m1 + i] = A[i * ldA + jj + j];
            }
        }
        for (i = 0; i < block_size; i++) {
            for (jj = 0; jj < m1; jj++) {
                A[jj * ldA + i + j] = A[(j + i) * ldA + jj];
            }
        }
        for (jj = 0; jj < block_size; jj++) {
            for (i = 0; i < m1; i++) {
                A[(jj + j) * ldA + i] = buff1[jj * m1 + i];
            }
        }

        // lower blocks
        for (ii = 0; ii < m2; ii++) {
            for (jj = 0; jj < block_size; jj++) {
                buff1[jj * m2 + ii] = A[(m1 + ii) * ldA + jj + j];
            }
        }
        for (ii = 0; ii < block_size; ii++) {
            for (jj = 0; jj < m2; jj++) {
                A[(m1 + jj) * ldA + j + ii] = A[(j + ii) * ldA + m1 + jj];
            }
        }
        for (jj = 0; jj < block_size; jj++) {
            for (ii = 0; ii < m2; ii++) {
                A[(j + jj) * ldA + m1 + ii] = buff1[jj * m2 + ii];
            }
        }
    }

    return dlatrn(n - m1 - m2, &A[(m1 + m2) * ldA + (m1 + m2)], ldA);
}

// routine to reverse (R)ows, (C)olumns, or (B)oth
void dlarev(const char *which, const ptrdiff_t n, double *A, ptrdiff_t ldA)
{
    double *col1;
    double *col2;
    double a, b, c, d;
    bool odd;
    ptrdiff_t i, j, n2;

    if (*which == 'B') {
        n2 = n / 2;
        odd = n & 1;
        for (i = 0; i < n2; i++) {
            col1 = &A[i * ldA];
            col2 = &A[(n - 1 - i) * ldA];
            for (j = 0; j < n2; j++) {
                a = col1[j];
                b = col2[j];
                c = col1[n - 1 - j];
                d = col2[n - 1 - j];
                col1[j] = d;
                col2[j] = c;
                col1[n - 1 - j] = b;
                col2[n - 1 - j] = a;
            }
            if (odd) {
                std::swap(col1[n2], col2[n2]);
            }
        }
        if (odd) {
            i = n2;
            col1 = &A[i * ldA];
            for (j = 0; j < n2; j++) {
                std::swap(col1[j], col1[n - 1 - j]);
            }
        }
    }
    else if (*which == 'R') {
        for (i = 0; i < n; i++) {
            for (j = 0; j < (n / 2); j++) {
                std::swap(A[i * ldA + j], A[i * ldA + (n - 1 - j)]);
            }
        }
    }
    else if (*which == 'C') {
        for (i = 0; i < (n / 2); i++) {
            for (j = 0; j < n; j++) {
                std::swap(A[i * ldA + j], A[(n - 1 - i) * ldA + j]);
            }
        }
    }
}

// RRRQ step of preprocessing for xGGEV4
void dggprp(const bool wantq, const bool wantz, const int n, double *A, const int ldA, double *B, const int ldB, double *Q, const int ldQ, double *Z, const int ldZ, double *work, const int lwork, int *jpvt, int *info)
{
    double tol, normb, dummy[1];
    int ierr, workneeded;
    ptrdiff_t i, j;

    *info = 0;
    workneeded = 0;
    if (n > 0) {
        dgeqp3(n, n, B, ldB, jpvt, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        dormqr("R", "N", n, n, n, B, ldB, NULL, A, ldA, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        if (wantz) {
            dorgqr(n, n, n, Z, ldZ, NULL, dummy, -1, &ierr);
            workneeded = std::max(workneeded, (int)*dummy);
        }
        workneeded += n;
    }
    workneeded = std::max(workneeded, 2);
    if (lwork == -1) {
        *info = 0;
        *work = workneeded;
        return;
    }
    if (lwork < workneeded) {
        *info = -13;
        return;
    }
    if (n == 0) {
        work[0] = 0.0;
        work[1] = 0.0;
        return;
    }

    normb = dlange("F", n, n, B, ldB, work);
    tol = normb * std::numeric_limits<double>::epsilon();

    // B = B^T
    dlatrn(n, B, ldB);

    // B = B[:, ::-1]
    dlarev("C", n, B, ldB);

    // RRQR(B)
    memset(jpvt, 0, sizeof(int) * n);
    dgeqp3(n, n, B, ldB, jpvt, work, &work[n], lwork - n, &ierr);
    if (ierr != 0) {
        *info = ierr;
        return;
    }

    // A = A[::-1]
    dlarev("R", n, A, ldA);
    // A = A[p]
    dlapmr(1, n, n, A, ldA, jpvt);
    // A = AQ
    dormqr("R", "N", n, n, n, B, ldB, work, A, ldA, &work[n], lwork - n, &ierr);
    if (ierr != 0) {
        *info = ierr;
        return;
    }
    if (wantq) {
        // initialize Q = J P J
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Q[i * ldQ + j] = 0;
            }
        }
        for (i = 0; i < n; i++) {
            j = n - jpvt[n - i - 1];
            Q[i * ldQ + j] = 1;
        }
    }
    if (wantz) {
        // copy B into Z
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Z[i * ldZ + j] = B[i * ldB + j];
            }
        }
        dorgqr(n, n, n, Z, ldZ, work, &work[n], lwork - n, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        dlarev("C", n, Z, ldZ);
    }
    // A = A[::-1][:, ::-1]
    dlarev("B", n, A, ldA);
    // B = B.T[::-1][:, ::-1]
    for (i = 0; i < (n - 1); i++) {
        for (j = i + 1; j < n; j++) {
            B[i * ldB + j] = 0;
        }
    }
    dlatrn(n, B, ldB);
    dlarev("B", n, B, ldB);
    work[0] = normb;
    work[1] = tol;
}

// HT reduction of subsystem using Steel et al method
void dgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, double *A, const ptrdiff_t ldA, double *B, const ptrdiff_t ldB, double *Q, const ptrdiff_t ldQ, double *Z, const ptrdiff_t ldZ, double *work, int lwork, int *info)
{
    constexpr int max_iters = 50;
    int workneeded, ierr;
    double dummy[1];
    double norma, tol, tmp, norm;
    int niter, ncols, jobq, jobz;
    double *X;
    ptrdiff_t i, j;
    ptrdiff_t k, col_len;
    const double eps = std::numeric_limits<double>::epsilon();
    const int n_int = (int)n;
    const int ld_query = std::max(1, n_int);

    *info = 0;

    if (*compq == 'I') {
        jobq = COMP_INIT;
    }
    else if (*compq == 'V') {
        jobq = COMP_UPDATE;
    }
    else {
        jobq = COMP_NONE;
    }

    if (*compz == 'I') {
        jobz = COMP_INIT;
    }
    else if (*compz == 'V') {
        jobz = COMP_UPDATE;
    }
    else {
        jobz = COMP_NONE;
    }

    // workspace for iterative portion
    workneeded = 2 * (n_int + 1);
    if (n > 0) {
        dgehrd(n_int, 1, n_int, NULL, ld_query, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        dormhr("L", "T", n_int, n_int, 1, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        if (jobq != COMP_NONE) {
            dormhr("R", "N", n_int, n_int, 1, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
            workneeded = std::max(workneeded, (int)(*dummy));
        }

        dgerqf(n_int, n_int, NULL, ld_query, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        dormrq("R", "T", n_int, n_int, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        workneeded += n_int * (n_int + 1);
    }

    if (lwork == -1) {
        *work = workneeded;
        *info = 0;
        return;
    }

    if (lwork < workneeded) {
        *info = -15;
        return;
    }

    X = work;
    work += n * n;
    lwork -= (int)(n * n);

    if (jobq == COMP_INIT) {
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                tmp = (i == j) ? 1.0 : 0.0;
                Q[i * ldQ + j] = tmp;
            }
        }
    }
    if (jobz == COMP_INIT) {
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                tmp = (i == j) ? 1.0 : 0.0;
                Z[i * ldZ + j] = tmp;
            }
        }
    }

    if (ihi - ilo <= 2) {
        return;
    }

    norma = dlange("F", n_int, n_int, A, (int)ldA, work);
    tol = eps * norma;
    niter = 0;
    k = ilo;
    while (k < ihi - 2) {
        niter++;
        ncols = ihi - (int)k;
        // copy A[k:ihi, k:ihi] into X
        for (ptrdiff_t ci = k, ii = 0; ci < ihi; ci++, ii++) {
            for (ptrdiff_t cj = k, jj = 0; cj < ihi; cj++, jj++) {
                X[ii * ncols + jj] = A[ci * ldA + cj];
            }
        }
        dtrsm("R", "U", "N", "N", ncols, ncols, 1.0, &B[k * ldB + k], (int)ldB, X, ncols);
        // _, Qc = hessenberg(X, calc_q=True)
        dgehrd(ncols, 1, ncols, X, ncols, work, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // A[k:ihi, k:ihi] = Qc.T @ A[k:ihi, k:ihi]
        dormhr("L", "T", ncols, ncols, 1, ncols, X, ncols, work, &A[k * ldA + k], (int)ldA, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // B[k:ihi, k:ihi] = Qc.T @ B[k:ihi, k:ihi]
        dormhr("L", "T", ncols, ncols, 1, ncols, X, ncols, work, &B[k * ldB + k], (int)ldB, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        if (jobq != COMP_NONE) {
            dormhr("R", "N", n_int, ncols, 1, ncols, X, ncols, work, &Q[k * ldQ], (int)ldQ, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }
        // B[k:ihi, k:ihi], Zc = rq(B[k:ihi, k:ihi])
        dgerqf(ncols, ncols, &B[k * ldB + k], (int)ldB, work, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // A[:ihi, k:ihi] = A[:ihi, k:ihi] @ Zc.T
        dormrq("R", "T", ihi, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &A[k * ldA], (int)ldA, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // B[:k, k:ihi] = B[:k, k:ihi] @ Zc.T
        if (k > 0) {
            dormrq("R", "T", (int)k, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &B[k * ldB], (int)ldB, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }
        if (jobz != COMP_NONE) {
            dormrq("R", "T", n_int, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &Z[k * ldZ], (int)ldZ, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }

        for (i = k; i < ihi - 1; i++) {
            memset(&B[i * ldB + i + 1], 0, (ihi - 1 - i) * sizeof(double));
        }

        while (k < ihi - 2) {
            col_len = ihi - 2 - k;
            norm = 0.0;
            for (i = 0; i < col_len; i++) {
                norm = std::max(norm, std::abs(A[k * ldA + k + 2 + i]));
            }
            if (norm > tol) {
                break;
            }
            memset(&A[k * ldA + k + 2], 0, col_len * sizeof(double));
            k++;
        }
        if (niter == max_iters && k < ihi - 2) {
            *info = (int)k + 1;
            return;
        }
    }
}

void dggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, double *A, const ptrdiff_t ldA, double *B, const ptrdiff_t ldB, double *vl, const ptrdiff_t ldvl, double *vr, const ptrdiff_t ldvr, double *work, const int lwork, int *info)
{
    ptrdiff_t i;
    const int n_int = (int)n;
    const int k_int = (int)k;
    const int rem = n_int - k_int;

    *info = 0;
    if (k <= 0 || n <= 0) {
        return;
    }

    // QR portion (unpivoted)
    // Q, A[:, :k] = qr(A[:, :k], mode="complete")
    dgeqrf(n_int, k_int, A, (int)ldA, work, &work[k], lwork - k_int, info);
    if (*info != 0) {
        return;
    }
    if (rem > 0) {
        // A[:, k:] = Q.T @ A[:, k:]
        dormqr("L", "T", n_int, rem, k_int, A, (int)ldA, work, &A[k * ldA], (int)ldA, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
        // B[:, k:] = Q.T @ B[:, k:]
        dormqr("L", "T", n_int, rem, k_int, A, (int)ldA, work, &B[k * ldB], (int)ldB, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
    }
    if (compvl) {
        // Q = QA @ Q
        dormqr("R", "N", n_int, n_int, k_int, A, (int)ldA, work, vl, (int)ldvl, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
    }

    // RQ portion (unpivoted)
    if (rem > 0) {
        // B[k:, k:], Q = rq(B[k:, k:])
        dgerqf(rem, rem, &B[k * ldB + k], (int)ldB, work, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        // A[:, k:] = A[:, k:] @ Q.T
        dormrq("R", "T", n_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &A[k * ldA], (int)ldA, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        // B[:k, k:] = B[:k, k:] @ Q.T
        dormrq("R", "T", k_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &B[k * ldB], (int)ldB, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        if (compvr) {
            // Z[:, k:] = Z[:, k:] @ QB.T
            dormrq("R", "T", n_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &vr[k * ldvr], (int)ldvr, &work[rem], lwork - rem, info);
            if (*info != 0) {
                return;
            }
        }
    }

    for (i = 0; i < std::min(k, n - 1); i++) {
        memset(&A[i * ldA + i + 1], 0, (n - i - 1) * sizeof(double));
    }
    for (i = k; i < n - 1; i++) {
        memset(&B[i * ldB + i + 1], 0, (n - i - 1) * sizeof(double));
    }
}

void dggev4(const char *jobvl, const char *jobvr, const int n, double *A, const int ldA, double *B, const int ldB, double *alphar, double *alphai, double *beta, double *vl, const int ldvl, double *vr, const int ldvr, double *work, const int lwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, in;
    double dummy[1], tol;
    bool compvl, compvr;
    char jobqz, jobvec;
    ptrdiff_t i, k;
    const int ld_query = std::max(1, n);

    *info = 0;
    compvl = (*jobvl == 'V' || *jobvl == 'v');
    compvr = (*jobvr == 'V' || *jobvr == 'v');

    if (!compvl && *jobvl != 'N' && *jobvl != 'n') {
        *info = -1;
        return;
    }
    if (!compvr && *jobvr != 'N' && *jobvr != 'n') {
        *info = -2;
        return;
    }
    if (n < 0) {
        *info = -3;
        return;
    }
    if (ldA < ld_query) {
        *info = -5;
        return;
    }
    if (ldB < ld_query) {
        *info = -7;
        return;
    }
    if (ldvl < 1 || (compvl && ldvl < n)) {
        *info = -12;
        return;
    }
    if (ldvr < 1 || (compvr && ldvr < n)) {
        *info = -14;
        return;
    }

    jobqz = (compvl || compvr) ? 'S' : 'E';
    if (compvl && compvr) {
        jobvec = 'B';
    }
    else if (compvl) {
        jobvec = 'L';
    }
    else if (compvr) {
        jobvec = 'R';
    }
    else {
        jobvec = 'N';
    }

    // workspace queries
    workneeded = 1;
    if (n > 0) {
        dggprp(compvl, compvr, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, dummy, -1, jpvt, info);
        workneeded = std::max(workneeded, (int)*dummy);
        dgghd4(compvl ? "V" : "N", compvr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, dummy, -1, info);
        workneeded = std::max(workneeded, (int)*dummy);
        dgeqrf(n, n, A, ldA, NULL, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dormqr("L", "T", n, n, n, A, ldA, NULL, NULL, ld_query, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dgerqf(n, n, A, ldA, NULL, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dormrq("R", "T", n, n, n, A, ldA, NULL, NULL, ld_query, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dlaqz0(&jobqz, compvl ? "V" : "N", compvr ? "V" : "N", n, 1, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, dummy, -1, 0, info);
        workneeded = std::max(workneeded, (int)*dummy);
        if (compvl || compvr) {
            dtgevc3(jobvec, 'B', NULL, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, n, &in, dummy, -1, info);
            workneeded = std::max(workneeded, (int)*dummy);
        }
    }

    if (lwork == -1) {
        *info = 0;
        *work = workneeded;
        return;
    }

    if (lwork < workneeded) {
        *info = -16;
        return;
    }

    if (n == 0) {
        *info = 0;
        *work = 0;
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const double eps = std::numeric_limits<double>::epsilon();
    const double safmin = std::numeric_limits<double>::min();
    const double smlnum = std::sqrt(safmin) / eps;
    const double bignum = 1.0 / smlnum;

    double anrm = dlange("M", n, n, A, ldA, work);
    double anrmto = 1.0;
    bool ilascl = false;
    if ((anrm > 0.0 && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        dlascl("G", 0, 0, anrm, anrmto, n, n, A, ldA, info);
        if (*info != 0) {
            return;
        }
    }

    double bnrm = dlange("M", n, n, B, ldB, work);
    double bnrmto = 1.0;
    bool ilbscl = false;
    if ((bnrm > 0.0 && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        dlascl("G", 0, 0, bnrm, bnrmto, n, n, B, ldB, info);
        if (*info != 0) {
            return;
        }
    }

    // Step 1: Preprocessing
    dggprp(compvl, compvr, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, jpvt, info);
    if (*info != 0) {
        return;
    }
    tol = work[1];
    ninfinite = 0;
    for (k = 0; k < n; k++) {
        if (tol < std::abs(B[k * ldB + k])) {
            break;
        }
        ninfinite++;
        memset(&B[ldB * k], 0, ninfinite * sizeof(double));
    }
    k = ninfinite;

    // Step 2: Deflation
    if (ninfinite) {
        dggdef(compvl, compvr, n, k, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, info);
        if (*info != 0) {
            return;
        }
    }

    // add small perturbation to B if needed
    // sometimes a very small amount of infinite eigenvalues
    // can be revealed when B has some near zero singular values
    for (i = k; i < n; i++) {
        if (tol < std::abs(B[i * ldB + i])) {
            continue;
        }
        B[i * ldB + i] = tol;
    }

    // Step 3: Hessenberg-Triangular Reduction
    dgghd4(compvl ? "V" : "N", compvr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, info);
    if (*info != 0) {
        return;
    }

    // Step 4: QZ
    // perform qz on remaining portion of A and B
    if (ninfinite != n) {
        dlaqz0(&jobqz, compvl ? "V" : "N", compvr ? "V" : "N", n, ninfinite + 1, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, work, lwork, 0, info);
        if (*info != 0) {
            return;
        }
    }
    else {
        for (i = 0; i < n; i++) {
            alphar[i] = A[i * ldA + i];
            alphai[i] = 0.0;
            beta[i] = 0.0;
        }
    }

    // Step 5: Eigenvectors
    // dtgevc3 normalizes eigenvectors to unit infinity-norm (max(|Re| + |Im|) = 1)
    if (compvl || compvr) {
        dtgevc3(jobvec, 'B', NULL, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, n, &in, work, lwork, info);
        if (*info != 0) {
            return;
        }
    }

    // Undo scaling if necessary
    if (ilascl) {
        dlascl("G", 0, 0, anrmto, anrm, n, 1, alphar, n, info);
        dlascl("G", 0, 0, anrmto, anrm, n, 1, alphai, n, info);
    }
    if (ilbscl) {
        dlascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, info);
    }

    *work = ninfinite;
}
