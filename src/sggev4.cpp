#include "tgevc3.h"
#include "xggev4.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

extern "C" {
    float slange_(const char *norm, const int *m, const int *n, const float *A, const int *ldA, float *work);
    void sgemm_(const char *, const char *, const int *, const int *, const int *, const float *, const float *, const int *, const float *, const int *, const float *, float *, const int *);
    void strsm_(const char *side, const char *uplo, const char *transa, const char *diag, const int *m, const int *n, const float *alpha, const float *A, const int *lda, float *B, const int *ldb);
    void sgehrd_(const int *n, const int *ilo, const int *ihi, float *A, const int *lda, float *tau, float *work, const int *lwork, int *info);
    void sormhr_(const char *side, const char *trans, const int *m, const int *n, const int *ilo, const int *ihi, const float *A, const int *lda, const float *tau, float *C, const int *ldc, float *work, const int *lwork, int *info);
    void sorghr_(const int *n, const int *ilo, const int *ihi, float *A, const int *lda, const float *tau, float *work, const int *lwork, int *info);
    void sgerqf_(const int *m, const int *n, float *A, const int *lda, float *tau, float *work, const int *lwork, int *info);
    void sormrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const float *A, const int *lda, const float *tau, float *C, const int *ldc, float *work, const int *lwork, int *info);
    void sgeqrf_(const int *m, const int *n, float *A, const int *lda, float *tau, float *work, const int *lwork, int *info);
    void sormqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const float *A, const int *lda, const float *tau, float *C, const int *ldc, float *work, const int *lwork, int *info);
    void sorgqr_(const int *m, const int *n, const int *k, float *A, const int *lda, const float *tau, float *work, const int *lwork, int *info);
    void sgeqp3_(const int32_t *m, const int32_t *n, float *A, const int32_t *lda, int32_t *JPVT, float *tau, float *work, const int32_t *lwork, int32_t *info);
    void slapmr_(const int32_t *forwrd, const int32_t *m, const int32_t *n, float *X, const int32_t *ldx, int32_t *K);
    void sggbal_(const char *job, const int *n, float *A, const int *ldA, float *B, const int *ldB, int *ilo, int *ihi, float *lscale, float *rscale, float *work, int *info);
    void slascl_(const char *type, const int *kl, const int *ku, const float *cfrom, const float *cto, const int *m, const int *n, float *A, const int *lda, int *info);
    void slaqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, float *A, const int *lda, float *B, const int *ldb, float *alphar, float *alphai, float *beta, float *Q, const int *ldq, float *Z, const int *ldz, float *work, const int *lwork, const int *rec, int *info);
}

void sgemm(const char *transa, const char *transb, const int nrow_op_a, const int ncol_op_b, const int nrow_op_b, const float alpha, const float *a, const int lda, const float *b, const int ldb, const float beta, float *c, const int ldc)
{
    sgemm_(transa, transb, &nrow_op_a, &ncol_op_b, &nrow_op_b, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

float slange(const char *norm, const int m, const int n, const float *A, const int ldA, float *work)
{
    return slange_(norm, &m, &n, A, &ldA, work);
}

void slapmr(const int32_t forwrd, const int32_t m, const int32_t n, float *X, const int32_t ldx, int32_t *K)
{
    slapmr_(&forwrd, &m, &n, X, &ldx, K);
}

void slaqz0(const char *job, const char *compq, const char *compz, const int n, const int ilo, const int ihi, float *A, const int lda, float *B, const int ldb, float *alphar, float *alphai, float *beta, float *Q, const int ldq, float *Z, const int ldz, float *work, const int lwork, const int rec, int *info)
{
    slaqz0_(job, compq, compz, &n, &ilo, &ihi, A, &lda, B, &ldb, alphar, alphai, beta, Q, &ldq, Z, &ldz, work, &lwork, &rec, info);
}

void sggbal(const char *job, const int n, float *A, const int ldA, float *B, const int ldB, int *ilo, int *ihi, float *lscale, float *rscale, float *work, int *info)
{
    sggbal_(job, &n, A, &ldA, B, &ldB, ilo, ihi, lscale, rscale, work, info);
}

void slascl(const char *type, const int kl, const int ku, const float cfrom, const float cto, const int m, const int n, float *A, const int lda, int *info)
{
    slascl_(type, &kl, &ku, &cfrom, &cto, &m, &n, A, &lda, info);
}

void sorgqr(const int m, const int n, const int k, float *A, const int lda, const float *tau, float *work, const int lwork, int *info)
{
    sorgqr_(&m, &n, &k, A, &lda, tau, work, &lwork, info);
}

void sorghr(const int n, const int ilo, const int ihi, float *A, const int lda, const float *tau, float *work, const int lwork, int *info)
{
    sorghr_(&n, &ilo, &ihi, A, &lda, tau, work, &lwork, info);
}

void sgeqp3(const int32_t m, const int32_t n, float *A, const int32_t lda, int32_t *JPVT, float *tau, float *work, const int32_t lwork, int32_t *info)
{
    sgeqp3_(&m, &n, A, &lda, JPVT, tau, work, &lwork, info);
}

void sgehrd(const int n, const int ilo, const int ihi, float *A, const int lda, float *tau, float *work, const int lwork, int *info)
{
    sgehrd_(&n, &ilo, &ihi, A, &lda, tau, work, &lwork, info);
}

void sormhr(const char *side, const char *trans, const int m, const int n, const int ilo, const int ihi, const float *A, const int lda, const float *tau, float *C, const int ldc, float *work, const int lwork, int *info)
{
    sormhr_(side, trans, &m, &n, &ilo, &ihi, A, &lda, tau, C, &ldc, work, &lwork, info);
}

void sgeqrf(const int m, const int n, float *A, const int lda, float *tau, float *work, const int lwork, int *info)
{
    sgeqrf_(&m, &n, A, &lda, tau, work, &lwork, info);
}

void sormqr(const char *side, const char *trans, const int m, const int n, const int k, const float *A, const int lda, const float *tau, float *C, const int ldc, float *work, const int lwork, int *info)
{
    sormqr_(side, trans, &m, &n, &k, A, &lda, tau, C, &ldc, work, &lwork, info);
}

void sgerqf(const int m, const int n, float *A, const int lda, float *tau, float *work, const int lwork, int *info)
{
    sgerqf_(&m, &n, A, &lda, tau, work, &lwork, info);
}

void sormrq(const char *side, const char *trans, const int m, const int n, const int k, const float *A, const int lda, const float *tau, float *C, const int ldc, float *work, const int lwork, int *info)
{
    sormrq_(side, trans, &m, &n, &k, A, &lda, tau, C, &ldc, work, &lwork, info);
}

void strsm(const char *side, const char *uplo, const char *transa, const char *diag, const int m, const int n, const float alpha, const float *A, const int lda, float *B, const int ldb)
{
    strsm_(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb);
}

// cache-optimized inplace transpose for square matrices
void slatrn(const ptrdiff_t n, float *A, const ptrdiff_t ldA)
{
    constexpr ptrdiff_t block_size = 8;
    float buff1[block_size * block_size];
    float temp;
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

    r = n % block_size;
    nn = n - r;

    if (r == 0) {
        for (i = 0; i < nn; i += block_size) {
            for (ii = i, k = 0; ii < i + block_size; ii++, k++) {
                for (jj = i + k + 1; jj < i + block_size; jj++) {
                    temp = A[ii * ldA + jj];
                    A[ii * ldA + jj] = A[jj * ldA + ii];
                    A[jj * ldA + ii] = temp;
                }
            }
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

    m1 = (r + block_size) / 2;
    m2 = block_size - m1 + r;

    for (i = 0; i < m1; i++) {
        for (j = i + 1; j < m1; j++) {
            temp = A[i * ldA + j];
            A[i * ldA + j] = A[j * ldA + i];
            A[j * ldA + i] = temp;
        }
    }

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

    for (i = m1; i < m1 + m2; i++) {
        for (j = i + 1; j < m1 + m2; j++) {
            temp = A[i * ldA + j];
            A[i * ldA + j] = A[j * ldA + i];
            A[j * ldA + i] = temp;
        }
    }

    for (j = m1 + m2; j < n; j += block_size) {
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

    return slatrn(n - m1 - m2, &A[(m1 + m2) * ldA + (m1 + m2)], ldA);
}

// routine to reverse (R)ows, (C)olumns, or (B)oth
void slarev(const char *which, const ptrdiff_t n, float *A, ptrdiff_t ldA)
{
    float *col1;
    float *col2;
    float a, b, c, d;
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
void sggprp(const bool wantq, const bool wantz, const int n, float *A, const int ldA, float *B, const int ldB, float *Q, const int ldQ, float *Z, const int ldZ, float *work, const int lwork, int *jpvt, int *info)
{
    float tol, normb, dummy[1];
    int ierr, workneeded;
    ptrdiff_t i, j;

    *info = 0;
    workneeded = 0;
    if (n > 0) {
        sgeqp3(n, n, B, ldB, jpvt, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        sormqr("R", "N", n, n, n, B, ldB, NULL, A, ldA, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        if (wantz) {
            sorgqr(n, n, n, Z, ldZ, NULL, dummy, -1, &ierr);
            workneeded = std::max(workneeded, (int)*dummy);
        }
        workneeded += n;
    }
    workneeded = std::max(workneeded, 2);
    if (lwork == -1) {
        *info = 0;
        *work = (float)workneeded;
        return;
    }
    if (lwork < workneeded) {
        *info = -13;
        return;
    }
    if (n == 0) {
        work[0] = 0.0f;
        work[1] = 0.0f;
        return;
    }

    normb = slange("F", n, n, B, ldB, work);
    tol = normb * std::numeric_limits<float>::epsilon();

    // B = B^T
    slatrn(n, B, ldB);

    // B = B[:, ::-1]
    slarev("C", n, B, ldB);

    // RRQR(B)
    memset(jpvt, 0, sizeof(int) * n);
    sgeqp3(n, n, B, ldB, jpvt, work, &work[n], lwork - n, &ierr);
    if (ierr != 0) {
        *info = ierr;
        return;
    }

    // A = A[::-1]
    slarev("R", n, A, ldA);
    // A = A[p]
    slapmr(1, n, n, A, ldA, jpvt);
    // A = AQ
    sormqr("R", "N", n, n, n, B, ldB, work, A, ldA, &work[n], lwork - n, &ierr);
    if (ierr != 0) {
        *info = ierr;
        return;
    }
    if (wantq) {
        // initialize Q = J P J
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Q[i * ldQ + j] = 0.0f;
            }
        }
        for (i = 0; i < n; i++) {
            j = n - jpvt[n - i - 1];
            Q[i * ldQ + j] = 1.0f;
        }
    }
    if (wantz) {
        // copy B into Z
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Z[i * ldZ + j] = B[i * ldB + j];
            }
        }
        sorgqr(n, n, n, Z, ldZ, work, &work[n], lwork - n, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        slarev("C", n, Z, ldZ);
    }
    // A = A[::-1][:, ::-1]
    slarev("B", n, A, ldA);
    // B = B.T[::-1][:, ::-1]
    for (i = 0; i < (n - 1); i++) {
        for (j = i + 1; j < n; j++) {
            B[i * ldB + j] = 0.0f;
        }
    }
    slatrn(n, B, ldB);
    slarev("B", n, B, ldB);
    work[0] = normb;
    work[1] = tol;
}

// HT reduction of subsystem using Steel et al method
void sgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, float *A, const ptrdiff_t ldA, float *B, const ptrdiff_t ldB, float *Q, const ptrdiff_t ldQ, float *Z, const ptrdiff_t ldZ, float *work, int lwork, int *info)
{
    constexpr int max_iters = 50;
    int workneeded, ierr;
    float dummy[1];
    float norma, tol, tmp, norm;
    int niter, ncols, jobq, jobz;
    float *X;
    ptrdiff_t i, j;
    ptrdiff_t k, col_len;
    const float eps = std::numeric_limits<float>::epsilon();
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
        sgehrd(n_int, 1, n_int, NULL, ld_query, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        sormhr("L", "T", n_int, n_int, 1, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        if (jobq != COMP_NONE) {
            sormhr("R", "N", n_int, n_int, 1, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
            workneeded = std::max(workneeded, (int)(*dummy));
        }

        sgerqf(n_int, n_int, NULL, ld_query, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        sormrq("R", "T", n_int, n_int, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)(*dummy));
        workneeded += n_int * (n_int + 1);
    }

    if (lwork == -1) {
        *work = (float)workneeded;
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
                tmp = (i == j) ? 1.0f : 0.0f;
                Q[i * ldQ + j] = tmp;
            }
        }
    }
    if (jobz == COMP_INIT) {
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                tmp = (i == j) ? 1.0f : 0.0f;
                Z[i * ldZ + j] = tmp;
            }
        }
    }

    if (ihi - ilo <= 2) {
        return;
    }

    norma = slange("F", n_int, n_int, A, (int)ldA, work);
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
        strsm("R", "U", "N", "N", ncols, ncols, 1.0f, &B[k * ldB + k], (int)ldB, X, ncols);
        // _, Qc = hessenberg(X, calc_q=True)
        sgehrd(ncols, 1, ncols, X, ncols, work, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // A[k:ihi, k:ihi] = Qc.T @ A[k:ihi, k:ihi]
        sormhr("L", "T", ncols, ncols, 1, ncols, X, ncols, work, &A[k * ldA + k], (int)ldA, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // B[k:ihi, k:ihi] = Qc.T @ B[k:ihi, k:ihi]
        sormhr("L", "T", ncols, ncols, 1, ncols, X, ncols, work, &B[k * ldB + k], (int)ldB, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        if (jobq != COMP_NONE) {
            sormhr("R", "N", n_int, ncols, 1, ncols, X, ncols, work, &Q[k * ldQ], (int)ldQ, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }
        // B[k:ihi, k:ihi], Zc = rq(B[k:ihi, k:ihi])
        sgerqf(ncols, ncols, &B[k * ldB + k], (int)ldB, work, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // A[:ihi, k:ihi] = A[:ihi, k:ihi] @ Zc.T
        sormrq("R", "T", ihi, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &A[k * ldA], (int)ldA, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        // B[:k, k:ihi] = B[:k, k:ihi] @ Zc.T
        if (k > 0) {
            sormrq("R", "T", (int)k, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &B[k * ldB], (int)ldB, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }
        if (jobz != COMP_NONE) {
            sormrq("R", "T", n_int, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &Z[k * ldZ], (int)ldZ, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }

        for (i = k; i < ihi - 1; i++) {
            memset(&B[i * ldB + i + 1], 0, (ihi - 1 - i) * sizeof(float));
        }

        while (k < ihi - 2) {
            col_len = ihi - 2 - k;
            norm = 0.0f;
            for (i = 0; i < col_len; i++) {
                norm = std::max(norm, std::abs(A[k * ldA + k + 2 + i]));
            }
            if (norm > tol) {
                break;
            }
            memset(&A[k * ldA + k + 2], 0, col_len * sizeof(float));
            k++;
        }
        if (niter == max_iters && k < ihi - 2) {
            *info = (int)k + 1;
            return;
        }
    }
}

void sggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, float *A, const ptrdiff_t ldA, float *B, const ptrdiff_t ldB, float *vl, const ptrdiff_t ldvl, float *vr, const ptrdiff_t ldvr, float *work, const int lwork, int *info)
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
    sgeqrf(n_int, k_int, A, (int)ldA, work, &work[k], lwork - k_int, info);
    if (*info != 0) {
        return;
    }
    if (rem > 0) {
        sormqr("L", "T", n_int, rem, k_int, A, (int)ldA, work, &A[k * ldA], (int)ldA, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
        sormqr("L", "T", n_int, rem, k_int, A, (int)ldA, work, &B[k * ldB], (int)ldB, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
    }
    if (compvl) {
        sormqr("R", "N", n_int, n_int, k_int, A, (int)ldA, work, vl, (int)ldvl, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
    }

    // RQ portion (unpivoted)
    if (rem > 0) {
        sgerqf(rem, rem, &B[k * ldB + k], (int)ldB, work, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        sormrq("R", "T", n_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &A[k * ldA], (int)ldA, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        sormrq("R", "T", k_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &B[k * ldB], (int)ldB, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        if (compvr) {
            sormrq("R", "T", n_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &vr[k * ldvr], (int)ldvr, &work[rem], lwork - rem, info);
            if (*info != 0) {
                return;
            }
        }
    }

    for (i = 0; i < std::min(k, n - 1); i++) {
        memset(&A[i * ldA + i + 1], 0, (n - i - 1) * sizeof(float));
    }
    for (i = k; i < n - 1; i++) {
        memset(&B[i * ldB + i + 1], 0, (n - i - 1) * sizeof(float));
    }
}

void sggev4(const char *jobvl, const char *jobvr, const int n, float *A, const int ldA, float *B, const int ldB, float *alphar, float *alphai, float *beta, float *vl, const int ldvl, float *vr, const int ldvr, float *work, const int lwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, in;
    float dummy[1], tol;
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
        sggprp(compvl, compvr, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, dummy, -1, jpvt, info);
        workneeded = std::max(workneeded, (int)*dummy);
        sgghd4(compvl ? "V" : "N", compvr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, dummy, -1, info);
        workneeded = std::max(workneeded, (int)*dummy);
        sgeqrf(n, n, A, ldA, NULL, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        sormqr("L", "T", n, n, n, A, ldA, NULL, NULL, ld_query, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        sgerqf(n, n, A, ldA, NULL, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        sormrq("R", "T", n, n, n, A, ldA, NULL, NULL, ld_query, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)*dummy);
        slaqz0(&jobqz, compvl ? "V" : "N", compvr ? "V" : "N", n, 1, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, dummy, -1, 0, info);
        workneeded = std::max(workneeded, (int)*dummy);
        if (compvl || compvr) {
            stgevc3(jobvec, 'B', NULL, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, n, &in, dummy, -1, info);
            workneeded = std::max(workneeded, (int)*dummy);
        }
    }

    if (lwork == -1) {
        *info = 0;
        *work = (float)workneeded;
        return;
    }

    if (lwork < workneeded) {
        *info = -16;
        return;
    }

    if (n == 0) {
        *info = 0;
        *work = 0.0f;
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const float eps = std::numeric_limits<float>::epsilon();
    const float safmin = std::numeric_limits<float>::min();
    const float smlnum = std::sqrt(safmin) / eps;
    const float bignum = 1.0f / smlnum;

    float anrm = slange("M", n, n, A, ldA, work);
    float anrmto = 1.0f;
    bool ilascl = false;
    if ((anrm > 0.0f && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        slascl("G", 0, 0, anrm, anrmto, n, n, A, ldA, info);
        if (*info != 0) {
            return;
        }
    }

    float bnrm = slange("M", n, n, B, ldB, work);
    float bnrmto = 1.0f;
    bool ilbscl = false;
    if ((bnrm > 0.0f && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        slascl("G", 0, 0, bnrm, bnrmto, n, n, B, ldB, info);
        if (*info != 0) {
            return;
        }
    }

    // Step 1: Preprocessing
    sggprp(compvl, compvr, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, jpvt, info);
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
        memset(&B[ldB * k], 0, ninfinite * sizeof(float));
    }
    k = ninfinite;

    // Step 2: Deflation
    if (ninfinite) {
        sggdef(compvl, compvr, n, k, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, info);
        if (*info != 0) {
            return;
        }
    }

    // add small perturbation to B if needed
    for (i = k; i < n; i++) {
        if (tol < std::abs(B[i * ldB + i])) {
            continue;
        }
        B[i * ldB + i] = tol;
    }

    // Step 3: Hessenberg-Triangular Reduction
    sgghd4(compvl ? "V" : "N", compvr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, info);
    if (*info != 0) {
        return;
    }

    // Step 4: QZ
    if (ninfinite != n) {
        slaqz0(&jobqz, compvl ? "V" : "N", compvr ? "V" : "N", n, ninfinite + 1, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, work, lwork, 0, info);
        if (*info != 0) {
            return;
        }
    }
    else {
        for (i = 0; i < n; i++) {
            alphar[i] = A[i * ldA + i];
            alphai[i] = 0.0f;
            beta[i] = 0.0f;
        }
    }

    // Step 5: Eigenvectors
    if (compvl || compvr) {
        stgevc3(jobvec, 'B', NULL, n, A, ldA, B, ldB, alphar, alphai, beta, vl, ldvl, vr, ldvr, n, &in, work, lwork, info);
        if (*info != 0) {
            return;
        }
    }

    // Undo scaling if necessary
    if (ilascl) {
        slascl("G", 0, 0, anrmto, anrm, n, 1, alphar, n, info);
        slascl("G", 0, 0, anrmto, anrm, n, 1, alphai, n, info);
    }
    if (ilbscl) {
        slascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, info);
    }

    *work = (float)ninfinite;
}
