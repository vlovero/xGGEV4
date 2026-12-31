#include "tgevc3.h"
#include "xggev4.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

extern "C" {
    float clange_(const char *norm, const int *m, const int *n, const std::complex<float> *A, const int *ldA, float *work);
    void cgemm_(const char *, const char *, const int *, const int *, const int *, const std::complex<float> *, const std::complex<float> *, const int *, const std::complex<float> *, const int *, const std::complex<float> *, std::complex<float> *, const int *);
    void ctrsm_(const char *side, const char *uplo, const char *transa, const char *diag, const int *m, const int *n, const std::complex<float> *alpha, const std::complex<float> *A, const int *lda, std::complex<float> *B, const int *ldb);
    void cgehrd_(const int *n, const int *ilo, const int *ihi, std::complex<float> *A, const int *lda, std::complex<float> *tau, std::complex<float> *work, const int *lwork, int *info);
    void cunmhr_(const char *side, const char *trans, const int *m, const int *n, const int *ilo, const int *ihi, const std::complex<float> *A, const int *lda, const std::complex<float> *tau, std::complex<float> *C, const int *ldc, std::complex<float> *work, const int *lwork, int *info);
    void cgerqf_(const int *m, const int *n, std::complex<float> *A, const int *lda, std::complex<float> *tau, std::complex<float> *work, const int *lwork, int *info);
    void cunmrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const std::complex<float> *A, const int *lda, const std::complex<float> *tau, std::complex<float> *C, const int *ldc, std::complex<float> *work, const int *lwork, int *info);
    void cgeqrf_(const int *m, const int *n, std::complex<float> *A, const int *lda, std::complex<float> *tau, std::complex<float> *work, const int *lwork, int *info);
    void cunmqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const std::complex<float> *A, const int *lda, const std::complex<float> *tau, std::complex<float> *C, const int *ldc, std::complex<float> *work, const int *lwork, int *info);
    void cungqr_(const int *m, const int *n, const int *k, std::complex<float> *A, const int *lda, const std::complex<float> *tau, std::complex<float> *work, const int *lwork, int *info);
    void cgeqp3_(const int32_t *m, const int32_t *n, std::complex<float> *A, const int32_t *lda, int32_t *JPVT, std::complex<float> *tau, std::complex<float> *work, const int32_t *lwork, float *rwork, int32_t *info);
    void clapmr_(const int32_t *forwrd, const int32_t *m, const int32_t *n, std::complex<float> *X, const int32_t *ldx, int32_t *K);
    void clascl_(const char *type, const int *kl, const int *ku, const float *cfrom, const float *cto, const int *m, const int *n, std::complex<float> *A, const int *lda, int *info);
    void claqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, std::complex<float> *A, const int *lda, std::complex<float> *B, const int *ldb, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *Q, const int *ldq, std::complex<float> *Z, const int *ldz, std::complex<float> *work, const int *lwork, float *rwork, const int *rec, int *info);
}

static float clange(const char *norm, const int m, const int n, const std::complex<float> *A, const int ldA, float *work)
{
    return clange_(norm, &m, &n, A, &ldA, work);
}

static void clapmr(const int32_t forwrd, const int32_t m, const int32_t n, std::complex<float> *X, const int32_t ldx, int32_t *K)
{
    clapmr_(&forwrd, &m, &n, X, &ldx, K);
}

static void claqz0(const char *job, const char *compq, const char *compz, const int n, const int ilo, const int ihi, std::complex<float> *A, const int lda, std::complex<float> *B, const int ldb, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *Q, const int ldq, std::complex<float> *Z, const int ldz, std::complex<float> *work, const int lwork, float *rwork, const int rec, int *info)
{
    claqz0_(job, compq, compz, &n, &ilo, &ihi, A, &lda, B, &ldb, alpha, beta, Q, &ldq, Z, &ldz, work, &lwork, rwork, &rec, info);
}

static void clascl(const char *type, const int kl, const int ku, const float cfrom, const float cto, const int m, const int n, std::complex<float> *A, const int lda, int *info)
{
    clascl_(type, &kl, &ku, &cfrom, &cto, &m, &n, A, &lda, info);
}

static void cungqr(const int m, const int n, const int k, std::complex<float> *A, const int lda, const std::complex<float> *tau, std::complex<float> *work, const int lwork, int *info)
{
    cungqr_(&m, &n, &k, A, &lda, tau, work, &lwork, info);
}

static void cgeqp3(const int32_t m, const int32_t n, std::complex<float> *A, const int32_t lda, int32_t *JPVT, std::complex<float> *tau, std::complex<float> *work, const int32_t lwork, float *rwork, int32_t *info)
{
    cgeqp3_(&m, &n, A, &lda, JPVT, tau, work, &lwork, rwork, info);
}

static void cgehrd(const int n, const int ilo, const int ihi, std::complex<float> *A, const int lda, std::complex<float> *tau, std::complex<float> *work, const int lwork, int *info)
{
    cgehrd_(&n, &ilo, &ihi, A, &lda, tau, work, &lwork, info);
}

static void cunmhr(const char *side, const char *trans, const int m, const int n, const int ilo, const int ihi, const std::complex<float> *A, const int lda, const std::complex<float> *tau, std::complex<float> *C, const int ldc, std::complex<float> *work, const int lwork, int *info)
{
    cunmhr_(side, trans, &m, &n, &ilo, &ihi, A, &lda, tau, C, &ldc, work, &lwork, info);
}

static void cgeqrf(const int m, const int n, std::complex<float> *A, const int lda, std::complex<float> *tau, std::complex<float> *work, const int lwork, int *info)
{
    cgeqrf_(&m, &n, A, &lda, tau, work, &lwork, info);
}

static void cunmqr(const char *side, const char *trans, const int m, const int n, const int k, const std::complex<float> *A, const int lda, const std::complex<float> *tau, std::complex<float> *C, const int ldc, std::complex<float> *work, const int lwork, int *info)
{
    cunmqr_(side, trans, &m, &n, &k, A, &lda, tau, C, &ldc, work, &lwork, info);
}

static void cgerqf(const int m, const int n, std::complex<float> *A, const int lda, std::complex<float> *tau, std::complex<float> *work, const int lwork, int *info)
{
    cgerqf_(&m, &n, A, &lda, tau, work, &lwork, info);
}

static void cunmrq(const char *side, const char *trans, const int m, const int n, const int k, const std::complex<float> *A, const int lda, const std::complex<float> *tau, std::complex<float> *C, const int ldc, std::complex<float> *work, const int lwork, int *info)
{
    cunmrq_(side, trans, &m, &n, &k, A, &lda, tau, C, &ldc, work, &lwork, info);
}

static void ctrsm(const char *side, const char *uplo, const char *transa, const char *diag, const int m, const int n, const std::complex<float> alpha, const std::complex<float> *A, const int lda, std::complex<float> *B, const int ldb)
{
    ctrsm_(side, uplo, transa, diag, &m, &n, &alpha, A, &lda, B, &ldb);
}

// cache-optimized inplace conjugate transpose (A = A^H) for square matrices
void clatrn(const ptrdiff_t n, std::complex<float> *A, const ptrdiff_t ldA)
{
    constexpr ptrdiff_t block_size = 8;
    std::complex<float> buff1[block_size * block_size];
    std::complex<float> temp;
    ptrdiff_t i, j, ii, jj, nn, r, m1, m2, k, kk;

    if (n <= 0) {
        return;
    }
    else if (n <= block_size) {
        for (i = 0; i < n; i++) {
            A[i * ldA + i] = std::conj(A[i * ldA + i]);
            for (j = i + 1; j < n; j++) {
                temp = std::conj(A[i * ldA + j]);
                A[i * ldA + j] = std::conj(A[j * ldA + i]);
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
                A[ii * ldA + ii] = std::conj(A[ii * ldA + ii]);
                for (jj = i + k + 1; jj < i + block_size; jj++) {
                    temp = std::conj(A[ii * ldA + jj]);
                    A[ii * ldA + jj] = std::conj(A[jj * ldA + ii]);
                    A[jj * ldA + ii] = temp;
                }
            }
            for (j = i + block_size; j < nn; j += block_size) {
                for (ii = i, k = 0; ii < i + block_size; ii++, k++) {
                    for (jj = j, kk = 0; jj < j + block_size; jj++, kk++) {
                        buff1[kk * block_size + k] = std::conj(A[ii * ldA + jj]);
                    }
                }
                for (ii = i; ii < i + block_size; ii++) {
                    for (jj = j; jj < j + block_size; jj++) {
                        A[ii * ldA + jj] = std::conj(A[jj * ldA + ii]);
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
        A[i * ldA + i] = std::conj(A[i * ldA + i]);
        for (j = i + 1; j < m1; j++) {
            temp = std::conj(A[i * ldA + j]);
            A[i * ldA + j] = std::conj(A[j * ldA + i]);
            A[j * ldA + i] = temp;
        }
    }

    for (i = 0; i < m1; i++) {
        for (j = 0; j < m2; j++) {
            buff1[j * m1 + i] = std::conj(A[i * ldA + j + m1]);
        }
    }
    for (i = 0; i < m2; i++) {
        for (j = 0; j < m1; j++) {
            A[j * ldA + i + m1] = std::conj(A[(m1 + i) * ldA + j]);
        }
    }
    for (j = 0; j < m2; j++) {
        for (i = 0; i < m1; i++) {
            A[(j + m1) * ldA + i] = buff1[j * m1 + i];
        }
    }

    for (i = m1; i < m1 + m2; i++) {
        A[i * ldA + i] = std::conj(A[i * ldA + i]);
        for (j = i + 1; j < m1 + m2; j++) {
            temp = std::conj(A[i * ldA + j]);
            A[i * ldA + j] = std::conj(A[j * ldA + i]);
            A[j * ldA + i] = temp;
        }
    }

    for (j = m1 + m2; j < n; j += block_size) {
        for (i = 0; i < m1; i++) {
            for (jj = 0; jj < block_size; jj++) {
                buff1[jj * m1 + i] = std::conj(A[i * ldA + jj + j]);
            }
        }
        for (i = 0; i < block_size; i++) {
            for (jj = 0; jj < m1; jj++) {
                A[jj * ldA + i + j] = std::conj(A[(j + i) * ldA + jj]);
            }
        }
        for (jj = 0; jj < block_size; jj++) {
            for (i = 0; i < m1; i++) {
                A[(jj + j) * ldA + i] = buff1[jj * m1 + i];
            }
        }

        for (ii = 0; ii < m2; ii++) {
            for (jj = 0; jj < block_size; jj++) {
                buff1[jj * m2 + ii] = std::conj(A[(m1 + ii) * ldA + jj + j]);
            }
        }
        for (ii = 0; ii < block_size; ii++) {
            for (jj = 0; jj < m2; jj++) {
                A[(m1 + jj) * ldA + j + ii] = std::conj(A[(j + ii) * ldA + m1 + jj]);
            }
        }
        for (jj = 0; jj < block_size; jj++) {
            for (ii = 0; ii < m2; ii++) {
                A[(j + jj) * ldA + m1 + ii] = buff1[jj * m2 + ii];
            }
        }
    }

    return clatrn(n - m1 - m2, &A[(m1 + m2) * ldA + (m1 + m2)], ldA);
}

// routine to reverse (R)ows, (C)olumns, or (B)oth
void clarev(const char *which, const ptrdiff_t n, std::complex<float> *A, ptrdiff_t ldA)
{
    std::complex<float> *col1;
    std::complex<float> *col2;
    std::complex<float> a, b, c, d;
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
void cggprp(const bool wantq, const bool wantz, const int n, std::complex<float> *A, const int ldA, std::complex<float> *B, const int ldB, std::complex<float> *Q, const int ldQ, std::complex<float> *Z, const int ldZ, std::complex<float> *work, const int lwork, float *rwork, int *jpvt, int *info)
{
    float tol, normb;
    std::complex<float> dummy[1];
    int ierr, workneeded;
    ptrdiff_t i, j;

    *info = 0;
    workneeded = 0;
    if (n > 0) {
        cgeqp3(n, n, B, ldB, jpvt, NULL, dummy, -1, rwork, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cunmqr("R", "N", n, n, n, B, ldB, NULL, A, ldA, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        if (wantz) {
            cungqr(n, n, n, Z, ldZ, NULL, dummy, -1, &ierr);
            workneeded = std::max(workneeded, (int)dummy[0].real());
        }
        workneeded += n;
    }
    workneeded = std::max(workneeded, 2);
    if (lwork == -1) {
        *info = 0;
        work[0] = std::complex<float>((float)workneeded, 0.0f);
        return;
    }
    if (lwork < workneeded) {
        *info = -13;
        return;
    }
    if (n == 0) {
        work[0] = std::complex<float>(0.0f, 0.0f);
        work[1] = std::complex<float>(0.0f, 0.0f);
        return;
    }

    normb = clange("F", n, n, B, ldB, rwork);
    tol = normb * std::numeric_limits<float>::epsilon();

    // B = B^H
    clatrn(n, B, ldB);

    // B = B[:, ::-1]
    clarev("C", n, B, ldB);

    // RRQR(B)
    memset(jpvt, 0, sizeof(int) * n);
    cgeqp3(n, n, B, ldB, jpvt, work, &work[n], lwork - n, rwork, &ierr);
    if (ierr != 0) {
        *info = ierr;
        return;
    }

    // A = A[::-1]
    clarev("R", n, A, ldA);
    // A = A[p]
    clapmr(1, n, n, A, ldA, jpvt);
    // A = AQ
    cunmqr("R", "N", n, n, n, B, ldB, work, A, ldA, &work[n], lwork - n, &ierr);
    if (ierr != 0) {
        *info = ierr;
        return;
    }
    if (wantq) {
        // initialize Q = J P J
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Q[i * ldQ + j] = std::complex<float>(0.0f, 0.0f);
            }
        }
        for (i = 0; i < n; i++) {
            j = n - jpvt[n - i - 1];
            Q[i * ldQ + j] = std::complex<float>(1.0f, 0.0f);
        }
    }
    if (wantz) {
        // copy B into Z
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Z[i * ldZ + j] = B[i * ldB + j];
            }
        }
        cungqr(n, n, n, Z, ldZ, work, &work[n], lwork - n, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        clarev("C", n, Z, ldZ);
    }
    // A = A[::-1][:, ::-1]
    clarev("B", n, A, ldA);
    // B = B^H[::-1][:, ::-1]
    for (i = 0; i < (n - 1); i++) {
        for (j = i + 1; j < n; j++) {
            B[i * ldB + j] = std::complex<float>(0.0f, 0.0f);
        }
    }
    clatrn(n, B, ldB);
    clarev("B", n, B, ldB);
    work[0] = std::complex<float>(normb, 0.0f);
    work[1] = std::complex<float>(tol, 0.0f);
}

// HT reduction of subsystem using Steel et al method
void cgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, std::complex<float> *A, const ptrdiff_t ldA, std::complex<float> *B, const ptrdiff_t ldB, std::complex<float> *Q, const ptrdiff_t ldQ, std::complex<float> *Z, const ptrdiff_t ldZ, std::complex<float> *work, int lwork, float *rwork, int *info)
{
    constexpr int max_iters = 50;
    int workneeded, ierr;
    std::complex<float> dummy[1];
    float norma, tol, norm;
    int niter, ncols, jobq, jobz;
    std::complex<float> *X;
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

    workneeded = 2 * (n_int + 1);
    if (n > 0) {
        cgehrd(n_int, 1, n_int, NULL, ld_query, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cunmhr("L", "C", n_int, n_int, 1, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        if (jobq != COMP_NONE) {
            cunmhr("R", "N", n_int, n_int, 1, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
            workneeded = std::max(workneeded, (int)dummy[0].real());
        }

        cgerqf(n_int, n_int, NULL, ld_query, NULL, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cunmrq("R", "C", n_int, n_int, n_int, NULL, ld_query, NULL, NULL, ld_query, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        workneeded += n_int * (n_int + 1);
    }

    if (lwork == -1) {
        work[0] = std::complex<float>((float)workneeded, 0.0f);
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
                Q[i * ldQ + j] = (i == j) ? std::complex<float>(1.0f, 0.0f) : std::complex<float>(0.0f, 0.0f);
            }
        }
    }
    if (jobz == COMP_INIT) {
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Z[i * ldZ + j] = (i == j) ? std::complex<float>(1.0f, 0.0f) : std::complex<float>(0.0f, 0.0f);
            }
        }
    }

    if (ihi - ilo <= 2) {
        return;
    }

    norma = clange("F", n_int, n_int, A, (int)ldA, rwork);
    tol = eps * norma;
    niter = 0;
    k = ilo;
    while (k < ihi - 2) {
        niter++;
        ncols = ihi - (int)k;
        for (ptrdiff_t ci = k, ii = 0; ci < ihi; ci++, ii++) {
            for (ptrdiff_t cj = k, jj = 0; cj < ihi; cj++, jj++) {
                X[ii * ncols + jj] = A[ci * ldA + cj];
            }
        }
        ctrsm("R", "U", "N", "N", ncols, ncols, std::complex<float>(1.0f, 0.0f), &B[k * ldB + k], (int)ldB, X, ncols);
        cgehrd(ncols, 1, ncols, X, ncols, work, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        cunmhr("L", "C", ncols, ncols, 1, ncols, X, ncols, work, &A[k * ldA + k], (int)ldA, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        cunmhr("L", "C", ncols, ncols, 1, ncols, X, ncols, work, &B[k * ldB + k], (int)ldB, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        if (jobq != COMP_NONE) {
            cunmhr("R", "N", n_int, ncols, 1, ncols, X, ncols, work, &Q[k * ldQ], (int)ldQ, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }
        cgerqf(ncols, ncols, &B[k * ldB + k], (int)ldB, work, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        cunmrq("R", "C", ihi, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &A[k * ldA], (int)ldA, &work[ncols], lwork - ncols, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
        if (k > 0) {
            cunmrq("R", "C", (int)k, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &B[k * ldB], (int)ldB, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }
        if (jobz != COMP_NONE) {
            cunmrq("R", "C", n_int, ncols, ncols, &B[k * ldB + k], (int)ldB, work, &Z[k * ldZ], (int)ldZ, &work[ncols], lwork - ncols, &ierr);
            if (ierr != 0) {
                *info = ierr;
                return;
            }
        }

        for (i = k; i < ihi - 1; i++) {
            memset(&B[i * ldB + i + 1], 0, (ihi - 1 - i) * sizeof(std::complex<float>));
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
            memset(&A[k * ldA + k + 2], 0, col_len * sizeof(std::complex<float>));
            k++;
        }
        if (niter == max_iters && k < ihi - 2) {
            *info = (int)k + 1;
            return;
        }
    }
}

void cggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, std::complex<float> *A, const ptrdiff_t ldA, std::complex<float> *B, const ptrdiff_t ldB, std::complex<float> *vl, const ptrdiff_t ldvl, std::complex<float> *vr, const ptrdiff_t ldvr, std::complex<float> *work, const int lwork, int *info)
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
    cgeqrf(n_int, k_int, A, (int)ldA, work, &work[k], lwork - k_int, info);
    if (*info != 0) {
        return;
    }
    if (rem > 0) {
        cunmqr("L", "C", n_int, rem, k_int, A, (int)ldA, work, &A[k * ldA], (int)ldA, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
        cunmqr("L", "C", n_int, rem, k_int, A, (int)ldA, work, &B[k * ldB], (int)ldB, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
    }
    if (compvl) {
        cunmqr("R", "N", n_int, n_int, k_int, A, (int)ldA, work, vl, (int)ldvl, &work[k], lwork - k_int, info);
        if (*info != 0) {
            return;
        }
    }

    // RQ portion (unpivoted)
    if (rem > 0) {
        cgerqf(rem, rem, &B[k * ldB + k], (int)ldB, work, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        cunmrq("R", "C", n_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &A[k * ldA], (int)ldA, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        cunmrq("R", "C", k_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &B[k * ldB], (int)ldB, &work[rem], lwork - rem, info);
        if (*info != 0) {
            return;
        }
        if (compvr) {
            cunmrq("R", "C", n_int, rem, rem, &B[k * ldB + k], (int)ldB, work, &vr[k * ldvr], (int)ldvr, &work[rem], lwork - rem, info);
            if (*info != 0) {
                return;
            }
        }
    }

    for (i = 0; i < std::min(k, n - 1); i++) {
        memset(&A[i * ldA + i + 1], 0, (n - i - 1) * sizeof(std::complex<float>));
    }
    for (i = k; i < n - 1; i++) {
        memset(&B[i * ldB + i + 1], 0, (n - i - 1) * sizeof(std::complex<float>));
    }
}

void cggev4(const char *jobvl, const char *jobvr, const int n, std::complex<float> *A, const int ldA, std::complex<float> *B, const int ldB, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *vl, const int ldvl, std::complex<float> *vr, const int ldvr, std::complex<float> *work, const int lwork, float *rwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, in;
    std::complex<float> dummy[1];
    float tol;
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
        *info = -11;
        return;
    }
    if (ldvr < 1 || (compvr && ldvr < n)) {
        *info = -13;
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
        cggprp(compvl, compvr, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, dummy, -1, rwork, jpvt, info);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cgghd4(compvl ? "V" : "N", compvr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, dummy, -1, rwork, info);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cgeqrf(n, n, A, ldA, NULL, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        cunmqr("L", "C", n, n, n, A, ldA, NULL, NULL, ld_query, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        cgerqf(n, n, A, ldA, NULL, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        cunmrq("R", "C", n, n, n, A, ldA, NULL, NULL, ld_query, dummy, -1, info);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        claqz0(&jobqz, compvl ? "V" : "N", compvr ? "V" : "N", n, 1, n, A, ldA, B, ldB, alpha, beta, vl, ldvl, vr, ldvr, dummy, -1, rwork, 0, info);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        if (compvl || compvr) {
            ctgevc3(jobvec, 'B', NULL, n, A, ldA, B, ldB, alpha, beta, vl, ldvl, vr, ldvr, n, &in, dummy, -1, info);
            workneeded = std::max(workneeded, (int)dummy[0].real());
        }
    }

    if (lwork == -1) {
        *info = 0;
        work[0] = std::complex<float>((float)workneeded, 0.0f);
        return;
    }

    if (lwork < workneeded) {
        *info = -15;
        return;
    }

    if (n == 0) {
        *info = 0;
        work[0] = std::complex<float>(0.0f, 0.0f);
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const float eps = std::numeric_limits<float>::epsilon();
    const float safmin = std::numeric_limits<float>::min();
    const float smlnum = std::sqrt(safmin) / eps;
    const float bignum = 1.0f / smlnum;

    float anrm = clange("M", n, n, A, ldA, rwork);
    float anrmto = 1.0f;
    bool ilascl = false;
    if ((anrm > 0.0f && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        clascl("G", 0, 0, anrm, anrmto, n, n, A, ldA, info);
        if (*info != 0) {
            return;
        }
    }

    float bnrm = clange("M", n, n, B, ldB, rwork);
    float bnrmto = 1.0f;
    bool ilbscl = false;
    if ((bnrm > 0.0f && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        clascl("G", 0, 0, bnrm, bnrmto, n, n, B, ldB, info);
        if (*info != 0) {
            return;
        }
    }

    // Step 1: Preprocessing
    cggprp(compvl, compvr, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, rwork, jpvt, info);
    if (*info != 0) {
        return;
    }
    tol = work[1].real();
    ninfinite = 0;
    for (k = 0; k < n; k++) {
        if (tol < std::abs(B[k * ldB + k])) {
            break;
        }
        ninfinite++;
        memset(&B[ldB * k], 0, ninfinite * sizeof(std::complex<float>));
    }
    k = ninfinite;

    // Step 2: Deflation
    if (ninfinite) {
        cggdef(compvl, compvr, n, k, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, info);
        if (*info != 0) {
            return;
        }
    }

    // add small perturbation to B if needed
    for (i = k; i < n; i++) {
        if (tol < std::abs(B[i * ldB + i])) {
            continue;
        }
        B[i * ldB + i] = std::complex<float>(tol, 0.0f);
    }

    // Step 3: Hessenberg-Triangular Reduction
    cgghd4(compvl ? "V" : "N", compvr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vl, ldvl, vr, ldvr, work, lwork, rwork, info);
    if (*info != 0) {
        return;
    }

    // Step 4: QZ
    if (ninfinite != n) {
        claqz0(&jobqz, compvl ? "V" : "N", compvr ? "V" : "N", n, ninfinite + 1, n, A, ldA, B, ldB, alpha, beta, vl, ldvl, vr, ldvr, work, lwork, rwork, 0, info);
        if (*info != 0) {
            return;
        }
    }
    else {
        for (i = 0; i < n; i++) {
            alpha[i] = A[i * ldA + i];
            beta[i] = std::complex<float>(0.0f, 0.0f);
        }
    }

    // Step 5: Eigenvectors
    if (compvl || compvr) {
        ctgevc3(jobvec, 'B', NULL, n, A, ldA, B, ldB, alpha, beta, vl, ldvl, vr, ldvr, n, &in, work, lwork, info);
        if (*info != 0) {
            return;
        }
    }

    // Undo scaling if necessary
    if (ilascl) {
        clascl("G", 0, 0, anrmto, anrm, n, 1, alpha, n, info);
    }
    if (ilbscl) {
        clascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, info);
    }

    work[0] = std::complex<float>((float)ninfinite, 0.0f);
}
