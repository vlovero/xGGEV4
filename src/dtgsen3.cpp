#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

extern "C" {
    void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const double *alpha, const double *a, const int *lda, const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
    void dtgexc_(const int *wantq, const int *wantz, const int *n, double *a, const int *lda, double *b, const int *ldb, double *q, const int *ldq, double *z, const int *ldz, int *ifst, int *ilst, double *work, const int *lwork, int *info);
    void dlag2_(const double *a, const int *lda, const double *b, const int *ldb, const double *safmin, double *scale1, double *scale2, double *wr1, double *wr2, double *wi);
    void dtgsyl_(const char *trans, const int *ijob, const int *m, const int *n, const double *a, const int *lda, const double *b, const int *ldb, double *c, const int *ldc, const double *d, const int *ldd, const double *e, const int *lde, double *f, const int *ldf, double *scale, double *dif, double *work, const int *lwork, int *iwork, int *info);
    void dlacn2_(const int *n, double *v, double *x, int *isgn, double *est, int *kase, int *isave);
    void dlassq_(const int *n, const double *x, const int *incx, double *scale, double *sumsq);
    void dlacpy_(const char *uplo, const int *m, const int *n, const double *a, const int *lda, double *b, const int *ldb);
    void dscal_(const int *n, const double *da, double *dx, const int *incx);
}

static inline int idlapb_tgsen(const double *A, const int ldA, const int curr, const int bsize)
{
    int idx = std::max(0, curr - bsize);
    if (idx > 0 && A[idx + (idx - 1) * ldA] != 0.0) {
        idx -= 1;
    }
    return idx;
}

static inline int dblock_size(const double *A, const int ldA, const int n, const int k)
{
    return (k + 1 < n && A[(k + 1) + k * ldA] != 0.0) ? 2 : 1;
}

static inline int dblock_is_selected(const double *A, const int ldA, const int n, const int *select, const int k)
{
    if (k + 1 < n && A[(k + 1) + k * ldA] != 0.0) {
        return (select[k] || select[k + 1]) ? 1 : 0;
    }
    return select[k] ? 1 : 0;
}

static inline int dprev_block_start(const double *A, const int ldA, const int pos)
{
    if (pos >= 2 && A[(pos - 1) + (pos - 2) * ldA] != 0.0) {
        return pos - 2;
    }
    return pos - 1;
}

static void dapply_window_updates(const bool wantq, const bool wantz, const int n, const int w0, const int c1, double *A, const int ldA, double *B, const int ldB, double *Q, const int ldQ, double *Z, const int ldZ, const double *U_loc, const double *V_loc, double *Temp)
{
    const int m_w = c1 - w0;
    const double one = 1.0;
    const double zero = 0.0;

    if (w0 > 0) {
        dgemm_("N", "N", &w0, &m_w, &m_w, &one, &A[w0 * ldA], &ldA, V_loc, &m_w, &zero, Temp, &w0);
        for (int j = 0; j < m_w; j++) {
            memcpy(&A[(w0 + j) * ldA], &Temp[j * w0], (size_t)w0 * sizeof(double));
        }

        dgemm_("N", "N", &w0, &m_w, &m_w, &one, &B[w0 * ldB], &ldB, V_loc, &m_w, &zero, Temp, &w0);
        for (int j = 0; j < m_w; j++) {
            memcpy(&B[(w0 + j) * ldB], &Temp[j * w0], (size_t)w0 * sizeof(double));
        }
    }

    if (c1 < n) {
        const int rem = n - c1;
        dgemm_("T", "N", &m_w, &rem, &m_w, &one, U_loc, &m_w, &A[w0 + c1 * ldA], &ldA, &zero, Temp, &m_w);
        for (int j = 0; j < rem; j++) {
            memcpy(&A[w0 + (c1 + j) * ldA], &Temp[j * m_w], (size_t)m_w * sizeof(double));
        }

        dgemm_("T", "N", &m_w, &rem, &m_w, &one, U_loc, &m_w, &B[w0 + c1 * ldB], &ldB, &zero, Temp, &m_w);
        for (int j = 0; j < rem; j++) {
            memcpy(&B[w0 + (c1 + j) * ldB], &Temp[j * m_w], (size_t)m_w * sizeof(double));
        }
    }

    if (wantq) {
        dgemm_("N", "N", &n, &m_w, &m_w, &one, &Q[w0 * ldQ], &ldQ, U_loc, &m_w, &zero, Temp, &n);
        for (int j = 0; j < m_w; j++) {
            memcpy(&Q[(w0 + j) * ldQ], &Temp[j * n], (size_t)n * sizeof(double));
        }
    }

    if (wantz) {
        dgemm_("N", "N", &n, &m_w, &m_w, &one, &Z[w0 * ldZ], &ldZ, V_loc, &m_w, &zero, Temp, &n);
        for (int j = 0; j < m_w; j++) {
            memcpy(&Z[(w0 + j) * ldZ], &Temp[j * n], (size_t)n * sizeof(double));
        }
    }
}

void dtgsen3(const int ijob, const bool wantq, const bool wantz, const int *select, const int n, double *A, const int ldA, double *B, const int ldB, double *alphar, double *alphai, double *beta, double *Q, const int ldQ, double *Z, const int ldZ, int *m, double *pl, double *pr, double *dif, double *work, const int lwork, int *iwork, const int liwork, int *info)
{
    const bool lquery = (lwork == -1 || liwork == -1);
    *info = 0;

    if (ijob < TGSEN_REORDER_ONLY || ijob > TGSEN_COND_AND_DIF_ONE) {
        *info = -1;
    }
    else if (n < 0) {
        *info = -5;
    }
    else if (ldA < std::max(1, n)) {
        *info = -7;
    }
    else if (ldB < std::max(1, n)) {
        *info = -9;
    }
    else if (ldQ < 1 || (wantq && ldQ < n)) {
        *info = -14;
    }
    else if (ldZ < 1 || (wantz && ldZ < n)) {
        *info = -16;
    }

    if (*info != 0) {
        return;
    }

    // Count selected eigenvalues (treating 2x2 blocks as indivisible units)
    int n1 = 0;
    if (!lquery || ijob != TGSEN_REORDER_ONLY) {
        for (int k = 0; k < n;) {
            const int blk = dblock_size(A, ldA, n, k);
            if (dblock_is_selected(A, ldA, n, select, k)) {
                n1 += blk;
            }
            k += blk;
        }
    }
    const int n2 = n - n1;
    const int mn2 = n1 * n2;
    *m = n1;

    const bool wantp = (ijob == TGSEN_COND_EIG || ijob == TGSEN_COND_AND_DIF_FROB || ijob == TGSEN_COND_AND_DIF_ONE);
    const bool wantd1 = (ijob == TGSEN_DIF_FROB || ijob == TGSEN_COND_AND_DIF_FROB);
    const bool wantd2 = (ijob == TGSEN_DIF_ONE || ijob == TGSEN_COND_AND_DIF_ONE);
    const bool wantd = (wantd1 || wantd2);

    // Minimum LAPACK-compatible workspace sizes
    int lwmin = 1;
    int liwmin = 1;
    if (ijob == TGSEN_COND_EIG) {
        lwmin = std::max(1, std::max(4 * n + 16, 2 * mn2 + 1));
        liwmin = std::max(1, n + 6);
    }
    else if (ijob == TGSEN_DIF_FROB || ijob == TGSEN_COND_AND_DIF_FROB) {
        lwmin = std::max(1, std::max(4 * n + 16, 4 * mn2 + 1));
        liwmin = std::max(1, n + 6);
    }
    else if (ijob == TGSEN_DIF_ONE || ijob == TGSEN_COND_AND_DIF_ONE) {
        lwmin = std::max(1, std::max(4 * n + 16, 4 * mn2 + 1));
        liwmin = std::max(1, 2 * mn2 + n + 6);
    }
    else {
        lwmin = std::max(1, 4 * n + 16);
        liwmin = 1;
    }

    // Optimal blocked reordering workspace
    int nw_opt = std::min((int)TGSEN_NW_OPT, std::max((int)TGSEN_NW_MIN, n));
    int nw_max_opt = nw_opt + 2;
    int lw_block_opt = (n > 1) ? (2 * nw_max_opt * nw_max_opt + n * nw_max_opt + 4 * nw_max_opt + 16) : 1;
    int lwopt = std::max(lwmin, lw_block_opt);

    if (lquery) {
        work[0] = (double)lwopt;
        iwork[0] = liwmin;
        return;
    }

    if (lwork < lwmin) {
        *info = -22;
        return;
    }
    if (liwork < liwmin) {
        *info = -24;
        return;
    }

    if (n == 0) {
        work[0] = 1.0;
        iwork[0] = 1;
        return;
    }

    // Determine effective blocking parameters fitting inside lwork
    int nw = nw_opt;
    while (nw >= TGSEN_NW_MIN) {
        const int nwm = nw + 2;
        const int req = 2 * nwm * nwm + n * nwm + 4 * nwm + 16;
        if (lwork >= req) {
            break;
        }
        nw -= 8;
    }
    const bool use_blocked = (nw >= TGSEN_NW_MIN && n > TGSEN_P_MIN);
    const int ne = std::max((int)TGSEN_P_MIN, (nw * 2) / 5);
    const int nw_max = nw + 2;

    const int iwantq = wantq ? 1 : 0;
    const int iwantz = wantz ? 1 : 0;
    const int one_int = 1;
    int ierr = 0;

    // Step 1: Collect selected eigenvalues at the top-left of (A, B)
    if (n1 > 0 && n1 < n) {
        if (!use_blocked) {
            // Unblocked fallback via dtgexc_
            int ks = 0;
            for (int k = 0; k < n;) {
                const int blk = dblock_size(A, ldA, n, k);
                if (dblock_is_selected(A, ldA, n, select, k)) {
                    if (k != ks) {
                        int ifst = k + 1;
                        int ilst = ks + 1;
                        dtgexc_(&iwantq, &iwantz, &n, A, &ldA, B, &ldB, Q, &ldQ, Z, &ldZ, &ifst, &ilst, work, &lwork, &ierr);
                        if (ierr > 0) {
                            *info = 1;
                            break;
                        }
                    }
                    ks += blk;
                }
                k += blk;
            }
        }
        else {
            // Blocked Kressner sliding-window algorithm
            double *U_loc = work;
            double *V_loc = U_loc + nw_max * nw_max;
            double *Temp = V_loc + nw_max * nw_max;
            double *work_loc = Temp + n * nw_max;
            const int lwork_loc = 4 * nw_max + 16;

            int top = 0;
            while (top < n && dblock_is_selected(A, ldA, n, select, top)) {
                top += dblock_size(A, ldA, n, top);
            }
            int scan_pos = top;

            while (top < n1 && *info == 0) {
                // Collect next batch of up to `ne` selected eigenvalues from untouched [scan_pos, n)
                int nbatch = 0;
                int batch_first = -1;
                int batch_end = scan_pos;
                int k = scan_pos;
                while (k < n) {
                    const int blk = dblock_size(A, ldA, n, k);
                    if (dblock_is_selected(A, ldA, n, select, k)) {
                        if (nbatch > 0 && nbatch + blk > ne) {
                            break;
                        }
                        if (batch_first < 0) {
                            batch_first = k;
                        }
                        nbatch += blk;
                        batch_end = k + blk;
                        if (nbatch >= ne) {
                            break;
                        }
                    }
                    k += blk;
                }

                if (nbatch == 0) {
                    break;
                }

                // Initialize active contiguous selected cluster [c0, c1) from trailing run ending at batch_end
                int c1 = batch_end;
                int c0 = dprev_block_start(A, ldA, c1);
                while (c0 > batch_first) {
                    const int prev = dprev_block_start(A, ldA, c0);
                    if (!dblock_is_selected(A, ldA, n, select, prev)) {
                        break;
                    }
                    c0 = prev;
                }

                // Sweep active cluster [c0, c1) upward to `top`
                while (c0 > top && *info == 0) {
                    const int p = c1 - c0;

                    // Check if any other selected block lies nearby above c0 in [max(batch_first, c1 - nw), c0)
                    bool has_nearby_sel = false;
                    if (c0 > batch_first) {
                        const int search_lo = std::max(batch_first, c1 - nw);
                        int probe = c0;
                        while (probe > search_lo) {
                            const int prev = dprev_block_start(A, ldA, probe);
                            if (dblock_is_selected(A, ldA, n, select, prev)) {
                                has_nearby_sel = true;
                                break;
                            }
                            probe = prev;
                        }
                    }

                    // Small sparse cluster guard: avoid w^2/(p*q) flop blowup when p < TGSEN_P_MIN
                    if (p < TGSEN_P_MIN && !has_nearby_sel) {
                        int target = top;
                        if (c0 > batch_first) {
                            int probe = c0;
                            while (probe > batch_first) {
                                const int prev = dprev_block_start(A, ldA, probe);
                                if (dblock_is_selected(A, ldA, n, select, prev)) {
                                    target = probe;
                                    break;
                                }
                                probe = prev;
                            }
                        }
                        int dst = target;
                        int src = c0;
                        while (src < c1) {
                            const int blk = dblock_size(A, ldA, n, src);
                            int ifst = src + 1;
                            int ilst = dst + 1;
                            dtgexc_(&iwantq, &iwantz, &n, A, &ldA, B, &ldB, Q, &ldQ, Z, &ldZ, &ifst, &ilst, work, &lwork, &ierr);
                            if (ierr > 0) {
                                *info = 1;
                                break;
                            }
                            dst += blk;
                            src += blk;
                        }
                        c0 = target;
                        c1 = dst;
                        while (c0 > batch_first) {
                            const int prev = dprev_block_start(A, ldA, c0);
                            if (!dblock_is_selected(A, ldA, n, select, prev)) {
                                break;
                            }
                            c0 = prev;
                        }
                        continue;
                    }

                    // Determine computational window [w0, c1)
                    int q_max = nw - p - 1;
                    if (!has_nearby_sel) {
                        q_max = std::min(q_max, 2 * p);
                    }
                    q_max = std::max(1, q_max);
                    int q = std::min(c0 - top, q_max);
                    int w0 = std::max(top, idlapb_tgsen(A, ldA, c0, q));
                    const int m_w = c1 - w0;

                    // Initialize local orthogonal accumulators U_loc = I, V_loc = I
                    memset(U_loc, 0, (size_t)m_w * m_w * sizeof(double));
                    memset(V_loc, 0, (size_t)m_w * m_w * sizeof(double));
                    for (int i = 0; i < m_w; i++) {
                        U_loc[i + i * m_w] = 1.0;
                        V_loc[i + i * m_w] = 1.0;
                    }

                    // Reorder selected blocks inside [w0, c1) to the top of the local window
                    int dst = 0;
                    int pos = 0;
                    bool any_swaps = false;
                    while (pos < m_w) {
                        const int gpos = w0 + pos;
                        const int blk = dblock_size(A, ldA, n, gpos);
                        const bool is_sel = (gpos >= c0) || (gpos >= batch_first && dblock_is_selected(A, ldA, n, select, gpos));
                        if (is_sel) {
                            if (pos > dst) {
                                int ifst = pos + 1;
                                int ilst = dst + 1;
                                dtgexc_(&one_int, &one_int, &m_w, &A[w0 + w0 * ldA], &ldA, &B[w0 + w0 * ldB], &ldB, U_loc, &m_w, V_loc, &m_w, &ifst, &ilst, work_loc, &lwork_loc, &ierr);
                                any_swaps = true;
                                if (ierr > 0) {
                                    *info = 1;
                                    break;
                                }
                            }
                            dst += blk;
                        }
                        pos += blk;
                    }

                    // Always apply accumulated U_loc / V_loc globally to preserve exact orthogonal equivalence
                    if (any_swaps) {
                        dapply_window_updates(wantq, wantz, n, w0, c1, A, ldA, B, ldB, Q, ldQ, Z, ldZ, U_loc, V_loc, Temp);
                    }

                    if (*info != 0) {
                        break;
                    }

                    c0 = w0;
                    c1 = w0 + dst;

                    // Absorb any immediately preceding contiguous selected blocks in [batch_first, c0)
                    while (c0 > batch_first) {
                        const int prev = dprev_block_start(A, ldA, c0);
                        if (!dblock_is_selected(A, ldA, n, select, prev)) {
                            break;
                        }
                        c0 = prev;
                    }
                }

                if (*info != 0) {
                    break;
                }

                top = c1;
                scan_pos = batch_end;
                if (top == scan_pos) {
                    while (top < n && dblock_is_selected(A, ldA, n, select, top)) {
                        top += dblock_size(A, ldA, n, top);
                    }
                    scan_pos = top;
                }
            }
        }
    }

    // Step 2: Compute generalized eigenvalues of the reordered pair (A, B)
    const double safmin = std::numeric_limits<double>::min();
    for (int k = 0; k < n;) {
        if (k + 1 < n && A[(k + 1) + k * ldA] != 0.0) {
            dlag2_(&A[k + k * ldA], &ldA, &B[k + k * ldB], &ldB, &safmin, &beta[k], &beta[k + 1], &alphar[k], &alphar[k + 1], &alphai[k]);
            alphai[k + 1] = -alphai[k];
            k += 2;
        }
        else {
            if (B[k + k * ldB] < 0.0) {
                for (int j = k; j < n; j++) {
                    A[k + j * ldA] = -A[k + j * ldA];
                    B[k + j * ldB] = -B[k + j * ldB];
                }
                if (wantq) {
                    for (int i = 0; i < n; i++) {
                        Q[i + k * ldQ] = -Q[i + k * ldQ];
                    }
                }
            }
            alphar[k] = (A[k + k * ldA] == 0.0) ? 0.0 : A[k + k * ldA];
            alphai[k] = 0.0;
            beta[k] = (B[k + k * ldB] == 0.0) ? 0.0 : B[k + k * ldB];
            k += 1;
        }
    }

    // Step 3: Condition numbers (IJOB = 1..5)
    if (ijob != TGSEN_REORDER_ONLY && *info == 0) {
        if (wantp) {
            *pl = 1.0;
            *pr = 1.0;
        }
        if (wantd) {
            double dscale = 0.0;
            double dsum = 1.0;
            for (int i = 0; i < n; i++) {
                dlassq_(&n, &A[i * ldA], &one_int, &dscale, &dsum);
            }
            double scale_b = 0.0;
            double sum_b = 1.0;
            for (int i = 0; i < n; i++) {
                dlassq_(&n, &B[i * ldB], &one_int, &scale_b, &sum_b);
            }
            const double norm_a = dscale * std::sqrt(dsum);
            const double norm_b = scale_b * std::sqrt(sum_b);
            const double pair_norm = std::hypot(norm_a, norm_b);
            dif[0] = pair_norm;
            dif[1] = pair_norm;
        }

        if (n1 > 0 && n1 < n) {
            if (wantp) {
                // Solve generalized Sylvester equation for R (in work[0..mn2-1]) and L (in work[mn2..2*mn2-1])
                dlacpy_("F", &n1, &n2, &A[n1 * ldA], &ldA, work, &n1);
                dlacpy_("F", &n1, &n2, &B[n1 * ldB], &ldB, &work[mn2], &n1);
                const int ijb = 0;
                double rdscal = 1.0;
                double dif_dummy = 0.0;
                const int lwork_syl = lwork - 2 * mn2;
                dtgsyl_("N", &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, work, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &work[mn2], &n1, &rdscal, &dif_dummy, &work[2 * mn2], &lwork_syl, iwork, &ierr);

                double dscale = 0.0;
                double dsum = 1.0;
                dlassq_(&mn2, work, &one_int, &dscale, &dsum);
                double norm_r = dscale * std::sqrt(dsum);
                *pl = (rdscal == 0.0 && norm_r == 0.0) ? 1.0 : (rdscal / std::hypot(rdscal, norm_r));

                dscale = 0.0;
                dsum = 1.0;
                dlassq_(&mn2, &work[mn2], &one_int, &dscale, &dsum);
                double norm_l = dscale * std::sqrt(dsum);
                *pr = (rdscal == 0.0 && norm_l == 0.0) ? 1.0 : (rdscal / std::hypot(rdscal, norm_l));
            }

            if (wantd1) {
                // Frobenius-norm based Difu and Difl via dtgsyl_
                const int ijb = 1;
                double rdscal = 1.0;
                const int lwork_syl = lwork - 2 * mn2;
                dtgsyl_("N", &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, work, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &work[mn2], &n1, &rdscal, &dif[0], &work[2 * mn2], &lwork_syl, iwork, &ierr);
                dtgsyl_("N", &ijb, &n2, &n1, &A[n1 + n1 * ldA], &ldA, A, &ldA, work, &n2, &B[n1 + n1 * ldB], &ldB, B, &ldB, &work[mn2], &n2, &rdscal, &dif[1], &work[2 * mn2], &lwork_syl, iwork, &ierr);
            }
            else if (wantd2) {
                // 1-norm based Difu and Difl via dlacn2_ + dtgsyl_
                const int n2mn = 2 * mn2;
                const int ijb = 0;
                const int lwork_syl = lwork - 4 * mn2;
                double *x = work;
                double *v = &work[n2mn];
                double *wsyl = &work[2 * n2mn];

                for (int idif = 0; idif < 2; idif++) {
                    int kase = 0;
                    int isave[3] = { 0, 0, 0 };
                    double est = 0.0;
                    double rdscal = 1.0;
                    double dif_dummy = 0.0;
                    while (true) {
                        dlacn2_(&n2mn, v, x, iwork, &est, &kase, isave);
                        if (kase == 0) {
                            break;
                        }
                        const char *trans = (kase == 1) ? "N" : "T";
                        if (idif == 0) {
                            dtgsyl_(trans, &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, x, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &x[mn2], &n1, &rdscal, &dif_dummy, wsyl, &lwork_syl, &iwork[n2mn], &ierr);
                        }
                        else {
                            dtgsyl_(trans, &ijb, &n2, &n1, &A[n1 + n1 * ldA], &ldA, A, &ldA, x, &n2, &B[n1 + n1 * ldB], &ldB, B, &ldB, &x[mn2], &n2, &rdscal, &dif_dummy, wsyl, &lwork_syl, &iwork[n2mn], &ierr);
                        }
                        if (rdscal != 1.0 && rdscal != 0.0) {
                            // Note: LAPACK dtgsen divides est by rdscal via scaling or reciprocal
                        }
                    }
                    dif[idif] = (est > 0.0) ? (rdscal / est) : 0.0;
                }
            }
        }
    }

    work[0] = (double)lwopt;
    iwork[0] = liwmin;
}
