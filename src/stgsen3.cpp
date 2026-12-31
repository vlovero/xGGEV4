#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

extern "C" {
    void sgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const float *alpha, const float *a, const int *lda, const float *b, const int *ldb, const float *beta, float *c, const int *ldc);
    void stgexc_(const int *wantq, const int *wantz, const int *n, float *a, const int *lda, float *b, const int *ldb, float *q, const int *ldq, float *z, const int *ldz, int *ifst, int *ilst, float *work, const int *lwork, int *info);
    void slag2_(const float *a, const int *lda, const float *b, const int *ldb, const float *safmin, float *scale1, float *scale2, float *wr1, float *wr2, float *wi);
    void stgsyl_(const char *trans, const int *ijob, const int *m, const int *n, const float *a, const int *lda, const float *b, const int *ldb, float *c, const int *ldc, const float *d, const int *ldd, const float *e, const int *lde, float *f, const int *ldf, float *scale, float *dif, float *work, const int *lwork, int *iwork, int *info);
    void slacn2_(const int *n, float *v, float *x, int *isgn, float *est, int *kase, int *isave);
    void slassq_(const int *n, const float *x, const int *incx, float *scale, float *sumsq);
    void slacpy_(const char *uplo, const int *m, const int *n, const float *a, const int *lda, float *b, const int *ldb);
}

static inline int islapb_tgsen(const float *A, const int ldA, const int curr, const int bsize)
{
    int idx = std::max(0, curr - bsize);
    if (idx > 0 && A[idx + (idx - 1) * ldA] != 0.0f) {
        idx -= 1;
    }
    return idx;
}

static inline int sblock_size(const float *A, const int ldA, const int n, const int k)
{
    return (k + 1 < n && A[(k + 1) + k * ldA] != 0.0f) ? 2 : 1;
}

static inline int sblock_is_selected(const float *A, const int ldA, const int n, const int *select, const int k)
{
    if (k + 1 < n && A[(k + 1) + k * ldA] != 0.0f) {
        return (select[k] || select[k + 1]) ? 1 : 0;
    }
    return select[k] ? 1 : 0;
}

static inline int sprev_block_start(const float *A, const int ldA, const int pos)
{
    if (pos >= 2 && A[(pos - 1) + (pos - 2) * ldA] != 0.0f) {
        return pos - 2;
    }
    return pos - 1;
}

static void sapply_window_updates(const bool wantq, const bool wantz, const int n, const int w0, const int c1, float *A, const int ldA, float *B, const int ldB, float *Q, const int ldQ, float *Z, const int ldZ, const float *U_loc, const float *V_loc, float *Temp)
{
    const int m_w = c1 - w0;
    const float one = 1.0f;
    const float zero = 0.0f;

    if (w0 > 0) {
        sgemm_("N", "N", &w0, &m_w, &m_w, &one, &A[w0 * ldA], &ldA, V_loc, &m_w, &zero, Temp, &w0);
        for (int j = 0; j < m_w; j++) {
            memcpy(&A[(w0 + j) * ldA], &Temp[j * w0], (size_t)w0 * sizeof(float));
        }

        sgemm_("N", "N", &w0, &m_w, &m_w, &one, &B[w0 * ldB], &ldB, V_loc, &m_w, &zero, Temp, &w0);
        for (int j = 0; j < m_w; j++) {
            memcpy(&B[(w0 + j) * ldB], &Temp[j * w0], (size_t)w0 * sizeof(float));
        }
    }

    if (c1 < n) {
        const int rem = n - c1;
        sgemm_("T", "N", &m_w, &rem, &m_w, &one, U_loc, &m_w, &A[w0 + c1 * ldA], &ldA, &zero, Temp, &m_w);
        for (int j = 0; j < rem; j++) {
            memcpy(&A[w0 + (c1 + j) * ldA], &Temp[j * m_w], (size_t)m_w * sizeof(float));
        }

        sgemm_("T", "N", &m_w, &rem, &m_w, &one, U_loc, &m_w, &B[w0 + c1 * ldB], &ldB, &zero, Temp, &m_w);
        for (int j = 0; j < rem; j++) {
            memcpy(&B[w0 + (c1 + j) * ldB], &Temp[j * m_w], (size_t)m_w * sizeof(float));
        }
    }

    if (wantq) {
        sgemm_("N", "N", &n, &m_w, &m_w, &one, &Q[w0 * ldQ], &ldQ, U_loc, &m_w, &zero, Temp, &n);
        for (int j = 0; j < m_w; j++) {
            memcpy(&Q[(w0 + j) * ldQ], &Temp[j * n], (size_t)n * sizeof(float));
        }
    }

    if (wantz) {
        sgemm_("N", "N", &n, &m_w, &m_w, &one, &Z[w0 * ldZ], &ldZ, V_loc, &m_w, &zero, Temp, &n);
        for (int j = 0; j < m_w; j++) {
            memcpy(&Z[(w0 + j) * ldZ], &Temp[j * n], (size_t)n * sizeof(float));
        }
    }
}

void stgsen3(const int ijob, const bool wantq, const bool wantz, const int *select, const int n, float *A, const int ldA, float *B, const int ldB, float *alphar, float *alphai, float *beta, float *Q, const int ldQ, float *Z, const int ldZ, int *m, float *pl, float *pr, float *dif, float *work, const int lwork, int *iwork, const int liwork, int *info)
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

    int n1 = 0;
    if (!lquery || ijob != TGSEN_REORDER_ONLY) {
        for (int k = 0; k < n;) {
            const int blk = sblock_size(A, ldA, n, k);
            if (sblock_is_selected(A, ldA, n, select, k)) {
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

    int nw_opt = std::min((int)TGSEN_NW_OPT, std::max((int)TGSEN_NW_MIN, n));
    int nw_max_opt = nw_opt + 2;
    int lw_block_opt = (n > 1) ? (2 * nw_max_opt * nw_max_opt + n * nw_max_opt + 4 * nw_max_opt + 16) : 1;
    int lwopt = std::max(lwmin, lw_block_opt);

    if (lquery) {
        work[0] = (float)lwopt;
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
        work[0] = 1.0f;
        iwork[0] = 1;
        return;
    }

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

    if (n1 > 0 && n1 < n) {
        if (!use_blocked) {
            int ks = 0;
            for (int k = 0; k < n;) {
                const int blk = sblock_size(A, ldA, n, k);
                if (sblock_is_selected(A, ldA, n, select, k)) {
                    if (k != ks) {
                        int ifst = k + 1;
                        int ilst = ks + 1;
                        stgexc_(&iwantq, &iwantz, &n, A, &ldA, B, &ldB, Q, &ldQ, Z, &ldZ, &ifst, &ilst, work, &lwork, &ierr);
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
            float *U_loc = work;
            float *V_loc = U_loc + nw_max * nw_max;
            float *Temp = V_loc + nw_max * nw_max;
            float *work_loc = Temp + n * nw_max;
            const int lwork_loc = 4 * nw_max + 16;

            int top = 0;
            while (top < n && sblock_is_selected(A, ldA, n, select, top)) {
                top += sblock_size(A, ldA, n, top);
            }
            int scan_pos = top;

            while (top < n1 && *info == 0) {
                int nbatch = 0;
                int batch_first = -1;
                int batch_end = scan_pos;
                int k = scan_pos;
                while (k < n) {
                    const int blk = sblock_size(A, ldA, n, k);
                    if (sblock_is_selected(A, ldA, n, select, k)) {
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

                int c1 = batch_end;
                int c0 = sprev_block_start(A, ldA, c1);
                while (c0 > batch_first) {
                    const int prev = sprev_block_start(A, ldA, c0);
                    if (!sblock_is_selected(A, ldA, n, select, prev)) {
                        break;
                    }
                    c0 = prev;
                }

                while (c0 > top && *info == 0) {
                    const int p = c1 - c0;

                    bool has_nearby_sel = false;
                    if (c0 > batch_first) {
                        const int search_lo = std::max(batch_first, c1 - nw);
                        int probe = c0;
                        while (probe > search_lo) {
                            const int prev = sprev_block_start(A, ldA, probe);
                            if (sblock_is_selected(A, ldA, n, select, prev)) {
                                has_nearby_sel = true;
                                break;
                            }
                            probe = prev;
                        }
                    }

                    if (p < TGSEN_P_MIN && !has_nearby_sel) {
                        int target = top;
                        if (c0 > batch_first) {
                            int probe = c0;
                            while (probe > batch_first) {
                                const int prev = sprev_block_start(A, ldA, probe);
                                if (sblock_is_selected(A, ldA, n, select, prev)) {
                                    target = probe;
                                    break;
                                }
                                probe = prev;
                            }
                        }
                        int dst = target;
                        int src = c0;
                        while (src < c1) {
                            const int blk = sblock_size(A, ldA, n, src);
                            int ifst = src + 1;
                            int ilst = dst + 1;
                            stgexc_(&iwantq, &iwantz, &n, A, &ldA, B, &ldB, Q, &ldQ, Z, &ldZ, &ifst, &ilst, work, &lwork, &ierr);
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
                            const int prev = sprev_block_start(A, ldA, c0);
                            if (!sblock_is_selected(A, ldA, n, select, prev)) {
                                break;
                            }
                            c0 = prev;
                        }
                        continue;
                    }

                    int q_max = nw - p - 1;
                    if (!has_nearby_sel) {
                        q_max = std::min(q_max, 2 * p);
                    }
                    q_max = std::max(1, q_max);
                    int q = std::min(c0 - top, q_max);
                    int w0 = std::max(top, islapb_tgsen(A, ldA, c0, q));
                    const int m_w = c1 - w0;

                    memset(U_loc, 0, (size_t)m_w * m_w * sizeof(float));
                    memset(V_loc, 0, (size_t)m_w * m_w * sizeof(float));
                    for (int i = 0; i < m_w; i++) {
                        U_loc[i + i * m_w] = 1.0f;
                        V_loc[i + i * m_w] = 1.0f;
                    }

                    int dst = 0;
                    int pos = 0;
                    bool any_swaps = false;
                    while (pos < m_w) {
                        const int gpos = w0 + pos;
                        const int blk = sblock_size(A, ldA, n, gpos);
                        const bool is_sel = (gpos >= c0) || (gpos >= batch_first && sblock_is_selected(A, ldA, n, select, gpos));
                        if (is_sel) {
                            if (pos > dst) {
                                int ifst = pos + 1;
                                int ilst = dst + 1;
                                stgexc_(&one_int, &one_int, &m_w, &A[w0 + w0 * ldA], &ldA, &B[w0 + w0 * ldB], &ldB, U_loc, &m_w, V_loc, &m_w, &ifst, &ilst, work_loc, &lwork_loc, &ierr);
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

                    if (any_swaps) {
                        sapply_window_updates(wantq, wantz, n, w0, c1, A, ldA, B, ldB, Q, ldQ, Z, ldZ, U_loc, V_loc, Temp);
                    }

                    if (*info != 0) {
                        break;
                    }

                    c0 = w0;
                    c1 = w0 + dst;

                    while (c0 > batch_first) {
                        const int prev = sprev_block_start(A, ldA, c0);
                        if (!sblock_is_selected(A, ldA, n, select, prev)) {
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
                    while (top < n && sblock_is_selected(A, ldA, n, select, top)) {
                        top += sblock_size(A, ldA, n, top);
                    }
                    scan_pos = top;
                }
            }
        }
    }

    const float safmin = std::numeric_limits<float>::min();
    for (int k = 0; k < n;) {
        if (k + 1 < n && A[(k + 1) + k * ldA] != 0.0f) {
            slag2_(&A[k + k * ldA], &ldA, &B[k + k * ldB], &ldB, &safmin, &beta[k], &beta[k + 1], &alphar[k], &alphar[k + 1], &alphai[k]);
            alphai[k + 1] = -alphai[k];
            k += 2;
        }
        else {
            if (B[k + k * ldB] < 0.0f) {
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
            alphar[k] = (A[k + k * ldA] == 0.0f) ? 0.0f : A[k + k * ldA];
            alphai[k] = 0.0f;
            beta[k] = (B[k + k * ldB] == 0.0f) ? 0.0f : B[k + k * ldB];
            k += 1;
        }
    }

    if (ijob != TGSEN_REORDER_ONLY && *info == 0) {
        if (wantp) {
            *pl = 1.0f;
            *pr = 1.0f;
        }
        if (wantd) {
            float dscale = 0.0f;
            float dsum = 1.0f;
            for (int i = 0; i < n; i++) {
                slassq_(&n, &A[i * ldA], &one_int, &dscale, &dsum);
            }
            float scale_b = 0.0f;
            float sum_b = 1.0f;
            for (int i = 0; i < n; i++) {
                slassq_(&n, &B[i * ldB], &one_int, &scale_b, &sum_b);
            }
            const float norm_a = dscale * std::sqrt(dsum);
            const float norm_b = scale_b * std::sqrt(sum_b);
            const float pair_norm = std::hypot(norm_a, norm_b);
            dif[0] = pair_norm;
            dif[1] = pair_norm;
        }

        if (n1 > 0 && n1 < n) {
            if (wantp) {
                slacpy_("F", &n1, &n2, &A[n1 * ldA], &ldA, work, &n1);
                slacpy_("F", &n1, &n2, &B[n1 * ldB], &ldB, &work[mn2], &n1);
                const int ijb = 0;
                float rdscal = 1.0f;
                float dif_dummy = 0.0f;
                const int lwork_syl = lwork - 2 * mn2;
                stgsyl_("N", &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, work, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &work[mn2], &n1, &rdscal, &dif_dummy, &work[2 * mn2], &lwork_syl, iwork, &ierr);

                float dscale = 0.0f;
                float dsum = 1.0f;
                slassq_(&mn2, work, &one_int, &dscale, &dsum);
                float norm_r = dscale * std::sqrt(dsum);
                *pl = (rdscal == 0.0f && norm_r == 0.0f) ? 1.0f : (rdscal / std::hypot(rdscal, norm_r));

                dscale = 0.0f;
                dsum = 1.0f;
                slassq_(&mn2, &work[mn2], &one_int, &dscale, &dsum);
                float norm_l = dscale * std::sqrt(dsum);
                *pr = (rdscal == 0.0f && norm_l == 0.0f) ? 1.0f : (rdscal / std::hypot(rdscal, norm_l));
            }

            if (wantd1) {
                const int ijb = 1;
                float rdscal = 1.0f;
                const int lwork_syl = lwork - 2 * mn2;
                stgsyl_("N", &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, work, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &work[mn2], &n1, &rdscal, &dif[0], &work[2 * mn2], &lwork_syl, iwork, &ierr);
                stgsyl_("N", &ijb, &n2, &n1, &A[n1 + n1 * ldA], &ldA, A, &ldA, work, &n2, &B[n1 + n1 * ldB], &ldB, B, &ldB, &work[mn2], &n2, &rdscal, &dif[1], &work[2 * mn2], &lwork_syl, iwork, &ierr);
            }
            else if (wantd2) {
                const int n2mn = 2 * mn2;
                const int ijb = 0;
                const int lwork_syl = lwork - 4 * mn2;
                float *x = work;
                float *v = &work[n2mn];
                float *wsyl = &work[2 * n2mn];

                for (int idif = 0; idif < 2; idif++) {
                    int kase = 0;
                    int isave[3] = { 0, 0, 0 };
                    float est = 0.0f;
                    float rdscal = 1.0f;
                    float dif_dummy = 0.0f;
                    while (true) {
                        slacn2_(&n2mn, v, x, iwork, &est, &kase, isave);
                        if (kase == 0) {
                            break;
                        }
                        const char *trans = (kase == 1) ? "N" : "T";
                        if (idif == 0) {
                            stgsyl_(trans, &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, x, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &x[mn2], &n1, &rdscal, &dif_dummy, wsyl, &lwork_syl, &iwork[n2mn], &ierr);
                        }
                        else {
                            stgsyl_(trans, &ijb, &n2, &n1, &A[n1 + n1 * ldA], &ldA, A, &ldA, x, &n2, &B[n1 + n1 * ldB], &ldB, B, &ldB, &x[mn2], &n2, &rdscal, &dif_dummy, wsyl, &lwork_syl, &iwork[n2mn], &ierr);
                        }
                    }
                    dif[idif] = (est > 0.0f) ? (rdscal / est) : 0.0f;
                }
            }
        }
    }

    work[0] = (float)lwopt;
    iwork[0] = liwmin;
}
