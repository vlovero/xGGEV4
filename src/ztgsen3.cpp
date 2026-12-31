#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>

extern "C" {
    void zgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const std::complex<double> *alpha, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, const std::complex<double> *beta, std::complex<double> *c, const int *ldc);
    void ztgexc_(const int *wantq, const int *wantz, const int *n, std::complex<double> *a, const int *lda, std::complex<double> *b, const int *ldb, std::complex<double> *q, const int *ldq, std::complex<double> *z, const int *ldz, const int *ifst, int *ilst, int *info);
    void ztgsyl_(const char *trans, const int *ijob, const int *m, const int *n, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, std::complex<double> *c, const int *ldc, const std::complex<double> *d, const int *ldd, const std::complex<double> *e, const int *lde, std::complex<double> *f, const int *ldf, double *scale, double *dif, std::complex<double> *work, const int *lwork, int *iwork, int *info);
    void zlacn2_(const int *n, std::complex<double> *v, std::complex<double> *x, double *est, int *kase, int *isave);
    void zlassq_(const int *n, const std::complex<double> *x, const int *incx, double *scale, double *sumsq);
    void zlacpy_(const char *uplo, const int *m, const int *n, const std::complex<double> *a, const int *lda, std::complex<double> *b, const int *ldb);
}

static void zapply_window_updates(const bool wantq, const bool wantz, const int n, const int w0, const int c1, std::complex<double> *A, const int ldA, std::complex<double> *B, const int ldB, std::complex<double> *Q, const int ldQ, std::complex<double> *Z, const int ldZ, const std::complex<double> *U_loc, const std::complex<double> *V_loc, std::complex<double> *Temp)
{
    const int m_w = c1 - w0;
    const std::complex<double> one(1.0, 0.0);
    const std::complex<double> zero(0.0, 0.0);

    if (w0 > 0) {
        zgemm_("N", "N", &w0, &m_w, &m_w, &one, &A[w0 * ldA], &ldA, V_loc, &m_w, &zero, Temp, &w0);
        for (int j = 0; j < m_w; j++) {
            memcpy(&A[(w0 + j) * ldA], &Temp[j * w0], (size_t)w0 * sizeof(std::complex<double>));
        }

        zgemm_("N", "N", &w0, &m_w, &m_w, &one, &B[w0 * ldB], &ldB, V_loc, &m_w, &zero, Temp, &w0);
        for (int j = 0; j < m_w; j++) {
            memcpy(&B[(w0 + j) * ldB], &Temp[j * w0], (size_t)w0 * sizeof(std::complex<double>));
        }
    }

    if (c1 < n) {
        const int rem = n - c1;
        zgemm_("C", "N", &m_w, &rem, &m_w, &one, U_loc, &m_w, &A[w0 + c1 * ldA], &ldA, &zero, Temp, &m_w);
        for (int j = 0; j < rem; j++) {
            memcpy(&A[w0 + (c1 + j) * ldA], &Temp[j * m_w], (size_t)m_w * sizeof(std::complex<double>));
        }

        zgemm_("C", "N", &m_w, &rem, &m_w, &one, U_loc, &m_w, &B[w0 + c1 * ldB], &ldB, &zero, Temp, &m_w);
        for (int j = 0; j < rem; j++) {
            memcpy(&B[w0 + (c1 + j) * ldB], &Temp[j * m_w], (size_t)m_w * sizeof(std::complex<double>));
        }
    }

    if (wantq) {
        zgemm_("N", "N", &n, &m_w, &m_w, &one, &Q[w0 * ldQ], &ldQ, U_loc, &m_w, &zero, Temp, &n);
        for (int j = 0; j < m_w; j++) {
            memcpy(&Q[(w0 + j) * ldQ], &Temp[j * n], (size_t)n * sizeof(std::complex<double>));
        }
    }

    if (wantz) {
        zgemm_("N", "N", &n, &m_w, &m_w, &one, &Z[w0 * ldZ], &ldZ, V_loc, &m_w, &zero, Temp, &n);
        for (int j = 0; j < m_w; j++) {
            memcpy(&Z[(w0 + j) * ldZ], &Temp[j * n], (size_t)n * sizeof(std::complex<double>));
        }
    }
}

void ztgsen3(const int ijob, const bool wantq, const bool wantz, const int *select, const int n, std::complex<double> *A, const int ldA, std::complex<double> *B, const int ldB, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *Q, const int ldQ, std::complex<double> *Z, const int ldZ, int *m, double *pl, double *pr, double *dif, std::complex<double> *work, const int lwork, int *iwork, const int liwork, int *info)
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
        *info = -13;
    }
    else if (ldZ < 1 || (wantz && ldZ < n)) {
        *info = -15;
    }

    if (*info != 0) {
        return;
    }

    int n1 = 0;
    if (!lquery || ijob != TGSEN_REORDER_ONLY) {
        for (int k = 0; k < n; k++) {
            if (select[k]) {
                n1++;
            }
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
        lwmin = std::max(1, 2 * mn2 + 1);
        liwmin = std::max(1, n + 6);
    }
    else if (ijob == TGSEN_DIF_FROB || ijob == TGSEN_COND_AND_DIF_FROB || ijob == TGSEN_DIF_ONE || ijob == TGSEN_COND_AND_DIF_ONE) {
        lwmin = std::max(1, 4 * mn2 + 1);
        liwmin = std::max(1, n + 6);
    }

    int nw_opt = std::min((int)TGSEN_NW_OPT, std::max((int)TGSEN_NW_MIN, n));
    int lw_block_opt = (n > 1) ? (2 * nw_opt * nw_opt + n * nw_opt) : 1;
    int lwopt = std::max(lwmin, lw_block_opt);

    if (lquery) {
        work[0] = std::complex<double>((double)lwopt, 0.0);
        iwork[0] = liwmin;
        return;
    }

    if (lwork < lwmin) {
        *info = -21;
        return;
    }
    if (liwork < liwmin) {
        *info = -23;
        return;
    }

    if (n == 0) {
        work[0] = std::complex<double>(1.0, 0.0);
        iwork[0] = 1;
        return;
    }

    int nw = nw_opt;
    while (nw >= TGSEN_NW_MIN) {
        const int req = 2 * nw * nw + n * nw;
        if (lwork >= req) {
            break;
        }
        nw -= 8;
    }
    const bool use_blocked = (nw >= TGSEN_NW_MIN && n > TGSEN_P_MIN);
    const int ne = std::max((int)TGSEN_P_MIN, (nw * 2) / 5);

    const int iwantq = wantq ? 1 : 0;
    const int iwantz = wantz ? 1 : 0;
    const int one_int = 1;
    int ierr = 0;

    if (n1 > 0 && n1 < n) {
        if (!use_blocked) {
            int ks = 0;
            for (int k = 0; k < n; k++) {
                if (select[k]) {
                    if (k != ks) {
                        const int ifst = k + 1;
                        int ilst = ks + 1;
                        ztgexc_(&iwantq, &iwantz, &n, A, &ldA, B, &ldB, Q, &ldQ, Z, &ldZ, &ifst, &ilst, &ierr);
                        if (ierr > 0) {
                            *info = 1;
                            break;
                        }
                    }
                    ks++;
                }
            }
        }
        else {
            std::complex<double> *U_loc = work;
            std::complex<double> *V_loc = U_loc + nw * nw;
            std::complex<double> *Temp = V_loc + nw * nw;

            int top = 0;
            while (top < n && select[top]) {
                top++;
            }
            int scan_pos = top;

            while (top < n1 && *info == 0) {
                int nbatch = 0;
                int batch_first = -1;
                int batch_end = scan_pos;
                for (int k = scan_pos; k < n; k++) {
                    if (select[k]) {
                        if (batch_first < 0) {
                            batch_first = k;
                        }
                        nbatch++;
                        batch_end = k + 1;
                        if (nbatch >= ne) {
                            break;
                        }
                    }
                }

                if (nbatch == 0) {
                    break;
                }

                int c1 = batch_end;
                int c0 = c1 - 1;
                while (c0 > batch_first && select[c0 - 1]) {
                    c0--;
                }

                while (c0 > top && *info == 0) {
                    const int p = c1 - c0;

                    bool has_nearby_sel = false;
                    if (c0 > batch_first) {
                        const int search_lo = std::max(batch_first, c1 - nw);
                        for (int probe = c0 - 1; probe >= search_lo; probe--) {
                            if (select[probe]) {
                                has_nearby_sel = true;
                                break;
                            }
                        }
                    }

                    if (p < TGSEN_P_MIN && !has_nearby_sel) {
                        int target = top;
                        if (c0 > batch_first) {
                            for (int probe = c0 - 1; probe >= batch_first; probe--) {
                                if (select[probe]) {
                                    target = probe + 1;
                                    break;
                                }
                            }
                        }
                        int dst = target;
                        for (int src = c0; src < c1; src++) {
                            const int ifst = src + 1;
                            int ilst = dst + 1;
                            ztgexc_(&iwantq, &iwantz, &n, A, &ldA, B, &ldB, Q, &ldQ, Z, &ldZ, &ifst, &ilst, &ierr);
                            if (ierr > 0) {
                                *info = 1;
                                break;
                            }
                            dst++;
                        }
                        c0 = target;
                        c1 = dst;
                        while (c0 > batch_first && select[c0 - 1]) {
                            c0--;
                        }
                        continue;
                    }

                    int q_max = nw - p;
                    if (!has_nearby_sel) {
                        q_max = std::min(q_max, 2 * p);
                    }
                    q_max = std::max(1, q_max);
                    const int q = std::min(c0 - top, q_max);
                    const int w0 = c0 - q;
                    const int m_w = c1 - w0;

                    memset(U_loc, 0, (size_t)m_w * m_w * sizeof(std::complex<double>));
                    memset(V_loc, 0, (size_t)m_w * m_w * sizeof(std::complex<double>));
                    for (int i = 0; i < m_w; i++) {
                        U_loc[i + i * m_w] = std::complex<double>(1.0, 0.0);
                        V_loc[i + i * m_w] = std::complex<double>(1.0, 0.0);
                    }

                    int dst = 0;
                    bool any_swaps = false;
                    for (int pos = 0; pos < m_w; pos++) {
                        const int gpos = w0 + pos;
                        const bool is_sel = (gpos >= c0) || (gpos >= batch_first && select[gpos]);
                        if (is_sel) {
                            if (pos > dst) {
                                const int ifst = pos + 1;
                                int ilst = dst + 1;
                                ztgexc_(&one_int, &one_int, &m_w, &A[w0 + w0 * ldA], &ldA, &B[w0 + w0 * ldB], &ldB, U_loc, &m_w, V_loc, &m_w, &ifst, &ilst, &ierr);
                                any_swaps = true;
                                if (ierr > 0) {
                                    *info = 1;
                                    break;
                                }
                            }
                            dst++;
                        }
                    }

                    if (any_swaps) {
                        zapply_window_updates(wantq, wantz, n, w0, c1, A, ldA, B, ldB, Q, ldQ, Z, ldZ, U_loc, V_loc, Temp);
                    }

                    if (*info != 0) {
                        break;
                    }

                    c0 = w0;
                    c1 = w0 + dst;

                    while (c0 > batch_first && select[c0 - 1]) {
                        c0--;
                    }
                }

                if (*info != 0) {
                    break;
                }

                top = c1;
                scan_pos = batch_end;
                if (top == scan_pos) {
                    while (top < n && select[top]) {
                        top++;
                    }
                    scan_pos = top;
                }
            }
        }
    }

    for (int k = 0; k < n; k++) {
        alpha[k] = A[k + k * ldA];
        beta[k] = B[k + k * ldB];
    }

    if (ijob != TGSEN_REORDER_ONLY && *info == 0) {
        if (wantp) {
            *pl = 1.0;
            *pr = 1.0;
        }
        if (wantd) {
            double dscale = 0.0;
            double dsum = 1.0;
            for (int i = 0; i < n; i++) {
                zlassq_(&n, &A[i * ldA], &one_int, &dscale, &dsum);
            }
            double scale_b = 0.0;
            double sum_b = 1.0;
            for (int i = 0; i < n; i++) {
                zlassq_(&n, &B[i * ldB], &one_int, &scale_b, &sum_b);
            }
            const double norm_a = dscale * std::sqrt(dsum);
            const double norm_b = scale_b * std::sqrt(sum_b);
            const double pair_norm = std::hypot(norm_a, norm_b);
            dif[0] = pair_norm;
            dif[1] = pair_norm;
        }

        if (n1 > 0 && n1 < n) {
            if (wantp) {
                zlacpy_("F", &n1, &n2, &A[n1 * ldA], &ldA, work, &n1);
                zlacpy_("F", &n1, &n2, &B[n1 * ldB], &ldB, &work[mn2], &n1);
                const int ijb = 0;
                double rdscal = 1.0;
                double dif_dummy = 0.0;
                const int lwork_syl = lwork - 2 * mn2;
                ztgsyl_("N", &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, work, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &work[mn2], &n1, &rdscal, &dif_dummy, &work[2 * mn2], &lwork_syl, iwork, &ierr);

                double dscale = 0.0;
                double dsum = 1.0;
                zlassq_(&mn2, work, &one_int, &dscale, &dsum);
                double norm_r = dscale * std::sqrt(dsum);
                *pl = (rdscal == 0.0 && norm_r == 0.0) ? 1.0 : (rdscal / std::hypot(rdscal, norm_r));

                dscale = 0.0;
                dsum = 1.0;
                zlassq_(&mn2, &work[mn2], &one_int, &dscale, &dsum);
                double norm_l = dscale * std::sqrt(dsum);
                *pr = (rdscal == 0.0 && norm_l == 0.0) ? 1.0 : (rdscal / std::hypot(rdscal, norm_l));
            }

            if (wantd1) {
                const int ijb = 1;
                double rdscal = 1.0;
                const int lwork_syl = lwork - 2 * mn2;
                ztgsyl_("N", &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, work, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &work[mn2], &n1, &rdscal, &dif[0], &work[2 * mn2], &lwork_syl, iwork, &ierr);
                ztgsyl_("N", &ijb, &n2, &n1, &A[n1 + n1 * ldA], &ldA, A, &ldA, work, &n2, &B[n1 + n1 * ldB], &ldB, B, &ldB, &work[mn2], &n2, &rdscal, &dif[1], &work[2 * mn2], &lwork_syl, iwork, &ierr);
            }
            else if (wantd2) {
                const int n2mn = 2 * mn2;
                const int ijb = 0;
                const int lwork_syl = lwork - 4 * mn2;
                std::complex<double> *x = work;
                std::complex<double> *v = &work[n2mn];
                std::complex<double> *wsyl = &work[2 * n2mn];

                for (int idif = 0; idif < 2; idif++) {
                    int kase = 0;
                    int isave[3] = { 0, 0, 0 };
                    double est = 0.0;
                    double rdscal = 1.0;
                    double dif_dummy = 0.0;
                    while (true) {
                        zlacn2_(&n2mn, v, x, &est, &kase, isave);
                        if (kase == 0) {
                            break;
                        }
                        const char *trans = (kase == 1) ? "N" : "C";
                        if (idif == 0) {
                            ztgsyl_(trans, &ijb, &n1, &n2, A, &ldA, &A[n1 + n1 * ldA], &ldA, x, &n1, B, &ldB, &B[n1 + n1 * ldB], &ldB, &x[mn2], &n1, &rdscal, &dif_dummy, wsyl, &lwork_syl, iwork, &ierr);
                        }
                        else {
                            ztgsyl_(trans, &ijb, &n2, &n1, &A[n1 + n1 * ldA], &ldA, A, &ldA, x, &n2, &B[n1 + n1 * ldB], &ldB, B, &ldB, &x[mn2], &n2, &rdscal, &dif_dummy, wsyl, &lwork_syl, iwork, &ierr);
                        }
                    }
                    dif[idif] = (est > 0.0) ? (rdscal / est) : 0.0;
                }
            }
        }
    }

    // Standardize diagonal of B to be real non-negative (matching LAPACK zgges3/ztgsen)
    for (int k = 0; k < n; k++) {
        const double absb = std::abs(B[k + k * ldB]);
        if (absb > 0.0) {
            const std::complex<double> d = std::conj(B[k + k * ldB]) / absb;
            const std::complex<double> dconj = std::conj(d);
            for (int j = k; j < n; j++) {
                A[k + j * ldA] *= d;
                B[k + j * ldB] *= d;
            }
            B[k + k * ldB] = std::complex<double>(absb, 0.0);
            if (wantq) {
                for (int i = 0; i < n; i++) {
                    Q[i + k * ldQ] *= dconj;
                }
            }
        }
        alpha[k] = A[k + k * ldA];
        beta[k] = B[k + k * ldB];
    }

    work[0] = std::complex<double>((double)lwopt, 0.0);
    iwork[0] = liwmin;
}
