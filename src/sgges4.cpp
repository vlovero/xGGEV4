#include "xggev4.h"
#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

extern "C" {
    float slange_(const char *norm, const int *m, const int *n, const float *A, const int *ldA, float *work);
    void slascl_(const char *type, const int *kl, const int *ku, const float *cfrom, const float *cto, const int *m, const int *n, float *A, const int *lda, int *info);
    void slaset_(const char *uplo, const int *m, const int *n, const float *alpha, const float *beta, float *A, const int *lda);
    void sggbal_(const char *job, const int *n, float *A, const int *lda, float *B, const int *ldb, int *ilo, int *ihi, float *lscale, float *rscale, float *work, int *info);
    void sggbak_(const char *job, const char *side, const int *n, const int *ilo, const int *ihi, const float *lscale, const float *rscale, const int *m, float *V, const int *ldv, int *info);
    void sgeqrf_(const int *m, const int *n, float *A, const int *lda, float *tau, float *work, const int *lwork, int *info);
    void sormqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const float *A, const int *lda, const float *tau, float *C, const int *ldc, float *work, const int *lwork, int *info);
    void sgerqf_(const int *m, const int *n, float *A, const int *lda, float *tau, float *work, const int *lwork, int *info);
    void sormrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const float *A, const int *lda, const float *tau, float *C, const int *ldc, float *work, const int *lwork, int *info);
    void slaqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, float *A, const int *lda, float *B, const int *ldb, float *alphar, float *alphai, float *beta, float *Q, const int *ldq, float *Z, const int *ldz, float *work, const int *lwork, const int *rec, int *info);
}

void sgges4(const char *jobvsl, const char *jobvsr, const char *sort, sselctg_t selctg, const int n, float *A, const int ldA, float *B, const int ldB, int *sdim, float *alphar, float *alphai, float *beta, float *vsl, const int ldvsl, float *vsr, const int ldvsr, float *work, const int lwork, int *bwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, ierr;
    float dummy[1] = { 0.0f }, tol;
    bool wantvsl, wantvsr, wantsort;
    ptrdiff_t i, k;
    const int ld_query = std::max(1, n);
    const int one = 1;
    const int zero = 0;
    const int lwork_query = -1;

    *info = 0;
    wantvsl = (*jobvsl == 'V' || *jobvsl == 'v');
    wantvsr = (*jobvsr == 'V' || *jobvsr == 'v');
    wantsort = (*sort == 'S' || *sort == 's');

    if (!wantvsl && *jobvsl != 'N' && *jobvsl != 'n') {
        *info = -1;
        return;
    }
    if (!wantvsr && *jobvsr != 'N' && *jobvsr != 'n') {
        *info = -2;
        return;
    }
    if (!wantsort && *sort != 'N' && *sort != 'n') {
        *info = -3;
        return;
    }
    if (n < 0) {
        *info = -5;
        return;
    }
    if (ldA < ld_query) {
        *info = -7;
        return;
    }
    if (ldB < ld_query) {
        *info = -9;
        return;
    }
    if (ldvsl < 1 || (wantvsl && ldvsl < n)) {
        *info = -15;
        return;
    }
    if (ldvsr < 1 || (wantvsr && ldvsr < n)) {
        *info = -17;
        return;
    }

    workneeded = 1;
    if (n > 0) {
        sggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, jpvt, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        sgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        sgeqrf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        sormqr_("L", "T", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        sgerqf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        sormrq_("R", "T", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        slaqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &one, &n, A, &ldA, B, &ldB, alphar, alphai, beta, vsl, &ldvsl, vsr, &ldvsr, dummy, &lwork_query, &zero, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        if (wantsort) {
            int idum[1] = { 0 };
            int m_dum = 0;
            float pvsl = 0.0f, pvsr = 0.0f, dif_dum[2] = { 0.0f, 0.0f };
            stgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, &m_dum, &pvsl, &pvsr, dif_dum, dummy, -1, idum, -1, &ierr);
            workneeded = std::max(workneeded, (int)*dummy);
        }
        workneeded += 2 * n;
    }

    if (lwork == -1) {
        *info = 0;
        work[0] = (float)workneeded;
        return;
    }

    if (lwork < workneeded) {
        *info = -19;
        return;
    }

    *sdim = 0;
    if (n == 0) {
        *info = 0;
        work[0] = 1.0f;
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const float eps = std::numeric_limits<float>::epsilon();
    const float safmin = std::numeric_limits<float>::min();
    const float smlnum = std::sqrt(safmin) / eps;
    const float bignum = 1.0f / smlnum;

    float anrm = slange_("M", &n, &n, A, &ldA, work);
    float anrmto = 1.0f;
    bool ilascl = false;
    if ((anrm > 0.0f && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        slascl_("G", &zero, &zero, &anrm, &anrmto, &n, &n, A, &ldA, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    float bnrm = slange_("M", &n, &n, B, &ldB, work);
    float bnrmto = 1.0f;
    bool ilbscl = false;
    if ((bnrm > 0.0f && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        slascl_("G", &zero, &zero, &bnrm, &bnrmto, &n, &n, B, &ldB, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    // Step 0b: Permutation balancing (isolates already-triangular rows/columns orthogonally)
    float *lscale = work;
    float *rscale = &work[n];
    float *iwork_s = &work[2 * n];
    const int lwork_s = lwork - 2 * n;
    int ilo_bal = 1;
    int ihi_bal = n;
    sggbal_("P", &n, A, &ldA, B, &ldB, &ilo_bal, &ihi_bal, lscale, rscale, iwork_s, &ierr);

    tol = 0.0f;
    ninfinite = 0;

    if (ilo_bal == ihi_bal) {
        const float fzero = 0.0f;
        const float fone = 1.0f;
        if (wantvsl) {
            slaset_("F", &n, &n, &fzero, &fone, vsl, &ldvsl);
        }
        if (wantvsr) {
            slaset_("F", &n, &n, &fzero, &fone, vsr, &ldvsr);
        }
        for (i = 0; i < n; i++) {
            if (B[i * ldB + i] < 0.0f) {
                for (ptrdiff_t j = i; j < n; j++) {
                    A[j * ldA + i] = -A[j * ldA + i];
                    B[j * ldB + i] = -B[j * ldB + i];
                }
                if (wantvsl) {
                    vsl[i * ldvsl + i] = -vsl[i * ldvsl + i];
                }
            }
            alphar[i] = (A[i * ldA + i] == 0.0f) ? 0.0f : A[i * ldA + i];
            alphai[i] = 0.0f;
            beta[i] = (B[i * ldB + i] == 0.0f) ? 0.0f : B[i * ldB + i];
        }
    }
    else {
        // Step 1: Preprocessing
        sggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, iwork_s, lwork_s, jpvt, &ierr);
        if (ierr != 0) {
            *info = n + 1;
            return;
        }
        tol = iwork_s[1];
        for (k = 0; k < n; k++) {
            if (tol < std::abs(B[k * ldB + k])) {
                break;
            }
            ninfinite++;
            memset(&B[ldB * k], 0, (size_t)ninfinite * sizeof(float));
        }
        k = ninfinite;

        // Step 2: Deflation
        if (ninfinite > 0) {
            sggdef(wantvsl, wantvsr, n, k, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, iwork_s, lwork_s, &ierr);
            if (ierr != 0) {
                *info = n + 1;
                return;
            }
        }

        for (i = k; i < n; i++) {
            if (tol < std::abs(B[i * ldB + i])) {
                continue;
            }
            B[i * ldB + i] = tol;
        }

        // Step 3: Blocked Hessenberg-Triangular Reduction
        sgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, iwork_s, lwork_s, &ierr);
        if (ierr != 0) {
            *info = n + 1;
            return;
        }

        // Step 4: Multishift QZ
        if (ninfinite < n) {
            const int ilo_qz = ninfinite + 1;
            slaqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &ilo_qz, &n, A, &ldA, B, &ldB, alphar, alphai, beta, vsl, &ldvsl, vsr, &ldvsr, iwork_s, &lwork_s, &zero, &ierr);
            if (ierr != 0) {
                if (ierr > 0 && ierr <= n) {
                    *info = ierr;
                }
                else if (ierr > n && ierr <= 2 * n) {
                    *info = ierr - n;
                }
                else {
                    *info = n + 1;
                }
            }
            for (i = 0; i < ninfinite; i++) {
                if (A[i * ldA + i] < 0.0f) {
                    for (ptrdiff_t j = i; j < n; j++) {
                        A[j * ldA + i] = -A[j * ldA + i];
                        B[j * ldB + i] = -B[j * ldB + i];
                    }
                    if (wantvsl) {
                        for (ptrdiff_t r = 0; r < n; r++) {
                            vsl[i * ldvsl + r] = -vsl[i * ldvsl + r];
                        }
                    }
                }
                alphar[i] = (A[i * ldA + i] == 0.0f) ? 0.0f : A[i * ldA + i];
                alphai[i] = 0.0f;
                beta[i] = 0.0f;
            }
        }
        else {
            for (i = 0; i < n; i++) {
                if (A[i * ldA + i] < 0.0f) {
                    for (ptrdiff_t j = i; j < n; j++) {
                        A[j * ldA + i] = -A[j * ldA + i];
                    }
                    if (wantvsl) {
                        for (ptrdiff_t r = 0; r < n; r++) {
                            vsl[i * ldvsl + r] = -vsl[i * ldvsl + r];
                        }
                    }
                }
                alphar[i] = (A[i * ldA + i] == 0.0f) ? 0.0f : A[i * ldA + i];
                alphai[i] = 0.0f;
                beta[i] = 0.0f;
            }
        }
    }

    for (i = 0; i < n; i++) {
        if (alphar[i] == 0.0f) {
            alphar[i] = 0.0f;
        }
        if (alphai[i] == 0.0f) {
            alphai[i] = 0.0f;
        }
        if (beta[i] == 0.0f) {
            beta[i] = 0.0f;
        }
    }

    // Step 5: Reorder eigenvalues using blocked stgsen3 if SORT == 'S'
    if (wantsort && *info == 0) {
        if (tol > 0.0f) {
            const float anrm_scaled = ilascl ? anrmto : anrm;
            const float tol_a = (float)n * eps * anrm_scaled;
            for (int idx = 0; idx < n;) {
                if (idx + 1 < n && A[(idx + 1) + idx * ldA] != 0.0f) {
                    idx += 2;
                    continue;
                }
                if (std::abs(B[idx * ldB + idx]) <= tol && std::abs(A[idx * ldA + idx]) <= tol_a) {
                    B[idx * ldB + idx] = tol;
                    beta[idx] = tol;
                }
                idx += 1;
            }
        }

        if (ilascl) {
            slascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphar, &n, &ierr);
            slascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphai, &n, &ierr);
        }
        if (ilbscl) {
            slascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
        }

        for (int idx = 0; idx < n; idx++) {
            bwork[idx] = selctg(&alphar[idx], &alphai[idx], &beta[idx]) ? 1 : 0;
        }

        int idum[1] = { 0 };
        float pvsl = 0.0f, pvsr = 0.0f, dif_dum[2] = { 0.0f, 0.0f };
        stgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, sdim, &pvsl, &pvsr, dif_dum, iwork_s, lwork_s, idum, 1, &ierr);
        if (ierr == 1) {
            *info = n + 3;
        }
    }

    // Back-transform Schur vectors for permutation balancing
    if (wantvsl) {
        sggbak_("P", "L", &n, &ilo_bal, &ihi_bal, lscale, rscale, &n, vsl, &ldvsl, &ierr);
    }
    if (wantvsr) {
        sggbak_("P", "R", &n, &ilo_bal, &ihi_bal, lscale, rscale, &n, vsr, &ldvsr, &ierr);
    }

    // Step 6: Undo scaling
    if (ilascl) {
        slascl_("H", &zero, &zero, &anrmto, &anrm, &n, &n, A, &ldA, &ierr);
        slascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphar, &n, &ierr);
        slascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphai, &n, &ierr);
    }
    if (ilbscl) {
        slascl_("U", &zero, &zero, &bnrmto, &bnrm, &n, &n, B, &ldB, &ierr);
        slascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
    }

    if (wantsort && *info == 0) {
        bool lastsl = true;
        bool lst2sl = true;
        *sdim = 0;
        int ip = 0;
        for (int idx = 0; idx < n; idx++) {
            const bool cursl = (selctg(&alphar[idx], &alphai[idx], &beta[idx]) != 0);
            if (alphai[idx] == 0.0f) {
                if (cursl) {
                    (*sdim)++;
                }
                ip = 0;
                if (cursl && !lastsl) {
                    *info = n + 2;
                }
            }
            else {
                if (ip == 1) {
                    const bool pair_sel = cursl || lastsl;
                    lastsl = pair_sel;
                    if (pair_sel) {
                        *sdim += 2;
                    }
                    ip = -1;
                    if (pair_sel && !lst2sl) {
                        *info = n + 2;
                    }
                }
                else {
                    ip = 1;
                }
            }
            lst2sl = lastsl;
            lastsl = cursl;
        }
    }

    work[0] = (float)workneeded;
}
