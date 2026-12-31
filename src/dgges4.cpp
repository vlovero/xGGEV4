#include "xggev4.h"
#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

extern "C" {
    double dlange_(const char *norm, const int *m, const int *n, const double *A, const int *ldA, double *work);
    void dlascl_(const char *type, const int *kl, const int *ku, const double *cfrom, const double *cto, const int *m, const int *n, double *A, const int *lda, int *info);
    void dlaset_(const char *uplo, const int *m, const int *n, const double *alpha, const double *beta, double *A, const int *lda);
    void dggbal_(const char *job, const int *n, double *A, const int *lda, double *B, const int *ldb, int *ilo, int *ihi, double *lscale, double *rscale, double *work, int *info);
    void dggbak_(const char *job, const char *side, const int *n, const int *ilo, const int *ihi, const double *lscale, const double *rscale, const int *m, double *V, const int *ldv, int *info);
    void dgeqrf_(const int *m, const int *n, double *A, const int *lda, double *tau, double *work, const int *lwork, int *info);
    void dormqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const double *A, const int *lda, const double *tau, double *C, const int *ldc, double *work, const int *lwork, int *info);
    void dgerqf_(const int *m, const int *n, double *A, const int *lda, double *tau, double *work, const int *lwork, int *info);
    void dormrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const double *A, const int *lda, const double *tau, double *C, const int *ldc, double *work, const int *lwork, int *info);
    void dlaqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, double *A, const int *lda, double *B, const int *ldb, double *alphar, double *alphai, double *beta, double *Q, const int *ldq, double *Z, const int *ldz, double *work, const int *lwork, const int *rec, int *info);
}

void dgges4(const char *jobvsl, const char *jobvsr, const char *sort, dselctg_t selctg, const int n, double *A, const int ldA, double *B, const int ldB, int *sdim, double *alphar, double *alphai, double *beta, double *vsl, const int ldvsl, double *vsr, const int ldvsr, double *work, const int lwork, int *bwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, ierr;
    double dummy[1] = { 0.0 }, tol;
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

    // Workspace queries
    workneeded = 1;
    if (n > 0) {
        dggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, jpvt, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        dgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        dgeqrf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dormqr_("L", "T", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dgerqf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dormrq_("R", "T", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)*dummy);
        dlaqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &one, &n, A, &ldA, B, &ldB, alphar, alphai, beta, vsl, &ldvsl, vsr, &ldvsr, dummy, &lwork_query, &zero, &ierr);
        workneeded = std::max(workneeded, (int)*dummy);
        if (wantsort) {
            int idum[1] = { 0 };
            int m_dum = 0;
            double pvsl = 0.0, pvsr = 0.0, dif_dum[2] = { 0.0, 0.0 };
            dtgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, &m_dum, &pvsl, &pvsr, dif_dum, dummy, -1, idum, -1, &ierr);
            workneeded = std::max(workneeded, (int)*dummy);
        }
        workneeded += 2 * n;
    }

    if (lwork == -1) {
        *info = 0;
        work[0] = (double)workneeded;
        return;
    }

    if (lwork < workneeded) {
        *info = -19;
        return;
    }

    *sdim = 0;
    if (n == 0) {
        *info = 0;
        work[0] = 1.0;
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const double eps = std::numeric_limits<double>::epsilon();
    const double safmin = std::numeric_limits<double>::min();
    const double smlnum = std::sqrt(safmin) / eps;
    const double bignum = 1.0 / smlnum;

    double anrm = dlange_("M", &n, &n, A, &ldA, work);
    double anrmto = 1.0;
    bool ilascl = false;
    if ((anrm > 0.0 && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        dlascl_("G", &zero, &zero, &anrm, &anrmto, &n, &n, A, &ldA, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    double bnrm = dlange_("M", &n, &n, B, &ldB, work);
    double bnrmto = 1.0;
    bool ilbscl = false;
    if ((bnrm > 0.0 && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        dlascl_("G", &zero, &zero, &bnrm, &bnrmto, &n, &n, B, &ldB, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    // Step 0b: Permutation balancing (isolates already-triangular rows/columns orthogonally)
    double *lscale = work;
    double *rscale = &work[n];
    double *iwork_d = &work[2 * n];
    const int lwork_d = lwork - 2 * n;
    int ilo_bal = 1;
    int ihi_bal = n;
    dggbal_("P", &n, A, &ldA, B, &ldB, &ilo_bal, &ihi_bal, lscale, rscale, iwork_d, &ierr);

    tol = 0.0;
    ninfinite = 0;

    if (ilo_bal == ihi_bal) {
        // Matrix pair is already upper triangular after permutation balancing
        const double dzero = 0.0;
        const double done = 1.0;
        if (wantvsl) {
            dlaset_("F", &n, &n, &dzero, &done, vsl, &ldvsl);
        }
        if (wantvsr) {
            dlaset_("F", &n, &n, &dzero, &done, vsr, &ldvsr);
        }
        for (i = 0; i < n; i++) {
            if (B[i * ldB + i] < 0.0) {
                for (ptrdiff_t j = i; j < n; j++) {
                    A[j * ldA + i] = -A[j * ldA + i];
                    B[j * ldB + i] = -B[j * ldB + i];
                }
                if (wantvsl) {
                    vsl[i * ldvsl + i] = -vsl[i * ldvsl + i];
                }
            }
            alphar[i] = (A[i * ldA + i] == 0.0) ? 0.0 : A[i * ldA + i];
            alphai[i] = 0.0;
            beta[i] = (B[i * ldB + i] == 0.0) ? 0.0 : B[i * ldB + i];
        }
    }
    else {
        // Step 1: Preprocessing (RRRQ on B)
        dggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, iwork_d, lwork_d, jpvt, &ierr);
        if (ierr != 0) {
            *info = n + 1;
            return;
        }
        tol = iwork_d[1];
        for (k = 0; k < n; k++) {
            if (tol < std::abs(B[k * ldB + k])) {
                break;
            }
            ninfinite++;
            memset(&B[ldB * k], 0, (size_t)ninfinite * sizeof(double));
        }
        k = ninfinite;

        // Step 2: Deflation of infinite eigenvalues
        if (ninfinite > 0) {
            dggdef(wantvsl, wantvsr, n, k, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, iwork_d, lwork_d, &ierr);
            if (ierr != 0) {
                *info = n + 1;
                return;
            }
        }

        // Perturb tiny remaining diagonal entries of B within O(eps * ||B||)
        for (i = k; i < n; i++) {
            if (tol < std::abs(B[i * ldB + i])) {
                continue;
            }
            B[i * ldB + i] = tol;
        }

        // Step 3: Blocked Hessenberg-Triangular Reduction
        dgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, iwork_d, lwork_d, &ierr);
        if (ierr != 0) {
            *info = n + 1;
            return;
        }

        // Step 4: Multishift QZ (always JOB = 'S' for generalized Schur form)
        if (ninfinite < n) {
            const int ilo_qz = ninfinite + 1;
            dlaqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &ilo_qz, &n, A, &ldA, B, &ldB, alphar, alphai, beta, vsl, &ldvsl, vsr, &ldvsr, iwork_d, &lwork_d, &zero, &ierr);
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
                if (A[i * ldA + i] < 0.0) {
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
                alphar[i] = (A[i * ldA + i] == 0.0) ? 0.0 : A[i * ldA + i];
                alphai[i] = 0.0;
                beta[i] = 0.0;
            }
        }
        else {
            for (i = 0; i < n; i++) {
                if (A[i * ldA + i] < 0.0) {
                    for (ptrdiff_t j = i; j < n; j++) {
                        A[j * ldA + i] = -A[j * ldA + i];
                    }
                    if (wantvsl) {
                        for (ptrdiff_t r = 0; r < n; r++) {
                            vsl[i * ldvsl + r] = -vsl[i * ldvsl + r];
                        }
                    }
                }
                alphar[i] = (A[i * ldA + i] == 0.0) ? 0.0 : A[i * ldA + i];
                alphai[i] = 0.0;
                beta[i] = 0.0;
            }
        }
    }

    // Normalize -0.0 to +0.0 on eigenvalues so selctg sees canonical zeros
    for (i = 0; i < n; i++) {
        if (alphar[i] == 0.0) {
            alphar[i] = 0.0;
        }
        if (alphai[i] == 0.0) {
            alphai[i] = 0.0;
        }
        if (beta[i] == 0.0) {
            beta[i] = 0.0;
        }
    }

    // Step 5: Reorder eigenvalues using blocked dtgsen3 if SORT == 'S'
    if (wantsort && *info == 0) {
        if (tol > 0.0) {
            const double anrm_scaled = ilascl ? anrmto : anrm;
            const double tol_a = (double)n * eps * anrm_scaled;
            for (int idx = 0; idx < n;) {
                if (idx + 1 < n && A[(idx + 1) + idx * ldA] != 0.0) {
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

        // Temporarily unscale eigenvalues so selctg sees true unscaled values
        if (ilascl) {
            dlascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphar, &n, &ierr);
            dlascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphai, &n, &ierr);
        }
        if (ilbscl) {
            dlascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
        }

        for (int idx = 0; idx < n; idx++) {
            bwork[idx] = selctg(&alphar[idx], &alphai[idx], &beta[idx]) ? 1 : 0;
        }

        int idum[1] = { 0 };
        double pvsl = 0.0, pvsr = 0.0, dif_dum[2] = { 0.0, 0.0 };
        dtgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, sdim, &pvsl, &pvsr, dif_dum, iwork_d, lwork_d, idum, 1, &ierr);
        if (ierr == 1) {
            *info = n + 3;
        }
    }

    // Back-transform Schur vectors for permutation balancing
    if (wantvsl) {
        dggbak_("P", "L", &n, &ilo_bal, &ihi_bal, lscale, rscale, &n, vsl, &ldvsl, &ierr);
    }
    if (wantvsr) {
        dggbak_("P", "R", &n, &ilo_bal, &ihi_bal, lscale, rscale, &n, vsr, &ldvsr, &ierr);
    }

    // Step 6: Undo scaling on (S, T) and eigenvalues
    if (ilascl) {
        dlascl_("H", &zero, &zero, &anrmto, &anrm, &n, &n, A, &ldA, &ierr);
        dlascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphar, &n, &ierr);
        dlascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alphai, &n, &ierr);
    }
    if (ilbscl) {
        dlascl_("U", &zero, &zero, &bnrmto, &bnrm, &n, &n, B, &ldB, &ierr);
        dlascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
    }

    // Verify selection after reordering and unscaling (matching LAPACK dgges3)
    if (wantsort && *info == 0) {
        bool lastsl = true;
        bool lst2sl = true;
        *sdim = 0;
        int ip = 0;
        for (int idx = 0; idx < n; idx++) {
            const bool cursl = (selctg(&alphar[idx], &alphai[idx], &beta[idx]) != 0);
            if (alphai[idx] == 0.0) {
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

    work[0] = (double)workneeded;
}
