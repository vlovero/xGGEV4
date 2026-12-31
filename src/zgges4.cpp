#include "xggev4.h"
#include "xggev4_internal.h"
#include "xtgsen3.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <limits>

extern "C" {
    double zlange_(const char *norm, const int *m, const int *n, const std::complex<double> *A, const int *ldA, double *work);
    void zlascl_(const char *type, const int *kl, const int *ku, const double *cfrom, const double *cto, const int *m, const int *n, std::complex<double> *A, const int *lda, int *info);
    void zgeqrf_(const int *m, const int *n, std::complex<double> *A, const int *lda, std::complex<double> *tau, std::complex<double> *work, const int *lwork, int *info);
    void zunmqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const std::complex<double> *A, const int *lda, const std::complex<double> *tau, std::complex<double> *C, const int *ldc, std::complex<double> *work, const int *lwork, int *info);
    void zgerqf_(const int *m, const int *n, std::complex<double> *A, const int *lda, std::complex<double> *tau, std::complex<double> *work, const int *lwork, int *info);
    void zunmrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const std::complex<double> *A, const int *lda, const std::complex<double> *tau, std::complex<double> *C, const int *ldc, std::complex<double> *work, const int *lwork, int *info);
    void zlaqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, std::complex<double> *A, const int *lda, std::complex<double> *B, const int *ldb, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *Q, const int *ldq, std::complex<double> *Z, const int *ldz, std::complex<double> *work, const int *lwork, double *rwork, const int *rec, int *info);
}

void zgges4(const char *jobvsl, const char *jobvsr, const char *sort, zselctg_t selctg, const int n, std::complex<double> *A, const int ldA, std::complex<double> *B, const int ldB, int *sdim, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *vsl, const int ldvsl, std::complex<double> *vsr, const int ldvsr, std::complex<double> *work, const int lwork, double *rwork, int *bwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, ierr;
    std::complex<double> dummy[1] = { std::complex<double>(0.0, 0.0) };
    double tol;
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
        *info = -14;
        return;
    }
    if (ldvsr < 1 || (wantvsr && ldvsr < n)) {
        *info = -16;
        return;
    }

    workneeded = 1;
    if (n > 0) {
        zggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, rwork, jpvt, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        zgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, rwork, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        zgeqrf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        zunmqr_("L", "C", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        zgerqf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        zunmrq_("R", "C", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        zlaqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &one, &n, A, &ldA, B, &ldB, alpha, beta, vsl, &ldvsl, vsr, &ldvsr, dummy, &lwork_query, rwork, &zero, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        if (wantsort) {
            int idum[1] = { 0 };
            int m_dum = 0;
            double pvsl = 0.0, pvsr = 0.0, dif_dum[2] = { 0.0, 0.0 };
            ztgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alpha, beta, vsl, ldvsl, vsr, ldvsr, &m_dum, &pvsl, &pvsr, dif_dum, dummy, -1, idum, -1, &ierr);
            workneeded = std::max(workneeded, (int)dummy[0].real());
        }
    }

    if (lwork == -1) {
        *info = 0;
        work[0] = std::complex<double>((double)workneeded, 0.0);
        return;
    }

    if (lwork < workneeded) {
        *info = -18;
        return;
    }

    *sdim = 0;
    if (n == 0) {
        *info = 0;
        work[0] = std::complex<double>(1.0, 0.0);
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const double eps = std::numeric_limits<double>::epsilon();
    const double safmin = std::numeric_limits<double>::min();
    const double smlnum = std::sqrt(safmin) / eps;
    const double bignum = 1.0 / smlnum;

    double anrm = zlange_("M", &n, &n, A, &ldA, rwork);
    double anrmto = 1.0;
    bool ilascl = false;
    if ((anrm > 0.0 && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        zlascl_("G", &zero, &zero, &anrm, &anrmto, &n, &n, A, &ldA, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    double bnrm = zlange_("M", &n, &n, B, &ldB, rwork);
    double bnrmto = 1.0;
    bool ilbscl = false;
    if ((bnrm > 0.0 && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        zlascl_("G", &zero, &zero, &bnrm, &bnrmto, &n, &n, B, &ldB, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    // Step 1: Preprocessing
    zggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, work, lwork, rwork, jpvt, &ierr);
    if (ierr != 0) {
        *info = n + 1;
        return;
    }
    tol = work[1].real();
    ninfinite = 0;
    for (k = 0; k < n; k++) {
        if (tol < std::abs(B[k * ldB + k])) {
            break;
        }
        ninfinite++;
        memset(&B[ldB * k], 0, (size_t)ninfinite * sizeof(std::complex<double>));
    }
    k = ninfinite;

    // Step 2: Deflation
    if (ninfinite > 0) {
        zggdef(wantvsl, wantvsr, n, k, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, work, lwork, &ierr);
        if (ierr != 0) {
            *info = n + 1;
            return;
        }
    }

    for (i = k; i < n; i++) {
        if (tol < std::abs(B[i * ldB + i])) {
            continue;
        }
        B[i * ldB + i] = std::complex<double>(tol, 0.0);
    }

    // Step 3: Blocked Hessenberg-Triangular Reduction
    zgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, work, lwork, rwork, &ierr);
    if (ierr != 0) {
        *info = n + 1;
        return;
    }

    // Step 4: Multishift QZ
    if (ninfinite < n) {
        const int ilo_qz = ninfinite + 1;
        zlaqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &ilo_qz, &n, A, &ldA, B, &ldB, alpha, beta, vsl, &ldvsl, vsr, &ldvsr, work, &lwork, rwork, &zero, &ierr);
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
            alpha[i] = A[i * ldA + i];
            beta[i] = std::complex<double>(0.0, 0.0);
        }
    }
    else {
        for (i = 0; i < n; i++) {
            alpha[i] = A[i * ldA + i];
            beta[i] = std::complex<double>(0.0, 0.0);
        }
    }

    // Step 5: Reorder eigenvalues using blocked ztgsen3 if SORT == 'S'
    if (wantsort && *info == 0) {
        if (ilascl) {
            zlascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alpha, &n, &ierr);
        }
        if (ilbscl) {
            zlascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
        }

        for (int idx = 0; idx < n; idx++) {
            bwork[idx] = selctg(&alpha[idx], &beta[idx]) ? 1 : 0;
        }

        int idum[1] = { 0 };
        double pvsl = 0.0, pvsr = 0.0, dif_dum[2] = { 0.0, 0.0 };
        ztgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alpha, beta, vsl, ldvsl, vsr, ldvsr, sdim, &pvsl, &pvsr, dif_dum, work, lwork, idum, 1, &ierr);
        if (ierr == 1) {
            *info = n + 3;
        }
    }

    // Step 6: Undo scaling
    if (ilascl) {
        zlascl_("U", &zero, &zero, &anrmto, &anrm, &n, &n, A, &ldA, &ierr);
        zlascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alpha, &n, &ierr);
    }
    if (ilbscl) {
        zlascl_("U", &zero, &zero, &bnrmto, &bnrm, &n, &n, B, &ldB, &ierr);
        zlascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
    }

    if (wantsort && *info == 0) {
        bool lastsl = true;
        *sdim = 0;
        for (int idx = 0; idx < n; idx++) {
            const bool cursl = (selctg(&alpha[idx], &beta[idx]) != 0);
            if (cursl) {
                (*sdim)++;
            }
            if (cursl && !lastsl) {
                *info = n + 2;
            }
            lastsl = cursl;
        }
    }

    work[0] = std::complex<double>((double)workneeded, 0.0);
}
