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
    float clange_(const char *norm, const int *m, const int *n, const std::complex<float> *A, const int *ldA, float *work);
    void clascl_(const char *type, const int *kl, const int *ku, const float *cfrom, const float *cto, const int *m, const int *n, std::complex<float> *A, const int *lda, int *info);
    void cgeqrf_(const int *m, const int *n, std::complex<float> *A, const int *lda, std::complex<float> *tau, std::complex<float> *work, const int *lwork, int *info);
    void cunmqr_(const char *side, const char *trans, const int *m, const int *n, const int *k, const std::complex<float> *A, const int *lda, const std::complex<float> *tau, std::complex<float> *C, const int *ldc, std::complex<float> *work, const int *lwork, int *info);
    void cgerqf_(const int *m, const int *n, std::complex<float> *A, const int *lda, std::complex<float> *tau, std::complex<float> *work, const int *lwork, int *info);
    void cunmrq_(const char *side, const char *trans, const int *m, const int *n, const int *k, const std::complex<float> *A, const int *lda, const std::complex<float> *tau, std::complex<float> *C, const int *ldc, std::complex<float> *work, const int *lwork, int *info);
    void claqz0_(const char *wants, const char *wantq, const char *wantz, const int *n, const int *ilo, const int *ihi, std::complex<float> *A, const int *lda, std::complex<float> *B, const int *ldb, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *Q, const int *ldq, std::complex<float> *Z, const int *ldz, std::complex<float> *work, const int *lwork, float *rwork, const int *rec, int *info);
}

void cgges4(const char *jobvsl, const char *jobvsr, const char *sort, cselctg_t selctg, const int n, std::complex<float> *A, const int ldA, std::complex<float> *B, const int ldB, int *sdim, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *vsl, const int ldvsl, std::complex<float> *vsr, const int ldvsr, std::complex<float> *work, const int lwork, float *rwork, int *bwork, int *jpvt, int *info)
{
    int workneeded, ninfinite, ierr;
    std::complex<float> dummy[1] = { std::complex<float>(0.0f, 0.0f) };
    float tol;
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
        cggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, rwork, jpvt, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, 0, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, dummy, -1, rwork, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        cgeqrf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        cunmqr_("L", "C", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        cgerqf_(&n, &n, A, &ldA, NULL, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        cunmrq_("R", "C", &n, &n, &n, A, &ldA, NULL, NULL, &ld_query, dummy, &lwork_query, &ierr);
        workneeded = std::max(workneeded, n + (int)dummy[0].real());
        claqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &one, &n, A, &ldA, B, &ldB, alpha, beta, vsl, &ldvsl, vsr, &ldvsr, dummy, &lwork_query, rwork, &zero, &ierr);
        workneeded = std::max(workneeded, (int)dummy[0].real());
        if (wantsort) {
            int idum[1] = { 0 };
            int m_dum = 0;
            float pvsl = 0.0f, pvsr = 0.0f, dif_dum[2] = { 0.0f, 0.0f };
            ctgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alpha, beta, vsl, ldvsl, vsr, ldvsr, &m_dum, &pvsl, &pvsr, dif_dum, dummy, -1, idum, -1, &ierr);
            workneeded = std::max(workneeded, (int)dummy[0].real());
        }
    }

    if (lwork == -1) {
        *info = 0;
        work[0] = std::complex<float>((float)workneeded, 0.0f);
        return;
    }

    if (lwork < workneeded) {
        *info = -18;
        return;
    }

    *sdim = 0;
    if (n == 0) {
        *info = 0;
        work[0] = std::complex<float>(1.0f, 0.0f);
        return;
    }

    // Step 0: Scale A and B if max element is outside [smlnum, bignum]
    const float eps = std::numeric_limits<float>::epsilon();
    const float safmin = std::numeric_limits<float>::min();
    const float smlnum = std::sqrt(safmin) / eps;
    const float bignum = 1.0f / smlnum;

    float anrm = clange_("M", &n, &n, A, &ldA, rwork);
    float anrmto = 1.0f;
    bool ilascl = false;
    if ((anrm > 0.0f && anrm < smlnum) || anrm > bignum) {
        ilascl = true;
    }
    if (ilascl) {
        clascl_("G", &zero, &zero, &anrm, &anrmto, &n, &n, A, &ldA, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    float bnrm = clange_("M", &n, &n, B, &ldB, rwork);
    float bnrmto = 1.0f;
    bool ilbscl = false;
    if ((bnrm > 0.0f && bnrm < smlnum) || bnrm > bignum) {
        ilbscl = true;
    }
    if (ilbscl) {
        clascl_("G", &zero, &zero, &bnrm, &bnrmto, &n, &n, B, &ldB, &ierr);
        if (ierr != 0) {
            *info = ierr;
            return;
        }
    }

    // Step 1: Preprocessing
    cggprp(wantvsl, wantvsr, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, work, lwork, rwork, jpvt, &ierr);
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
        memset(&B[ldB * k], 0, (size_t)ninfinite * sizeof(std::complex<float>));
    }
    k = ninfinite;

    // Step 2: Deflation
    if (ninfinite > 0) {
        cggdef(wantvsl, wantvsr, n, k, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, work, lwork, &ierr);
        if (ierr != 0) {
            *info = n + 1;
            return;
        }
    }

    for (i = k; i < n; i++) {
        if (tol < std::abs(B[i * ldB + i])) {
            continue;
        }
        B[i * ldB + i] = std::complex<float>(tol, 0.0f);
    }

    // Step 3: Blocked Hessenberg-Triangular Reduction
    cgghd4(wantvsl ? "V" : "N", wantvsr ? "V" : "N", n, (int)k, n, A, ldA, B, ldB, vsl, ldvsl, vsr, ldvsr, work, lwork, rwork, &ierr);
    if (ierr != 0) {
        *info = n + 1;
        return;
    }

    // Step 4: Multishift QZ
    if (ninfinite < n) {
        const int ilo_qz = ninfinite + 1;
        claqz0_("S", wantvsl ? "V" : "N", wantvsr ? "V" : "N", &n, &ilo_qz, &n, A, &ldA, B, &ldB, alpha, beta, vsl, &ldvsl, vsr, &ldvsr, work, &lwork, rwork, &zero, &ierr);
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
            beta[i] = std::complex<float>(0.0f, 0.0f);
        }
    }
    else {
        for (i = 0; i < n; i++) {
            alpha[i] = A[i * ldA + i];
            beta[i] = std::complex<float>(0.0f, 0.0f);
        }
    }

    // Step 5: Reorder eigenvalues using blocked ctgsen3 if SORT == 'S'
    if (wantsort && *info == 0) {
        if (ilascl) {
            clascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alpha, &n, &ierr);
        }
        if (ilbscl) {
            clascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
        }

        for (int idx = 0; idx < n; idx++) {
            bwork[idx] = selctg(&alpha[idx], &beta[idx]) ? 1 : 0;
        }

        int idum[1] = { 0 };
        float pvsl = 0.0f, pvsr = 0.0f, dif_dum[2] = { 0.0f, 0.0f };
        ctgsen3(TGSEN_REORDER_ONLY, wantvsl, wantvsr, bwork, n, A, ldA, B, ldB, alpha, beta, vsl, ldvsl, vsr, ldvsr, sdim, &pvsl, &pvsr, dif_dum, work, lwork, idum, 1, &ierr);
        if (ierr == 1) {
            *info = n + 3;
        }
    }

    // Step 6: Undo scaling
    if (ilascl) {
        clascl_("U", &zero, &zero, &anrmto, &anrm, &n, &n, A, &ldA, &ierr);
        clascl_("G", &zero, &zero, &anrmto, &anrm, &n, &one, alpha, &n, &ierr);
    }
    if (ilbscl) {
        clascl_("U", &zero, &zero, &bnrmto, &bnrm, &n, &n, B, &ldB, &ierr);
        clascl_("G", &zero, &zero, &bnrmto, &bnrm, &n, &one, beta, &n, &ierr);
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

    work[0] = std::complex<float>((float)workneeded, 0.0f);
}
