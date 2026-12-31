#pragma once

#include <complex>
#include <cstddef>

enum SortMode
{
    SORT_NONE = 0,
    SORT_SELECT = 1
};

enum TgsenJob
{
    TGSEN_REORDER_ONLY = 0,
    TGSEN_COND_EIG = 1,
    TGSEN_DIF_FROB = 2,
    TGSEN_DIF_ONE = 3,
    TGSEN_COND_AND_DIF_FROB = 4,
    TGSEN_COND_AND_DIF_ONE = 5
};

enum TgsenBlockParams
{
    TGSEN_NE_OPT = 32,
    TGSEN_NW_OPT = 80,
    TGSEN_NW_MAX = 82,
    TGSEN_P_MIN = 4,
    TGSEN_NW_MIN = 10
};

void sggprp(const bool wantq, const bool wantz, const int n, float *A, const int ldA, float *B, const int ldB, float *Q, const int ldQ, float *Z, const int ldZ, float *work, const int lwork, int *jpvt, int *info);
void sgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, float *A, const ptrdiff_t ldA, float *B, const ptrdiff_t ldB, float *Q, const ptrdiff_t ldQ, float *Z, const ptrdiff_t ldZ, float *work, int lwork, int *info);
void sggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, float *A, const ptrdiff_t ldA, float *B, const ptrdiff_t ldB, float *vl, const ptrdiff_t ldvl, float *vr, const ptrdiff_t ldvr, float *work, const int lwork, int *info);

void dggprp(const bool wantq, const bool wantz, const int n, double *A, const int ldA, double *B, const int ldB, double *Q, const int ldQ, double *Z, const int ldZ, double *work, const int lwork, int *jpvt, int *info);
void dgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, double *A, const ptrdiff_t ldA, double *B, const ptrdiff_t ldB, double *Q, const ptrdiff_t ldQ, double *Z, const ptrdiff_t ldZ, double *work, int lwork, int *info);
void dggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, double *A, const ptrdiff_t ldA, double *B, const ptrdiff_t ldB, double *vl, const ptrdiff_t ldvl, double *vr, const ptrdiff_t ldvr, double *work, const int lwork, int *info);

void cggprp(const bool wantq, const bool wantz, const int n, std::complex<float> *A, const int ldA, std::complex<float> *B, const int ldB, std::complex<float> *Q, const int ldQ, std::complex<float> *Z, const int ldZ, std::complex<float> *work, const int lwork, float *rwork, int *jpvt, int *info);
void cgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, std::complex<float> *A, const ptrdiff_t ldA, std::complex<float> *B, const ptrdiff_t ldB, std::complex<float> *Q, const ptrdiff_t ldQ, std::complex<float> *Z, const ptrdiff_t ldZ, std::complex<float> *work, int lwork, float *rwork, int *info);
void cggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, std::complex<float> *A, const ptrdiff_t ldA, std::complex<float> *B, const ptrdiff_t ldB, std::complex<float> *vl, const ptrdiff_t ldvl, std::complex<float> *vr, const ptrdiff_t ldvr, std::complex<float> *work, const int lwork, int *info);

void zggprp(const bool wantq, const bool wantz, const int n, std::complex<double> *A, const int ldA, std::complex<double> *B, const int ldB, std::complex<double> *Q, const int ldQ, std::complex<double> *Z, const int ldZ, std::complex<double> *work, const int lwork, double *rwork, int *jpvt, int *info);
void zgghd4(const char *compq, const char *compz, const ptrdiff_t n, const int ilo, const int ihi, std::complex<double> *A, const ptrdiff_t ldA, std::complex<double> *B, const ptrdiff_t ldB, std::complex<double> *Q, const ptrdiff_t ldQ, std::complex<double> *Z, const ptrdiff_t ldZ, std::complex<double> *work, int lwork, double *rwork, int *info);
void zggdef(const bool compvl, const bool compvr, const ptrdiff_t n, const ptrdiff_t k, std::complex<double> *A, const ptrdiff_t ldA, std::complex<double> *B, const ptrdiff_t ldB, std::complex<double> *vl, const ptrdiff_t ldvl, std::complex<double> *vr, const ptrdiff_t ldvr, std::complex<double> *work, const int lwork, int *info);
