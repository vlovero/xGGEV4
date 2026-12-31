#pragma once

#include <complex>
#include <cstddef>

enum CompMode
{
    COMP_NONE = 0,
    COMP_INIT = 1,
    COMP_UPDATE = 2
};

void sggev4(const char *jobvl, const char *jobvr, const int n, float *A, const int ldA, float *B, const int ldB, float *alphar, float *alphai, float *beta, float *vl, const int ldvl, float *vr, const int ldvr, float *work, const int lwork, int *jpvt, int *info);
void dggev4(const char *jobvl, const char *jobvr, const int n, double *A, const int ldA, double *B, const int ldB, double *alphar, double *alphai, double *beta, double *vl, const int ldvl, double *vr, const int ldvr, double *work, const int lwork, int *jpvt, int *info);
void cggev4(const char *jobvl, const char *jobvr, const int n, std::complex<float> *A, const int ldA, std::complex<float> *B, const int ldB, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *vl, const int ldvl, std::complex<float> *vr, const int ldvr, std::complex<float> *work, const int lwork, float *rwork, int *jpvt, int *info);
void zggev4(const char *jobvl, const char *jobvr, const int n, std::complex<double> *A, const int ldA, std::complex<double> *B, const int ldB, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *vl, const int ldvl, std::complex<double> *vr, const int ldvr, std::complex<double> *work, const int lwork, double *rwork, int *jpvt, int *info);

typedef int (*sselctg_t)(const float *alphar, const float *alphai, const float *beta);
typedef int (*dselctg_t)(const double *alphar, const double *alphai, const double *beta);
typedef int (*cselctg_t)(const std::complex<float> *alpha, const std::complex<float> *beta);
typedef int (*zselctg_t)(const std::complex<double> *alpha, const std::complex<double> *beta);

void sgges4(const char *jobvsl, const char *jobvsr, const char *sort, sselctg_t selctg, const int n, float *A, const int ldA, float *B, const int ldB, int *sdim, float *alphar, float *alphai, float *beta, float *vsl, const int ldvsl, float *vsr, const int ldvsr, float *work, const int lwork, int *bwork, int *jpvt, int *info);
void dgges4(const char *jobvsl, const char *jobvsr, const char *sort, dselctg_t selctg, const int n, double *A, const int ldA, double *B, const int ldB, int *sdim, double *alphar, double *alphai, double *beta, double *vsl, const int ldvsl, double *vsr, const int ldvsr, double *work, const int lwork, int *bwork, int *jpvt, int *info);
void cgges4(const char *jobvsl, const char *jobvsr, const char *sort, cselctg_t selctg, const int n, std::complex<float> *A, const int ldA, std::complex<float> *B, const int ldB, int *sdim, std::complex<float> *alpha, std::complex<float> *beta, std::complex<float> *vsl, const int ldvsl, std::complex<float> *vsr, const int ldvsr, std::complex<float> *work, const int lwork, float *rwork, int *bwork, int *jpvt, int *info);
void zgges4(const char *jobvsl, const char *jobvsr, const char *sort, zselctg_t selctg, const int n, std::complex<double> *A, const int ldA, std::complex<double> *B, const int ldB, int *sdim, std::complex<double> *alpha, std::complex<double> *beta, std::complex<double> *vsl, const int ldvsl, std::complex<double> *vsr, const int ldvsr, std::complex<double> *work, const int lwork, double *rwork, int *bwork, int *jpvt, int *info);
