      PROGRAM TEST_LAPACK_CGGEV4
      IMPLICIT NONE
*
      INTEGER            TOTAL_FAILS, TOTAL_RUNS, TOTAL_ERRS
      COMMON /TESTSTATS/ TOTAL_FAILS, TOTAL_RUNS, TOTAL_ERRS
*
      INTEGER            CGG_SIZES( 7 ), MED_SIZES( 1 ),
     $                   LARGE_SIZES( 1 )
      INTEGER            INFO1, INFO2, INFO3, REG_FAILS
*
      TOTAL_FAILS = 0
      TOTAL_RUNS = 0
      TOTAL_ERRS = 0
*
      CGG_SIZES( 1 ) = 0
      CGG_SIZES( 2 ) = 1
      CGG_SIZES( 3 ) = 2
      CGG_SIZES( 4 ) = 3
      CGG_SIZES( 5 ) = 5
      CGG_SIZES( 6 ) = 10
      CGG_SIZES( 7 ) = 16
      MED_SIZES( 1 ) = 32
      LARGE_SIZES( 1 ) = 64
*
      PRINT *, '=== Running Reference-LAPACK CDRGEV3 (Fortran)',
     $         ' sizes: 0, 1, 2, 3, 5, 10, 16, thresh=20 ==='
      CALL RUN_SUITE( CGG_SIZES, 7, 20.0E0, INFO1 )
*
      PRINT *, '=== Running Reference-LAPACK CDRGEV3 (Fortran)',
     $         ' size: 32, thresh=40 ==='
      CALL RUN_SUITE( MED_SIZES, 1, 40.0E0, INFO2 )
*
      PRINT *, '=== Running Reference-LAPACK CDRGEV3 (Fortran)',
     $         ' size: 64, thresh=80 ==='
      CALL RUN_SUITE( LARGE_SIZES, 1, 80.0E0, INFO3 )
*
      CALL RUN_REGRESSION_TESTS( REG_FAILS )
*
      WRITE( *, 9000 ) TOTAL_FAILS, TOTAL_ERRS, TOTAL_RUNS, REG_FAILS
 9000 FORMAT( /, 'Summary: ', I0, ' LAPACK failures, ', I0,
     $        ' LAPACK errors across ', I0, ' tests, ', I0,
     $        ' regression failures' )
*
      IF ( TOTAL_FAILS .NE. 0 .OR. TOTAL_ERRS .NE. 0 .OR.
     $     REG_FAILS .NE. 0 .OR. INFO1 .NE. 0 .OR. INFO2 .NE. 0 .OR.
     $     INFO3 .NE. 0 ) THEN
         STOP 1
      END IF
      END
*
      SUBROUTINE ALASVM( TYPE, NOUT, NFAIL, NRUN, NERRS )
      IMPLICIT NONE
      CHARACTER*3        TYPE
      INTEGER            NOUT, NFAIL, NRUN, NERRS
      INTEGER            TOTAL_FAILS, TOTAL_RUNS, TOTAL_ERRS
      COMMON /TESTSTATS/ TOTAL_FAILS, TOTAL_RUNS, TOTAL_ERRS
*
      TOTAL_FAILS = TOTAL_FAILS + NFAIL
      TOTAL_RUNS = TOTAL_RUNS + NRUN
      TOTAL_ERRS = TOTAL_ERRS + NERRS
      IF ( NFAIL .GT. 0 ) THEN
         WRITE( NOUT, 9999 ) TYPE, NFAIL, NRUN
      ELSE
         WRITE( NOUT, 9998 ) TYPE, NRUN
      END IF
      IF ( NERRS .GT. 0 ) THEN
         WRITE( NOUT, 9997 ) NERRS
      END IF
 9999 FORMAT( 1X, A3, ' drivers: ', I6, ' out of ', I6,
     $        ' tests failed to pass the threshold' )
 9998 FORMAT( /, ' All tests for ', A3,
     $        ' drivers passed the threshold ( ', I6, ' tests run)' )
 9997 FORMAT( 14X, I6, ' error messages recorded' )
      RETURN
      END
*
      SUBROUTINE CGV4FT( JOBVL, JOBVR, N, A, LDA, B, LDB, ALPHA, BETA,
     $                   VL, LDVL, VR, LDVR, WORK, LWORK, RWORK, INFO )
      IMPLICIT NONE
      CHARACTER          JOBVL, JOBVR
      INTEGER            N, LDA, LDB, LDVL, LDVR, LWORK, INFO
      REAL               RWORK( * )
      COMPLEX            A( LDA, * ), B( LDB, * ), ALPHA( * ),
     $                   BETA( * ), VL( LDVL, * ), VR( LDVR, * ),
     $                   WORK( * )
*
      COMPLEX            WORK_OPT( 1 )
      INTEGER            LWORK_OPT
      INTEGER, ALLOCATABLE :: JPVT( : )
      COMPLEX, ALLOCATABLE :: TMP_WORK( : )
      EXTERNAL           CGGEV4
*
      ALLOCATE( JPVT( MAX( 1, N ) ) )
      JPVT = 0
*
      CALL CGGEV4( JOBVL, JOBVR, N, A, LDA, B, LDB, ALPHA, BETA,
     $             VL, LDVL, VR, LDVR, WORK_OPT, -1, RWORK, JPVT, INFO )
      IF ( INFO .NE. 0 ) THEN
         DEALLOCATE( JPVT )
         RETURN
      END IF
*
      IF ( LWORK .EQ. -1 ) THEN
         WORK( 1 ) = WORK_OPT( 1 )
         DEALLOCATE( JPVT )
         RETURN
      END IF
*
      LWORK_OPT = INT( REAL( WORK_OPT( 1 ) ) )
      IF ( LWORK .GE. LWORK_OPT ) THEN
         CALL CGGEV4( JOBVL, JOBVR, N, A, LDA, B, LDB, ALPHA, BETA,
     $                VL, LDVL, VR, LDVR, WORK, LWORK, RWORK,
     $                JPVT, INFO )
      ELSE
         ALLOCATE( TMP_WORK( MAX( 1, LWORK_OPT ) ) )
         CALL CGGEV4( JOBVL, JOBVR, N, A, LDA, B, LDB, ALPHA, BETA,
     $                VL, LDVL, VR, LDVR, TMP_WORK, LWORK_OPT, RWORK,
     $                JPVT, INFO )
         DEALLOCATE( TMP_WORK )
      END IF
*
      DEALLOCATE( JPVT )
      RETURN
      END
*
      SUBROUTINE RUN_SUITE( SIZES, NSIZES, THRESH, INFO )
      IMPLICIT NONE
      INTEGER            NSIZES, INFO
      INTEGER            SIZES( NSIZES )
      REAL               THRESH
*
      INTEGER            NTYPES
      PARAMETER          ( NTYPES = 26 )
      LOGICAL            DOTYPE( NTYPES )
      INTEGER            ISEED( 4 ), NOUNIT, NMAX, I, LDA, LDQ, LDQE,
     $                   LWORK
      REAL               RESULT( 7 )
      COMPLEX, ALLOCATABLE :: A( :, : ), B( :, : ), S( :, : ),
     $                   T( :, : ), Q( :, : ), Z( :, : ), QE( :, : ),
     $                   ALPHA( : ), BETA( : ), ALPHA1( : ),
     $                   BETA1( : ), WORK( : )
      REAL, ALLOCATABLE :: RWORK( : )
      EXTERNAL           CDRGEV3
*
      ISEED( 1 ) = 0
      ISEED( 2 ) = 0
      ISEED( 3 ) = 0
      ISEED( 4 ) = 1
      NOUNIT = 6
      INFO = 0
      NMAX = 1
      DO I = 1, NSIZES
         NMAX = MAX( NMAX, SIZES( I ) )
      END DO
      DO I = 1, NTYPES
         DOTYPE( I ) = .TRUE.
      END DO
*
      LDA = MAX( 2, NMAX )
      LDQ = MAX( 2, NMAX )
      LDQE = MAX( 2, NMAX )
      LWORK = MAX( 1, 132 * NMAX * NMAX )
*
      ALLOCATE( A( LDA, NMAX ), B( LDA, NMAX ), S( LDA, NMAX ),
     $          T( LDA, NMAX ), Q( LDQ, NMAX ), Z( LDQ, NMAX ),
     $          QE( LDQE, NMAX ), ALPHA( NMAX ), BETA( NMAX ),
     $          ALPHA1( NMAX ), BETA1( NMAX ), WORK( LWORK ),
     $          RWORK( MAX( 1, 8 * NMAX ) ) )
*
      CALL CDRGEV3( NSIZES, SIZES, NTYPES, DOTYPE, ISEED, THRESH,
     $              NOUNIT, A, LDA, B, S, T, Q, LDQ, Z, QE, LDQE,
     $              ALPHA, BETA, ALPHA1, BETA1, WORK, LWORK, RWORK,
     $              RESULT, INFO )
*
      DEALLOCATE( A, B, S, T, Q, Z, QE, ALPHA, BETA, ALPHA1, BETA1,
     $            WORK, RWORK )
      RETURN
      END
*
      SUBROUTINE RUN_REGRESSION_TESTS( FAILURES )
      IMPLICIT NONE
      INTEGER            FAILURES
*
      INTEGER            N, LDA, LDB, LDVL, LDVR, LWORK, INFO, I, C, R
      INTEGER            JPVT10( 10 ), JPVT8( 8 )
      REAL               RWORK10( 80 ), RWORK8( 64 ), RESL( 2 ),
     $                   RESR( 2 )
      COMPLEX            WOPT( 1 ), DUM( 1 )
      COMPLEX            A0( 13, 10 ), B0( 17, 10 ), A10( 13, 10 ),
     $                   B10( 17, 10 ), VL10( 19, 10 ), VR10( 23, 10 ),
     $                   AL10( 10 ), BE10( 10 )
      COMPLEX            A8( 8, 8 ), B8( 8, 8 ), AL8( 8 ), BE8( 8 )
      COMPLEX, ALLOCATABLE :: WORK( : )
      EXTERNAL           CGGEV4, CGET52
*
      FAILURES = 0
*
*     1. Distinct leading dimensions
      N = 10
      LDA = 13
      LDB = 17
      LDVL = 19
      LDVR = 23
      A0 = ( 0.0E0, 0.0E0 )
      B0 = ( 0.0E0, 0.0E0 )
      DO C = 1, N
         DO R = 1, N
            A0( R, C ) = CMPLX( REAL( MOD( R * ( C + 2 ), 11 ) ) -
     $                          5.0E0,
     $                          REAL( MOD( R + C, 5 ) ) - 2.0E0 )
            B0( R, C ) = CMPLX( REAL( MOD( ( R - 1 ) * 3 + C, 7 ) ) -
     $                          3.0E0,
     $                          REAL( MOD( R * 2 + C, 5 ) ) - 2.0E0 )
         END DO
         B0( C, C ) = B0( C, C ) + ( 10.0E0, 0.0E0 )
      END DO
      A10 = A0
      B10 = B0
      JPVT10 = 0
      CALL CGGEV4( 'V', 'V', N, A10, LDA, B10, LDB, AL10, BE10,
     $             VL10, LDVL, VR10, LDVR, WOPT, -1, RWORK10,
     $             JPVT10, INFO )
      LWORK = MAX( 100, INT( REAL( WOPT( 1 ) ) ) )
      ALLOCATE( WORK( LWORK ) )
      CALL CGGEV4( 'V', 'V', N, A10, LDA, B10, LDB, AL10, BE10,
     $             VL10, LDVL, VR10, LDVR, WORK, LWORK, RWORK10,
     $             JPVT10, INFO )
      CALL CGET52( .TRUE., N, A0, LDA, B0, LDB, VL10, LDVL, AL10,
     $             BE10, WORK, RWORK10, RESL )
      CALL CGET52( .FALSE., N, A0, LDA, B0, LDB, VR10, LDVR, AL10,
     $             BE10, WORK, RWORK10, RESR )
      IF ( INFO .NE. 0 .OR. RESL( 1 ) .GT. 20.0E0 .OR.
     $     RESL( 2 ) .GT. 20.0E0 .OR. RESR( 1 ) .GT. 20.0E0 .OR.
     $     RESR( 2 ) .GT. 20.0E0 ) THEN
         PRINT *, 'FAIL: distinct leading dimensions', INFO, RESL, RESR
         FAILURES = FAILURES + 1
      END IF
      DEALLOCATE( WORK )
*
*     2. Small-norm nonsingular B
      N = 8
      A8 = ( 0.0E0, 0.0E0 )
      B8 = ( 0.0E0, 0.0E0 )
      DO I = 1, N
         A8( I, I ) = CMPLX( REAL( I ), 0.0E0 )
         B8( I, I ) = CMPLX( 1.0E-15, 0.0E0 )
      END DO
      JPVT8 = 0
      CALL CGGEV4( 'N', 'N', N, A8, N, B8, N, AL8, BE8,
     $             DUM, 1, DUM, 1, WOPT, -1, RWORK8, JPVT8, INFO )
      LWORK = INT( REAL( WOPT( 1 ) ) )
      ALLOCATE( WORK( LWORK ) )
      CALL CGGEV4( 'N', 'N', N, A8, N, B8, N, AL8, BE8,
     $             DUM, 1, DUM, 1, WORK, LWORK, RWORK8, JPVT8, INFO )
      IF ( INFO .NE. 0 .OR. REAL( WORK( 1 ) ) .NE. 0.0E0 ) THEN
         PRINT *, 'FAIL: small-norm B falsely deflated', INFO,
     $            REAL( WORK( 1 ) )
         FAILURES = FAILURES + 1
      END IF
      DO I = 1, N
         IF ( ABS( BE8( I ) ) .EQ. 0.0E0 ) THEN
            PRINT *, 'FAIL: small-norm B produced zero beta', I
            FAILURES = FAILURES + 1
            EXIT
         END IF
      END DO
      DEALLOCATE( WORK )
*
      IF ( FAILURES .EQ. 0 ) THEN
         PRINT *, ' All regression tests passed.'
      END IF
      RETURN
      END
