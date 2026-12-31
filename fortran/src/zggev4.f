      SUBROUTINE ZGGEV4( JOBVL, JOBVR, N, A, LDA, B, LDB, ALPHA, BETA,
     $                   VL, LDVL, VR, LDVR, WORK, LWORK, RWORK,
     $                   JPVT, INFO )
      IMPLICIT NONE
*
*     Computes the generalized eigenvalues and, optionally, the left
*     and/or right generalized eigenvectors for a pair of N-by-N
*     double complex nonsymmetric matrices (A, B).
*
      CHARACTER          JOBVL, JOBVR
      INTEGER            N, LDA, LDB, LDVL, LDVR, LWORK, INFO
      INTEGER            JPVT( * )
      DOUBLE PRECISION   RWORK( * )
      COMPLEX*16         A( LDA, * ), B( LDB, * ), ALPHA( * ),
     $                   BETA( * ), VL( LDVL, * ), VR( LDVR, * ),
     $                   WORK( * )
*
      DOUBLE PRECISION   ZERO, ONE
      PARAMETER          ( ZERO = 0.0D0, ONE = 1.0D0 )
      COMPLEX*16         CZERO
      PARAMETER          ( CZERO = ( 0.0D0, 0.0D0 ) )
*
      LOGICAL            COMPVL, COMPVR, ILASCL, ILBSCL, LDUM( 1 )
      CHARACTER          JOBQZ, JOBVEC, COMPQ, COMPZ
      INTEGER            WORKNEEDED, NINFINITE, IN, I, J, K, LDQRY
      DOUBLE PRECISION   TOL, EPS, SAFMIN, SMLNUM, BIGNUM,
     $                   ANRM, ANRMTO, BNRM, BNRMTO, TEMP
      COMPLEX*16         DUMMY( 1 )
*
      LOGICAL            LSAME
      DOUBLE PRECISION   ZLANGE, DLAMCH
      EXTERNAL           LSAME, ZLANGE, DLAMCH
      EXTERNAL           ZGGPRP, ZGGHD4, ZGGDEF, ZGEQRF, ZUNMQR,
     $                   ZGERQF, ZUNMRQ, ZLAQZ0, ZTGEVC3, ZLASCL
*
      INFO = 0
      COMPVL = LSAME( JOBVL, 'V' )
      COMPVR = LSAME( JOBVR, 'V' )
*
      IF ( .NOT. COMPVL .AND. .NOT. LSAME( JOBVL, 'N' ) ) THEN
         INFO = -1
         RETURN
      END IF
      IF ( .NOT. COMPVR .AND. .NOT. LSAME( JOBVR, 'N' ) ) THEN
         INFO = -2
         RETURN
      END IF
      IF ( N .LT. 0 ) THEN
         INFO = -3
         RETURN
      END IF
      LDQRY = MAX( 1, N )
      IF ( LDA .LT. LDQRY ) THEN
         INFO = -5
         RETURN
      END IF
      IF ( LDB .LT. LDQRY ) THEN
         INFO = -7
         RETURN
      END IF
      IF ( LDVL .LT. 1 .OR. ( COMPVL .AND. LDVL .LT. N ) ) THEN
         INFO = -11
         RETURN
      END IF
      IF ( LDVR .LT. 1 .OR. ( COMPVR .AND. LDVR .LT. N ) ) THEN
         INFO = -13
         RETURN
      END IF
*
      IF ( COMPVL .OR. COMPVR ) THEN
         JOBQZ = 'S'
      ELSE
         JOBQZ = 'E'
      END IF
*
      IF ( COMPVL ) THEN
         COMPQ = 'V'
      ELSE
         COMPQ = 'N'
      END IF
      IF ( COMPVR ) THEN
         COMPZ = 'V'
      ELSE
         COMPZ = 'N'
      END IF
*
      IF ( COMPVL .AND. COMPVR ) THEN
         JOBVEC = 'B'
      ELSE IF ( COMPVL ) THEN
         JOBVEC = 'L'
      ELSE IF ( COMPVR ) THEN
         JOBVEC = 'R'
      ELSE
         JOBVEC = 'N'
      END IF
*
*     Workspace queries
      WORKNEEDED = 1
      IF ( N .GT. 0 ) THEN
         CALL ZGGPRP( COMPVL, COMPVR, N, A, LDA, B, LDB, VL, LDVL,
     $                VR, LDVR, DUMMY, -1, RWORK, JPVT, INFO )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZGGHD4( COMPQ, COMPZ, N, 1, N, A, LDA, B, LDB,
     $                VL, LDVL, VR, LDVR, DUMMY, -1, RWORK, INFO )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZGEQRF( N, N, A, LDA, DUMMY, DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZUNMQR( 'L', 'C', N, N, N, A, LDA, DUMMY, DUMMY, LDQRY,
     $                DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZGERQF( N, N, A, LDA, DUMMY, DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZUNMRQ( 'R', 'C', N, N, N, A, LDA, DUMMY, DUMMY, LDQRY,
     $                DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZLAQZ0( JOBQZ, COMPQ, COMPZ, N, 1, N, A, LDA, B, LDB,
     $                ALPHA, BETA, VL, LDVL, VR, LDVR,
     $                DUMMY, -1, RWORK, 0, INFO )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         IF ( COMPVL .OR. COMPVR ) THEN
            LDUM( 1 ) = .FALSE.
            CALL ZTGEVC3( JOBVEC, 'B', LDUM, N, A, LDA, B, LDB,
     $                    ALPHA, BETA, VL, LDVL, VR, LDVR,
     $                    N, IN, DUMMY, -1, INFO )
            WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         END IF
      END IF
*
      IF ( LWORK .EQ. -1 ) THEN
         INFO = 0
         WORK( 1 ) = DCMPLX( DBLE( WORKNEEDED ), ZERO )
         RETURN
      END IF
*
      IF ( LWORK .LT. WORKNEEDED ) THEN
         INFO = -15
         RETURN
      END IF
*
      IF ( N .EQ. 0 ) THEN
         INFO = 0
         WORK( 1 ) = CZERO
         RETURN
      END IF
*
*     Step 0: Scale A and B if max element is outside [SMLNUM, BIGNUM]
      EPS = DLAMCH( 'P' )
      SAFMIN = DLAMCH( 'S' )
      SMLNUM = SQRT( SAFMIN ) / EPS
      BIGNUM = ONE / SMLNUM
*
      ANRM = ZLANGE( 'M', N, N, A, LDA, RWORK )
      ANRMTO = ONE
      ILASCL = .FALSE.
      IF ( ( ANRM .GT. ZERO .AND. ANRM .LT. SMLNUM ) .OR.
     $     ANRM .GT. BIGNUM ) THEN
         ILASCL = .TRUE.
      END IF
      IF ( ILASCL ) THEN
         CALL ZLASCL( 'G', 0, 0, ANRM, ANRMTO, N, N, A, LDA, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
      BNRM = ZLANGE( 'M', N, N, B, LDB, RWORK )
      BNRMTO = ONE
      ILBSCL = .FALSE.
      IF ( ( BNRM .GT. ZERO .AND. BNRM .LT. SMLNUM ) .OR.
     $     BNRM .GT. BIGNUM ) THEN
         ILBSCL = .TRUE.
      END IF
      IF ( ILBSCL ) THEN
         CALL ZLASCL( 'G', 0, 0, BNRM, BNRMTO, N, N, B, LDB, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     Step 1: Preprocessing
      CALL ZGGPRP( COMPVL, COMPVR, N, A, LDA, B, LDB, VL, LDVL,
     $             VR, LDVR, WORK, LWORK, RWORK, JPVT, INFO )
      IF ( INFO .NE. 0 ) THEN
         RETURN
      END IF
      TOL = DBLE( WORK( 2 ) )
      NINFINITE = 0
      DO K = 1, N
         IF ( TOL .LT. ABS( B( K, K ) ) ) EXIT
         NINFINITE = NINFINITE + 1
         DO I = 1, NINFINITE
            B( I, K ) = CZERO
         END DO
      END DO
*
*     Step 2: Deflation
      IF ( NINFINITE .GT. 0 ) THEN
         CALL ZGGDEF( COMPVL, COMPVR, N, NINFINITE, A, LDA, B, LDB,
     $                VL, LDVL, VR, LDVR, WORK, LWORK, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     Add small perturbation to B if needed
      DO I = NINFINITE + 1, N
         IF ( TOL .GE. ABS( B( I, I ) ) ) THEN
            B( I, I ) = DCMPLX( TOL, ZERO )
         END IF
      END DO
*
*     Step 3: Hessenberg-Triangular Reduction
      CALL ZGGHD4( COMPQ, COMPZ, N, NINFINITE + 1, N, A, LDA, B, LDB,
     $             VL, LDVL, VR, LDVR, WORK, LWORK, RWORK, INFO )
      IF ( INFO .NE. 0 ) THEN
         RETURN
      END IF
*
*     Step 4: QZ
      IF ( NINFINITE .NE. N ) THEN
         CALL ZLAQZ0( JOBQZ, COMPQ, COMPZ, N, NINFINITE + 1, N,
     $                A, LDA, B, LDB, ALPHA, BETA,
     $                VL, LDVL, VR, LDVR, WORK, LWORK, RWORK, 0, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      ELSE
         DO I = 1, N
            ALPHA( I ) = A( I, I )
            BETA( I ) = CZERO
         END DO
      END IF
*
*     Step 5: Eigenvectors
      IF ( COMPVL .OR. COMPVR ) THEN
         LDUM( 1 ) = .FALSE.
         CALL ZTGEVC3( JOBVEC, 'B', LDUM, N, A, LDA, B, LDB,
     $                 ALPHA, BETA, VL, LDVL, VR, LDVR,
     $                 N, IN, WORK, LWORK, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     Undo scaling if necessary
      IF ( ILASCL ) THEN
         CALL ZLASCL( 'G', 0, 0, ANRMTO, ANRM, N, 1, ALPHA, N, INFO )
      END IF
      IF ( ILBSCL ) THEN
         CALL ZLASCL( 'G', 0, 0, BNRMTO, BNRM, N, 1, BETA, N, INFO )
      END IF
*
      WORK( 1 ) = DCMPLX( DBLE( NINFINITE ), ZERO )
*
      RETURN
      END
