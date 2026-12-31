      SUBROUTINE DGGEV4( JOBVL, JOBVR, N, A, LDA, B, LDB, ALPHAR,
     $                   ALPHAI, BETA, VL, LDVL, VR, LDVR, WORK,
     $                   LWORK, JPVT, INFO )
      IMPLICIT NONE
*
*     Computes the generalized eigenvalues and, optionally, the left
*     and/or right generalized eigenvectors for a pair of N-by-N real
*     nonsymmetric matrices (A, B).
*
      CHARACTER          JOBVL, JOBVR
      INTEGER            N, LDA, LDB, LDVL, LDVR, LWORK, INFO
      INTEGER            JPVT( * )
      DOUBLE PRECISION   A( LDA, * ), B( LDB, * ), ALPHAR( * ),
     $                   ALPHAI( * ), BETA( * ), VL( LDVL, * ),
     $                   VR( LDVR, * ), WORK( * )
*
      DOUBLE PRECISION   ZERO, ONE
      PARAMETER          ( ZERO = 0.0D0, ONE = 1.0D0 )
*
      LOGICAL            COMPVL, COMPVR, ILASCL, ILBSCL, LDUM( 1 )
      CHARACTER          JOBQZ, JOBVEC, COMPQ, COMPZ
      INTEGER            WORKNEEDED, NINFINITE, IN, I, J, K, LDQRY
      INTEGER            W1, W2
      DOUBLE PRECISION   DUMMY( 1 ), ZEROS( 2 ), TOL, EPS, SAFMIN,
     $                   SMLNUM, BIGNUM, ANRM, ANRMTO, BNRM, BNRMTO,
     $                   TEMP
*
      LOGICAL            LSAME
      DOUBLE PRECISION   DLANGE, DLAMCH
      EXTERNAL           LSAME, DLANGE, DLAMCH
      EXTERNAL           DGGPRP, DGGHD4, DGGDEF, DGEQRF, DORMQR,
     $                   DGERQF, DORMRQ, DLAQZ0, DTGEVC3, DLASCL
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
         INFO = -12
         RETURN
      END IF
      IF ( LDVR .LT. 1 .OR. ( COMPVR .AND. LDVR .LT. N ) ) THEN
         INFO = -14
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
         CALL DGGPRP( COMPVL, COMPVR, N, A, LDA, B, LDB, VL, LDVL,
     $                VR, LDVR, DUMMY, -1, JPVT, INFO )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         CALL DGGHD4( COMPQ, COMPZ, N, 1, N, A, LDA, B, LDB,
     $                VL, LDVL, VR, LDVR, DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         CALL DGEQRF( N, N, A, LDA, DUMMY, DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DUMMY( 1 ) ) )
         CALL DORMQR( 'L', 'T', N, N, N, A, LDA, DUMMY, DUMMY, LDQRY,
     $                DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DUMMY( 1 ) ) )
         CALL DGERQF( N, N, A, LDA, DUMMY, DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DUMMY( 1 ) ) )
         CALL DORMRQ( 'R', 'T', N, N, N, A, LDA, DUMMY, DUMMY, LDQRY,
     $                DUMMY, -1, INFO )
         WORKNEEDED = MAX( WORKNEEDED, N + INT( DUMMY( 1 ) ) )
         CALL DLAQZ0( JOBQZ, COMPQ, COMPZ, N, 1, N, A, LDA, B, LDB,
     $                ALPHAR, ALPHAI, BETA, VL, LDVL, VR, LDVR,
     $                DUMMY, -1, 0, INFO )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         IF ( COMPVL .OR. COMPVR ) THEN
*           Query DTGEVC3 safely without touching caller's ALPHAI
            ZEROS( 1 ) = ZERO
            ZEROS( 2 ) = ZERO
            LDUM( 1 ) = .FALSE.
            CALL DTGEVC3( JOBVEC, 'B', LDUM, 1, DUMMY, 1, DUMMY, 1,
     $                    ZEROS, ZEROS, ZEROS, DUMMY, 1, DUMMY, 1,
     $                    1, IN, DUMMY, -1, INFO )
            W1 = INT( DUMMY( 1 ) )
            CALL DTGEVC3( JOBVEC, 'B', LDUM, 2, DUMMY, 2, DUMMY, 2,
     $                    ZEROS, ZEROS, ZEROS, DUMMY, 2, DUMMY, 2,
     $                    2, IN, DUMMY, -1, INFO )
            W2 = INT( DUMMY( 1 ) )
            WORKNEEDED = MAX( WORKNEEDED, W1 + ( N - 1 ) * ( W2 - W1 ) )
         END IF
      END IF
*
      IF ( LWORK .EQ. -1 ) THEN
         INFO = 0
         WORK( 1 ) = DBLE( WORKNEEDED )
         RETURN
      END IF
*
      IF ( LWORK .LT. WORKNEEDED ) THEN
         INFO = -16
         RETURN
      END IF
*
      IF ( N .EQ. 0 ) THEN
         INFO = 0
         WORK( 1 ) = ZERO
         RETURN
      END IF
*
*     Step 0: Scale A and B if max element is outside [SMLNUM, BIGNUM]
      EPS = DLAMCH( 'P' )
      SAFMIN = DLAMCH( 'S' )
      SMLNUM = SQRT( SAFMIN ) / EPS
      BIGNUM = ONE / SMLNUM
*
      ANRM = DLANGE( 'M', N, N, A, LDA, WORK )
      ANRMTO = ONE
      ILASCL = .FALSE.
      IF ( ( ANRM .GT. ZERO .AND. ANRM .LT. SMLNUM ) .OR.
     $     ANRM .GT. BIGNUM ) THEN
         ILASCL = .TRUE.
      END IF
      IF ( ILASCL ) THEN
         CALL DLASCL( 'G', 0, 0, ANRM, ANRMTO, N, N, A, LDA, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
      BNRM = DLANGE( 'M', N, N, B, LDB, WORK )
      BNRMTO = ONE
      ILBSCL = .FALSE.
      IF ( ( BNRM .GT. ZERO .AND. BNRM .LT. SMLNUM ) .OR.
     $     BNRM .GT. BIGNUM ) THEN
         ILBSCL = .TRUE.
      END IF
      IF ( ILBSCL ) THEN
         CALL DLASCL( 'G', 0, 0, BNRM, BNRMTO, N, N, B, LDB, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     Step 1: Preprocessing
      CALL DGGPRP( COMPVL, COMPVR, N, A, LDA, B, LDB, VL, LDVL,
     $             VR, LDVR, WORK, LWORK, JPVT, INFO )
      IF ( INFO .NE. 0 ) THEN
         RETURN
      END IF
      TOL = WORK( 2 )
      NINFINITE = 0
      DO K = 1, N
         IF ( TOL .LT. ABS( B( K, K ) ) ) EXIT
         NINFINITE = NINFINITE + 1
         DO I = 1, NINFINITE
            B( I, K ) = ZERO
         END DO
      END DO
*
*     Step 2: Deflation
      IF ( NINFINITE .GT. 0 ) THEN
         CALL DGGDEF( COMPVL, COMPVR, N, NINFINITE, A, LDA, B, LDB,
     $                VL, LDVL, VR, LDVR, WORK, LWORK, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     Add small perturbation to B if needed
      DO I = NINFINITE + 1, N
         IF ( TOL .GE. ABS( B( I, I ) ) ) THEN
            B( I, I ) = TOL
         END IF
      END DO
*
*     Step 3: Hessenberg-Triangular Reduction
      CALL DGGHD4( COMPQ, COMPZ, N, NINFINITE + 1, N, A, LDA, B, LDB,
     $             VL, LDVL, VR, LDVR, WORK, LWORK, INFO )
      IF ( INFO .NE. 0 ) THEN
         RETURN
      END IF
*
*     Step 4: QZ
      IF ( NINFINITE .NE. N ) THEN
         CALL DLAQZ0( JOBQZ, COMPQ, COMPZ, N, NINFINITE + 1, N,
     $                A, LDA, B, LDB, ALPHAR, ALPHAI, BETA,
     $                VL, LDVL, VR, LDVR, WORK, LWORK, 0, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      ELSE
         DO I = 1, N
            ALPHAR( I ) = A( I, I )
            ALPHAI( I ) = ZERO
            BETA( I ) = ZERO
         END DO
      END IF
*
*     Step 5: Eigenvectors
      IF ( COMPVL .OR. COMPVR ) THEN
         LDUM( 1 ) = .FALSE.
         CALL DTGEVC3( JOBVEC, 'B', LDUM, N, A, LDA, B, LDB,
     $                 ALPHAR, ALPHAI, BETA, VL, LDVL, VR, LDVR,
     $                 N, IN, WORK, LWORK, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     Undo scaling if necessary
      IF ( ILASCL ) THEN
         CALL DLASCL( 'G', 0, 0, ANRMTO, ANRM, N, 1, ALPHAR, N, INFO )
         CALL DLASCL( 'G', 0, 0, ANRMTO, ANRM, N, 1, ALPHAI, N, INFO )
      END IF
      IF ( ILBSCL ) THEN
         CALL DLASCL( 'G', 0, 0, BNRMTO, BNRM, N, 1, BETA, N, INFO )
      END IF
*
      WORK( 1 ) = DBLE( NINFINITE )
*
      RETURN
      END
