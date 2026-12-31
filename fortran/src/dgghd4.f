      SUBROUTINE DGGHD4( COMPQ, COMPZ, N, ILO, IHI, A, LDA, B, LDB,
     $                   Q, LDQ, Z, LDZ, WORK, LWORK, INFO )
      IMPLICIT NONE
*
*     Hessenberg-Triangular reduction of (A, B) in rows/cols ILO:IHI
*     (1-indexed inclusive) using the Steel et al. method.
*
      CHARACTER          COMPQ, COMPZ
      INTEGER            N, ILO, IHI, LDA, LDB, LDQ, LDZ, LWORK, INFO
      DOUBLE PRECISION   A( LDA, * ), B( LDB, * ), Q( LDQ, * ),
     $                   Z( LDZ, * ), WORK( * )
*
      INTEGER            COMP_NONE, COMP_INIT, COMP_UPDATE, MAX_ITERS
      PARAMETER          ( COMP_NONE = 0, COMP_INIT = 1,
     $                     COMP_UPDATE = 2, MAX_ITERS = 50 )
      DOUBLE PRECISION   ZERO, ONE
      PARAMETER          ( ZERO = 0.0D0, ONE = 1.0D0 )
*
      INTEGER            WORKNEEDED, IERR, NITER, NCOLS, JOBQ, JOBZ
      INTEGER            I, J, K, LDQRY, IW, LW
      DOUBLE PRECISION   DUMMY( 1 ), NORMA, TOL, NORM, EPS
*
      LOGICAL            LSAME
      DOUBLE PRECISION   DLANGE, DLAMCH
      EXTERNAL           LSAME, DLANGE, DLAMCH
      EXTERNAL           DGEHRD, DORMHR, DGERQF, DORMRQ, DTRSM, DLACPY
*
      INFO = 0
*
      IF ( LSAME( COMPQ, 'I' ) ) THEN
         JOBQ = COMP_INIT
      ELSE IF ( LSAME( COMPQ, 'V' ) ) THEN
         JOBQ = COMP_UPDATE
      ELSE
         JOBQ = COMP_NONE
      END IF
*
      IF ( LSAME( COMPZ, 'I' ) ) THEN
         JOBZ = COMP_INIT
      ELSE IF ( LSAME( COMPZ, 'V' ) ) THEN
         JOBZ = COMP_UPDATE
      ELSE
         JOBZ = COMP_NONE
      END IF
*
      LDQRY = MAX( 1, N )
      WORKNEEDED = 2 * ( N + 1 )
      IF ( N .GT. 0 ) THEN
         CALL DGEHRD( N, 1, N, DUMMY, LDQRY, DUMMY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         CALL DORMHR( 'L', 'T', N, N, 1, N, DUMMY, LDQRY, DUMMY,
     $                DUMMY, LDQRY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         IF ( JOBQ .NE. COMP_NONE ) THEN
            CALL DORMHR( 'R', 'N', N, N, 1, N, DUMMY, LDQRY, DUMMY,
     $                   DUMMY, LDQRY, DUMMY, -1, IERR )
            WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         END IF
         CALL DGERQF( N, N, DUMMY, LDQRY, DUMMY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         CALL DORMRQ( 'R', 'T', N, N, N, DUMMY, LDQRY, DUMMY,
     $                DUMMY, LDQRY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         WORKNEEDED = WORKNEEDED + N * ( N + 1 )
      END IF
*
      IF ( LWORK .EQ. -1 ) THEN
         WORK( 1 ) = DBLE( WORKNEEDED )
         INFO = 0
         RETURN
      END IF
*
      IF ( LWORK .LT. WORKNEEDED ) THEN
         INFO = -15
         RETURN
      END IF
*
      IF ( JOBQ .EQ. COMP_INIT ) THEN
         DO J = 1, N
            DO I = 1, N
               Q( I, J ) = ZERO
            END DO
            Q( J, J ) = ONE
         END DO
      END IF
      IF ( JOBZ .EQ. COMP_INIT ) THEN
         DO J = 1, N
            DO I = 1, N
               Z( I, J ) = ZERO
            END DO
            Z( J, J ) = ONE
         END DO
      END IF
*
      IF ( IHI - ILO .LE. 1 ) THEN
         RETURN
      END IF
*
      IW = N * N + 1
      LW = LWORK - N * N
*
      EPS = DLAMCH( 'P' )
      NORMA = DLANGE( 'F', N, N, A, LDA, WORK( IW ) )
      TOL = EPS * NORMA
      NITER = 0
      K = ILO
*
      DO WHILE ( K .LE. IHI - 2 )
         NITER = NITER + 1
         NCOLS = IHI - K + 1
*
*        Copy A(K:IHI, K:IHI) into X = WORK(1:NCOLS*NCOLS)
         CALL DLACPY( 'A', NCOLS, NCOLS, A( K, K ), LDA,
     $                WORK( 1 ), NCOLS )
*
*        X = X * B(K:IHI, K:IHI)^{-1}
         CALL DTRSM( 'R', 'U', 'N', 'N', NCOLS, NCOLS, ONE,
     $               B( K, K ), LDB, WORK( 1 ), NCOLS )
*
*        Hessenberg reduction of X
         CALL DGEHRD( NCOLS, 1, NCOLS, WORK( 1 ), NCOLS, WORK( IW ),
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        A(K:IHI, K:IHI) = Qc^T * A(K:IHI, K:IHI)
         CALL DORMHR( 'L', 'T', NCOLS, NCOLS, 1, NCOLS, WORK( 1 ),
     $                NCOLS, WORK( IW ), A( K, K ), LDA,
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        B(K:IHI, K:IHI) = Qc^T * B(K:IHI, K:IHI)
         CALL DORMHR( 'L', 'T', NCOLS, NCOLS, 1, NCOLS, WORK( 1 ),
     $                NCOLS, WORK( IW ), B( K, K ), LDB,
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
         IF ( JOBQ .NE. COMP_NONE ) THEN
            CALL DORMHR( 'R', 'N', N, NCOLS, 1, NCOLS, WORK( 1 ),
     $                   NCOLS, WORK( IW ), Q( 1, K ), LDQ,
     $                   WORK( IW + NCOLS ), LW - NCOLS, IERR )
            IF ( IERR .NE. 0 ) THEN
               INFO = IERR
               RETURN
            END IF
         END IF
*
*        RQ factorization of B(K:IHI, K:IHI)
         CALL DGERQF( NCOLS, NCOLS, B( K, K ), LDB, WORK( IW ),
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        A(1:IHI, K:IHI) = A(1:IHI, K:IHI) * Zc^T
         CALL DORMRQ( 'R', 'T', IHI, NCOLS, NCOLS, B( K, K ), LDB,
     $                WORK( IW ), A( 1, K ), LDA,
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        B(1:K-1, K:IHI) = B(1:K-1, K:IHI) * Zc^T
         IF ( K .GT. 1 ) THEN
            CALL DORMRQ( 'R', 'T', K - 1, NCOLS, NCOLS, B( K, K ),
     $                   LDB, WORK( IW ), B( 1, K ), LDB,
     $                   WORK( IW + NCOLS ), LW - NCOLS, IERR )
            IF ( IERR .NE. 0 ) THEN
               INFO = IERR
               RETURN
            END IF
         END IF
*
         IF ( JOBZ .NE. COMP_NONE ) THEN
            CALL DORMRQ( 'R', 'T', N, NCOLS, NCOLS, B( K, K ), LDB,
     $                   WORK( IW ), Z( 1, K ), LDZ,
     $                   WORK( IW + NCOLS ), LW - NCOLS, IERR )
            IF ( IERR .NE. 0 ) THEN
               INFO = IERR
               RETURN
            END IF
         END IF
*
*        Zero strictly lower triangular part of B(K:IHI, K:IHI)
         DO J = K, IHI - 1
            DO I = J + 1, IHI
               B( I, J ) = ZERO
            END DO
         END DO
*
*        Advance K while sub-subdiagonal entries of column K are <= TOL
         DO WHILE ( K .LE. IHI - 2 )
            NORM = ZERO
            DO I = K + 2, IHI
               NORM = MAX( NORM, ABS( A( I, K ) ) )
            END DO
            IF ( NORM .GT. TOL ) EXIT
            DO I = K + 2, IHI
               A( I, K ) = ZERO
            END DO
            K = K + 1
         END DO
*
         IF ( NITER .EQ. MAX_ITERS .AND. K .LE. IHI - 2 ) THEN
            INFO = K
            RETURN
         END IF
      END DO
*
      RETURN
      END
