      SUBROUTINE ZGGHD4( COMPQ, COMPZ, N, ILO, IHI, A, LDA, B, LDB,
     $                   Q, LDQ, Z, LDZ, WORK, LWORK, RWORK, INFO )
      IMPLICIT NONE
*
*     Hessenberg-Triangular reduction of (A, B) in rows/cols ILO:IHI
*     (1-indexed inclusive) using the Steel et al. method.
*
      CHARACTER          COMPQ, COMPZ
      INTEGER            N, ILO, IHI, LDA, LDB, LDQ, LDZ, LWORK, INFO
      DOUBLE PRECISION   RWORK( * )
      COMPLEX*16         A( LDA, * ), B( LDB, * ), Q( LDQ, * ),
     $                   Z( LDZ, * ), WORK( * )
*
      INTEGER            COMP_NONE, COMP_INIT, COMP_UPDATE, MAX_ITERS
      PARAMETER          ( COMP_NONE = 0, COMP_INIT = 1,
     $                     COMP_UPDATE = 2, MAX_ITERS = 50 )
      DOUBLE PRECISION   ZERO
      PARAMETER          ( ZERO = 0.0D0 )
      COMPLEX*16         CZERO, CONE
      PARAMETER          ( CZERO = ( 0.0D0, 0.0D0 ),
     $                     CONE = ( 1.0D0, 0.0D0 ) )
*
      INTEGER            WORKNEEDED, IERR, NITER, NCOLS, JOBQ, JOBZ
      INTEGER            I, J, K, LDQRY, IW, LW
      DOUBLE PRECISION   NORMA, TOL, NORM, EPS
      COMPLEX*16         DUMMY( 1 )
*
      LOGICAL            LSAME
      DOUBLE PRECISION   ZLANGE, DLAMCH
      EXTERNAL           LSAME, ZLANGE, DLAMCH
      EXTERNAL           ZGEHRD, ZUNMHR, ZGERQF, ZUNMRQ, ZTRSM, ZLACPY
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
         CALL ZGEHRD( N, 1, N, DUMMY, LDQRY, DUMMY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZUNMHR( 'L', 'C', N, N, 1, N, DUMMY, LDQRY, DUMMY,
     $                DUMMY, LDQRY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         IF ( JOBQ .NE. COMP_NONE ) THEN
            CALL ZUNMHR( 'R', 'N', N, N, 1, N, DUMMY, LDQRY, DUMMY,
     $                   DUMMY, LDQRY, DUMMY, -1, IERR )
            WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         END IF
         CALL ZGERQF( N, N, DUMMY, LDQRY, DUMMY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZUNMRQ( 'R', 'C', N, N, N, DUMMY, LDQRY, DUMMY,
     $                DUMMY, LDQRY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         WORKNEEDED = WORKNEEDED + N * ( N + 1 )
      END IF
*
      IF ( LWORK .EQ. -1 ) THEN
         WORK( 1 ) = DCMPLX( DBLE( WORKNEEDED ), ZERO )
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
               Q( I, J ) = CZERO
            END DO
            Q( J, J ) = CONE
         END DO
      END IF
      IF ( JOBZ .EQ. COMP_INIT ) THEN
         DO J = 1, N
            DO I = 1, N
               Z( I, J ) = CZERO
            END DO
            Z( J, J ) = CONE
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
      NORMA = ZLANGE( 'F', N, N, A, LDA, RWORK )
      TOL = EPS * NORMA
      NITER = 0
      K = ILO
*
      DO WHILE ( K .LE. IHI - 2 )
         NITER = NITER + 1
         NCOLS = IHI - K + 1
*
*        Copy A(K:IHI, K:IHI) into X = WORK(1:NCOLS*NCOLS)
         CALL ZLACPY( 'A', NCOLS, NCOLS, A( K, K ), LDA,
     $                WORK( 1 ), NCOLS )
*
*        X = X * B(K:IHI, K:IHI)^{-1}
         CALL ZTRSM( 'R', 'U', 'N', 'N', NCOLS, NCOLS, CONE,
     $               B( K, K ), LDB, WORK( 1 ), NCOLS )
*
*        Hessenberg reduction of X
         CALL ZGEHRD( NCOLS, 1, NCOLS, WORK( 1 ), NCOLS, WORK( IW ),
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        A(K:IHI, K:IHI) = Qc^H * A(K:IHI, K:IHI)
         CALL ZUNMHR( 'L', 'C', NCOLS, NCOLS, 1, NCOLS, WORK( 1 ),
     $                NCOLS, WORK( IW ), A( K, K ), LDA,
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        B(K:IHI, K:IHI) = Qc^H * B(K:IHI, K:IHI)
         CALL ZUNMHR( 'L', 'C', NCOLS, NCOLS, 1, NCOLS, WORK( 1 ),
     $                NCOLS, WORK( IW ), B( K, K ), LDB,
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
         IF ( JOBQ .NE. COMP_NONE ) THEN
            CALL ZUNMHR( 'R', 'N', N, NCOLS, 1, NCOLS, WORK( 1 ),
     $                   NCOLS, WORK( IW ), Q( 1, K ), LDQ,
     $                   WORK( IW + NCOLS ), LW - NCOLS, IERR )
            IF ( IERR .NE. 0 ) THEN
               INFO = IERR
               RETURN
            END IF
         END IF
*
*        RQ factorization of B(K:IHI, K:IHI)
         CALL ZGERQF( NCOLS, NCOLS, B( K, K ), LDB, WORK( IW ),
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        A(1:IHI, K:IHI) = A(1:IHI, K:IHI) * Zc^H
         CALL ZUNMRQ( 'R', 'C', IHI, NCOLS, NCOLS, B( K, K ), LDB,
     $                WORK( IW ), A( 1, K ), LDA,
     $                WORK( IW + NCOLS ), LW - NCOLS, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
*
*        B(1:K-1, K:IHI) = B(1:K-1, K:IHI) * Zc^H
         IF ( K .GT. 1 ) THEN
            CALL ZUNMRQ( 'R', 'C', K - 1, NCOLS, NCOLS, B( K, K ),
     $                   LDB, WORK( IW ), B( 1, K ), LDB,
     $                   WORK( IW + NCOLS ), LW - NCOLS, IERR )
            IF ( IERR .NE. 0 ) THEN
               INFO = IERR
               RETURN
            END IF
         END IF
*
         IF ( JOBZ .NE. COMP_NONE ) THEN
            CALL ZUNMRQ( 'R', 'C', N, NCOLS, NCOLS, B( K, K ), LDB,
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
               B( I, J ) = CZERO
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
               A( I, K ) = CZERO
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
