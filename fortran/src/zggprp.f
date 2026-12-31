      SUBROUTINE ZGGPRP( WANTQ, WANTZ, N, A, LDA, B, LDB, Q, LDQ,
     $                   Z, LDZ, WORK, LWORK, RWORK, JPVT, INFO )
      IMPLICIT NONE
*
*     RRRQ preprocessing step for ZGGEV4.
*
      LOGICAL            WANTQ, WANTZ
      INTEGER            N, LDA, LDB, LDQ, LDZ, LWORK, INFO
      INTEGER            JPVT( * )
      DOUBLE PRECISION   RWORK( * )
      COMPLEX*16         A( LDA, * ), B( LDB, * ), Q( LDQ, * ),
     $                   Z( LDZ, * ), WORK( * )
*
      DOUBLE PRECISION   ZERO
      PARAMETER          ( ZERO = 0.0D0 )
      COMPLEX*16         CZERO, CONE
      PARAMETER          ( CZERO = ( 0.0D0, 0.0D0 ),
     $                     CONE = ( 1.0D0, 0.0D0 ) )
*
      INTEGER            I, J, IERR, WORKNEEDED
      DOUBLE PRECISION   NORMB, TOL
      COMPLEX*16         DUMMY( 1 )
*
      DOUBLE PRECISION   ZLANGE, DLAMCH
      EXTERNAL           ZLANGE, DLAMCH
      EXTERNAL           ZGEQP3, ZUNMQR, ZUNGQR, ZLAPMR, ZLATRN, ZLAREV
*
      INFO = 0
      WORKNEEDED = 0
      IF ( N .GT. 0 ) THEN
         CALL ZGEQP3( N, N, B, LDB, JPVT, DUMMY, DUMMY, -1, RWORK,
     $                IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         CALL ZUNMQR( 'R', 'N', N, N, N, B, LDB, DUMMY, A, LDA,
     $                DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         IF ( WANTZ ) THEN
            CALL ZUNGQR( N, N, N, Z, LDZ, DUMMY, DUMMY, -1, IERR )
            WORKNEEDED = MAX( WORKNEEDED, INT( DBLE( DUMMY( 1 ) ) ) )
         END IF
         WORKNEEDED = WORKNEEDED + N
      END IF
      WORKNEEDED = MAX( WORKNEEDED, 2 )
*
      IF ( LWORK .EQ. -1 ) THEN
         WORK( 1 ) = DCMPLX( DBLE( WORKNEEDED ), ZERO )
         INFO = 0
         RETURN
      END IF
      IF ( LWORK .LT. WORKNEEDED ) THEN
         INFO = -13
         RETURN
      END IF
      IF ( N .EQ. 0 ) THEN
         WORK( 1 ) = CZERO
         WORK( 2 ) = CZERO
         RETURN
      END IF
*
      NORMB = ZLANGE( 'F', N, N, B, LDB, RWORK )
      TOL = NORMB * DLAMCH( 'P' )
*
*     B = B^H
      CALL ZLATRN( N, B, LDB )
*
*     B = B(:, ::-1)
      CALL ZLAREV( 'C', N, B, LDB )
*
*     RRQR(B)
      DO I = 1, N
         JPVT( I ) = 0
      END DO
      CALL ZGEQP3( N, N, B, LDB, JPVT, WORK( 1 ), WORK( N + 1 ),
     $             LWORK - N, RWORK, IERR )
      IF ( IERR .NE. 0 ) THEN
         INFO = IERR
         RETURN
      END IF
*
*     A = A[::-1]
      CALL ZLAREV( 'R', N, A, LDA )
*     A = A[p]
      CALL ZLAPMR( .TRUE., N, N, A, LDA, JPVT )
*     A = A * Q
      CALL ZUNMQR( 'R', 'N', N, N, N, B, LDB, WORK( 1 ), A, LDA,
     $             WORK( N + 1 ), LWORK - N, IERR )
      IF ( IERR .NE. 0 ) THEN
         INFO = IERR
         RETURN
      END IF
*
      IF ( WANTQ ) THEN
*        Initialize Q = J * P * J
         DO J = 1, N
            DO I = 1, N
               Q( I, J ) = CZERO
            END DO
         END DO
         DO J = 1, N
            I = N - JPVT( N - J + 1 ) + 1
            Q( I, J ) = CONE
         END DO
      END IF
*
      IF ( WANTZ ) THEN
*        Copy B into Z
         DO J = 1, N
            DO I = 1, N
               Z( I, J ) = B( I, J )
            END DO
         END DO
         CALL ZUNGQR( N, N, N, Z, LDZ, WORK( 1 ), WORK( N + 1 ),
     $                LWORK - N, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
         CALL ZLAREV( 'C', N, Z, LDZ )
      END IF
*
*     A = A[::-1, ::-1]
      CALL ZLAREV( 'B', N, A, LDA )
*
*     B = triu(B)^H[::-1, ::-1]
      DO J = 1, N - 1
         DO I = J + 1, N
            B( I, J ) = CZERO
         END DO
      END DO
      CALL ZLATRN( N, B, LDB )
      CALL ZLAREV( 'B', N, B, LDB )
*
      WORK( 1 ) = DCMPLX( NORMB, ZERO )
      WORK( 2 ) = DCMPLX( TOL, ZERO )
*
      RETURN
      END
