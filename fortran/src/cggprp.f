      SUBROUTINE CGGPRP( WANTQ, WANTZ, N, A, LDA, B, LDB, Q, LDQ,
     $                   Z, LDZ, WORK, LWORK, RWORK, JPVT, INFO )
      IMPLICIT NONE
*
*     RRRQ preprocessing step for CGGEV4.
*
      LOGICAL            WANTQ, WANTZ
      INTEGER            N, LDA, LDB, LDQ, LDZ, LWORK, INFO
      INTEGER            JPVT( * )
      REAL               RWORK( * )
      COMPLEX            A( LDA, * ), B( LDB, * ), Q( LDQ, * ),
     $                   Z( LDZ, * ), WORK( * )
*
      REAL               ZERO
      PARAMETER          ( ZERO = 0.0E0 )
      COMPLEX            CZERO, CONE
      PARAMETER          ( CZERO = ( 0.0E0, 0.0E0 ),
     $                     CONE = ( 1.0E0, 0.0E0 ) )
*
      INTEGER            I, J, IERR, WORKNEEDED
      REAL               NORMB, TOL
      COMPLEX            DUMMY( 1 )
*
      REAL               CLANGE, SLAMCH
      EXTERNAL           CLANGE, SLAMCH
      EXTERNAL           CGEQP3, CUNMQR, CUNGQR, CLAPMR, CLATRN, CLAREV
*
      INFO = 0
      WORKNEEDED = 0
      IF ( N .GT. 0 ) THEN
         CALL CGEQP3( N, N, B, LDB, JPVT, DUMMY, DUMMY, -1, RWORK,
     $                IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( REAL( DUMMY( 1 ) ) ) )
         CALL CUNMQR( 'R', 'N', N, N, N, B, LDB, DUMMY, A, LDA,
     $                DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( REAL( DUMMY( 1 ) ) ) )
         IF ( WANTZ ) THEN
            CALL CUNGQR( N, N, N, Z, LDZ, DUMMY, DUMMY, -1, IERR )
            WORKNEEDED = MAX( WORKNEEDED, INT( REAL( DUMMY( 1 ) ) ) )
         END IF
         WORKNEEDED = WORKNEEDED + N
      END IF
      WORKNEEDED = MAX( WORKNEEDED, 2 )
*
      IF ( LWORK .EQ. -1 ) THEN
         WORK( 1 ) = CMPLX( REAL( WORKNEEDED ), ZERO )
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
      NORMB = CLANGE( 'F', N, N, B, LDB, RWORK )
      TOL = NORMB * SLAMCH( 'P' )
*
*     B = B^H
      CALL CLATRN( N, B, LDB )
*
*     B = B(:, ::-1)
      CALL CLAREV( 'C', N, B, LDB )
*
*     RRQR(B)
      DO I = 1, N
         JPVT( I ) = 0
      END DO
      CALL CGEQP3( N, N, B, LDB, JPVT, WORK( 1 ), WORK( N + 1 ),
     $             LWORK - N, RWORK, IERR )
      IF ( IERR .NE. 0 ) THEN
         INFO = IERR
         RETURN
      END IF
*
*     A = A[::-1]
      CALL CLAREV( 'R', N, A, LDA )
*     A = A[p]
      CALL CLAPMR( .TRUE., N, N, A, LDA, JPVT )
*     A = A * Q
      CALL CUNMQR( 'R', 'N', N, N, N, B, LDB, WORK( 1 ), A, LDA,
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
         CALL CUNGQR( N, N, N, Z, LDZ, WORK( 1 ), WORK( N + 1 ),
     $                LWORK - N, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
         CALL CLAREV( 'C', N, Z, LDZ )
      END IF
*
*     A = A[::-1, ::-1]
      CALL CLAREV( 'B', N, A, LDA )
*
*     B = triu(B)^H[::-1, ::-1]
      DO J = 1, N - 1
         DO I = J + 1, N
            B( I, J ) = CZERO
         END DO
      END DO
      CALL CLATRN( N, B, LDB )
      CALL CLAREV( 'B', N, B, LDB )
*
      WORK( 1 ) = CMPLX( NORMB, ZERO )
      WORK( 2 ) = CMPLX( TOL, ZERO )
*
      RETURN
      END
