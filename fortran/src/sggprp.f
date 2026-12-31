      SUBROUTINE SGGPRP( WANTQ, WANTZ, N, A, LDA, B, LDB, Q, LDQ,
     $                   Z, LDZ, WORK, LWORK, JPVT, INFO )
      IMPLICIT NONE
*
*     RRRQ preprocessing step for SGGEV4.
*
      LOGICAL            WANTQ, WANTZ
      INTEGER            N, LDA, LDB, LDQ, LDZ, LWORK, INFO
      INTEGER            JPVT( * )
      REAL               A( LDA, * ), B( LDB, * ), Q( LDQ, * ),
     $                   Z( LDZ, * ), WORK( * )
*
      REAL               ZERO, ONE
      PARAMETER          ( ZERO = 0.0E0, ONE = 1.0E0 )
*
      INTEGER            I, J, IERR, WORKNEEDED
      REAL               NORMB, TOL, DUMMY( 1 )
*
      REAL               SLANGE, SLAMCH
      EXTERNAL           SLANGE, SLAMCH
      EXTERNAL           SGEQP3, SORMQR, SORGQR, SLAPMR, SLATRN, SLAREV
*
      INFO = 0
      WORKNEEDED = 0
      IF ( N .GT. 0 ) THEN
         CALL SGEQP3( N, N, B, LDB, JPVT, DUMMY, DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         CALL SORMQR( 'R', 'N', N, N, N, B, LDB, DUMMY, A, LDA,
     $                DUMMY, -1, IERR )
         WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         IF ( WANTZ ) THEN
            CALL SORGQR( N, N, N, Z, LDZ, DUMMY, DUMMY, -1, IERR )
            WORKNEEDED = MAX( WORKNEEDED, INT( DUMMY( 1 ) ) )
         END IF
         WORKNEEDED = WORKNEEDED + N
      END IF
      WORKNEEDED = MAX( WORKNEEDED, 2 )
*
      IF ( LWORK .EQ. -1 ) THEN
         WORK( 1 ) = REAL( WORKNEEDED )
         INFO = 0
         RETURN
      END IF
      IF ( LWORK .LT. WORKNEEDED ) THEN
         INFO = -13
         RETURN
      END IF
      IF ( N .EQ. 0 ) THEN
         WORK( 1 ) = ZERO
         WORK( 2 ) = ZERO
         RETURN
      END IF
*
      NORMB = SLANGE( 'F', N, N, B, LDB, WORK )
      TOL = NORMB * SLAMCH( 'P' )
*
*     B = B^T
      CALL SLATRN( N, B, LDB )
*
*     B = B(:, ::-1)
      CALL SLAREV( 'C', N, B, LDB )
*
*     RRQR(B)
      DO I = 1, N
         JPVT( I ) = 0
      END DO
      CALL SGEQP3( N, N, B, LDB, JPVT, WORK( 1 ), WORK( N + 1 ),
     $             LWORK - N, IERR )
      IF ( IERR .NE. 0 ) THEN
         INFO = IERR
         RETURN
      END IF
*
*     A = A[::-1]
      CALL SLAREV( 'R', N, A, LDA )
*     A = A[p]
      CALL SLAPMR( .TRUE., N, N, A, LDA, JPVT )
*     A = A * Q
      CALL SORMQR( 'R', 'N', N, N, N, B, LDB, WORK( 1 ), A, LDA,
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
               Q( I, J ) = ZERO
            END DO
         END DO
         DO J = 1, N
            I = N - JPVT( N - J + 1 ) + 1
            Q( I, J ) = ONE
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
         CALL SORGQR( N, N, N, Z, LDZ, WORK( 1 ), WORK( N + 1 ),
     $                LWORK - N, IERR )
         IF ( IERR .NE. 0 ) THEN
            INFO = IERR
            RETURN
         END IF
         CALL SLAREV( 'C', N, Z, LDZ )
      END IF
*
*     A = A[::-1, ::-1]
      CALL SLAREV( 'B', N, A, LDA )
*
*     B = triu(B)^T[::-1, ::-1]
      DO J = 1, N - 1
         DO I = J + 1, N
            B( I, J ) = ZERO
         END DO
      END DO
      CALL SLATRN( N, B, LDB )
      CALL SLAREV( 'B', N, B, LDB )
*
      WORK( 1 ) = NORMB
      WORK( 2 ) = TOL
*
      RETURN
      END
