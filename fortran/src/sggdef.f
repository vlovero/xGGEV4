      SUBROUTINE SGGDEF( COMPVL, COMPVR, N, K, A, LDA, B, LDB,
     $                   VL, LDVL, VR, LDVR, WORK, LWORK, INFO )
      IMPLICIT NONE
*
*     Deflation of K infinite eigenvalues for SGGEV4.
*
      LOGICAL            COMPVL, COMPVR
      INTEGER            N, K, LDA, LDB, LDVL, LDVR, LWORK, INFO
      REAL               A( LDA, * ), B( LDB, * ), VL( LDVL, * ),
     $                   VR( LDVR, * ), WORK( * )
*
      REAL               ZERO
      PARAMETER          ( ZERO = 0.0E0 )
*
      INTEGER            I, J, REM
*
      EXTERNAL           SGEQRF, SORMQR, SGERQF, SORMRQ
*
      INFO = 0
      IF ( K .LE. 0 .OR. N .LE. 0 ) THEN
         RETURN
      END IF
*
      REM = N - K
*
*     QR portion (unpivoted) on A(:, 1:K)
      CALL SGEQRF( N, K, A, LDA, WORK( 1 ), WORK( K + 1 ),
     $             LWORK - K, INFO )
      IF ( INFO .NE. 0 ) THEN
         RETURN
      END IF
*
      IF ( REM .GT. 0 ) THEN
         CALL SORMQR( 'L', 'T', N, REM, K, A, LDA, WORK( 1 ),
     $                A( 1, K + 1 ), LDA, WORK( K + 1 ),
     $                LWORK - K, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
         CALL SORMQR( 'L', 'T', N, REM, K, A, LDA, WORK( 1 ),
     $                B( 1, K + 1 ), LDB, WORK( K + 1 ),
     $                LWORK - K, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
      IF ( COMPVL ) THEN
         CALL SORMQR( 'R', 'N', N, N, K, A, LDA, WORK( 1 ),
     $                VL, LDVL, WORK( K + 1 ), LWORK - K, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
      END IF
*
*     RQ portion (unpivoted) on B(K+1:N, K+1:N)
      IF ( REM .GT. 0 ) THEN
         CALL SGERQF( REM, REM, B( K + 1, K + 1 ), LDB, WORK( 1 ),
     $                WORK( REM + 1 ), LWORK - REM, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
         CALL SORMRQ( 'R', 'T', N, REM, REM, B( K + 1, K + 1 ), LDB,
     $                WORK( 1 ), A( 1, K + 1 ), LDA, WORK( REM + 1 ),
     $                LWORK - REM, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
         CALL SORMRQ( 'R', 'T', K, REM, REM, B( K + 1, K + 1 ), LDB,
     $                WORK( 1 ), B( 1, K + 1 ), LDB, WORK( REM + 1 ),
     $                LWORK - REM, INFO )
         IF ( INFO .NE. 0 ) THEN
            RETURN
         END IF
         IF ( COMPVR ) THEN
            CALL SORMRQ( 'R', 'T', N, REM, REM, B( K + 1, K + 1 ), LDB,
     $                   WORK( 1 ), VR( 1, K + 1 ), LDVR,
     $                   WORK( REM + 1 ), LWORK - REM, INFO )
            IF ( INFO .NE. 0 ) THEN
               RETURN
            END IF
         END IF
      END IF
*
      DO J = 1, MIN( K, N - 1 )
         DO I = J + 1, N
            A( I, J ) = ZERO
         END DO
      END DO
      DO J = K + 1, N - 1
         DO I = J + 1, N
            B( I, J ) = ZERO
         END DO
      END DO
*
      RETURN
      END
