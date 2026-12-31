cmake_minimum_required(VERSION 3.12)
project(fxggev4 VERSION 0.1.0 LANGUAGES Fortran)

include(GNUInstallDirs)

# ==============================================================================
# 1. Build the Fortran Library (STATIC -> libfxggev4.a)
# ==============================================================================
file(GLOB LIB_SOURCES "src/*.f")

add_library(fxggev4 STATIC ${LIB_SOURCES})

# Link against Fortran xtgevc3 (fxgtevc3) and BLAS/LAPACK
target_link_libraries(fxggev4 PUBLIC fxgtevc3 ${BLAS_LIBRARIES})

# ==============================================================================
# 2. Create Test Executables
# ==============================================================================
enable_testing()

file(GLOB TEST_SOURCES "tests/*.f")
set(TEST_TARGETS "")

foreach(TEST_SRC ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
    set(FULL_TEST_NAME "f${TEST_NAME}")

    add_executable(${FULL_TEST_NAME} ${TEST_SRC})

    if(TARGET lapack_eig_test)
        target_link_libraries(${FULL_TEST_NAME} PRIVATE lapack_eig_test)
    endif()
    target_link_libraries(${FULL_TEST_NAME} PRIVATE fxggev4)

    add_test(NAME ${FULL_TEST_NAME} COMMAND ${FULL_TEST_NAME})
    list(APPEND TEST_TARGETS ${FULL_TEST_NAME})
endforeach()

# ==============================================================================
# 3. Install Rules
# ==============================================================================
install(TARGETS fxggev4
    EXPORT fxggev4Targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(TEST_TARGETS)
    install(TARGETS ${TEST_TARGETS}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}/fortran
    )
endif()
