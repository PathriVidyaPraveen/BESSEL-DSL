# proves we can build and link against MLIR 17
add_executable(mlir_smoke mlir_smoke.cpp)
target_link_libraries(mlir_smoke PRIVATE MLIRIR MLIRArithDialect MLIRFuncDialect)

# proves the C front end works when called from C++
add_executable(frontend_smoke frontend_smoke.cpp)
target_link_libraries(frontend_smoke PRIVATE bessel_frontend)

# optional: checks the old C headers can be included from C++
add_library(bessel_header_check OBJECT EXCLUDE_FROM_ALL header_check.cpp)
target_include_directories(bessel_header_check PRIVATE ${BESSEL_ROOT}/src)
add_subdirectory(bessel-opt)
add_subdirectory(bessel)