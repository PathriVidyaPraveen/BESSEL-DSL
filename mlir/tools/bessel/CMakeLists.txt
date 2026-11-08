# Every compiled program is linked with this library (bessel_main.c has main).
add_library(bessel_rt STATIC
  ${BESSEL_ROOT}/runtime/bessel_runtime.c
  ${BESSEL_ROOT}/runtime/bessel_runtime_mlir.c
  ${BESSEL_ROOT}/runtime/bessel_eigs.c
  ${BESSEL_ROOT}/runtime/bessel_main.c)
target_include_directories(bessel_rt PRIVATE ${BESSEL_ROOT}/runtime)
set_target_properties(bessel_rt PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# clang from the same LLVM install (the driver's last step)
find_program(BESSEL_CLANG_PATH clang HINTS ${LLVM_TOOLS_BINARY_DIR} NO_DEFAULT_PATH)
if(NOT BESSEL_CLANG_PATH)
  set(BESSEL_CLANG_PATH clang)
endif()
message(STATUS "bessel driver uses clang: ${BESSEL_CLANG_PATH}")

add_executable(bessel bessel.cpp)
add_dependencies(bessel bessel_rt)
target_compile_definitions(bessel PRIVATE
  BESSEL_RUNTIME_LIB="$<TARGET_FILE:bessel_rt>"
  BESSEL_CLANG="${BESSEL_CLANG_PATH}")
target_include_directories(bessel PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/frontend)
target_link_libraries(bessel PRIVATE
  bessel_frontend
  MLIRBesselOptimize
  MLIRBesselLowering
  MLIRBessel
  MLIRAffineDialect
  MLIRArithDialect
  MLIRArithTransforms
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRMemRefTransforms
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRAffineToStandard
  MLIRSCFToControlFlow
  MLIRVectorToSCF
  MLIRVectorToLLVM
  MLIRComplexToStandard
  MLIRComplexToLLVM
  MLIRMathToLLVM
  MLIRMathToLibm
  MLIRMemRefToLLVM
  MLIRArithToLLVM
  MLIRFuncToLLVM
  MLIRControlFlowToLLVM
  MLIRReconcileUnrealizedCasts
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport)