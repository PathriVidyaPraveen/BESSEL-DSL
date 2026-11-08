add_library(MLIRBessel STATIC BesselDialect.cpp BesselOps.cpp)
add_dependencies(MLIRBessel BesselOpsIncGen)
target_include_directories(MLIRBessel PUBLIC
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include)
target_link_libraries(MLIRBessel PUBLIC MLIRIR MLIRSideEffectInterfaces)

add_library(MLIRBesselLowering STATIC LowerToAffine.cpp EquationCodegen.cpp)
add_dependencies(MLIRBesselLowering BesselOpsIncGen)
target_include_directories(MLIRBesselLowering PUBLIC
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include)
target_link_libraries(MLIRBesselLowering PUBLIC
  MLIRBessel
  MLIRAffineDialect
  MLIRArithDialect
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRPass
  MLIRIR
  MLIRSupport)