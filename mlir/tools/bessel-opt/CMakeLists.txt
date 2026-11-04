add_executable(bessel-opt bessel-opt.cpp)
target_link_libraries(bessel-opt PRIVATE
  MLIRBessel
  MLIROptLib
  MLIRArithDialect
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRIR
  bessel_frontend)
