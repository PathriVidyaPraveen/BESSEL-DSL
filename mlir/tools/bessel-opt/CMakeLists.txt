add_executable(bessel-opt bessel-opt.cpp)

target_include_directories(bessel-opt PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/frontend
)

target_link_libraries(bessel-opt PRIVATE
  bessel_frontend
  MLIRBesselOptimize
  MLIRBesselLowering
  MLIRBessel 
  MLIRAffineDialect
  MLIRArithDialect
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport
  MLIROptLib
)