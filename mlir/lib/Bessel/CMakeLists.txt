add_library(MLIRBessel STATIC BesselDialect.cpp BesselOps.cpp)
add_dependencies(MLIRBessel BesselOpsIncGen)
target_include_directories(MLIRBessel PUBLIC
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include)
target_link_libraries(MLIRBessel PUBLIC MLIRIR MLIRSideEffectInterfaces)
