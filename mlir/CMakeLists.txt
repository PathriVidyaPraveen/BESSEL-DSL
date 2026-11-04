cmake_minimum_required(VERSION 3.20)
project(bessel_mlir LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIR from: ${MLIR_DIR}")
message(STATUS "Using LLVM from: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>)

set(BESSEL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_subdirectory(frontend)
add_subdirectory(include/Bessel)
add_subdirectory(lib/Bessel)
add_subdirectory(tools)

# Register Bessel dialect parser, printer, and verifier tests.
include(CTest)

if(BUILD_TESTING)
  file(GLOB BESSEL_ROUNDTRIP_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/roundtrip/*.mlir")
  file(GLOB BESSEL_INVALID_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/invalid/*.mlir")

  foreach(test_file ${BESSEL_ROUNDTRIP_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(
      NAME "bessel_roundtrip_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> "${test_file}")
  endforeach()

  foreach(test_file ${BESSEL_INVALID_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(
      NAME "bessel_invalid_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> "${test_file}")
    set_tests_properties("bessel_invalid_${test_name}"
      PROPERTIES WILL_FAIL TRUE)
  endforeach()
endif()
