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
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>)
endif()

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
  file(GLOB BESSEL_LOWER_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/lower/*.mlir")
  file(GLOB BESSEL_LOWER_INVALID_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/lower_invalid/*.mlir")

  foreach(test_file ${BESSEL_LOWER_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(
      NAME "bessel_lower_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> --emit-affine "${test_file}")
    set_tests_properties("bessel_lower_${test_name}" PROPERTIES
      FAIL_REGULAR_EXPRESSION
      "bessel\\.(alloc|pointwise|integrate|expectation|apply|laplacian|output|coord|kinetic|potential|add|sub|compose|commutator)")
  endforeach()

  foreach(test_file ${BESSEL_LOWER_INVALID_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(
      NAME "bessel_lower_invalid_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> --emit-affine "${test_file}")
    set_tests_properties("bessel_lower_invalid_${test_name}" PROPERTIES WILL_FAIL TRUE)
  endforeach()

  file(GLOB BESSEL_LOWER_STUB_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/lower_stub/*.mlir")
  foreach(test_file ${BESSEL_LOWER_STUB_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(
      NAME "bessel_lower_stub_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> --emit-affine --stub-solvers "${test_file}")
    set_tests_properties("bessel_lower_stub_${test_name}" PROPERTIES
      FAIL_REGULAR_EXPRESSION
      "bessel\\.(alloc|pointwise|integrate|expectation|apply|laplacian|output|coord|kinetic|potential|evolve|eigensolve)")
  endforeach()
  file(GLOB BESSEL_TB_APPLY_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/opt_apply/*.mlir")
  foreach(test_file ${BESSEL_TB_APPLY_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(NAME "bessel_tb_apply_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> "--bessel-temporal-blocking=report=true" "${test_file}")
    set_tests_properties("bessel_tb_apply_${test_name}" PROPERTIES
      PASS_REGULAR_EXPRESSION "temporal blocking applied")
  endforeach()

  file(GLOB BESSEL_TB_REFUSE_TESTS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test/opt_refuse/*.mlir")
  foreach(test_file ${BESSEL_TB_REFUSE_TESTS})
    get_filename_component(test_name "${test_file}" NAME_WE)
    add_test(NAME "bessel_tb_refuse_${test_name}"
      COMMAND $<TARGET_FILE:bessel-opt> "--bessel-temporal-blocking=report=true" "${test_file}")
    set_tests_properties("bessel_tb_refuse_${test_name}" PROPERTIES
      PASS_REGULAR_EXPRESSION "temporal blocking not applied"
      FAIL_REGULAR_EXPRESSION "temporal blocking applied")
  endforeach()

  file(GLOB BESSEL_EXAMPLES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../examples/*.bessel")
  foreach(ex ${BESSEL_EXAMPLES})
    get_filename_component(test_name "${ex}" NAME_WE)
    add_test(NAME "bessel_tb_never_${test_name}"
      COMMAND sh -c "\"$1\" --emit-affine \"$2\" -o - | \"$1\" --bessel-optimize=report=true -o /dev/null"
              sh $<TARGET_FILE:bessel-opt> "${ex}")
    set_tests_properties("bessel_tb_never_${test_name}" PROPERTIES
      FAIL_REGULAR_EXPRESSION "temporal blocking applied|error")
  endforeach()
endif()
