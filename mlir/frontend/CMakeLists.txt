set(SRC "${BESSEL_ROOT}/src")
set(GEN "${CMAKE_CURRENT_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${GEN}")

find_program(BISON_EXE bison REQUIRED)
find_program(FLEX_EXE flex REQUIRED)

add_custom_command(
  OUTPUT "${GEN}/bessel_parser.tab.c" "${GEN}/bessel_parser.tab.h"
  COMMAND ${BISON_EXE} -d -o "${GEN}/bessel_parser.tab.c" "${SRC}/bessel_parser.y"
  DEPENDS "${SRC}/bessel_parser.y"
  COMMENT "Running bison")

add_custom_command(
  OUTPUT "${GEN}/lex.yy.c"
  COMMAND ${FLEX_EXE} -o "${GEN}/lex.yy.c" "${SRC}/bessel_lexer.l"
  DEPENDS "${SRC}/bessel_lexer.l" "${GEN}/bessel_parser.tab.h"
  COMMENT "Running flex")

# Define C files and C++ files separately
set(C_SOURCES
  ${SRC}/ast.c ${SRC}/ast_expr.c ${SRC}/const_table.c ${SRC}/stencil.c
  ${SRC}/sema.c ${SRC}/sema_scope.c ${SRC}/sema_stubs.c ${SRC}/sema_types.c
  ${SRC}/sema_expr.c ${SRC}/sema_stmt.c ${SRC}/sema_eq.c ${SRC}/sema_physics.c
  ${GEN}/bessel_parser.tab.c ${GEN}/lex.yy.c
  ${CMAKE_CURRENT_SOURCE_DIR}/bessel_frontend.c
)

# Create the library with BOTH C and C++ files
add_library(bessel_frontend STATIC
  ${C_SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/MLIRGen.cpp
)

# C-specific properties
set_target_properties(bessel_frontend PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_definitions(bessel_frontend PRIVATE _POSIX_C_SOURCE=200809L)

# Include directories (Private for C files, Public for MLIRGen.h)
target_include_directories(bessel_frontend PRIVATE ${SRC} ${GEN})
target_include_directories(bessel_frontend PUBLIC 
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
)

# Link libraries (MLIR + Math)
target_link_libraries(bessel_frontend PUBLIC 
  m
  MLIRIR
  MLIRFuncDialect
  MLIRArithDialect
  MLIRMathDialect
  MLIRComplexDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRBessel 
)